//! Model manager for local GGUF import, resumable downloads, and active-model selection.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::{info, warn};

use crate::catalog::{Catalog, CatalogModel};
use crate::db::Db;
use crate::hardware::HardwareProbe;
use crate::inference::InferenceEngine;
use crate::{BoxFuture, CancelFlag};

use super::download::{
    CurlDownloader, Downloader, finalize_verified, sha256_file_hex, validate_trusted_url,
    verify_sha256,
};
use super::error::ModelError;
use super::gguf::read_gguf_metadata;
use super::installed::{InstalledModel, SqliteInstalledModelStore};
use super::job::{DownloadJob, DownloadStatus, SqliteDownloadJobStore};

/// Required free disk space margin (1 GiB) above a model's file size.
pub const DISK_SAFETY_MARGIN_BYTES: u64 = 1024 * 1024 * 1024;

/// Service interface for managing installed and downloadable GGUF models.
pub trait ModelManager: Send + Sync {
    /// Validates a local GGUF file, computes its SHA-256, and records it as installed.
    fn import_local_gguf(&self, path: &Path) -> Result<InstalledModel, ModelError>;

    /// Downloads, verifies, and installs a catalog model.
    fn download<'a>(
        &'a self,
        model: &'a CatalogModel,
    ) -> BoxFuture<'a, Result<InstalledModel, ModelError>>;

    /// Signals cancellation for an in-flight download and marks its job paused.
    fn cancel_download(&self, model_id: &str) -> Result<(), ModelError>;

    /// Deletes an installed model from disk and SQLite, unloading it first if active.
    fn delete<'a>(&'a self, model_id: &'a str) -> BoxFuture<'a, Result<(), ModelError>>;

    /// Marks an installed model as the active model.
    fn set_active(&self, model_id: &str) -> Result<(), ModelError>;

    /// Returns the currently active installed model, if any.
    fn active(&self) -> Result<Option<InstalledModel>, ModelError>;

    /// Lists all installed models.
    fn installed(&self) -> Result<Vec<InstalledModel>, ModelError>;

    /// Resumes any `pending` or interrupted `downloading` jobs found in SQLite.
    fn resume_pending_downloads<'a>(
        &'a self,
        catalog: &'a Catalog,
    ) -> BoxFuture<'a, Result<Vec<InstalledModel>, ModelError>>;

    /// Lists all persisted download jobs (active, paused, failed, completed).
    fn download_jobs(&self) -> Result<Vec<DownloadJob>, ModelError>;

    /// Cancels an active download, deletes its partial file, and clears its job so it can restart cleanly.
    fn discard_download(&self, model_id: &str) -> Result<(), ModelError>;
}

struct ActiveDownload {
    cancel: CancelFlag,
    discard: Arc<AtomicBool>,
    /// Unique claim token; the guard that created the entry may only
    /// remove it while this token is still installed.
    token: u64,
}

static NEXT_ACTIVE_DOWNLOAD_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Default [`ModelManager`] backed by SQLite stores and a [`Downloader`].
#[derive(Clone)]
pub struct DefaultModelManager {
    store: SqliteInstalledModelStore,
    jobs: SqliteDownloadJobStore,
    models_dir: PathBuf,
    downloader: Arc<dyn Downloader>,
    hardware_probe: Option<Arc<dyn HardwareProbe>>,
    engine: Option<Arc<dyn InferenceEngine>>,
    active_downloads: Arc<Mutex<HashMap<String, ActiveDownload>>>,
}

impl DefaultModelManager {
    /// Creates a new [`DefaultModelManager`] sharing `db` with default settings.
    pub fn new(db: Arc<Db>) -> Self {
        Self {
            store: SqliteInstalledModelStore::new(Arc::clone(&db)),
            jobs: SqliteDownloadJobStore::new(db),
            models_dir: PathBuf::from("models"),
            downloader: Arc::new(CurlDownloader::default()),
            hardware_probe: None,
            engine: None,
            active_downloads: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Sets the directory where downloaded `.part` and `.gguf` files are stored.
    pub fn with_models_dir(mut self, models_dir: impl Into<PathBuf>) -> Self {
        self.models_dir = models_dir.into();
        self
    }

    /// Sets the [`Downloader`] implementation used for fetching models.
    pub fn with_downloader(mut self, downloader: Arc<dyn Downloader>) -> Self {
        self.downloader = downloader;
        self
    }

    /// Sets the [`HardwareProbe`] used to check free disk space before downloading.
    pub fn with_hardware_probe(mut self, probe: Arc<dyn HardwareProbe>) -> Self {
        self.hardware_probe = Some(probe);
        self
    }

    /// Sets the [`InferenceEngine`] unloaded before deleting an active model.
    pub fn with_engine(mut self, engine: Arc<dyn InferenceEngine>) -> Self {
        self.engine = Some(engine);
        self
    }

    /// Returns a reference to the underlying [`SqliteInstalledModelStore`].
    pub fn store(&self) -> &SqliteInstalledModelStore {
        &self.store
    }

    /// Returns a reference to the underlying [`SqliteDownloadJobStore`].
    pub fn jobs(&self) -> &SqliteDownloadJobStore {
        &self.jobs
    }

    fn check_disk_space(&self, size_bytes: u64) -> Result<(), ModelError> {
        let Some(probe) = &self.hardware_probe else {
            return Ok(());
        };
        let info = probe
            .probe(&self.models_dir)
            .map_err(|err| ModelError::Io(std::io::Error::other(err.to_string())))?;
        let needed_bytes = size_bytes.saturating_add(DISK_SAFETY_MARGIN_BYTES);
        if needed_bytes > info.free_disk_bytes {
            return Err(ModelError::InsufficientDiskSpace {
                needed_bytes,
                available_bytes: info.free_disk_bytes,
            });
        }
        Ok(())
    }

    fn register_active_download(
        &self,
        model_id: &str,
    ) -> Result<(CancelFlag, Arc<AtomicBool>, ActiveDownloadGuard), ModelError> {
        let flag = CancelFlag::new();
        let discard = Arc::new(AtomicBool::new(false));
        let token = NEXT_ACTIVE_DOWNLOAD_TOKEN.fetch_add(1, Ordering::AcqRel);
        let mut guard = lock_active_downloads(&self.active_downloads);
        if guard.contains_key(model_id) {
            return Err(ModelError::AlreadyDownloading(model_id.to_string()));
        }
        guard.insert(
            model_id.to_string(),
            ActiveDownload {
                cancel: flag.clone(),
                discard: Arc::clone(&discard),
                token,
            },
        );
        let drop_guard = ActiveDownloadGuard {
            model_id: model_id.to_string(),
            token,
            active_downloads: Arc::clone(&self.active_downloads),
        };
        Ok((flag, discard, drop_guard))
    }
}

impl ModelManager for DefaultModelManager {
    fn import_local_gguf(&self, path: &Path) -> Result<InstalledModel, ModelError> {
        let _gguf = read_gguf_metadata(path)?;
        let size_bytes = std::fs::metadata(path)?.len();
        let sha256 = sha256_file_hex(path)?;
        let prefix_len = sha256.len().min(12);
        let model_id = format!("local-{}", &sha256[..prefix_len]);

        let existing_active = self
            .store
            .get(&model_id)?
            .is_some_and(|existing| existing.is_active);

        let installed = InstalledModel {
            model_id,
            file_path: path.to_path_buf(),
            sha256,
            size_bytes,
            installed_at: unix_now_secs(),
            is_active: existing_active,
        };

        self.store.upsert(&installed)?;
        Ok(installed)
    }

    fn download<'a>(
        &'a self,
        model: &'a CatalogModel,
    ) -> BoxFuture<'a, Result<InstalledModel, ModelError>> {
        Box::pin(async move {
            // Claim the model id first, before any job/file side effects, so
            // a duplicate Download/Retry is rejected instead of sharing the
            // same `.part` file with the in-flight download.
            let (cancel, discard, _active_guard) = self.register_active_download(&model.id)?;
            validate_trusted_url(&model.url)?;
            tokio::fs::create_dir_all(&self.models_dir).await?;
            self.check_disk_space(model.size_bytes)?;

            let part_path = self.models_dir.join(format!("{}.part", model.file_name));
            let final_path = self.models_dir.join(&model.file_name);
            let initial_bytes = part_file_len(&part_path).await;

            let job = DownloadJob {
                model_id: model.id.clone(),
                url: model.url.clone(),
                part_path: part_path.clone(),
                total_bytes: model.size_bytes,
                downloaded_bytes: initial_bytes,
                status: DownloadStatus::Pending,
                error_message: None,
                updated_at: unix_now_secs(),
            };
            self.jobs.upsert(&job)?;
            self.jobs.update_status(
                &model.id,
                DownloadStatus::Downloading,
                initial_bytes,
                None,
                unix_now_secs(),
            )?;

            let fetch_fut = self
                .downloader
                .fetch(&model.url, &part_path, cancel.clone());
            tokio::pin!(fetch_fut);
            let mut progress_tick = tokio::time::interval(std::time::Duration::from_millis(200));
            progress_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let fetch_res = loop {
                tokio::select! {
                    res = &mut fetch_fut => break res,
                    _ = progress_tick.tick() => {
                        let bytes = part_file_len(&part_path).await;
                        let _ = self.jobs.update_progress(&model.id, bytes, unix_now_secs());
                    }
                }
            };

            let downloaded_bytes = part_file_len(&part_path).await;
            match fetch_res {
                Ok(()) => {
                    // A cancel/discard may have arrived while fetch was
                    // finishing; do not enter verification on a stale Ok.
                    if discard.load(Ordering::Acquire) || cancel.is_cancelled() {
                        abort_verification(
                            &self.jobs,
                            &model.id,
                            &part_path,
                            &final_path,
                            false,
                            discard.load(Ordering::Acquire),
                            downloaded_bytes,
                        )
                        .await?;
                        return Err(ModelError::Cancelled);
                    }
                    self.jobs.update_status(
                        &model.id,
                        DownloadStatus::Verifying,
                        downloaded_bytes,
                        None,
                        unix_now_secs(),
                    )?;
                }
                Err(ModelError::Cancelled) if discard.load(Ordering::Acquire) => {
                    // Intentionally ignore: best-effort cleanup of a discarded partial download.
                    let _ = tokio::fs::remove_file(&part_path).await;
                    let _ = self.jobs.delete(&model.id);
                    return Err(ModelError::Cancelled);
                }
                Err(ModelError::Cancelled) => {
                    self.jobs.update_status(
                        &model.id,
                        DownloadStatus::Paused,
                        downloaded_bytes,
                        Some("cancelled by user"),
                        unix_now_secs(),
                    )?;
                    return Err(ModelError::Cancelled);
                }
                Err(ModelError::DownloadPaused(reason)) => {
                    self.jobs.update_status(
                        &model.id,
                        DownloadStatus::Paused,
                        downloaded_bytes,
                        Some(&reason),
                        unix_now_secs(),
                    )?;
                    return Err(ModelError::DownloadPaused(reason));
                }
                Err(err) => {
                    let msg = err.to_string();
                    self.jobs.update_status(
                        &model.id,
                        DownloadStatus::Failed,
                        downloaded_bytes,
                        Some(&msg),
                        unix_now_secs(),
                    )?;
                    return Err(err);
                }
            }

            if let Err(err) = verify_sha256(&part_path, model.size_bytes, &model.sha256).await {
                if discard.load(Ordering::Acquire) {
                    abort_verification(
                        &self.jobs,
                        &model.id,
                        &part_path,
                        &final_path,
                        false,
                        true,
                        downloaded_bytes,
                    )
                    .await?;
                    return Err(ModelError::Cancelled);
                }
                let remaining_bytes = part_file_len(&part_path).await;
                let msg = err.to_string();
                self.jobs.update_status(
                    &model.id,
                    DownloadStatus::Failed,
                    remaining_bytes,
                    Some(&msg),
                    unix_now_secs(),
                )?;
                return Err(err);
            }

            // Re-check after hashing (the slow step) but before the rename.
            if discard.load(Ordering::Acquire) || cancel.is_cancelled() {
                abort_verification(
                    &self.jobs,
                    &model.id,
                    &part_path,
                    &final_path,
                    false,
                    discard.load(Ordering::Acquire),
                    downloaded_bytes,
                )
                .await?;
                return Err(ModelError::Cancelled);
            }

            if let Err(err) = finalize_verified(&part_path, &final_path).await {
                let remaining_bytes = part_file_len(&part_path).await;
                let msg = err.to_string();
                self.jobs.update_status(
                    &model.id,
                    DownloadStatus::Failed,
                    remaining_bytes,
                    Some(&msg),
                    unix_now_secs(),
                )?;
                return Err(err);
            }

            // Final check before recording the install in the DB.
            if discard.load(Ordering::Acquire) || cancel.is_cancelled() {
                abort_verification(
                    &self.jobs,
                    &model.id,
                    &part_path,
                    &final_path,
                    true,
                    discard.load(Ordering::Acquire),
                    model.size_bytes,
                )
                .await?;
                return Err(ModelError::Cancelled);
            }

            let existing_active = self
                .store
                .get(&model.id)?
                .is_some_and(|existing| existing.is_active);
            let installed = InstalledModel {
                model_id: model.id.clone(),
                file_path: final_path,
                sha256: model.sha256.clone(),
                size_bytes: model.size_bytes,
                installed_at: unix_now_secs(),
                is_active: existing_active,
            };

            self.store.upsert(&installed)?;
            self.jobs.update_status(
                &model.id,
                DownloadStatus::Completed,
                model.size_bytes,
                None,
                unix_now_secs(),
            )?;

            info!(model_id = %installed.model_id, size_bytes = installed.size_bytes, "model installed");
            Ok(installed)
        })
    }

    fn cancel_download(&self, model_id: &str) -> Result<(), ModelError> {
        {
            let guard = lock_active_downloads(&self.active_downloads);
            if let Some(active) = guard.get(model_id) {
                active.cancel.cancel();
            }
        }

        if let Some(job) = self.jobs.get(model_id)?
            && matches!(
                job.status,
                DownloadStatus::Pending | DownloadStatus::Downloading | DownloadStatus::Verifying
            )
        {
            let current_bytes = std::fs::metadata(&job.part_path)
                .map(|m| m.len())
                .unwrap_or(job.downloaded_bytes);
            self.jobs.update_status(
                model_id,
                DownloadStatus::Paused,
                current_bytes,
                Some("cancelled by user"),
                unix_now_secs(),
            )?;
        }

        Ok(())
    }

    fn download_jobs(&self) -> Result<Vec<DownloadJob>, ModelError> {
        self.jobs.list()
    }

    fn discard_download(&self, model_id: &str) -> Result<(), ModelError> {
        let mut active = false;
        {
            let guard = lock_active_downloads(&self.active_downloads);
            if let Some(download) = guard.get(model_id) {
                download.discard.store(true, Ordering::Release);
                download.cancel.cancel();
                active = true;
            }
        }

        let job = self.jobs.get(model_id)?;
        // Final file derived from the job's `.part` path, but only when the
        // model is not installed: an installed file belongs to `delete()`.
        let uninstalled_final = match &job {
            Some(job) if self.store.get(model_id)?.is_none() => final_path_for_part(&job.part_path),
            _ => None,
        };

        if active {
            // The running download task removes the `.part` and job row once
            // fetch/verification exits. Remove a stale final file now so a
            // retry cannot finalize over it; the task's discard check will
            // re-clean if a rename already happened.
            if let Some(job) = &job
                && matches!(
                    job.status,
                    DownloadStatus::Pending
                        | DownloadStatus::Downloading
                        | DownloadStatus::Verifying
                )
            {
                let current_bytes = std::fs::metadata(&job.part_path)
                    .map(|m| m.len())
                    .unwrap_or(job.downloaded_bytes);
                self.jobs.update_status(
                    model_id,
                    DownloadStatus::Paused,
                    current_bytes,
                    Some("cancelled by user"),
                    unix_now_secs(),
                )?;
            }
            if let Some(final_path) = uninstalled_final {
                remove_file_if_exists(&final_path)?;
            }
            return Ok(());
        }

        if let Some(job) = &job {
            remove_file_if_exists(&job.part_path)?;
            if let Some(final_path) = uninstalled_final {
                remove_file_if_exists(&final_path)?;
            }
            self.jobs.delete(model_id)?;
        }
        Ok(())
    }

    fn delete<'a>(&'a self, model_id: &'a str) -> BoxFuture<'a, Result<(), ModelError>> {
        Box::pin(async move {
            let Some(installed) = self.store.get(model_id)? else {
                return Err(ModelError::NotFound(model_id.to_string()));
            };

            if installed.is_active {
                if let Some(engine) = &self.engine
                    && let Err(err) = engine.unload().await
                {
                    warn!(model_id, error = %err, "failed to unload active model before delete");
                }
                self.store.clear_active()?;
            }

            match tokio::fs::remove_file(&installed.file_path).await {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(ModelError::Io(err)),
            }

            self.store.delete(model_id)?;
            // Intentionally ignore: a locally imported model may not have a download_job row.
            let _ = self.jobs.delete(model_id)?;

            info!(model_id, "model deleted");
            Ok(())
        })
    }

    fn set_active(&self, model_id: &str) -> Result<(), ModelError> {
        self.store.set_active(model_id)
    }

    fn active(&self) -> Result<Option<InstalledModel>, ModelError> {
        self.store.get_active()
    }

    fn installed(&self) -> Result<Vec<InstalledModel>, ModelError> {
        self.store.list()
    }

    fn resume_pending_downloads<'a>(
        &'a self,
        catalog: &'a Catalog,
    ) -> BoxFuture<'a, Result<Vec<InstalledModel>, ModelError>> {
        Box::pin(async move {
            let pending = self.jobs.list_pending()?;
            let mut resumed = Vec::new();

            for job in pending {
                let Some(catalog_model) = catalog.models.iter().find(|m| m.id == job.model_id)
                else {
                    warn!(model_id = %job.model_id, "pending download model missing from catalog");
                    self.jobs.update_status(
                        &job.model_id,
                        DownloadStatus::Failed,
                        job.downloaded_bytes,
                        Some("model not found in catalog"),
                        unix_now_secs(),
                    )?;
                    continue;
                };

                let installed = self.download(catalog_model).await?;
                resumed.push(installed);
            }

            Ok(resumed)
        })
    }
}

struct ActiveDownloadGuard {
    model_id: String,
    token: u64,
    active_downloads: Arc<Mutex<HashMap<String, ActiveDownload>>>,
}

impl Drop for ActiveDownloadGuard {
    fn drop(&mut self) {
        let mut guard = lock_active_downloads(&self.active_downloads);
        // Only remove the entry this guard claimed: a newer download for
        // the same id must not lose its cancellation entry.
        if guard
            .get(&self.model_id)
            .is_some_and(|entry| entry.token == self.token)
        {
            guard.remove(&self.model_id);
        }
    }
}

fn lock_active_downloads(
    lock: &Mutex<HashMap<String, ActiveDownload>>,
) -> std::sync::MutexGuard<'_, HashMap<String, ActiveDownload>> {
    match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Cleans up after a cancel/discard observed during verification and
/// returns so the caller can return [`ModelError::Cancelled`].
///
/// Discard removes the `.part` (or the already-renamed final file) and the
/// job row. Pause keeps the `.part` for resume: if the rename already
/// happened, the final file is renamed back to `.part` instead of being
/// installed.
async fn abort_verification(
    jobs: &SqliteDownloadJobStore,
    model_id: &str,
    part_path: &Path,
    final_path: &Path,
    final_renamed: bool,
    discard: bool,
    downloaded_bytes: u64,
) -> Result<(), ModelError> {
    if discard {
        // Intentionally ignore: best-effort cleanup, as in the fetch path.
        if final_renamed {
            let _ = tokio::fs::remove_file(final_path).await;
        } else {
            let _ = tokio::fs::remove_file(part_path).await;
        }
        let _ = jobs.delete(model_id);
        return Ok(());
    }
    if final_renamed && tokio::fs::rename(final_path, part_path).await.is_err() {
        // Rollback failed; drop the orphaned final file rather than leave
        // an uninstalled GGUF behind. A later download restarts from 0.
        let _ = tokio::fs::remove_file(final_path).await;
    }
    jobs.update_status(
        model_id,
        DownloadStatus::Paused,
        downloaded_bytes,
        Some("cancelled by user"),
        unix_now_secs(),
    )?;
    Ok(())
}

/// Derives the final `.gguf` path from a `<file_name>.part` path.
fn final_path_for_part(part_path: &Path) -> Option<PathBuf> {
    let stem = part_path.file_name()?.to_str()?.strip_suffix(".part")?;
    if stem.is_empty() {
        return None;
    }
    Some(part_path.with_file_name(stem))
}

fn remove_file_if_exists(path: &Path) -> Result<(), ModelError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(ModelError::Io(err)),
    }
}

async fn part_file_len(path: &Path) -> u64 {
    tokio::fs::metadata(path)
        .await
        .map(|m| m.len())
        .unwrap_or(0)
}

fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}
