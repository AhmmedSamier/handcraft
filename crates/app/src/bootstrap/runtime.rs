//! Dedicated background OS thread running a tokio `current_thread` runtime.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use tokio::sync::{mpsc, watch};

use super::state::AppState;

/// Interval between periodic idle-unload checks in [`BackgroundRuntime`].
const IDLE_CHECK_INTERVAL: Duration = Duration::from_secs(30);

/// Commands dispatched from the Slint UI thread to the background runtime.
#[derive(Debug, Clone)]
pub enum AppCommand {
    /// Load persisted settings and reconcile OS autostart state.
    LoadSettings,
    /// Enable or disable launching Handcraft on OS login (`--tray`).
    SetRunOnStartup {
        /// Desired autostart state.
        enabled: bool,
    },
    /// Connects a third-party API provider and unloads the local model.
    ConnectApi {
        /// Provider index from the Settings UI ComboBox.
        provider_index: i32,
        /// Custom OpenAI-compatible base URL (when provider_index == 6).
        base_url: String,
        /// Secret API key.
        api_key: String,
        /// Model identifier.
        model: String,
    },
    /// Tests a third-party API key and endpoint without switching modes.
    TestApi {
        /// Provider index from the Settings UI ComboBox.
        provider_index: i32,
        /// Custom OpenAI-compatible base URL (when provider_index == 6).
        base_url: String,
        /// Secret API key.
        api_key: String,
        /// Model identifier.
        model: String,
    },
    /// Updates the model name for an already-connected API provider using the vault key.
    UpdateModel {
        /// Provider index from the Settings UI ComboBox.
        provider_index: i32,
        /// Custom OpenAI-compatible base URL (when provider_index == 6).
        base_url: String,
        /// Model identifier.
        model: String,
    },
    /// Disconnects the third-party API provider and returns to local mode.
    DisconnectApi,
    /// Asks the connected API to recommend a low-RAM local model.
    RecommendLocalViaApi,
    /// Import a local `.gguf` file and mark it as the active model.
    ImportAndActivateModel {
        /// Path to the local `.gguf` file.
        path: PathBuf,
    },
    /// Warm the cache index after startup (with `INDEX_WARM_DELAY` on `--tray`).
    WarmStartup {
        /// Whether the app started in tray mode.
        start_in_tray: bool,
    },
    /// Global hotkey was pressed by the user.
    HotkeyPressed,
    /// User clicked Use/Copy on the Quick-fix card.
    UseQuickFix,
    /// User clicked Use/Copy on AI suggestion card `index`.
    UseSuggestion {
        /// Zero-based suggestion card index.
        index: usize,
    },
    /// Popup window was closed or cancelled.
    ClosePopup,
    /// Typing in the instruction box cancels any running assist request.
    CancelAssist,
    /// Submit a rewrite instruction from the popup instruction box.
    SubmitInstruction {
        /// Rewrite instruction text.
        instruction: String,
    },
    /// Run `ImprovePrompt` on the captured text.
    ImprovePrompt,
    /// Generate the next batch of suggestions up to `MAX_SUGGESTIONS`.
    MoreSuggestions,
    /// Load a page of cached entries.
    LoadCachePage {
        /// Zero-based page index.
        page: usize,
    },
    /// Delete a single cached entry by row ID.
    DeleteCacheEntry {
        /// Row ID to delete.
        id: i64,
        /// Current page index to refresh.
        page: usize,
    },
    /// Mark or unmark a cache entry.
    SetCacheMarked {
        /// Row ID.
        id: i64,
        /// Marked state.
        marked: bool,
        /// Current page index.
        page: usize,
    },
    /// Mark or unmark all cache entries on the current page.
    SelectCachePageMarked {
        /// Marked state.
        marked: bool,
        /// Current page index.
        page: usize,
    },
    /// Delete all marked cache entries.
    DeleteMarkedCache {
        /// Current page index.
        page: usize,
    },
    /// Clear all cached entries.
    ClearAllCache,
    /// Load a page of fix history entries.
    LoadHistoryPage {
        /// Zero-based page index.
        page: usize,
    },
    /// Delete a single history entry.
    DeleteHistoryEntry {
        /// Row ID to delete.
        id: i32,
        /// Current page index.
        page: usize,
    },
    /// Mark or unmark a history entry.
    SetHistoryMarked {
        /// Row ID.
        id: i32,
        /// Marked state.
        marked: bool,
        /// Current page index.
        page: usize,
    },
    /// Mark or unmark all history entries on the current page.
    SelectHistoryPageMarked {
        /// Marked state.
        marked: bool,
        /// Current page index.
        page: usize,
    },
    /// Delete all marked history entries.
    DeleteMarkedHistory {
        /// Current page index.
        page: usize,
    },
    /// Clear all history entries.
    ClearAllHistory,
    /// Copy history text to the clipboard.
    CopyHistoryText {
        /// Text to copy.
        text: String,
    },
    /// Run storage cleanup immediately and update the Settings usage readout.
    CleanStorageNow,
    /// Load setup wizard recommendations, changelog, and readiness.
    LoadSetupPage,
    /// Run a live Fix pass inside the setup wizard's "Try it" step.
    TrySetupFix {
        /// Sample text from the embedded editor.
        text: String,
    },
    /// Finish the setup wizard, persist prefs + autostart + done version.
    FinishSetup {
        /// Whether to start with Windows.
        autostart: bool,
        /// Preferences configured in the wizard.
        prefs: Box<handcraft_core::prefs::Prefs>,
    },
    /// Open the main window directly on the Setup wizard page.
    OpenMainSetup,
    /// Load hardware info, recommendation, and model list.
    LoadModelsPage,
    /// Run the memory bandwidth speed test.
    RunSpeedTest,
    /// Download or resume a catalog model.
    DownloadModel {
        /// Catalog model ID.
        model_id: String,
    },
    /// Pause an active model download.
    PauseDownload {
        /// Catalog model ID.
        model_id: String,
    },
    /// Cancel an active or paused model download and remove its partial file.
    CancelDownload {
        /// Catalog model ID.
        model_id: String,
    },
    /// Activate a downloaded or imported model.
    UseModel {
        /// Model ID.
        model_id: String,
        /// Whether the user confirmed an override warning.
        confirmed_override: bool,
    },
    /// Delete or remove a model.
    DeleteModel {
        /// Model ID.
        model_id: String,
    },
    /// Open a file dialog to import a local GGUF model.
    ImportGgufDialog,
    /// Periodically check whether the inference worker has exceeded `WORKER_IDLE_TIMEOUT`.
    CheckIdleUnload,
    /// Starts auto mode (called once the windows exist).
    StartAuto,
    /// Undo the last automatic fix.
    UndoAuto,
    /// Restore the original text of the last fix.
    RestoreOriginal,
    /// Re-apply the last fix after restoring the original text.
    ReapplyLast,
    /// Accept the suggestion waiting in the pill.
    AcceptSuggestion,
    /// A suggestion appeared or went away (the Tab shortcut follows it).
    SuggestionVisible(bool),
    /// Pause or resume auto mode in the app being typed in.
    PauseCurrentApp,
    /// Switch the active engine between API and Local (`Ctrl+Alt+E`).
    ToggleEngine,
    /// Turn auto mode on or off (`Ctrl+Alt+A`).
    ToggleAuto,
    /// Hide or show the pill.
    TogglePill,
    /// Save preferences edited in Settings. `report` marks the explicit
    /// Save button / tab-switch path, whose dirty flag and toast must only
    /// change after the durable write succeeds.
    SavePrefs {
        /// Preferences to persist.
        prefs: Box<handcraft_core::prefs::Prefs>,
        /// Whether to clear the dirty flag and toast on success.
        report: bool,
    },
    /// Persist one hotkey binding; roll back to `rollback` on failure.
    SaveHotkey {
        action: handcraft_core::hotkeys::HotkeyAction,
        binding: Option<handcraft_core::hotkeys::Binding>,
        rollback: Option<handcraft_core::hotkeys::Binding>,
    },
    /// Persist a swap of two hotkey bindings; roll back on failure.
    SaveHotkeySwap {
        a: handcraft_core::hotkeys::HotkeyAction,
        b: handcraft_core::hotkeys::HotkeyAction,
        new_a: Option<handcraft_core::hotkeys::Binding>,
        new_b: Option<handcraft_core::hotkeys::Binding>,
        old_a: Option<handcraft_core::hotkeys::Binding>,
        old_b: Option<handcraft_core::hotkeys::Binding>,
    },
    /// Persist all hotkey bindings after Reset all; roll back on failure.
    SaveAllHotkeys {
        bindings: Vec<(
            handcraft_core::hotkeys::HotkeyAction,
            Option<handcraft_core::hotkeys::Binding>,
        )>,
        old_bindings: Vec<(
            handcraft_core::hotkeys::HotkeyAction,
            Option<handcraft_core::hotkeys::Binding>,
        )>,
    },
    /// Turn auto mode on from the pill's "Auto ○" chip.
    EnableAutoMode,
    /// Look up the recommended model for the setup card.
    #[allow(dead_code)]
    PrepareSetupCard,
    /// Download the recommended model and make it active.
    DownloadRecommended,
    /// Request graceful shutdown of the background runtime.
    Shutdown,
}

/// Handle to the dedicated background runtime thread.
pub struct BackgroundRuntime {
    tx: mpsc::UnboundedSender<AppCommand>,
    shutdown_tx: watch::Sender<bool>,
    thread: Option<JoinHandle<()>>,
}

impl BackgroundRuntime {
    /// Starts the dedicated background OS thread with a `current_thread` tokio runtime.
    pub fn start<F>(state: Arc<AppState>, on_command: F) -> Result<Self, std::io::Error>
    where
        F: Fn(Arc<AppState>, AppCommand) -> Pin<Box<dyn Future<Output = ()> + Send>>
            + Send
            + Sync
            + 'static,
    {
        let (tx, mut rx) = mpsc::unbounded_channel::<AppCommand>();
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

        let thread = std::thread::Builder::new()
            .name("handcraft-rt".to_string())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        tracing::error!(error = %err, "failed to build tokio runtime");
                        return;
                    }
                };

                rt.block_on(async move {
                    let handler = Arc::new(on_command);
                    let mut idle_tick = tokio::time::interval(IDLE_CHECK_INTERVAL);
                    idle_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                    // Track every spawned command so shutdown can drain it
                    // instead of dropping in-flight work (e.g. hotkey saves).
                    let mut in_flight: Vec<tokio::task::JoinHandle<()>> = Vec::new();
                    loop {
                        tokio::select! {
                            maybe_cmd = rx.recv() => match maybe_cmd {
                                Some(AppCommand::Shutdown) | None => break,
                                Some(cmd) => {
                                    // Prune finished tasks so the drain list
                                    // tracks only genuinely in-flight work.
                                    in_flight.retain(|h| !h.is_finished());
                                    let st = Arc::clone(&state);
                                    let h = Arc::clone(&handler);
                                    in_flight.push(tokio::spawn(async move {
                                        h(st, cmd).await;
                                    }));
                                }
                            },
                            _ = idle_tick.tick() => {
                                in_flight.retain(|h| !h.is_finished());
                                let st = Arc::clone(&state);
                                let h = Arc::clone(&handler);
                                in_flight.push(tokio::spawn(async move {
                                    h(st, AppCommand::CheckIdleUnload).await;
                                }));
                            }
                            changed = shutdown_rx.changed() => {
                                if changed.is_err() || *shutdown_rx.borrow() {
                                    break;
                                }
                            }
                        }
                    }
                    // Bounded drain: await in-flight tasks, but never hang
                    // shutdown on a stuck one. Remaining handles are dropped
                    // (detached) once the deadline passes.
                    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
                    for handle in in_flight {
                        if handle.is_finished() {
                            let _ = handle.await;
                            continue;
                        }
                        let remaining =
                            deadline.saturating_duration_since(tokio::time::Instant::now());
                        if remaining.is_zero() {
                            break;
                        }
                        if tokio::time::timeout(remaining, handle).await.is_err() {
                            break;
                        }
                    }
                });
            })?;

        Ok(Self {
            tx,
            shutdown_tx,
            thread: Some(thread),
        })
    }

    /// Sends a command to the background runtime.
    pub fn send(&self, cmd: AppCommand) {
        // Intentionally ignore: channel only closes during shutdown.
        let _ = self.tx.send(cmd);
    }

    /// Returns a cloneable sender handle for non-blocking event callbacks.
    pub fn sender(&self) -> mpsc::UnboundedSender<AppCommand> {
        self.tx.clone()
    }

    /// Signals shutdown and joins the background runtime thread.
    pub fn shutdown(&mut self) {
        // Intentionally ignore: receiver may have already exited.
        let _ = self.shutdown_tx.send(true);
        // Intentionally ignore: channel only closes during shutdown.
        let _ = self.tx.send(AppCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            // Intentionally ignore: avoid panicking if background thread panicked.
            let _ = handle.join();
        }
    }
}

impl Drop for BackgroundRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock, RwLock};
    use std::time::{Duration, Instant};

    use handcraft_core::assist::DefaultAssistService;
    use handcraft_core::autostart::{Autostart, AutostartError};
    use handcraft_core::bridge::{
        BridgeError, CaptureTarget, CapturedText, ReplaceOutcome, TextBridge,
    };
    use handcraft_core::cache::{CacheService, DefaultCacheService, SqliteCacheStore};
    use handcraft_core::catalog::Catalog;
    use handcraft_core::db::Db;
    use handcraft_core::engine_config::EngineConfigStore;
    use handcraft_core::history::{DefaultHistoryService, HistoryService, SqliteHistoryStore};
    use handcraft_core::inference::{InferenceEngine, SwitchableEngine, WorkerEngine};
    use handcraft_core::models::{DefaultModelManager, ModelManager};
    use handcraft_core::prefs::{Prefs, PrefsStore};
    use handcraft_core::secret_vault::{SecretVault, VaultError, Zeroizing};
    use handcraft_core::settings::{SettingsStore, SqliteSettingsStore};

    use super::*;

    struct MemVault(Mutex<HashMap<String, Vec<u8>>>);

    impl Default for MemVault {
        fn default() -> Self {
            Self(Mutex::new(HashMap::new()))
        }
    }

    impl SecretVault for MemVault {
        fn get(&self, name: &str) -> Result<Option<Zeroizing<Vec<u8>>>, VaultError> {
            Ok(self
                .0
                .lock()
                .expect("lock")
                .get(name)
                .cloned()
                .map(Zeroizing::new))
        }

        fn set(&self, name: &str, secret: &[u8]) -> Result<(), VaultError> {
            self.0
                .lock()
                .expect("lock")
                .insert(name.to_owned(), secret.to_vec());
            Ok(())
        }

        fn delete(&self, name: &str) -> Result<(), VaultError> {
            self.0.lock().expect("lock").remove(name);
            Ok(())
        }
    }

    struct DummyAutostart;

    impl Autostart for DummyAutostart {
        fn is_enabled(&self) -> Result<bool, AutostartError> {
            Ok(false)
        }

        fn set_enabled(&self, _enabled: bool) -> Result<(), AutostartError> {
            Ok(())
        }
    }

    struct DummyBridge;

    impl TextBridge for DummyBridge {
        fn capture(&self) -> Result<CapturedText, BridgeError> {
            Err(BridgeError::UnsupportedTarget("test".to_string()))
        }

        fn replace(
            &self,
            _target: &CaptureTarget,
            _replacement: &str,
        ) -> Result<ReplaceOutcome, BridgeError> {
            Err(BridgeError::UnsupportedTarget("test".to_string()))
        }

        fn copy_to_clipboard(&self, _text: &str) -> Result<(), BridgeError> {
            Err(BridgeError::UnsupportedTarget("test".to_string()))
        }
    }

    /// A hermetic `AppState` for runtime tests: in-memory DB, real
    /// SQLite-backed services, and dummy OS adapters. The handler under
    /// test ignores the state, so no OS interaction is needed.
    fn test_state() -> Arc<super::super::state::AppState> {
        let db = Arc::new(Db::open_in_memory().expect("in-memory db"));
        let settings: Arc<dyn SettingsStore> = Arc::new(SqliteSettingsStore::new(Arc::clone(&db)));
        let vault: Arc<dyn SecretVault> = Arc::new(MemVault::default());
        let cache: Arc<dyn CacheService> = Arc::new(DefaultCacheService::new(
            Arc::new(SqliteCacheStore::new(Arc::clone(&db))),
            Arc::clone(&vault),
        ));
        let history: Arc<dyn HistoryService> = Arc::new(DefaultHistoryService::new(
            Arc::new(SqliteHistoryStore::new(Arc::clone(&db))),
            Arc::clone(&vault),
        ));
        let worker = Arc::new(WorkerEngine::new(PathBuf::from("nonexistent-worker")));
        let local: Arc<dyn InferenceEngine> = worker.clone();
        let switch = Arc::new(SwitchableEngine::new(local));
        let engine: Arc<dyn InferenceEngine> = switch.clone();
        let models: Arc<dyn ModelManager> = Arc::new(
            DefaultModelManager::new(Arc::clone(&db)).with_models_dir(PathBuf::from("models")),
        );
        let assist = Arc::new(DefaultAssistService::new(engine.clone(), cache.clone()));
        let engine_cfg = Arc::new(EngineConfigStore::new(
            Arc::clone(&settings),
            Arc::clone(&vault),
        ));
        let prefs = Arc::new(PrefsStore::new(Arc::clone(&settings)));
        let catalog = Arc::new(Catalog::load().expect("embedded catalog"));
        Arc::new(super::super::state::AppState {
            data_dir: PathBuf::from("."),
            db,
            settings,
            cache,
            history,
            engine,
            switch,
            worker,
            engine_cfg,
            prefs,
            api_command_hook: Arc::new(|_| {}),
            prefs_cache: RwLock::new(Prefs::default()),
            quiet_until: Mutex::new(Instant::now()),
            auto: OnceLock::new(),
            storage_writes: AtomicU64::new(0),
            models,
            assist,
            autostart: Arc::new(DummyAutostart),
            bridge: Arc::new(DummyBridge),
            catalog,
            probe: None,
            has_discrete_gpu: false,
            active_model: RwLock::new(None),
            popup_session: Mutex::new(None),
            popup_generation: AtomicU64::new(0),
        })
    }

    /// Handler that records entry/completion around a fixed sleep.
    fn sleeping_handler(
        started: Arc<AtomicUsize>,
        completed: Arc<AtomicUsize>,
        delay: Duration,
    ) -> impl Fn(
        Arc<super::super::state::AppState>,
        AppCommand,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
    + Send
    + Sync
    + 'static {
        move |_state, _cmd| {
            let started = Arc::clone(&started);
            let completed = Arc::clone(&completed);
            Box::pin(async move {
                started.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(delay).await;
                completed.fetch_add(1, Ordering::SeqCst);
            })
        }
    }

    fn wait_until_started(started: &AtomicUsize, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while started.load(Ordering::SeqCst) < expected {
            assert!(
                Instant::now() < deadline,
                "handler did not start {expected} tasks (saw {})",
                started.load(Ordering::SeqCst)
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn shutdown_drains_in_flight_commands() {
        let started = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));
        let mut runtime = BackgroundRuntime::start(
            test_state(),
            sleeping_handler(
                Arc::clone(&started),
                Arc::clone(&completed),
                Duration::from_millis(200),
            ),
        )
        .expect("start runtime");
        // The idle tick fires immediately on startup; baseline it out so
        // only the commands sent below are counted.
        wait_until_started(&started, 1);
        let baseline = started.load(Ordering::SeqCst);
        for _ in 0..3 {
            runtime.send(AppCommand::CheckIdleUnload);
        }
        wait_until_started(&started, baseline + 3);
        runtime.shutdown();
        assert_eq!(
            completed.load(Ordering::SeqCst),
            baseline + 3,
            "shutdown must drain in-flight handlers to completion"
        );
    }

    #[test]
    fn shutdown_returns_after_bound_with_stuck_command() {
        let started = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));
        let mut runtime = BackgroundRuntime::start(
            test_state(),
            sleeping_handler(
                Arc::clone(&started),
                Arc::clone(&completed),
                Duration::from_secs(30),
            ),
        )
        .expect("start runtime");
        wait_until_started(&started, 1);
        let baseline = started.load(Ordering::SeqCst);
        runtime.send(AppCommand::CheckIdleUnload);
        wait_until_started(&started, baseline + 1);
        let began = Instant::now();
        runtime.shutdown();
        let elapsed = began.elapsed();
        assert!(
            elapsed >= Duration::from_secs(4),
            "shutdown returned before the 5s drain bound: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(8),
            "shutdown must not hang on a stuck handler: {elapsed:?}"
        );
        assert_eq!(completed.load(Ordering::SeqCst), 0);
    }
}
