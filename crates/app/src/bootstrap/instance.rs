//! Single-instance advisory file lock on `<data_dir>/handcraft.lock`.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

use fs4::FileExt;

/// Filename of the single-instance lock file inside `data_dir`.
const LOCK_FILE_NAME: &str = "handcraft.lock";

/// Filename of the one-shot activation request a second launch leaves for
/// the running instance (consumed on its next idle tick).
pub const ACTIVATION_FILE_NAME: &str = "handcraft.activate";

/// Exclusive advisory lock ensuring only one Handcraft instance uses a data directory.
#[derive(Debug)]
pub struct SingleInstanceLock {
    file: File,
}

impl SingleInstanceLock {
    /// Attempts to acquire an exclusive advisory lock on `<data_dir>/handcraft.lock`.
    ///
    /// Returns `Ok(None)` if another running Handcraft instance already holds the lock.
    pub fn try_acquire(data_dir: &Path) -> Result<Option<Self>, io::Error> {
        std::fs::create_dir_all(data_dir)?;
        let lock_path = data_dir.join(LOCK_FILE_NAME);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;

        match FileExt::try_lock(&file) {
            Ok(()) => Ok(Some(Self { file })),
            Err(fs4::TryLockError::WouldBlock) => Ok(None),
            Err(fs4::TryLockError::Error(err)) if is_lock_contended(&err) => Ok(None),
            Err(err) => Err(err.into()),
        }
    }
}

impl Drop for SingleInstanceLock {
    fn drop(&mut self) {
        // Intentionally ignore: releasing an advisory lock during shutdown is best-effort.
        let _ = FileExt::unlock(&self.file);
    }
}

/// Writes a one-shot activation request for the running instance and
/// returns. Bounded: a single file write, no waiting or polling, so a
/// second launch never blocks on the existing instance.
pub fn request_activation(data_dir: &Path) -> io::Result<()> {
    std::fs::create_dir_all(data_dir)?;
    std::fs::write(data_dir.join(ACTIVATION_FILE_NAME), b"activate")
}

/// Consumes a pending activation request, if any, returning `true` once.
/// The running instance checks this on its existing idle tick and shows
/// the main window; a missing file (or a removal failure) is not an error
/// for the caller beyond returning `false` when no file is present.
pub fn take_activation_request(data_dir: &Path) -> bool {
    let path = data_dir.join(ACTIVATION_FILE_NAME);
    if !path.exists() {
        return false;
    }
    // Intentionally ignore: if removal fails the request simply retries
    // on the next tick.
    let _ = std::fs::remove_file(&path);
    true
}

fn is_lock_contended(err: &io::Error) -> bool {
    // Explicit lock-contention signals only: `WouldBlock`, or Windows
    // ERROR_LOCK_NOT_ACQUIRED (33). Substring matching on the error text
    // misclassifies unrelated failures whose message merely mentions
    // "lock" (e.g. a locked file or a lockfile path problem).
    err.kind() == io::ErrorKind::WouldBlock || err.raw_os_error() == Some(33)
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{
        SingleInstanceLock, is_lock_contended, request_activation, take_activation_request,
    };

    fn temp_lock_dir(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "handcraft-test-{label}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn second_instance_lock_returns_none_until_first_is_dropped() {
        let dir = temp_lock_dir("single-instance");

        let first = SingleInstanceLock::try_acquire(&dir)
            .expect("acquire first lock")
            .expect("first lock should succeed");

        let second = SingleInstanceLock::try_acquire(&dir).expect("try second lock");
        assert!(second.is_none(), "second lock must report contention");

        drop(first);

        let third = SingleInstanceLock::try_acquire(&dir)
            .expect("acquire after drop")
            .expect("lock should succeed after previous holder drops");
        drop(third);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lock_contention_requires_explicit_lock_error() {
        assert!(is_lock_contended(&io::Error::from(
            io::ErrorKind::WouldBlock
        )));
        assert!(is_lock_contended(&io::Error::from_raw_os_error(33)));
        // A message mentioning "lock" alone is not contention.
        let mentioned = io::Error::other("failed to lock the data file");
        assert!(!is_lock_contended(&mentioned));
        assert!(!is_lock_contended(&io::Error::from_raw_os_error(5))); // ERROR_ACCESS_DENIED
        assert!(!is_lock_contended(&io::Error::from(
            io::ErrorKind::NotFound
        )));
    }

    #[test]
    fn activation_request_is_one_shot() {
        let dir = temp_lock_dir("activation");
        assert!(!take_activation_request(&dir));
        request_activation(&dir).expect("request activation");
        assert!(take_activation_request(&dir));
        assert!(!take_activation_request(&dir), "consumed once");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
