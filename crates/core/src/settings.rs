//! Key-value settings persistence backed by the SQLite `setting` table.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::OptionalExtension;
use thiserror::Error;

use crate::db::Db;

/// Errors raised while reading or writing application settings.
#[derive(Debug, Error)]
pub enum SettingsError {
    /// SQLite returned an error.
    #[error("Settings database error: {0}")]
    Db(#[from] rusqlite::Error),
}

/// Persistence interface for string key-value settings.
pub trait SettingsStore: Send + Sync {
    /// Reads the stored value for `key`, if present.
    fn get(&self, key: &str) -> Result<Option<String>, SettingsError>;

    /// Inserts or updates `key` with `value`.
    fn set(&self, key: &str, value: &str) -> Result<(), SettingsError>;

    /// Deletes `key`, returning `true` if a row was removed.
    fn delete(&self, key: &str) -> Result<bool, SettingsError>;

    /// Writes every `(key, value)` pair all-or-nothing.
    ///
    /// The default implementation snapshots prior values first and, if any
    /// write fails, restores every entry attempted so far (deleting entries
    /// that did not exist before) before returning the original error.
    /// Backends with transactions should override this to roll back instead.
    fn set_many(&self, entries: &[(String, String)]) -> Result<(), SettingsError> {
        let mut priors: Vec<(String, Option<String>)> = Vec::with_capacity(entries.len());
        for (key, _) in entries {
            priors.push((key.clone(), self.get(key)?));
        }
        for (index, (key, value)) in entries.iter().enumerate() {
            if let Err(err) = self.set(key, value) {
                for (prior_key, prior_value) in &priors[..=index] {
                    match prior_value {
                        Some(prior) => {
                            // Intentionally ignore: best-effort compensation.
                            let _ = self.set(prior_key, prior);
                        }
                        None => {
                            // Intentionally ignore: best-effort compensation.
                            let _ = self.delete(prior_key);
                        }
                    }
                }
                return Err(err);
            }
        }
        Ok(())
    }
}

/// SQLite-backed [`SettingsStore`] operating on the `setting` table.
#[derive(Debug, Clone)]
pub struct SqliteSettingsStore {
    db: Arc<Db>,
}

impl SqliteSettingsStore {
    /// Creates a new [`SqliteSettingsStore`] sharing `db`.
    pub fn new(db: Arc<Db>) -> Self {
        Self { db }
    }
}

impl SettingsStore for SqliteSettingsStore {
    fn get(&self, key: &str) -> Result<Option<String>, SettingsError> {
        self.db.with_conn(|conn| {
            conn.query_row("SELECT value FROM setting WHERE key = ?1;", [key], |row| {
                row.get(0)
            })
            .optional()
            .map_err(SettingsError::from)
        })
    }

    fn set(&self, key: &str, value: &str) -> Result<(), SettingsError> {
        let now = unix_now_secs();
        self.db.with_conn(|conn| {
            conn.execute(
                "
                INSERT INTO setting (key, value, updated_at)
                VALUES (?1, ?2, ?3)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at;
                ",
                rusqlite::params![key, value, now],
            )?;
            Ok(())
        })
    }

    fn delete(&self, key: &str) -> Result<bool, SettingsError> {
        self.db.with_conn(|conn| {
            let changed = conn.execute("DELETE FROM setting WHERE key = ?1;", [key])?;
            Ok(changed > 0)
        })
    }

    fn set_many(&self, entries: &[(String, String)]) -> Result<(), SettingsError> {
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let now = unix_now_secs();
            for (key, value) in entries {
                tx.execute(
                    "
                    INSERT INTO setting (key, value, updated_at)
                    VALUES (?1, ?2, ?3)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at;
                    ",
                    rusqlite::params![key, value, now],
                )?;
            }
            tx.commit()?;
            Ok(())
        })
    }
}

fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip() {
        let db = Arc::new(Db::open_in_memory().expect("open in-memory db"));
        let store = SqliteSettingsStore::new(db);

        assert_eq!(store.get("theme").expect("get missing"), None);

        store.set("theme", "fluent-dark").expect("set initial");
        assert_eq!(
            store.get("theme").expect("get initial").as_deref(),
            Some("fluent-dark")
        );

        store.set("theme", "system").expect("overwrite");
        assert_eq!(
            store.get("theme").expect("get updated").as_deref(),
            Some("system")
        );

        assert!(store.delete("theme").expect("delete existing"));
        assert!(!store.delete("theme").expect("delete missing"));
        assert_eq!(store.get("theme").expect("get after delete"), None);
    }

    #[test]
    fn set_many_writes_all_pairs() {
        let db = Arc::new(Db::open_in_memory().expect("open in-memory db"));
        let store = SqliteSettingsStore::new(db);
        store
            .set_many(&[
                ("a".to_string(), "1".to_string()),
                ("b".to_string(), "2".to_string()),
            ])
            .expect("set_many");
        assert_eq!(store.get("a").expect("get a").as_deref(), Some("1"));
        assert_eq!(store.get("b").expect("get b").as_deref(), Some("2"));
    }
}
