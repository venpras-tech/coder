//! Encrypted-at-rest secret storage.
//!
//! Tokens never go into `settings.json`, `active-remote.json`, or localStorage.
//! Instead a 32-byte master key lives in `{app_data}/secret-master.key` (mode
//! 0600 on Unix, best-effort elsewhere) and every secret is sealed into
//! `{app_data}/secrets.dat` with ring's AES-256-GCM. The key id is used as
//! additional authenticated data, so a ciphertext cannot be moved from one
//! key slot to another without failing authentication.
//!
//! This is an encrypted *file* backend rather than an OS keychain: it keeps the
//! application dependency-free and works identically on all three supported
//! platforms, while still guaranteeing that no plaintext token is written to
//! app data. Status APIs report the backend so the UI can be honest about it.

use std::io::Write;
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::atomic::AtomicUsize;

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Hugging Face access token key id.
pub const KEY_HF_TOKEN: &str = "hf-token";
/// Loopback API bearer token key id.
pub const KEY_LOOPBACK_TOKEN: &str = "loopback-token";
/// Prefix for per-provider API key ids (`provider:<id>`).
pub const PROVIDER_KEY_PREFIX: &str = "provider:";
/// Human-readable backend name exposed by `secret_status()` / security APIs.
pub const SECRETS_BACKEND: &str = "encrypted-file (ring AES-256-GCM)";

const MASTER_KEY_FILE: &str = "secret-master.key";
const SECRETS_FILE: &str = "secrets.dat";
const HF_TOKEN_FILE: &str = "hf-token.txt";
const ACTIVE_REMOTE_FILE: &str = "active-remote.json";
const API_KEY_REF_FIELD: &str = "apiKeyRef";
const MASTER_KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
const ENVELOPE_VERSION: u8 = 1;

#[cfg(test)]
static TEST_DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Key id used for a provider's API key.
pub fn provider_key_id(provider_id: &str) -> String {
    format!("{PROVIDER_KEY_PREFIX}{}", provider_id.trim())
}

/// True for ids produced by [`provider_key_id`].
pub fn is_provider_key_id(key_id: &str) -> bool {
    key_id.starts_with(PROVIDER_KEY_PREFIX)
        && key_id.len() > PROVIDER_KEY_PREFIX.len()
        && !key_id[PROVIDER_KEY_PREFIX.len()..].trim().is_empty()
}

/// One authenticated envelope. `v` is the format version, `nonce` and `ct`
/// are base64; the key id itself is the AEAD associated data.
#[derive(Debug, Serialize, Deserialize, Clone)]
struct Envelope {
    v: u8,
    nonce: String,
    ct: String,
}

/// Contents of `secrets.dat`.
#[derive(Debug, Serialize, Deserialize, Default)]
struct SecretFile {
    #[serde(default)]
    secrets: std::collections::BTreeMap<String, Envelope>,
}

/// Status snapshot for Settings / the loopback agent card. Never contains a
/// secret value — only booleans and file names.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SecretStatus {
    pub backend: String,
    pub has_hf_token: bool,
    pub has_loopback_token: bool,
    pub provider_key_count: usize,
    pub legacy_plaintext_files: Vec<String>,
}

/// A secret store rooted at an app-data directory. Cheap to construct; every
/// operation re-reads the envelope file so multiple handles stay consistent.
pub struct SecretStore {
    dir: PathBuf,
}

impl SecretStore {
    pub fn new(app_data_dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: app_data_dir.into(),
        }
    }

    /// Get a decrypted secret, or `None` when the key id is absent.
    ///
    /// Corrupt/tampered envelopes are errors (never silently treated as
    /// missing), so callers can tell the user their secrets need attention.
    pub fn get(&self, key_id: &str) -> Result<Option<String>, String> {
        check_key_id(key_id)?;
        let file = self.read_file()?;
        let Some(envelope) = file.secrets.get(key_id) else {
            return Ok(None);
        };
        let key = self.master_key()?;
        open(&key, key_id, envelope).map(Some)
    }

    /// Store (or replace) a secret. Blank values are deleted rather than
    /// written as an empty ciphertext.
    pub fn set(&self, key_id: &str, value: &str) -> Result<(), String> {
        check_key_id(key_id)?;
        if value.trim().is_empty() {
            self.delete(key_id)?;
            return Ok(());
        }
        let key = self.master_key()?;
        let envelope = seal(&key, key_id, value)?;
        let mut file = self.read_file()?;
        file.secrets.insert(key_id.to_string(), envelope);
        self.write_file(&file)
    }

    /// Delete a secret; returns `true` when a key was actually removed.
    pub fn delete(&self, key_id: &str) -> Result<bool, String> {
        check_key_id(key_id)?;
        let mut file = self.read_file()?;
        let removed = file.secrets.remove(key_id).is_some();
        if removed {
            self.write_file(&file)?;
        }
        Ok(removed)
    }

    /// Non-error variant of `get(...).is_some()` for status snapshots.
    pub fn has(&self, key_id: &str) -> bool {
        self.get(key_id).ok().flatten().is_some()
    }

    /// Status of this store's directory.
    pub fn status(&self) -> SecretStatus {
        secret_status(&self.dir)
    }

    /// Migrate the legacy plaintext `hf-token.txt` into the store and remove
    /// the file. Returns the migrated token when one was present.
    pub fn migrate_legacy_hf_token(&self) -> Result<Option<String>, String> {
        let path = self.dir.join(HF_TOKEN_FILE);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(None);
        };
        let token = text.trim().to_string();
        if token.is_empty() {
            let _ = std::fs::remove_file(&path);
            return Ok(None);
        }
        self.set(KEY_HF_TOKEN, &token)?;
        let _ = std::fs::remove_file(&path);
        Ok(Some(token))
    }

    /// Migrate the legacy plaintext `apiKey` in `active-remote.json` into
    /// `provider:<provider>` and blank the field, leaving an `apiKeyRef`
    /// pointer behind. Returns the migrated key when one was present.
    pub fn migrate_legacy_remote_api_key(&self) -> Result<Option<String>, String> {
        let path = self.dir.join(ACTIVE_REMOTE_FILE);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(None);
        };
        let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Ok(None);
        };
        let api_key = legacy_api_key(&value);
        let Some(key) = api_key else {
            return Ok(None);
        };
        let provider = value
            .get("provider")
            .or_else(|| value.get("providerId"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("active-remote");
        let key_id = provider_key_id(provider);
        self.set(&key_id, &key)?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert("apiKey".into(), json!(""));
            if obj.contains_key("api_key") {
                obj.insert("api_key".into(), json!(""));
            }
            obj.insert(API_KEY_REF_FIELD.into(), json!(key_id));
        }
        self.write_json(&path, &value)?;
        Ok(Some(key))
    }

    fn master_key(&self) -> Result<[u8; MASTER_KEY_LEN], String> {
        let path = self.dir.join(MASTER_KEY_FILE);
        if path.is_file() {
            let bytes = std::fs::read(&path).map_err(|e| format!("read master key: {e}"))?;
            if bytes.len() != MASTER_KEY_LEN {
                return Err(format!(
                    "{} has an invalid length ({} bytes, expected {MASTER_KEY_LEN})",
                    path.display(),
                    bytes.len()
                ));
            }
            let mut key = [0u8; MASTER_KEY_LEN];
            key.copy_from_slice(&bytes);
            return Ok(key);
        }
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("create app data dir: {e}"))?;
        let mut key = [0u8; MASTER_KEY_LEN];
        SystemRandom::new()
            .fill(&mut key)
            .map_err(|_| "could not generate master key".to_string())?;

        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(mut file) => {
                file.write_all(&key)
                    .map_err(|e| format!("write master key: {e}"))?;
                Ok(key)
            }
            // Another process/thread won the race: use the key it wrote.
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let bytes = std::fs::read(&path).map_err(|e| format!("read master key: {e}"))?;
                if bytes.len() != MASTER_KEY_LEN {
                    return Err("master key has an invalid length".into());
                }
                let mut key = [0u8; MASTER_KEY_LEN];
                key.copy_from_slice(&bytes);
                Ok(key)
            }
            Err(e) => Err(format!("create master key: {e}")),
        }
    }

    fn read_file(&self) -> Result<SecretFile, String> {
        let path = self.dir.join(SECRETS_FILE);
        if !path.is_file() {
            return Ok(SecretFile::default());
        }
        let text = std::fs::read_to_string(&path).map_err(|e| format!("read secrets: {e}"))?;
        if text.trim().is_empty() {
            return Ok(SecretFile::default());
        }
        serde_json::from_str(&text).map_err(|e| format!("corrupt secrets file: {e}"))
    }

    fn write_file(&self, file: &SecretFile) -> Result<(), String> {
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("create app data dir: {e}"))?;
        let text = serde_json::to_string_pretty(file).map_err(|e| e.to_string())?;
        write_restricted(&self.dir.join(SECRETS_FILE), text.as_bytes())
    }

    fn write_json(&self, path: &Path, value: &serde_json::Value) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create app data dir: {e}"))?;
        }
        let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
        write_restricted(path, text.as_bytes())
    }
}

/// Write a sensitive file, restricting permissions where the platform allows
/// it. Failure to restrict is not fatal (Windows ACLs need a different API),
/// but the write itself is.
fn write_restricted(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(path)
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    file.write_all(bytes)
        .map_err(|e| format!("write {}: {e}", path.display()))
}

fn check_key_id(key_id: &str) -> Result<(), String> {
    if key_id.trim().is_empty() || key_id.len() > 256 {
        return Err("invalid secret key id".into());
    }
    Ok(())
}

fn seal(key: &[u8; MASTER_KEY_LEN], key_id: &str, value: &str) -> Result<Envelope, String> {
    let unbound = UnboundKey::new(&AES_256_GCM, key)
        .map_err(|_| "could not initialize AES-256-GCM".to_string())?;
    let aead = LessSafeKey::new(unbound);
    let mut nonce_bytes = [0u8; NONCE_LEN];
    SystemRandom::new()
        .fill(&mut nonce_bytes)
        .map_err(|_| "could not generate nonce".to_string())?;
    let nonce =
        Nonce::try_assume_unique_for_key(&nonce_bytes).map_err(|_| "invalid nonce".to_string())?;
    let mut in_out = value.as_bytes().to_vec();
    aead.seal_in_place_append_tag(nonce, Aad::from(key_id.as_bytes()), &mut in_out)
        .map_err(|_| "encryption failed".to_string())?;
    Ok(Envelope {
        v: ENVELOPE_VERSION,
        nonce: B64.encode(nonce_bytes),
        ct: B64.encode(in_out),
    })
}

fn open(key: &[u8; MASTER_KEY_LEN], key_id: &str, envelope: &Envelope) -> Result<String, String> {
    if envelope.v != ENVELOPE_VERSION {
        return Err(format!(
            "unsupported secret envelope version {}",
            envelope.v
        ));
    }
    let nonce_bytes = B64
        .decode(&envelope.nonce)
        .map_err(|_| "invalid secret nonce".to_string())?;
    if nonce_bytes.len() != NONCE_LEN {
        return Err("invalid secret nonce length".to_string());
    }
    let nonce = Nonce::try_assume_unique_for_key(&nonce_bytes)
        .map_err(|_| "invalid secret nonce".to_string())?;
    let mut in_out = B64
        .decode(&envelope.ct)
        .map_err(|_| "invalid secret ciphertext".to_string())?;
    let unbound = UnboundKey::new(&AES_256_GCM, key)
        .map_err(|_| "could not initialize AES-256-GCM".to_string())?;
    let aead = LessSafeKey::new(unbound);
    let plaintext = aead
        .open_in_place(nonce, Aad::from(key_id.as_bytes()), &mut in_out)
        .map_err(|_| "secret failed authentication (tampered or wrong master key)".to_string())?;
    String::from_utf8(plaintext.to_vec()).map_err(|_| "secret is not UTF-8".to_string())
}

fn legacy_api_key(value: &serde_json::Value) -> Option<String> {
    ["apiKey", "api_key"]
        .iter()
        .find_map(|field| value.get(*field).and_then(|v| v.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Names of legacy plaintext secret files still present in app data. Reported
/// by `secret_status()` so Settings can offer a one-click migration / warning.
pub fn legacy_plaintext_files(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    if dir.join(HF_TOKEN_FILE).is_file() {
        files.push(HF_TOKEN_FILE.to_string());
    }
    let path = dir.join(ACTIVE_REMOTE_FILE);
    if path.is_file()
        && std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .as_ref()
            .and_then(legacy_api_key)
            .is_some()
    {
        files.push(ACTIVE_REMOTE_FILE.to_string());
    }
    files
}

/// Snapshot of the secret backend (no secret values).
pub fn secret_status(dir: &Path) -> SecretStatus {
    let store = SecretStore::new(dir);
    let provider_key_count = store
        .read_file()
        .map(|f| f.secrets.keys().filter(|id| is_provider_key_id(id)).count())
        .unwrap_or(0);
    SecretStatus {
        backend: SECRETS_BACKEND.to_string(),
        has_hf_token: store.has(KEY_HF_TOKEN),
        has_loopback_token: store.has(KEY_LOOPBACK_TOKEN),
        provider_key_count,
        legacy_plaintext_files: legacy_plaintext_files(dir),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    struct Scratch {
        dir: PathBuf,
    }

    impl Scratch {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!(
                "ai-secrets-test-{}-{}",
                std::process::id(),
                TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create scratch dir");
            Scratch { dir }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn key_ids_are_namespaced() {
        assert_eq!(provider_key_id(" openai "), "provider:openai");
        assert!(is_provider_key_id("provider:openai"));
        assert!(!is_provider_key_id(KEY_HF_TOKEN));
        assert!(!is_provider_key_id("provider:"));
    }

    #[test]
    fn encrypt_decrypt_roundtrip_and_no_plaintext_on_disk() {
        let s = Scratch::new();
        let store = SecretStore::new(&s.dir);
        store.set(KEY_HF_TOKEN, "hf_super_secret").unwrap();
        store
            .set(&provider_key_id("openai"), "sk-provider-secret")
            .unwrap();

        assert_eq!(
            store.get(KEY_HF_TOKEN).unwrap().as_deref(),
            Some("hf_super_secret")
        );
        assert_eq!(
            store.get(&provider_key_id("openai")).unwrap().as_deref(),
            Some("sk-provider-secret")
        );
        assert_eq!(store.get("missing").unwrap(), None);

        let master = std::fs::read(s.dir.join(MASTER_KEY_FILE)).unwrap();
        assert_eq!(master.len(), MASTER_KEY_LEN);
        let disk = std::fs::read_to_string(s.dir.join(SECRETS_FILE)).unwrap();
        assert!(!disk.contains("hf_super_secret"), "plaintext leaked");
        assert!(!disk.contains("sk-provider-secret"), "plaintext leaked");

        let status = secret_status(&s.dir);
        assert_eq!(status.backend, SECRETS_BACKEND);
        assert!(status.has_hf_token);
        assert!(!status.has_loopback_token);
        assert_eq!(status.provider_key_count, 1);
        assert!(status.legacy_plaintext_files.is_empty());
    }

    #[test]
    fn tampered_ciphertext_is_rejected() {
        let s = Scratch::new();
        let store = SecretStore::new(&s.dir);
        store.set(KEY_LOOPBACK_TOKEN, "bearer-token").unwrap();

        let path = s.dir.join(SECRETS_FILE);
        let mut value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        value["secrets"][KEY_LOOPBACK_TOKEN]["ct"] = json!(B64.encode(b"tampered ciphertext"));
        std::fs::write(&path, serde_json::to_string(&value).unwrap()).unwrap();

        let err = store.get(KEY_LOOPBACK_TOKEN).unwrap_err();
        assert!(
            err.contains("authentication"),
            "unhelpful tamper error: {err}"
        );
    }

    #[test]
    fn ciphertext_bound_to_its_key_id() {
        let mut key = [0u8; MASTER_KEY_LEN];
        key[0] = 7;
        let env = seal(&key, "hf-token", "hf_value").unwrap();
        let err = open(&key, "provider:openai", &env).unwrap_err();
        assert!(err.contains("authentication"), "got: {err}");
        assert_eq!(open(&key, "hf-token", &env).unwrap(), "hf_value");
    }

    #[test]
    fn delete_and_blank_remove_the_secret() {
        let s = Scratch::new();
        let store = SecretStore::new(&s.dir);
        store.set(KEY_LOOPBACK_TOKEN, "secret").unwrap();
        assert!(store.has(KEY_LOOPBACK_TOKEN));
        assert!(store.delete(KEY_LOOPBACK_TOKEN).unwrap());
        assert!(!store.delete(KEY_LOOPBACK_TOKEN).unwrap());
        assert!(!store.has(KEY_LOOPBACK_TOKEN));

        store.set(KEY_HF_TOKEN, "hf_x").unwrap();
        store.set(KEY_HF_TOKEN, "  ").unwrap();
        assert!(!store.has(KEY_HF_TOKEN));
    }

    #[test]
    fn legacy_plaintext_files_are_migrated_and_removed() {
        let s = Scratch::new();
        std::fs::write(s.dir.join(HF_TOKEN_FILE), "hf_legacy\n").unwrap();
        std::fs::write(
            s.dir.join(ACTIVE_REMOTE_FILE),
            r#"{"provider":"openai","baseUrl":"https://api.openai.com/v1","apiKey":"sk-legacy","model":"gpt-4o-mini"}"#,
        )
        .unwrap();

        let store = SecretStore::new(&s.dir);
        assert_eq!(
            legacy_plaintext_files(&s.dir),
            vec![HF_TOKEN_FILE.to_string(), ACTIVE_REMOTE_FILE.to_string()]
        );
        assert_eq!(
            store.migrate_legacy_hf_token().unwrap().as_deref(),
            Some("hf_legacy")
        );
        assert_eq!(
            store.migrate_legacy_remote_api_key().unwrap().as_deref(),
            Some("sk-legacy")
        );

        assert!(!s.dir.join(HF_TOKEN_FILE).exists());
        let remote = std::fs::read_to_string(s.dir.join(ACTIVE_REMOTE_FILE)).unwrap();
        assert!(!remote.contains("sk-legacy"));
        assert!(remote.contains(API_KEY_REF_FIELD));
        assert_eq!(
            store.get(KEY_HF_TOKEN).unwrap().as_deref(),
            Some("hf_legacy")
        );
        assert_eq!(
            store.get(&provider_key_id("openai")).unwrap().as_deref(),
            Some("sk-legacy")
        );
        assert!(legacy_plaintext_files(&s.dir).is_empty());
    }
}
