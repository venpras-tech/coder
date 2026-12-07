//! Local GGUF embeddings (separate from the text-generation engine).
//!
//! The generation pool in [`crate::engine`] deliberately does not enable
//! llama.cpp embeddings (its contexts are built for token sampling). This
//! module loads a *second*, dedicated GGUF — normally a small embedding model —
//! into its own embedding-enabled context and exposes normalized vectors to:
//!
//! * [`crate::commands::index`] semantic codebase search, and
//! * [`crate::agent::rag`] attached-file search.
//!
//! When no embedding model is loaded both consumers keep using their existing
//! dependency-free keyword / hashed-n-gram fallbacks, so the feature is purely
//! additive.

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::AddBos;
use serde::Serialize;
use tauri::{AppHandle, State};

use crate::commands::settings::{models_dir, read_settings, write_settings_best_effort};
use crate::engine::{bos_policy, load_model_with_progress, LoadedModel, ModelInitParams};

/// Safe ceiling for the dedicated embedding context. Embedding inputs are
/// short chunks, so a large KV cache would be wasted RAM on CPU-only machines.
const DEFAULT_CONTEXT_SIZE: u32 = 2048;
const DEFAULT_BATCH: u32 = 512;
const MAX_BATCH: u32 = 1024;
/// An embedding-enabled llama context.
///
/// `LlamaContext` wraps raw pointers and is not `Send`. As in
/// [`crate::engine::StandaloneEngine`] the model/backend are kept alive by the
/// enclosing [`LocalEmbedder`], and every access goes through the
/// [`Mutex`] in [`LocalEmbedder`], so moving the wrapper to another thread is
/// sound.
struct EmbeddingContext {
    ctx: LlamaContext<'static>,
}

// SAFETY: the context is only ever touched while holding `LocalEmbedder.context`,
// and its model + backend are owned by the same `LocalEmbedder` (dropped after
// the context).
unsafe impl Send for EmbeddingContext {}

/// A loaded embedding GGUF with its own context.
pub struct LocalEmbedder {
    /// Keeps the mmap'd weights and the process-wide backend alive for `ctx`.
    _model: LoadedModel,
    context: Mutex<EmbeddingContext>,
    dim: usize,
    n_ctx: usize,
    n_batch: usize,
    pooling: String,
    model_name: String,
    /// Optional, model-specific retrieval instruction. Empty by default: the
    /// app never invents an instruction for an arbitrary embedding GGUF.
    query_prefix: String,
    document_prefix: String,
    add_bos: AddBos,
}

impl LocalEmbedder {
    /// Output width reported by llama.cpp (`n_embd_out`, or `n_cls_out` for
    /// RANK pooling). Used by both callers and the status command.
    pub fn dimension(&self) -> usize {
        self.dim
    }

    /// Embed one string. `query` selects the retrieval instruction prefix.
    pub fn embed_one(&self, text: &str, query: bool) -> Result<Vec<f32>, String> {
        let mut vectors = self.embed_all(&[text.to_string()], query)?;
        vectors
            .pop()
            .ok_or_else(|| "Embedding model returned no vector".to_string())
    }

    /// Embed several strings sequentially in the dedicated context. Vectors
    /// are L2-normalized, matching the cosine scoring used by the RAG index.
    pub fn embed_all(&self, inputs: &[String], query: bool) -> Result<Vec<Vec<f32>>, String> {
        let mut guard = self
            .context
            .lock()
            .map_err(|e| format!("Embedding context is poisoned: {e}"))?;
        let ctx = &mut guard.ctx;
        let mut out = Vec::with_capacity(inputs.len());
        for input in inputs {
            let prefix = if query {
                self.query_prefix.as_str()
            } else {
                self.document_prefix.as_str()
            };
            let prepared = format!("{prefix}{input}");
            let mut tokens = ctx
                .model
                .str_to_token(&prepared, self.add_bos)
                .map_err(|e| format!("Failed to tokenize embedding input: {e}"))?;
            if tokens.is_empty() {
                out.push(vec![0.0; self.dim]);
                continue;
            }
            if tokens.len() > self.n_ctx {
                tokens.truncate(self.n_ctx);
            }

            // Each input is an independent sequence: drop the previous KV
            // state before evaluating it.
            ctx.clear_kv_cache();
            let mut batch = LlamaBatch::new(self.n_batch, 1);
            let mut pos = 0usize;
            while pos < tokens.len() {
                batch.clear();
                let end = (pos + self.n_batch).min(tokens.len());
                for (i, token) in tokens[pos..end].iter().enumerate() {
                    // Match llama.cpp's embedding example: output tokens are
                    // required for the pooled sequence embedding to be set.
                    batch
                        .add(*token, (pos + i) as i32, &[0], true)
                        .map_err(|e| format!("Failed to queue embedding token: {e}"))?;
                }
                ctx.decode(&mut batch)
                    .map_err(|e| format!("Embedding evaluation failed: {e}"))?;
                pos = end;
            }

            let raw = ctx
                .embeddings_seq_ith(0)
                .map_err(|e| format!("Failed to read embeddings: {e}"))?;
            out.push(l2_normalize(raw));
        }
        Ok(out)
    }
}

fn l2_normalize(raw: &[f32]) -> Vec<f32> {
    let mut v = raw.to_vec();
    let norm: f32 = v.iter().map(|x| x * x).sum();
    if norm.is_finite() && norm > 0.0 {
        let inv = 1.0 / norm.sqrt();
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

/// Tauri-managed handle to the optional embedding model.
pub struct EmbeddingState {
    pub(crate) model: tokio::sync::RwLock<Option<Arc<LocalEmbedder>>>,
    pub(crate) loaded_path: Mutex<Option<String>>,
    /// Incremented on every load/unload so cached vectors can be invalidated
    /// when one embedder replaces another (even at the same dimension).
    generation: AtomicU64,
}

impl Default for EmbeddingState {
    fn default() -> Self {
        Self {
            model: tokio::sync::RwLock::new(None),
            loaded_path: Mutex::new(None),
            generation: AtomicU64::new(0),
        }
    }
}

/// Process-wide accessor so sync consumers (RAG tools, the search-index
/// backend) can use the embedder without extra dependency injection.
static GLOBAL: OnceLock<Arc<EmbeddingState>> = OnceLock::new();

pub fn global() -> Arc<EmbeddingState> {
    GLOBAL
        .get_or_init(|| Arc::new(EmbeddingState::default()))
        .clone()
}

/// Current embedder, if one has been loaded. Uses `try_read` so this is safe
/// to call from synchronous tool code while a load is in flight.
pub fn current_embedder() -> Option<Arc<LocalEmbedder>> {
    global().model.try_read().ok()?.clone()
}

/// Monotonic id of the active embedding space, for cache invalidation.
pub fn current_generation() -> u64 {
    global().generation.load(Ordering::Relaxed)
}

/// Snapshot returned by `embedding_model_status` / `embedding_model_load`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingStatus {
    pub loaded: bool,
    pub path: Option<String>,
    pub saved_path: Option<String>,
    pub model_name: Option<String>,
    pub dimension: Option<usize>,
    pub context_size: Option<usize>,
    pub pooling: Option<String>,
    /// Optional retrieval prefixes configured for this embedder.
    pub query_prefix: Option<String>,
    pub document_prefix: Option<String>,
    /// `"llama.cpp"` when a model is loaded, otherwise `"keyword"`.
    pub backend: &'static str,
}

impl EmbeddingStatus {
    fn from_state(state: &EmbeddingState, saved_path: Option<String>) -> Self {
        let path = state.loaded_path.lock().unwrap().clone();
        let model = state.model.try_read().ok().and_then(|g| (*g).clone());
        let backend = if model.is_some() {
            "llama.cpp"
        } else {
            "keyword"
        };
        Self {
            loaded: model.is_some(),
            path,
            saved_path,
            model_name: model.as_ref().map(|m| m.model_name.clone()),
            dimension: model.as_ref().map(|m| m.dim),
            context_size: model.as_ref().map(|m| m.n_ctx),
            pooling: model.as_ref().map(|m| m.pooling.clone()),
            query_prefix: model.as_ref().map(|m| m.query_prefix.clone()),
            document_prefix: model.as_ref().map(|m| m.document_prefix.clone()),
            backend,
        }
    }
}

fn pooling_from_name(value: Option<&str>) -> Result<LlamaPoolingType, String> {
    match value.unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
        // `auto` lets llama.cpp read `*.pooling_type` from the GGUF metadata
        // (Qwen3-Embedding ships `pooling_type = 3` = LAST).
        "auto" | "unspecified" => Ok(LlamaPoolingType::Unspecified),
        "none" => Err("pooling 'none' cannot produce a sequence embedding".into()),
        "mean" => Ok(LlamaPoolingType::Mean),
        "cls" => Ok(LlamaPoolingType::Cls),
        "last" => Ok(LlamaPoolingType::Last),
        "rank" => Ok(LlamaPoolingType::Rank),
        other => Err(format!(
            "Unknown pooling type '{other}' (expected auto, mean, cls, last or rank)"
        )),
    }
}

/// Resolve a user-supplied path: absolute paths are kept, relative ones are
/// looked up in the configured models folder.
fn resolve_path(app: &AppHandle, path: &str) -> PathBuf {
    let p = Path::new(path);
    if p.is_absolute() || path.starts_with("\\\\") || path.starts_with("//") {
        p.to_path_buf()
    } else {
        models_dir(app).join(p)
    }
}

#[tauri::command]
pub async fn embedding_model_status(
    app: AppHandle,
    state: State<'_, Arc<EmbeddingState>>,
) -> Result<EmbeddingStatus, String> {
    let saved = read_settings(&app).embedding_model_path;
    Ok(EmbeddingStatus::from_state(&state, saved))
}

/// Blocking load shared by the Tauri command and the optional smoke test.
fn load_embedder_at(
    path: &Path,
    ctx_size: u32,
    pool: LlamaPoolingType,
    threads: i32,
    query_prefix: String,
    document_prefix: String,
) -> Result<Arc<LocalEmbedder>, String> {
    let params = ModelInitParams {
        context_size: Some(ctx_size),
        n_gpu_layers: Some(0),
        n_batch: Some(DEFAULT_BATCH),
        n_ubatch: Some(DEFAULT_BATCH),
        use_mmap: Some(true),
        ..ModelInitParams::default()
    };
    let loaded = load_model_with_progress(path, &params, |_| true)?;
    let model = loaded.model();
    let dim = match pool {
        LlamaPoolingType::Rank => model.n_cls_out() as usize,
        _ => model.n_embd_out().max(0) as usize,
    }
    .max(1);
    let n_ctx = loaded.n_ctx() as usize;
    let n_batch = DEFAULT_BATCH.min(MAX_BATCH) as usize;
    let add_bos = bos_policy(model);

    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(loaded.n_ctx()))
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_n_batch(n_batch as u32)
        .with_n_ubatch(n_batch as u32)
        .with_n_seq_max(1)
        .with_embeddings(true)
        .with_pooling_type(pool);

    let context = model
        .new_context(loaded.backend(), ctx_params)
        .map_err(|e| format!("Failed to create the embedding context: {e}"))?;
    let context: LlamaContext<'static> = unsafe { std::mem::transmute(context) };
    let model_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "embedding-model".to_string());

    Ok(Arc::new(LocalEmbedder {
        _model: loaded,
        context: Mutex::new(EmbeddingContext { ctx: context }),
        dim,
        n_ctx,
        n_batch,
        pooling: pool_name(pool).to_string(),
        model_name,
        query_prefix,
        document_prefix,
        add_bos,
    }))
}

/// Load a dedicated embedding GGUF. Existing generation models are untouched.
#[tauri::command]
pub async fn embedding_model_load(
    app: AppHandle,
    state: State<'_, Arc<EmbeddingState>>,
    path: String,
    context_size: Option<u32>,
    pooling: Option<String>,
    query_prefix: Option<String>,
    document_prefix: Option<String>,
) -> Result<EmbeddingStatus, String> {
    let path_buf = resolve_path(&app, &path);
    let display = path_buf.to_string_lossy().into_owned();
    let ctx_size = context_size
        .unwrap_or(DEFAULT_CONTEXT_SIZE)
        .clamp(64, 32768);
    let pool = pooling_from_name(pooling.as_deref())?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(4)
        .clamp(1, 8);

    let loaded = tokio::task::spawn_blocking(move || {
        load_embedder_at(
            &path_buf,
            ctx_size,
            pool,
            threads,
            query_prefix.unwrap_or_default(),
            document_prefix.unwrap_or_default(),
        )
    })
    .await
    .map_err(|e| format!("Embedding load task failed: {e}"))??;

    let mut guard = state.model.write().await;
    *guard = Some(loaded);
    *state.loaded_path.lock().unwrap() = Some(display.clone());
    state.generation.fetch_add(1, Ordering::Relaxed);
    drop(guard);

    let mut settings = read_settings(&app);
    settings.embedding_model_path = Some(display.clone());
    write_settings_best_effort(&app, &settings).await;

    Ok(EmbeddingStatus::from_state(&state, Some(display)))
}

fn pool_name(pool: LlamaPoolingType) -> &'static str {
    match pool {
        LlamaPoolingType::None => "none",
        LlamaPoolingType::Mean => "mean",
        LlamaPoolingType::Cls => "cls",
        LlamaPoolingType::Last => "last",
        LlamaPoolingType::Rank => "rank",
        LlamaPoolingType::Unspecified => "auto",
    }
}

/// Unload the embedding model. Generation is never affected.
#[tauri::command]
pub async fn embedding_model_unload(state: State<'_, Arc<EmbeddingState>>) -> Result<bool, String> {
    let mut guard = state.model.write().await;
    let had_model = guard.is_some();
    if had_model {
        state.generation.fetch_add(1, Ordering::Relaxed);
    }
    *guard = None;
    *state.loaded_path.lock().unwrap() = None;
    Ok(had_model)
}

/// Debug / verification helper: return normalized vectors for a batch of
/// strings. `query` applies the retrieval instruction prefix.
#[tauri::command]
pub async fn embed_texts(
    state: State<'_, Arc<EmbeddingState>>,
    inputs: Vec<String>,
    query: Option<bool>,
) -> Result<Vec<Vec<f32>>, String> {
    let embedder = state
        .model
        .read()
        .await
        .clone()
        .ok_or("No embedding model is loaded")?;
    tokio::task::spawn_blocking(move || embedder.embed_all(&inputs, query.unwrap_or(false)))
        .await
        .map_err(|e| format!("Embedding task failed: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_names_are_validated() {
        assert_eq!(
            pooling_from_name(None).unwrap(),
            LlamaPoolingType::Unspecified
        );
        assert_eq!(
            pooling_from_name(Some("LAST")).unwrap(),
            LlamaPoolingType::Last
        );
        assert_eq!(
            pooling_from_name(Some("mean")).unwrap(),
            LlamaPoolingType::Mean
        );
        assert!(pooling_from_name(Some("none")).is_err());
        assert!(pooling_from_name(Some("bogus")).is_err());
    }

    /// Real-model verification. Run with:
    /// `AI_EMBED_SMOKE_PATH=D:\ai\models\Qwen3-Embedding-0.6B-f16.gguf cargo test -- --ignored embed::tests::local_gguf_smoke`
    #[test]
    #[ignore = "requires a local embedding GGUF; set AI_EMBED_SMOKE_PATH"]
    fn local_gguf_smoke() {
        let Ok(path) = std::env::var("AI_EMBED_SMOKE_PATH") else {
            return;
        };
        let embedder = load_embedder_at(
            Path::new(&path),
            DEFAULT_CONTEXT_SIZE,
            LlamaPoolingType::Unspecified,
            4,
            String::new(),
            String::new(),
        )
        .expect("load embedding GGUF");
        let vectors = embedder
            .embed_all(
                &[
                    "JWT tokens are used by the login flow".to_string(),
                    "Stripe webhooks update invoice state".to_string(),
                ],
                false,
            )
            .expect("embed texts");
        assert_eq!(vectors.len(), 2);
        assert_eq!(vectors[0].len(), embedder.dimension());
        for v in &vectors {
            let norm: f32 = v.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() < 1e-3, "not normalized: {norm}");
        }
        let query = embedder
            .embed_one("how are passwords hashed", true)
            .unwrap();
        assert_eq!(query.len(), embedder.dimension());
    }

    /// Real-model verification for a chat GGUF: `AI_CHAT_SMOKE_PATH=…
    /// cargo test -- --ignored embed::tests::chat_gguf_smoke`
    #[test]
    #[ignore = "requires a local chat GGUF; set AI_CHAT_SMOKE_PATH"]
    fn chat_gguf_smoke() {
        let Ok(path) = std::env::var("AI_CHAT_SMOKE_PATH") else {
            return;
        };
        let params = ModelInitParams {
            n_gpu_layers: Some(0),
            context_size: Some(512),
            ..ModelInitParams::default()
        };
        let loaded =
            load_model_with_progress(Path::new(&path), &params, |_| true).expect("load chat GGUF");
        assert!(loaded.n_ctx() >= 64);
    }

    #[test]
    fn l2_normalize_produces_unit_vectors() {
        let v = l2_normalize(&[3.0, 4.0]);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        assert_eq!(l2_normalize(&[0.0, 0.0]), vec![0.0, 0.0]);
    }
}
