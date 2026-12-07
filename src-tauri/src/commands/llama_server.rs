//! Standalone `llama-server` installer / launcher for the llama.cpp page.
//!
//! Unlike the in-process `llama-cpp-2` bindings, this downloads the newest
//! prebuilt binary published on GitHub releases, unpacks it under the app data
//! directory and can run it as a managed child process. The GitHub release list
//! is scanned (rather than `/releases/latest`) because stable tags such as
//! `v1.1.0` only ship a tag file while the runnable builds live on the rolling
//! `bNNNNN` pre-releases.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;
use walkdir::WalkDir;

use crate::app_data_dir;

const RELEASES_URL: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30";
const USER_AGENT: &str = "ai-editor/0.1 (llama-server-setup)";
const MAX_ARCHIVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const PROGRESS_EVERY_MS: u64 = 120;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LlamaServerAsset {
    pub name: String,
    pub url: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LlamaServerReleaseInfo {
    pub tag: String,
    pub name: String,
    pub url: String,
    pub published_at: Option<String>,
    pub platform: String,
    pub recommended_asset: String,
    pub newer_than_installed: bool,
    pub assets: Vec<LlamaServerAsset>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LlamaServerInstallInfo {
    pub installed: bool,
    pub version: String,
    pub binary_path: Option<String>,
    pub install_dir: String,
    pub asset_name: Option<String>,
    pub installed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LlamaServerStatus {
    pub install: LlamaServerInstallInfo,
    pub running: bool,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub host: Option<String>,
    pub model_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LlamaServerStartRequest {
    pub model_path: String,
    pub port: Option<u16>,
    pub host: Option<String>,
    pub context_size: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub extra_args: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ProgressEvent {
    phase: String,
    asset: String,
    received_bytes: u64,
    total_bytes: u64,
    percent: f64,
    message: String,
    done: bool,
    cancelled: bool,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct LogEvent {
    stream: String,
    line: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct InstallMetadata {
    version: String,
    binary_path: Option<String>,
    asset_name: Option<String>,
    installed_at: Option<String>,
}

struct RunningServer {
    child: Child,
    port: u16,
    host: String,
    model_path: String,
}

pub struct LlamaServerState {
    running: Mutex<Option<RunningServer>>,
    download: Mutex<Option<CancellationToken>>,
}

impl Default for LlamaServerState {
    fn default() -> Self {
        Self {
            running: Mutex::new(None),
            download: Mutex::new(None),
        }
    }
}

fn install_dir(app: &AppHandle) -> PathBuf {
    app_data_dir(app).join("llama-server")
}

fn metadata_path(app: &AppHandle) -> PathBuf {
    install_dir(app).join("install.json")
}

fn load_metadata(app: &AppHandle) -> InstallMetadata {
    std::fs::read_to_string(metadata_path(app))
        .ok()
        .and_then(|text| serde_json::from_str::<InstallMetadata>(&text).ok())
        .unwrap_or_default()
}

fn install_info(app: &AppHandle) -> LlamaServerInstallInfo {
    let meta = load_metadata(app);
    let binary = meta
        .binary_path
        .as_deref()
        .map(PathBuf::from)
        .filter(|p| p.is_file());
    LlamaServerInstallInfo {
        installed: binary.is_some(),
        version: meta.version,
        binary_path: binary.map(|p| p.to_string_lossy().into_owned()),
        install_dir: install_dir(app).to_string_lossy().into_owned(),
        asset_name: meta.asset_name,
        installed_at: meta.installed_at,
    }
}

fn platform_key() -> &'static str {
    if cfg!(all(windows, target_arch = "x86_64")) {
        "win-x64"
    } else if cfg!(all(windows, target_arch = "aarch64")) {
        "win-arm64"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "macos-arm64"
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        "macos-x64"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "linux-x64"
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "linux-arm64"
    } else {
        "unsupported"
    }
}

fn has_token(name: &str, token: &str) -> bool {
    name.split(|c: char| !c.is_ascii_alphanumeric() && c != '+')
        .any(|part| part.eq_ignore_ascii_case(token))
}

fn asset_matches_platform(name: &str, platform: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if !(lower.ends_with(".zip") || lower.ends_with(".tar.gz") || lower.ends_with(".tgz")) {
        return false;
    }
    if lower.starts_with("cudart-") || lower.contains("android") || lower.contains("s390x") {
        return false;
    }
    match platform {
        "win-x64" => lower.contains("win") && has_token(&lower, "x64") && !lower.contains("arm64"),
        "win-arm64" => lower.contains("win") && lower.contains("arm64"),
        "macos-arm64" => lower.contains("macos") && lower.contains("arm64"),
        "macos-x64" => lower.contains("macos") && has_token(&lower, "x64"),
        "linux-x64" => {
            lower.contains("ubuntu") && has_token(&lower, "x64") && !lower.contains("arm64")
        }
        "linux-arm64" => lower.contains("ubuntu") && lower.contains("arm64"),
        _ => false,
    }
}

fn asset_score(name: &str) -> i32 {
    let lower = name.to_ascii_lowercase();
    let mut score = 0;
    if lower.contains("-cpu-") || (lower.contains("ubuntu") && !lower.contains("-cuda")) {
        score += 50;
    }
    if lower.contains("vulkan") {
        score -= 10;
    }
    for backend in ["cuda", "rocm", "sycl", "openvino", "zdnn", "adreno"] {
        if lower.contains(backend) {
            score -= 30;
        }
    }
    score
}

fn recommended_asset(release: &LlamaServerReleaseInfo) -> Option<&LlamaServerAsset> {
    release.assets.iter().max_by(|a, b| {
        asset_score(&a.name)
            .cmp(&asset_score(&b.name))
            .then_with(|| b.size.cmp(&a.size))
    })
}

fn leading_number(value: &str) -> u64 {
    value
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse()
        .unwrap_or(0)
}

fn tag_rank(tag: &str) -> u64 {
    let trimmed = tag
        .trim()
        .trim_start_matches(|c| c == 'v' || c == 'b' || c == 'V' || c == 'B');
    if trimmed.contains('.') {
        let mut parts = trimmed.split('.');
        let major = leading_number(parts.next().unwrap_or("0"));
        let minor = leading_number(parts.next().unwrap_or("0"));
        let patch = leading_number(parts.next().unwrap_or("0"));
        major * 1_000_000 + minor * 1_000 + patch
    } else {
        leading_number(trimmed)
    }
}

fn is_newer_tag(candidate: &str, current: &str) -> bool {
    if current.trim().is_empty() {
        return false;
    }
    if candidate.trim().eq_ignore_ascii_case(current.trim()) {
        return false;
    }
    let a = tag_rank(candidate);
    let b = tag_rank(current);
    if a > 0 || b > 0 {
        a > b
    } else {
        true
    }
}

fn split_args(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut has_value = false;
    for ch in input.chars() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
            has_value = true;
        } else if ch.is_whitespace() {
            if has_value || !current.is_empty() {
                out.push(std::mem::take(&mut current));
                has_value = false;
            }
        } else {
            current.push(ch);
            has_value = true;
        }
    }
    if has_value || !current.is_empty() {
        out.push(current);
    }
    out
}

fn http_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))
}

fn parse_release(value: &serde_json::Value, platform: &str) -> Option<LlamaServerReleaseInfo> {
    let tag = value.get("tag_name")?.as_str()?.to_string();
    let empty_assets = Vec::new();
    let assets: Vec<LlamaServerAsset> = value
        .get("assets")
        .and_then(|a| a.as_array())
        .unwrap_or(&empty_assets)
        .iter()
        .filter_map(|a| {
            let name = a.get("name")?.as_str()?.to_string();
            if !asset_matches_platform(&name, platform) {
                return None;
            }
            Some(LlamaServerAsset {
                url: a.get("browser_download_url")?.as_str()?.to_string(),
                size: a.get("size").and_then(|v| v.as_u64()).unwrap_or(0),
                name,
            })
        })
        .collect();
    if assets.is_empty() {
        return None;
    }
    let recommended = recommended_asset_from(&assets)
        .map(|a| a.name.clone())
        .unwrap_or_default();
    Some(LlamaServerReleaseInfo {
        tag: tag.clone(),
        name: value
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or(tag.as_str())
            .to_string(),
        url: value
            .get("html_url")
            .and_then(|v| v.as_str())
            .unwrap_or("https://github.com/ggml-org/llama.cpp/releases")
            .to_string(),
        published_at: value
            .get("published_at")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        platform: platform.to_string(),
        recommended_asset: recommended,
        newer_than_installed: false,
        assets,
    })
}

fn recommended_asset_from(assets: &[LlamaServerAsset]) -> Option<&LlamaServerAsset> {
    assets.iter().max_by(|a, b| {
        asset_score(&a.name)
            .cmp(&asset_score(&b.name))
            .then_with(|| b.size.cmp(&a.size))
    })
}

async fn fetch_latest_release(app: &AppHandle) -> Result<LlamaServerReleaseInfo, String> {
    let platform = platform_key();
    if platform == "unsupported" {
        return Err(format!(
            "No prebuilt llama-server is published for this platform ({}-{}).",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
    }
    let client = http_client()?;
    let resp = client
        .get(RELEASES_URL)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Could not reach GitHub releases: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        return Err(if status.as_u16() == 429 {
            "GitHub API rate limit reached — retry in a few minutes.".into()
        } else {
            format!("GitHub releases returned HTTP {status}")
        });
    }
    let body: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    let releases = body
        .as_array()
        .ok_or_else(|| "Unexpected GitHub releases response".to_string())?;
    let mut found = None;
    for release in releases {
        if let Some(info) = parse_release(release, platform) {
            found = Some(info);
            break;
        }
    }
    let mut info = found.ok_or_else(|| {
        format!("No llama-server binary found for {platform} in the latest GitHub releases.")
    })?;
    info.newer_than_installed = is_newer_tag(&info.tag, &load_metadata(app).version);
    Ok(info)
}

fn emit_progress(app: &AppHandle, event: &ProgressEvent) {
    let _ = app.emit("llama-server-download-progress", event);
}

fn progress(phase: &str, asset: &str, received: u64, total: u64, message: &str) -> ProgressEvent {
    ProgressEvent {
        phase: phase.into(),
        asset: asset.into(),
        received_bytes: received,
        total_bytes: total,
        percent: if total == 0 {
            0.0
        } else {
            (received as f64 / total as f64 * 100.0).min(100.0)
        },
        message: message.into(),
        done: phase == "done",
        cancelled: phase == "cancelled",
        error: if phase == "error" {
            Some(message.into())
        } else {
            None
        },
    }
}

fn sanitize_file_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

async fn download_archive(
    app: &AppHandle,
    cancel: &CancellationToken,
    asset: &LlamaServerAsset,
    dir: &Path,
) -> Result<PathBuf, String> {
    let downloads = dir.join("downloads");
    std::fs::create_dir_all(&downloads)
        .map_err(|e| format!("Could not create download folder: {e}"))?;
    let dest = downloads.join(sanitize_file_name(&asset.name));
    let part = PathBuf::from(format!("{}.part", dest.display()));
    if dest.is_file()
        && dest.metadata().map(|m| m.len()).unwrap_or(0) == asset.size
        && asset.size > 0
    {
        emit_progress(
            app,
            &progress(
                "downloading",
                &asset.name,
                asset.size,
                asset.size,
                "Using cached archive",
            ),
        );
        return Ok(dest);
    }
    if asset.size > MAX_ARCHIVE_BYTES {
        return Err(format!(
            "Archive is larger than the {} MB safety limit",
            MAX_ARCHIVE_BYTES / 1024 / 1024
        ));
    }
    let resume_from = part.metadata().map(|m| m.len()).unwrap_or(0);
    let mut request = http_client()?.get(&asset.url);
    if resume_from > 0 {
        request = request.header("Range", format!("bytes={resume_from}-"));
    }
    let resp = request
        .send()
        .await
        .map_err(|e| format!("Download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Asset download returned HTTP {}", resp.status()));
    }
    let resumed = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let mut received = if resumed { resume_from } else { 0 };
    let total = resp
        .content_length()
        .map(|n| n + received)
        .unwrap_or(asset.size);
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(!resumed)
        .open(&part)
        .await
        .map_err(|e| format!("Could not write `{}`: {e}", part.display()))?;
    if !resumed && resume_from > 0 {
        file.set_len(0).await.map_err(|e| e.to_string())?;
    }
    if resumed {
        file.seek(std::io::SeekFrom::End(0))
            .await
            .map_err(|e| e.to_string())?;
    }
    let mut stream = resp.bytes_stream();
    let mut last = std::time::Instant::now();
    loop {
        if cancel.is_cancelled() {
            emit_progress(
                app,
                &progress(
                    "cancelled",
                    &asset.name,
                    received,
                    total,
                    "Download cancelled",
                ),
            );
            return Err("__cancelled__".into());
        }
        let chunk = match stream.next().await {
            Some(Ok(chunk)) => chunk,
            Some(Err(e)) => return Err(format!("Download stream failed: {e}")),
            None => break,
        };
        file.write_all(&chunk).await.map_err(|e| e.to_string())?;
        received += chunk.len() as u64;
        if received > total.saturating_add(1024 * 1024) {
            return Err("Download exceeded the expected archive size".into());
        }
        if last.elapsed() >= std::time::Duration::from_millis(PROGRESS_EVERY_MS) {
            last = std::time::Instant::now();
            emit_progress(
                app,
                &progress(
                    "downloading",
                    &asset.name,
                    received,
                    total,
                    "Downloading llama-server",
                ),
            );
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    if asset.size > 0 && received < asset.size {
        return Err(format!(
            "Download incomplete: received {received} of {} bytes — retry to resume",
            asset.size
        ));
    }
    tokio::fs::rename(&part, &dest)
        .await
        .map_err(|e| format!("Could not finalize archive: {e}"))?;
    emit_progress(
        app,
        &progress(
            "downloading",
            &asset.name,
            received,
            total,
            "Download complete",
        ),
    );
    Ok(dest)
}

fn extract_archive(archive: &Path, target: &Path) -> Result<(), String> {
    if target.exists() {
        std::fs::remove_dir_all(target).map_err(|e| format!("Could not clear old install: {e}"))?;
    }
    std::fs::create_dir_all(target).map_err(|e| format!("Could not create install folder: {e}"))?;
    let name = archive.file_name().unwrap_or_default().to_string_lossy();
    let output = if name.to_ascii_lowercase().ends_with(".zip") {
        #[cfg(windows)]
        {
            let escaped = |p: &Path| p.to_string_lossy().replace('\'', "''");
            let script = format!(
                "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force -ErrorAction Stop",
                escaped(archive),
                escaped(target)
            );
            let mut cmd = Command::new("powershell.exe");
            cmd.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", &script])
                .creation_flags(0x0800_0000)
                .output()
        }
        #[cfg(not(windows))]
        {
            let script = format!(
                "python3 -c 'import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \"{}\" \"{}\"",
                archive.display(),
                target.display()
            );
            Command::new("sh").args(["-c", &script]).output()
        }
    } else {
        Command::new("tar")
            .arg("-xzf")
            .arg(archive)
            .arg("-C")
            .arg(target)
            .output()
    }
    .map_err(|e| format!("Could not run archive extractor: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "Failed to extract {name}: {}",
            stderr.trim().lines().last().unwrap_or("extractor error")
        ));
    }
    Ok(())
}

fn find_server_binary(dir: &Path) -> Option<PathBuf> {
    let expected = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    WalkDir::new(dir)
        .max_depth(3)
        .into_iter()
        .filter_map(|e| e.ok())
        .find(|e| {
            e.file_type().is_file()
                && e.file_name()
                    .to_string_lossy()
                    .eq_ignore_ascii_case(expected)
        })
        .map(|e| e.into_path())
}

fn server_version(binary: &Path) -> Option<String> {
    let mut cmd = Command::new(binary);
    cmd.arg("--version");
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let output = cmd.output().ok()?;
    let text = if output.status.success() {
        String::from_utf8_lossy(&output.stdout).into_owned()
    } else {
        String::new()
    };
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_string)
}

async fn install_asset(
    app: &AppHandle,
    cancel: &CancellationToken,
    release_tag: &str,
    asset: &LlamaServerAsset,
) -> Result<LlamaServerInstallInfo, String> {
    let root = install_dir(app);
    let target = root.join(sanitize_file_name(release_tag));
    let archive = download_archive(app, cancel, asset, &root).await?;
    if cancel.is_cancelled() {
        return Err("__cancelled__".into());
    }
    emit_progress(
        app,
        &progress("extracting", &asset.name, 0, 0, "Extracting llama-server"),
    );
    let extracted = tokio::task::spawn_blocking({
        let archive = archive.clone();
        let target = target.clone();
        move || extract_archive(&archive, &target)
    })
    .await
    .map_err(|e| e.to_string())?;
    extracted.map_err(|e| e.to_string())?;
    let binary = find_server_binary(&target)
        .ok_or_else(|| "Archive did not contain llama-server.exe / llama-server".to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = std::fs::metadata(&binary)
            .map_err(|e| e.to_string())?
            .permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&binary, permissions).map_err(|e| e.to_string())?;
    }
    let previous = load_metadata(app);
    let metadata = InstallMetadata {
        version: release_tag.to_string(),
        binary_path: Some(binary.to_string_lossy().into_owned()),
        asset_name: Some(asset.name.clone()),
        installed_at: Some(chrono::Utc::now().to_rfc3339()),
    };
    let meta_path = metadata_path(app);
    if let Some(parent) = meta_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(
        &meta_path,
        serde_json::to_string_pretty(&metadata).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Could not save install metadata: {e}"))?;
    if let Some(old) = previous
        .binary_path
        .as_deref()
        .and_then(|p| Path::new(p).parent())
    {
        if old != target && old != root && old.starts_with(&root) {
            let _ = std::fs::remove_dir_all(old);
        }
    }
    let mut info = install_info(app);
    info.version = server_version(&binary).unwrap_or_else(|| release_tag.to_string());
    Ok(info)
}

#[tauri::command]
pub async fn llama_server_latest_release(app: AppHandle) -> Result<LlamaServerReleaseInfo, String> {
    fetch_latest_release(&app).await
}

#[tauri::command]
pub async fn llama_server_status(
    app: AppHandle,
    state: State<'_, Arc<LlamaServerState>>,
) -> Result<LlamaServerStatus, String> {
    let mut running = state.running.lock().map_err(|e| e.to_string())?;
    let mut snapshot = (false, None, None, None, None);
    if let Some(server) = running.as_mut() {
        if server
            .child
            .try_wait()
            .map_err(|e| e.to_string())?
            .is_none()
        {
            snapshot = (
                true,
                Some(server.child.id()),
                Some(server.port),
                Some(server.host.clone()),
                Some(server.model_path.clone()),
            );
        } else {
            *running = None;
        }
    }
    Ok(LlamaServerStatus {
        install: install_info(&app),
        running: snapshot.0,
        pid: snapshot.1,
        port: snapshot.2,
        host: snapshot.3,
        model_path: snapshot.4,
    })
}

#[tauri::command]
pub async fn llama_server_download(
    app: AppHandle,
    state: State<'_, Arc<LlamaServerState>>,
    asset_name: Option<String>,
) -> Result<(), String> {
    let release = fetch_latest_release(&app).await?;
    let asset = if let Some(name) = asset_name.as_deref().filter(|n| !n.trim().is_empty()) {
        release
            .assets
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case(name))
            .cloned()
            .ok_or_else(|| format!("Asset `{name}` is not available on release {}", release.tag))?
    } else {
        recommended_asset(&release)
            .cloned()
            .ok_or_else(|| "No compatible asset found for this platform".to_string())?
    };
    let token = {
        let mut guard = state.download.lock().map_err(|e| e.to_string())?;
        if guard.as_ref().is_some_and(|t| !t.is_cancelled()) {
            return Err("A llama.cpp server download is already running".into());
        }
        let token = CancellationToken::new();
        *guard = Some(token.clone());
        token
    };
    emit_progress(
        &app,
        &progress(
            "downloading",
            &asset.name,
            0,
            asset.size,
            "Starting download",
        ),
    );
    let shared = Arc::clone(state.inner());
    let sink = app.clone();
    let tag = release.tag.clone();
    let asset_for_task = asset.clone();
    tokio::spawn(async move {
        let result = install_asset(&sink, &token, &tag, &asset_for_task).await;
        match result {
            Ok(info) => {
                emit_progress(
                    &sink,
                    &progress(
                        "done",
                        &asset.name,
                        asset.size,
                        asset.size,
                        &format!("Installed llama-server {}", info.version),
                    ),
                );
            }
            Err(e) if e == "__cancelled__" => {
                emit_progress(
                    &sink,
                    &progress("cancelled", &asset.name, 0, 0, "Download cancelled"),
                );
            }
            Err(e) => emit_progress(&sink, &progress("error", &asset.name, 0, 0, &e)),
        }
        if let Ok(mut guard) = shared.download.lock() {
            if guard.as_ref().is_some_and(|t| t == &token) {
                *guard = None;
            }
        }
    });
    Ok(())
}

#[tauri::command]
pub async fn llama_server_cancel_download(
    state: State<'_, Arc<LlamaServerState>>,
) -> Result<(), String> {
    if let Some(token) = state.download.lock().map_err(|e| e.to_string())?.as_ref() {
        token.cancel();
    }
    Ok(())
}

fn spawn_log_pump<R: std::io::Read + Send + 'static>(
    app: AppHandle,
    stream: &'static str,
    pipe: R,
) {
    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(pipe).lines().map_while(Result::ok) {
            let _ = app.emit(
                "llama-server-log",
                LogEvent {
                    stream: stream.into(),
                    line,
                },
            );
        }
    });
}

#[tauri::command]
pub async fn llama_server_start(
    app: AppHandle,
    state: State<'_, Arc<LlamaServerState>>,
    request: LlamaServerStartRequest,
) -> Result<LlamaServerStatus, String> {
    {
        let mut guard = state.running.lock().map_err(|e| e.to_string())?;
        if let Some(server) = guard.as_mut() {
            if server
                .child
                .try_wait()
                .map_err(|e| e.to_string())?
                .is_none()
            {
                return Err("llama-server is already running — stop it first".into());
            }
            *guard = None;
        }
    }
    let model = PathBuf::from(&request.model_path);
    if !model.is_file() {
        return Err(format!("Model file not found: {}", model.display()));
    }
    let install = install_info(&app);
    let binary = PathBuf::from(
        install
            .binary_path
            .as_deref()
            .ok_or_else(|| "Install a llama.cpp server binary first".to_string())?,
    );
    if !binary.is_file() {
        return Err("Installed llama-server binary is missing — reinstall it".into());
    }
    let port = request.port.unwrap_or(8080);
    let host = request
        .host
        .map(|h| h.trim().to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "127.0.0.1".into());
    let mut args = vec![
        "-m".into(),
        model.to_string_lossy().into_owned(),
        "--host".into(),
        host.clone(),
        "--port".into(),
        port.to_string(),
    ];
    if let Some(tokens) = request.context_size {
        args.push("-c".into());
        args.push(tokens.to_string());
    }
    if let Some(layers) = request.gpu_layers {
        args.push("-ngl".into());
        args.push(layers.to_string());
    }
    args.extend(split_args(request.extra_args.as_deref().unwrap_or("")));

    let mut cmd = Command::new(&binary);
    cmd.args(&args)
        .current_dir(Path::new(&install.install_dir))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Could not start llama-server: {e}"))?;
    let pid = child.id();
    if let Some(pipe) = child.stdout.take() {
        spawn_log_pump(app.clone(), "stdout", pipe);
    }
    if let Some(pipe) = child.stderr.take() {
        spawn_log_pump(app.clone(), "stderr", pipe);
    }
    let _ = app.emit(
        "llama-server-log",
        LogEvent {
            stream: "status".into(),
            line: format!(
                "Started llama-server (pid {pid}) at http://{host}:{port} — model {}",
                model.display()
            ),
        },
    );
    *state.running.lock().map_err(|e| e.to_string())? = Some(RunningServer {
        child,
        port,
        host: host.clone(),
        model_path: model.to_string_lossy().into_owned(),
    });
    Ok(LlamaServerStatus {
        install,
        running: true,
        pid: Some(pid),
        port: Some(port),
        host: Some(host),
        model_path: Some(model.to_string_lossy().into_owned()),
    })
}

fn kill_tree(pid: u32) {
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill")
            .args(["-9", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
}

pub(crate) fn shutdown(state: &LlamaServerState) {
    if let Ok(mut guard) = state.running.lock() {
        if let Some(mut server) = guard.take() {
            kill_tree(server.child.id());
            let _ = server.child.kill();
            let _ = server.child.wait();
        }
    }
}

#[tauri::command]
pub async fn llama_server_stop(
    app: AppHandle,
    state: State<'_, Arc<LlamaServerState>>,
) -> Result<LlamaServerStatus, String> {
    let server = state.running.lock().map_err(|e| e.to_string())?.take();
    if let Some(mut server) = server {
        kill_tree(server.child.id());
        let _ = server.child.kill();
        let _ = server.child.wait();
    }
    Ok(LlamaServerStatus {
        install: install_info(&app),
        ..LlamaServerStatus::default()
    })
}

#[tauri::command]
pub async fn llama_server_open_dir(app: AppHandle) -> Result<String, String> {
    use tauri_plugin_opener::OpenerExt;
    let dir = install_dir(&app);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    let path = dir.to_string_lossy().into_owned();
    app.opener()
        .open_path(path.clone(), None::<&str>)
        .map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset(name: &str, size: u64) -> LlamaServerAsset {
        LlamaServerAsset {
            name: name.into(),
            url: format!("https://example.test/{name}"),
            size,
        }
    }

    #[test]
    fn windows_cpu_asset_is_recommended() {
        let assets = vec![
            asset("llama-b99999-bin-win-cuda-12.4-x64.zip", 300),
            asset("llama-b99999-bin-win-cpu-x64.zip", 20),
        ];
        let best = recommended_asset_from(&assets).unwrap();
        assert_eq!(best.name, "llama-b99999-bin-win-cpu-x64.zip");
    }

    #[test]
    fn asset_platform_filtering() {
        assert!(asset_matches_platform(
            "llama-b99999-bin-win-cpu-x64.zip",
            "win-x64"
        ));
        assert!(!asset_matches_platform(
            "cudart-llama-bin-win-cuda-13.5-x64.zip",
            "win-x64"
        ));
        assert!(!asset_matches_platform(
            "llama-b99999-bin-win-cpu-arm64.zip",
            "win-x64"
        ));
        assert!(asset_matches_platform(
            "llama-b99999-bin-ubuntu-x64.tar.gz",
            "linux-x64"
        ));
        assert!(asset_matches_platform(
            "llama-b99999-bin-macos-arm64.tar.gz",
            "macos-arm64"
        ));
    }

    #[test]
    fn build_tag_comparison() {
        assert!(is_newer_tag("b12814", "b12810"));
        assert!(!is_newer_tag("b12810", "b12814"));
        assert!(!is_newer_tag("b12810", "b12810"));
        assert!(is_newer_tag("v1.2.0", "v1.1.0"));
    }

    #[test]
    fn cli_args_respect_quotes() {
        assert_eq!(
            split_args("--no-mmap --ctx-size \"two words\""),
            vec!["--no-mmap", "--ctx-size", "two words"]
        );
    }
}
