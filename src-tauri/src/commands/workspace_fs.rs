//! Workspace-scoped filesystem mutations.
//!
//! Every mutating command resolves its inputs through [`resolve_within`] so a
//! crafted path from the webview cannot reach outside the active workspace.
//! Names are validated separately: a name is a single path component, never a
//! path expression.

use std::path::{Path, PathBuf};

/// A file or folder returned by the workspace mutation commands. `path` is the
/// absolute on-disk path (matching `list_directory`), `name` is the leaf name.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct FsEntry {
    pub name: String,
    pub path: String,
    pub is_dir: bool,
}

impl FsEntry {
    fn from_path(path: &Path) -> Self {
        Self {
            name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            path: path.to_string_lossy().into_owned(),
            is_dir: path.is_dir(),
        }
    }
}

/// Resolve an absolute-or-workspace-relative path, rejecting `ParentDir`
/// components and anything that escapes the workspace root.
///
/// The lexical check is deliberately done on both `/` and `\` separators so a
/// Windows-style path cannot smuggle a parent component through on Unix (and
/// vice versa). `std::path::absolute` normalises `.` components without touching
/// the filesystem, so non-existent targets can be validated too.
pub(crate) fn resolve_within(root: &str, candidate: &str) -> Result<PathBuf, String> {
    if candidate.trim().is_empty() {
        return Err("Path must not be empty".into());
    }
    if candidate
        .split(|c| c == '/' || c == '\\')
        .any(|part| part == "..")
    {
        return Err("Path must not contain '..'".into());
    }

    let root_abs =
        std::path::absolute(root).map_err(|e| format!("Invalid workspace root `{root}`: {e}"))?;
    let input = Path::new(candidate);
    let joined = if input.is_absolute() {
        input.to_path_buf()
    } else {
        root_abs.join(input)
    };
    let resolved =
        std::path::absolute(&joined).map_err(|e| format!("Invalid path `{candidate}`: {e}"))?;
    if !resolved.starts_with(&root_abs) {
        return Err(format!("Path `{candidate}` is outside the workspace"));
    }
    Ok(resolved)
}

/// A name is one path component: no separators, no `.`/`..`, not empty.
fn validate_name(name: &str) -> Result<(), String> {
    if name.trim().is_empty() {
        return Err("Name must not be empty".into());
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') {
        return Err("Name must not contain path separators".into());
    }
    if name == "." || name == ".." {
        return Err("Name must not be '.' or '..'".into());
    }
    Ok(())
}

/// `foo.txt` -> `foo copy.txt`, `foo copy 2.txt`, ... ; directories use the
/// same scheme without an extension (`foo` -> `foo copy`, `foo copy 2`).
fn sibling_copy_name(original: &str, n: usize) -> String {
    let path = Path::new(original);
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| original.to_string());
    let extension = path
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy()))
        .unwrap_or_default();
    if n == 0 {
        format!("{stem} copy{extension}")
    } else {
        format!("{stem} copy {n}{extension}")
    }
}

/// Pick a non-colliding sibling name in `dir`, starting from `original`.
fn non_colliding_path(dir: &Path, original: &str) -> Result<PathBuf, String> {
    let first = dir.join(original);
    if !first.exists() {
        return Ok(first);
    }
    for n in 1..10_000 {
        let candidate = dir.join(sibling_copy_name(original, n));
        if !candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(format!("No free name for `{original}`"))
}

/// Recursive copy used by both `workspace_duplicate_entry` and directory
/// moves that cannot be expressed as a single rename.
fn copy_tree(src: &Path, dst: &Path) -> std::io::Result<()> {
    // symlink_metadata: never follow a link out of the workspace by accident.
    let meta = std::fs::symlink_metadata(src)?;
    if meta.file_type().is_dir() {
        std::fs::create_dir(dst)?;
        for entry in std::fs::read_dir(src)? {
            let entry = entry?;
            copy_tree(&entry.path(), &dst.join(entry.file_name()))?;
        }
    } else if meta.file_type().is_file() {
        std::fs::copy(src, dst)?;
    }
    // Symlinks and special files are intentionally skipped.
    Ok(())
}

async fn copy_in_background(src: PathBuf, dst: PathBuf) -> Result<(), String> {
    let dst_display = dst.to_string_lossy().into_owned();
    tokio::task::spawn_blocking(move || copy_tree(&src, &dst))
        .await
        .map_err(|e| format!("Copy task failed: {e}"))?
        .map_err(|e| format!("Failed to copy `{dst_display}`: {e}"))
}

/// Create an empty file or a directory. `parent = None` means the workspace
/// root; `Some(relative)` is a directory relative to that root.
#[tauri::command]
pub async fn workspace_create_entry(
    root: String,
    parent: Option<String>,
    name: String,
    is_dir: bool,
) -> Result<FsEntry, String> {
    validate_name(&name)?;
    let parent_dir = match parent.as_deref() {
        Some(p) => resolve_within(&root, p)?,
        None => std::path::absolute(&root)
            .map_err(|e| format!("Invalid workspace root `{root}`: {e}"))?,
    };
    if !parent_dir.is_dir() {
        return Err(format!("Not a directory: {}", parent_dir.display()));
    }
    let target = parent_dir.join(&name);
    if target.exists() || std::fs::symlink_metadata(&target).is_ok() {
        return Err(format!("Already exists: `{name}`"));
    }
    if is_dir {
        tokio::fs::create_dir(&target)
            .await
            .map_err(|e| format!("Failed to create directory `{name}`: {e}"))?;
    } else {
        tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .await
            .map_err(|e| format!("Failed to create file `{name}`: {e}"))?;
    }
    Ok(FsEntry::from_path(&target))
}

/// Rename (or move within the same parent) an entry. `new_name` must be a
/// single path component.
#[tauri::command]
pub async fn workspace_rename_entry(
    root: String,
    path: String,
    new_name: String,
) -> Result<FsEntry, String> {
    validate_name(&new_name)?;
    let source = resolve_within(&root, &path)?;
    let parent = source
        .parent()
        .ok_or_else(|| "Cannot rename the workspace root".to_string())?;
    let target = parent.join(&new_name);
    if !source.exists() {
        return Err(format!("Not found: `{path}`"));
    }
    if target.exists() || std::fs::symlink_metadata(&target).is_ok() {
        return Err(format!("Already exists: `{new_name}`"));
    }
    tokio::fs::rename(&source, &target)
        .await
        .map_err(|e| format!("Failed to rename `{path}`: {e}"))?;
    Ok(FsEntry::from_path(&target))
}

/// Delete a file or a directory (recursively). The workspace root itself is
/// never deletable through this command.
#[tauri::command]
pub async fn workspace_delete_entry(root: String, path: String) -> Result<(), String> {
    let target = resolve_within(&root, &path)?;
    let root_abs =
        std::path::absolute(&root).map_err(|e| format!("Invalid workspace root `{root}`: {e}"))?;
    if target == root_abs {
        return Err("Refusing to delete the workspace root".into());
    }
    let meta =
        std::fs::symlink_metadata(&target).map_err(|e| format!("Not found: `{path}` ({e})"))?;
    let result = if meta.file_type().is_dir() {
        tokio::fs::remove_dir_all(&target).await
    } else {
        tokio::fs::remove_file(&target).await
    };
    result.map_err(|e| format!("Failed to delete `{path}`: {e}"))
}

/// Shared implementation for duplicate/copy: resolve the source and the
/// destination directory, pick a free name and copy recursively. The source is
/// never moved or modified.
async fn copy_entry_to_dir(
    root: &str,
    source: &str,
    target_dir: Option<&str>,
) -> Result<FsEntry, String> {
    let from = resolve_within(root, source)?;
    let to_dir = match target_dir {
        Some(d) => resolve_within(root, d)?,
        None => std::path::absolute(root)
            .map_err(|e| format!("Invalid workspace root `{root}`: {e}"))?,
    };
    if !to_dir.is_dir() {
        return Err(format!("Not a directory: {}", to_dir.display()));
    }
    // Guard against copying a directory into itself (including the workspace
    // root), which would otherwise recurse into the destination forever.
    if from.is_dir() && to_dir.starts_with(&from) {
        return Err("Cannot copy a directory into itself".into());
    }
    if std::fs::symlink_metadata(&from).is_err() {
        return Err(format!("Not found: `{source}`"));
    }
    let file_name = from
        .file_name()
        .ok_or_else(|| format!("Invalid path: `{source}`"))?
        .to_string_lossy()
        .into_owned();
    let target = non_colliding_path(&to_dir, &file_name)?;
    copy_in_background(from, target.clone()).await?;
    Ok(FsEntry::from_path(&target))
}

/// Copy an entry to a non-colliding sibling name (`foo.txt` -> `foo copy.txt`,
/// then `foo copy 2.txt`, ...). Directories are copied recursively.
#[tauri::command]
pub async fn workspace_duplicate_entry(root: String, path: String) -> Result<FsEntry, String> {
    let source = resolve_within(&root, &path)?;
    let parent = source
        .parent()
        .ok_or_else(|| "Cannot duplicate the workspace root".to_string())?;
    copy_entry_to_dir(&root, &path, Some(&parent.to_string_lossy())).await
}

/// Copy a file or directory into `target_dir` (`None` = workspace root),
/// generating a non-colliding name on conflict. Unlike
/// `workspace_move_entry`, the source stays where it is.
#[tauri::command]
pub async fn workspace_copy_entry(
    root: String,
    source: String,
    target_dir: Option<String>,
) -> Result<FsEntry, String> {
    copy_entry_to_dir(&root, &source, target_dir.as_deref()).await
}

/// Move an entry into `target_dir` (the workspace root when `None`). A name
/// collision is resolved with the same `copy` suffix scheme as duplication.
#[tauri::command]
pub async fn workspace_move_entry(
    root: String,
    source: String,
    target_dir: Option<String>,
) -> Result<FsEntry, String> {
    let from = resolve_within(&root, &source)?;
    let root_abs =
        std::path::absolute(&root).map_err(|e| format!("Invalid workspace root `{root}`: {e}"))?;
    if from == root_abs {
        return Err("Refusing to move the workspace root".into());
    }
    let to_dir = match target_dir.as_deref() {
        Some(d) => resolve_within(&root, d)?,
        None => root_abs.clone(),
    };
    if !to_dir.is_dir() {
        return Err(format!("Not a directory: {}", to_dir.display()));
    }
    // `Path::starts_with` also catches `from == to_dir`.
    if from.is_dir() && to_dir.starts_with(&from) {
        return Err("Cannot move a directory into itself".into());
    }
    if std::fs::symlink_metadata(&from).is_err() {
        return Err(format!("Not found: `{source}`"));
    }
    let file_name = from
        .file_name()
        .ok_or_else(|| format!("Invalid path: `{source}`"))?
        .to_string_lossy()
        .into_owned();
    let target = non_colliding_path(&to_dir, &file_name)?;
    tokio::fs::rename(&from, &target)
        .await
        .map_err(|e| format!("Failed to move `{source}`: {e}"))?;
    Ok(FsEntry::from_path(&target))
}

/// Reveal a path in the OS file manager. This only opens Explorer/Finder; it
/// does not read or modify the entry.
#[tauri::command]
pub fn workspace_reveal_path(path: String) -> Result<(), String> {
    tauri_plugin_opener::reveal_item_in_dir(&path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_paths_inside_the_workspace() {
        let root = std::env::temp_dir().join("vencoder-workspace-fs-test-root");
        let root_s = root.to_string_lossy();
        let resolved = resolve_within(&root_s, "src/a.rs").unwrap();
        assert_eq!(resolved, root.join("src/a.rs"));
    }

    #[test]
    fn rejects_parent_dir_and_unrelated_absolute_paths() {
        let root = std::env::temp_dir().join("vencoder-workspace-fs-test-root");
        let root_s = root.to_string_lossy();
        assert!(resolve_within(&root_s, "../escape.rs").is_err());
        assert!(resolve_within(&root_s, "src/../escape.rs").is_err());
        assert!(resolve_within(&root_s, "src\\..\\escape.rs").is_err());

        let unrelated = std::env::temp_dir().join("vencoder-workspace-fs-test-other");
        assert!(resolve_within(&root_s, &unrelated.to_string_lossy()).is_err());
    }

    #[test]
    fn validates_single_component_names() {
        assert!(validate_name("note.txt").is_ok());
        assert!(validate_name("..").is_err());
        assert!(validate_name("").is_err());
        assert!(validate_name("a/b").is_err());
        assert!(validate_name("a\\b").is_err());
    }

    #[test]
    fn generates_copy_names() {
        assert_eq!(sibling_copy_name("foo.txt", 0), "foo copy.txt");
        assert_eq!(sibling_copy_name("foo.txt", 2), "foo copy 2.txt");
        assert_eq!(sibling_copy_name("foo", 0), "foo copy");
        assert_eq!(sibling_copy_name("foo", 3), "foo copy 3");
    }
}
