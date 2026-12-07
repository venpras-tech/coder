//! Persistent task store for agent tools (Gemini CLI-style task dependencies
//! and topics).
//!
//! The authoritative state lives in `{workspace}/.ai/tasks.json`. Unlike the
//! flat todo list in [`super::todo`], tasks form a dependency graph: a task may
//! only be worked on once the tasks it depends on are done. Mutations are kept
//! in memory by [`TaskStore`] and written back with [`TaskStore::save`].

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Authoritative task state file, relative to the workspace root.
pub const TASKS_JSON: &str = ".ai/tasks.json";

/// Valid task status values.
pub const STATUSES: [&str; 3] = ["pending", "in_progress", "done"];

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// One task in the store.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Task {
    /// 1-based stable id.
    pub id: usize,
    pub title: String,
    /// One of `pending`, `in_progress`, `done`.
    pub status: String,
    /// Ids of tasks that must be completed before this one.
    #[serde(default)]
    pub dependencies: Vec<usize>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub updated_at: u64,
}

/// Serializable state written to `tasks.json`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TaskStoreState {
    #[serde(default)]
    pub tasks: Vec<Task>,
    #[serde(default)]
    pub topic: String,
}

/// In-memory view of the persistent task store.
#[derive(Debug, Clone, Default)]
pub struct TaskStore {
    state: TaskStoreState,
}

impl TaskStore {
    /// Path of the authoritative JSON file for a workspace.
    pub fn path(root: &Path) -> PathBuf {
        root.join(TASKS_JSON)
    }

    /// Load tasks from `{root}/.ai/tasks.json`.
    ///
    /// A missing, unreadable or malformed file yields an empty store instead of
    /// an error: tools can always start with a clean state.
    pub fn load(root: &Path) -> Self {
        let state = std::fs::read_to_string(Self::path(root))
            .ok()
            .and_then(|text| serde_json::from_str::<TaskStoreState>(&text).ok())
            .unwrap_or_default();
        Self { state }
    }

    /// Write the authoritative JSON, creating `.ai` as needed.
    pub fn save(&self, root: &Path) -> Result<(), String> {
        let path = Self::path(root);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("Failed to create {}: {e}", dir.display()))?;
        }
        let text = serde_json::to_string_pretty(&self.state)
            .map_err(|e| format!("Failed to serialize tasks: {e}"))?;
        std::fs::write(&path, text).map_err(|e| format!("Failed to write {}: {e}", path.display()))
    }

    /// All tasks, ordered by id.
    pub fn list(&self) -> Vec<Task> {
        let mut tasks = self.state.tasks.clone();
        tasks.sort_by_key(|t| t.id);
        tasks
    }

    /// Look up a task by id.
    pub fn get(&self, id: usize) -> Option<Task> {
        self.state.tasks.iter().find(|t| t.id == id).cloned()
    }

    /// Append a new pending task and return it.
    pub fn add(&mut self, title: &str) -> Task {
        let next_id = self.state.tasks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
        let task = Task {
            id: next_id,
            title: title.trim().to_string(),
            status: "pending".to_string(),
            dependencies: Vec::new(),
            notes: String::new(),
            updated_at: now_ms(),
        };
        self.state.tasks.push(task.clone());
        task
    }

    /// Update a task's status and/or notes.
    pub fn update(
        &mut self,
        id: usize,
        status: Option<&str>,
        notes: Option<&str>,
    ) -> Result<Task, String> {
        if let Some(status) = status {
            if !STATUSES.contains(&status) {
                return Err(format!(
                    "Invalid status '{status}'; expected one of {}",
                    STATUSES.join(", ")
                ));
            }
        }
        let task = self
            .state
            .tasks
            .iter_mut()
            .find(|t| t.id == id)
            .ok_or_else(|| format!("Task {id} not found"))?;
        if let Some(status) = status {
            task.status = status.to_string();
        }
        if let Some(notes) = notes {
            task.notes = notes.to_string();
        }
        task.updated_at = now_ms();
        Ok(task.clone())
    }

    /// Record that task `id` depends on task `depends_on`.
    ///
    /// Rejects missing ids, self-dependencies and any edge that would close a
    /// cycle in the dependency graph. Duplicate edges are a no-op.
    pub fn add_dependency(&mut self, id: usize, depends_on: usize) -> Result<Task, String> {
        if id == depends_on {
            return Err(format!("Task {id} cannot depend on itself"));
        }
        if !self.state.tasks.iter().any(|t| t.id == id) {
            return Err(format!("Task {id} not found"));
        }
        if !self.state.tasks.iter().any(|t| t.id == depends_on) {
            return Err(format!("Dependency task {depends_on} not found"));
        }
        if self.depends_on(depends_on, id) {
            return Err(format!(
                "Dependency {depends_on} -> {id} would create a cycle"
            ));
        }

        let task = self
            .state
            .tasks
            .iter_mut()
            .find(|t| t.id == id)
            .expect("task existence checked above");
        if !task.dependencies.contains(&depends_on) {
            task.dependencies.push(depends_on);
        }
        task.updated_at = now_ms();
        Ok(task.clone())
    }

    /// Set the current discussion topic.
    pub fn set_topic(&mut self, topic: &str) {
        self.state.topic = topic.to_string();
    }

    /// Current discussion topic.
    pub fn topic(&self) -> String {
        self.state.topic.clone()
    }

    /// True when following `from`'s dependencies transitively reaches `target`.
    fn depends_on(&self, from: usize, target: usize) -> bool {
        let mut stack = vec![from];
        let mut seen = std::collections::HashSet::new();
        while let Some(id) = stack.pop() {
            if id == target {
                return true;
            }
            if !seen.insert(id) {
                continue;
            }
            if let Some(task) = self.state.tasks.iter().find(|t| t.id == id) {
                stack.extend(task.dependencies.iter().copied());
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static NEXT_DIR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn test_root() -> PathBuf {
        let n = NEXT_DIR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "task-store-test-{}-{}-{}",
            std::process::id(),
            n,
            now_ms()
        ))
    }

    #[test]
    fn add_list_and_get() {
        let mut store = TaskStore::default();
        let a = store.add("  first  ");
        let b = store.add("second");
        assert_eq!(a.id, 1);
        assert_eq!(b.id, 2);
        assert_eq!(a.title, "first");
        assert_eq!(a.status, "pending");
        assert!(a.notes.is_empty());
        assert!(a.dependencies.is_empty());
        assert_eq!(store.list().len(), 2);
        assert_eq!(store.get(2).unwrap().title, "second");
        assert!(store.get(99).is_none());
    }

    #[test]
    fn update_validates_status_and_id() {
        let mut store = TaskStore::default();
        store.add("task");
        let updated = store.update(1, Some("in_progress"), None).unwrap();
        assert_eq!(updated.status, "in_progress");
        let updated = store.update(1, None, Some("a note")).unwrap();
        assert_eq!(updated.status, "in_progress");
        assert_eq!(updated.notes, "a note");
        assert!(store
            .update(1, Some("done"), Some(""))
            .unwrap()
            .status
            .eq("done"));
        assert!(store.update(1, Some("invalid"), None).is_err());
        assert!(store.update(42, None, None).is_err());
    }

    #[test]
    fn dependencies_reject_missing_self_and_cycles() {
        let mut store = TaskStore::default();
        store.add("a");
        store.add("b");
        store.add("c");
        assert!(store.add_dependency(9, 1).is_err());
        assert!(store.add_dependency(1, 9).is_err());
        assert!(store.add_dependency(1, 1).is_err());
        store.add_dependency(1, 2).unwrap();
        store.add_dependency(2, 3).unwrap();
        assert_eq!(store.get(1).unwrap().dependencies, vec![2]);
        assert!(store.add_dependency(3, 1).is_err());
        // The duplicate edge must not duplicate the entry.
        store.add_dependency(1, 2).unwrap();
        assert_eq!(store.get(1).unwrap().dependencies, vec![2]);
    }

    #[test]
    fn roundtrips_through_disk_with_camel_case_keys() {
        let root = test_root();
        let mut store = TaskStore::default();
        store.set_topic("ship v1");
        store.add("build");
        store.update(1, Some("done"), Some("shipped")).unwrap();
        store.save(&root).unwrap();

        let raw = std::fs::read_to_string(TaskStore::path(&root)).unwrap();
        assert!(raw.contains("\"updatedAt\""));
        assert!(!raw.contains("\"updated_at\""));
        assert!(raw.contains("\"ship v1\""));

        let loaded = TaskStore::load(&root);
        assert_eq!(loaded.topic(), "ship v1");
        let task = loaded.get(1).unwrap();
        assert_eq!(task.title, "build");
        assert_eq!(task.status, "done");
        assert_eq!(task.notes, "shipped");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_missing_file_is_empty() {
        let root = test_root();
        let store = TaskStore::load(&root);
        assert!(store.list().is_empty());
        assert_eq!(store.topic(), "");
        let _ = std::fs::remove_dir_all(&root);
    }
}
