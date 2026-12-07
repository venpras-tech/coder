//! User-defined workflows (`.ai/workflows/*.md`).
//!
//! A workflow is a reusable, named agentic recipe: a trigger command
//! (`/name`), a short description, a system-prompt directive, and an optional
//! tool allow-list. It is a *template* the user invokes on demand in chat.
//! File format (frontmatter + body):
//!
//! ```markdown
//! ---
//! name: release-prep
//! description: Bump version, update changelog, tag.
//! allowedTools: write_file, apply_file_diff, run_tests, git_commit
//! worker: review
//! ---
//! You are preparing a release. Update the changelog, bump the version in
//! package.json, run the tests, and commit — verifying after each step.
//! ```
//!
//! Invoking `/release-prep <goal>` sends the body directive + the user's goal
//! as the agent prompt. `allowedTools` (when non-empty) scopes the run to that
//! tool set via the same enforcement the custom-mode allow-lists use. An
//! optional `worker:` field recommends a subagent for delegated steps.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Input accepted by the in-app workflow editor.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkflowInput {
    pub name: String,
    pub description: String,
    pub system_prompt: String,
    pub allowed_tools: Vec<String>,
    pub worker: Option<String>,
    /// Serialized visual node graph. Stored as a sidecar `.graph.json` so the
    /// Markdown file stays a plain, backwards-compatible directive.
    #[serde(default)]
    pub graph: Option<String>,
}

/// A user-defined workflow loaded from a `.ai/workflows/*.md` file.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Workflow {
    /// Trigger name (`/name`) used to invoke the workflow.
    pub name: String,
    /// One-line description surfaced in the `/` hint menu.
    pub description: String,
    /// System-prompt directive; `""` when the file body is empty.
    pub system_prompt: String,
    /// Tool allow-list (`allowedTools:`), empty when unrestricted.
    pub allowed_tools: Vec<String>,
    /// Optional custom worker the workflow recommends for delegated steps.
    pub worker: Option<String>,
    /// Serialized node graph for the visual editor, if this workflow was built
    /// with the graph canvas. `None` for plain Markdown directives.
    #[serde(default)]
    pub graph: Option<String>,
}

/// Load workflows from `.ai/workflows/*.md` files in the given workspace,
/// sorted by name.
pub fn load_workflows(workspace: &Path) -> Vec<Workflow> {
    let wf_dir = workspace.join(".ai").join("workflows");
    if !wf_dir.is_dir() {
        return Vec::new();
    }
    let mut workflows: Vec<Workflow> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&wf_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() && path.extension().map(|e| e == "md").unwrap_or(false) {
                if let Some(mut wf) = parse_workflow_file(&path) {
                    wf.graph = graph_path(workspace, &wf.name)
                        .ok()
                        .and_then(|p| std::fs::read_to_string(p).ok())
                        .filter(|s| !s.trim().is_empty());
                    workflows.push(wf);
                }
            }
        }
    }
    workflows.sort_by(|a, b| a.name.cmp(&b.name));
    workflows
}

/// Build the directive that describes how to execute a workflow. The backend
/// pins this into the run context; the user's own text remains the user turn.
pub fn directive_for(workflow: &Workflow) -> String {
    let mut directive = if workflow.system_prompt.is_empty() {
        format!(
            "You are executing the `{}` workflow. Follow the workflow's steps carefully, \
             verify after each change, and report what you did.",
            workflow.name
        )
    } else {
        workflow.system_prompt.clone()
    };
    if let Some(worker) = workflow.worker.as_deref().filter(|w| !w.is_empty()) {
        directive.push_str(&format!(
            "\n\nUse the `{worker}` worker for focused delegated steps where it helps."
        ));
    }
    directive
}

/// Build the effective user prompt for a workflow invocation:
/// `{directive}\n\nGoal: {goal}`. Used by authoring/tests and HTTP callers that
/// need a single prompt string. Runtime runs pin [`directive_for`] instead so
/// the goal remains a normal user turn.
#[allow(dead_code)]
pub fn prompt_for(workflow: &Workflow, goal: &str) -> String {
    format!("{}\n\nGoal: {goal}", directive_for(workflow))
}

fn parse_workflow_file(path: &Path) -> Option<Workflow> {
    let text = std::fs::read_to_string(path).ok()?;
    let (front, body) = split_frontmatter(&text)?;
    Some(Workflow {
        name: extract_yaml_field(&front, "name")?,
        description: extract_yaml_field(&front, "description").unwrap_or_default(),
        system_prompt: body.trim().to_string(),
        allowed_tools: extract_yaml_list(&front, "allowedTools"),
        worker: extract_yaml_field(&front, "worker").filter(|w| !w.is_empty()),
        graph: None,
    })
}

/// Split `---\nkey: value\n---\nbody` frontmatter.
pub(crate) fn split_frontmatter(text: &str) -> Option<(String, String)> {
    let rest = text.strip_prefix("---")?;
    let end = rest.find("\n---")?;
    let front = rest[..end].to_string();
    let body = rest[end + 4..].trim_start().to_string();
    Some((front, body))
}

pub(crate) fn extract_yaml_field(frontmatter: &str, key: &str) -> Option<String> {
    for line in frontmatter.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix(&format!("{key}:")) {
            let v = v.trim();
            let unquoted = if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
                v[1..v.len() - 1]
                    .replace("\\\"", "\"")
                    .replace("\\\\", "\\")
            } else {
                v.trim_matches('\'').to_string()
            };
            return Some(unquoted);
        }
    }
    None
}

pub(crate) fn extract_yaml_list(frontmatter: &str, key: &str) -> Vec<String> {
    match extract_yaml_list_opt(frontmatter, key) {
        Some(items) => items,
        None => Vec::new(),
    }
}

fn extract_yaml_list_opt(frontmatter: &str, key: &str) -> Option<Vec<String>> {
    let val = extract_yaml_field(frontmatter, key)?;
    if val.is_empty() {
        return Some(Vec::new());
    }
    let items: Vec<String> = val
        .split(',')
        .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if items.is_empty() {
        None
    } else {
        Some(items)
    }
}

/// Normalize a user-supplied name into a safe Markdown filename / command slug.
pub fn slugify_name(input: &str) -> Option<String> {
    let mut out = String::new();
    let mut pending_dash = false;
    for ch in input.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            if pending_dash && !out.is_empty() {
                out.push('-');
            }
            out.push(ch);
            pending_dash = false;
        } else {
            pending_dash = !out.is_empty();
        }
        if out.len() >= 64 {
            break;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn workflow_path(workspace: &Path, name: &str) -> Result<PathBuf, String> {
    let slug = slugify_name(name).ok_or("Workflow name must contain a letter or digit")?;
    Ok(workspace
        .join(".ai")
        .join("workflows")
        .join(format!("{slug}.md")))
}

/// Sidecar holding the visual node graph. Keeping it out of the Markdown body
/// means plain-text workflows and older files continue to work unchanged.
fn graph_path(workspace: &Path, name: &str) -> Result<PathBuf, String> {
    let slug = slugify_name(name).ok_or("Workflow name must contain a letter or digit")?;
    Ok(workspace
        .join(".ai")
        .join("workflows")
        .join(format!("{slug}.graph.json")))
}

pub(crate) fn quote_yaml(value: &str) -> String {
    format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Validate and normalize a user-authored tool allow-list.
///
/// Only canonical native tool names and `mcp__{server}__{tool}` native MCP
/// names are accepted, so a typo in the authoring UI cannot silently turn an
/// allow-list into an unusable workflow/worker.
pub fn validate_tool_names(tools: &[String]) -> Result<Vec<String>, String> {
    let known = super::core::tool_schemas();
    let mut out: Vec<String> = Vec::new();
    for raw in tools {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let valid = known.keys().any(|k| *k == name) || is_native_mcp_tool(name);
        if !valid {
            return Err(format!("Unknown tool `{name}` in allowedTools"));
        }
        if !out.iter().any(|t| t == name) {
            out.push(name.to_string());
        }
    }
    Ok(out)
}

fn is_native_mcp_tool(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("mcp__") else {
        return false;
    };
    let parts: Vec<&str> = rest.split("__").collect();
    parts.len() == 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        })
}

fn graph_config_field(node: &serde_json::Value, field: &str) -> Result<(), String> {
    let present = node
        .get("config")
        .and_then(|config| config.get(field))
        .and_then(serde_json::Value::as_str)
        .map(|value| !value.trim().is_empty())
        .unwrap_or(false);
    if present {
        Ok(())
    } else {
        Err(format!("Workflow graph node needs a non-empty `{field}`"))
    }
}

/// Validate a serialized visual graph before writing the sidecar. The editor
/// performs the same checks, but API/CLI callers can post a graph directly.
pub(crate) fn validate_graph_json(graph: &str) -> Result<(), String> {
    use serde_json::Value;

    let value: Value = serde_json::from_str(graph)
        .map_err(|e| format!("Workflow graph is not valid JSON: {e}"))?;
    if value.get("version").and_then(Value::as_i64) != Some(1) {
        return Err("Workflow graph version must be 1".into());
    }
    let nodes = value
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or("Workflow graph needs a nodes array")?;
    let edges = value
        .get("edges")
        .and_then(Value::as_array)
        .ok_or("Workflow graph needs an edges array")?;
    if nodes.is_empty() {
        return Err("Workflow graph needs at least one node".into());
    }

    let mut kinds: HashMap<String, &str> = HashMap::new();
    let mut has_trigger = false;
    let mut has_output = false;
    for node in nodes {
        let id = node
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())
            .ok_or("Workflow graph node needs an id")?;
        let kind = node
            .get("kind")
            .and_then(Value::as_str)
            .ok_or("Workflow graph node needs a kind")?;
        if kinds.insert(id.to_string(), kind).is_some() {
            return Err(format!("Duplicate workflow node id `{id}`"));
        }
        match kind {
            "trigger" => has_trigger = true,
            "prompt" => {}
            "worker" => graph_config_field(node, "worker")?,
            "tool" => graph_config_field(node, "tool")?,
            "condition" => graph_config_field(node, "expression")?,
            "output" => {
                graph_config_field(node, "format")?;
                has_output = true;
            }
            other => return Err(format!("Unknown workflow node kind `{other}`")),
        }
    }
    if !has_trigger {
        return Err("Workflow graph needs a Start node".into());
    }
    if !has_output {
        return Err("Workflow graph needs an Output node".into());
    }

    let mut incoming: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for edge in edges {
        let from = edge
            .get("from")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())
            .ok_or("Workflow graph edge needs a `from` node")?;
        let to = edge
            .get("to")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())
            .ok_or("Workflow graph edge needs a `to` node")?;
        let port = edge
            .get("port")
            .and_then(Value::as_str)
            .ok_or("Workflow graph edge needs a port")?;
        let from_kind = kinds
            .get(from)
            .ok_or_else(|| format!("Workflow graph edge starts at unknown node `{from}`"))?;
        if !kinds.contains_key(to) {
            return Err(format!("Workflow graph edge ends at unknown node `{to}`"));
        }
        incoming.insert(to);
        let valid_port = if *from_kind == "condition" {
            port == "yes" || port == "no"
        } else {
            port == "out"
        };
        if !valid_port {
            return Err(format!(
                "Workflow graph node `{from}` cannot use port `{port}`"
            ));
        }
    }
    for node in nodes {
        let id = node
            .get("id")
            .and_then(Value::as_str)
            .ok_or("Workflow graph node needs an id")?;
        if kinds.get(id) != Some(&"trigger") && !incoming.contains(id) {
            return Err(format!("Workflow graph node `{id}` is not connected"));
        }
    }
    Ok(())
}

/// Create or update a workflow as `.ai/workflows/<slug>.md`.
pub fn save_workflow(workspace: &Path, input: &WorkflowInput) -> Result<Workflow, String> {
    let name = slugify_name(&input.name).ok_or("Workflow name must contain a letter or digit")?;
    let worker = input
        .worker
        .as_deref()
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .map(|w| slugify_name(w).ok_or("Workflow worker name must contain a letter or digit"))
        .transpose()?;
    if let Some(graph) = input.graph.as_deref().filter(|g| !g.trim().is_empty()) {
        validate_graph_json(graph)?;
    }
    let workflow = Workflow {
        name,
        description: input.description.trim().to_string(),
        system_prompt: input.system_prompt.trim().to_string(),
        allowed_tools: validate_tool_names(&input.allowed_tools)?,
        worker,
        graph: input
            .graph
            .as_ref()
            .filter(|g| !g.trim().is_empty())
            .cloned(),
    };
    let path = workflow_path(workspace, &workflow.name)?;
    std::fs::create_dir_all(path.parent().ok_or("Invalid workflow path")?)
        .map_err(|e| format!("Failed to create workflows directory: {e}"))?;
    let mut text = format!(
        "---\nname: {}\ndescription: {}\n",
        quote_yaml(&workflow.name),
        quote_yaml(&workflow.description)
    );
    if !workflow.allowed_tools.is_empty() {
        text.push_str(&format!(
            "allowedTools: {}\n",
            workflow.allowed_tools.join(", ")
        ));
    }
    if let Some(worker) = workflow.worker.as_deref() {
        text.push_str(&format!("worker: {}\n", quote_yaml(worker)));
    }
    text.push_str("---\n");
    if !workflow.system_prompt.is_empty() {
        text.push_str(workflow.system_prompt.trim());
        text.push('\n');
    }
    std::fs::write(&path, text)
        .map_err(|e| format!("Failed to write workflow {}: {e}", path.display()))?;
    let graph_file = graph_path(workspace, &workflow.name)?;
    match workflow.graph.as_deref() {
        Some(graph) => std::fs::write(&graph_file, graph).map_err(|e| {
            format!(
                "Failed to write workflow graph {}: {e}",
                graph_file.display()
            )
        })?,
        None => {
            // Switching a graph workflow back to a plain directive must not
            // leave a stale canvas behind.
            if graph_file.is_file() {
                std::fs::remove_file(&graph_file).map_err(|e| {
                    format!(
                        "Failed to remove old workflow graph {}: {e}",
                        graph_file.display()
                    )
                })?;
            }
        }
    }
    Ok(workflow)
}

/// Delete a user-defined workflow. Built-in behavior is never stored as a file.
pub fn delete_workflow(workspace: &Path, name: &str) -> Result<(), String> {
    let path = workflow_path(workspace, name)?;
    if !path.is_file() {
        return Err(format!("Workflow `{}` not found", name.trim()));
    }
    std::fs::remove_file(&path)
        .map_err(|e| format!("Failed to delete workflow {}: {e}", path.display()))?;
    if let Ok(graph_file) = graph_path(workspace, name) {
        if graph_file.is_file() {
            let _ = std::fs::remove_file(&graph_file);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_workflows_returns_sorted_and_parses_prompt() {
        let dir = std::env::temp_dir().join(format!("ai-wf-sort-{}", std::process::id()));
        let wf_dir = dir.join(".ai").join("workflows");
        std::fs::create_dir_all(&wf_dir).unwrap();
        std::fs::write(
            wf_dir.join("zebra.md"),
            "---\nname: zebra\ndescription: Z\n---\nPrep zebra.",
        )
        .unwrap();
        std::fs::write(
            wf_dir.join("alpha.md"),
            "---\nname: alpha\ndescription: A\n---\nPrep alpha.",
        )
        .unwrap();

        let wfs = load_workflows(&dir);
        assert_eq!(wfs.len(), 2);
        assert_eq!(wfs[0].name, "alpha");
        assert_eq!(wfs[1].name, "zebra");
        assert_eq!(
            prompt_for(&wfs[0], "the api"),
            "Prep alpha.\n\nGoal: the api"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn workflow_without_body_gets_default_directive() {
        let dir = std::env::temp_dir().join(format!("ai-wf-empt-{}", std::process::id()));
        let wf_dir = dir.join(".ai").join("workflows");
        std::fs::create_dir_all(&wf_dir).unwrap();
        std::fs::write(
            wf_dir.join("blank.md"),
            "---\nname: blank\ndescription: No body\n---\n",
        )
        .unwrap();

        let wfs = load_workflows(&dir);
        assert_eq!(wfs.len(), 1);
        let p = prompt_for(&wfs[0], "share");
        assert!(p.contains("`blank` workflow"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_workflows_dir_returns_empty() {
        let dir = std::env::temp_dir().join(format!("ai-wf-empty-{}", std::process::id()));
        assert!(load_workflows(&dir).is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn workflow_allowed_tools_parsed() {
        let dir = std::env::temp_dir().join(format!("ai-wf-tools-{}", std::process::id()));
        let wf_dir = dir.join(".ai").join("workflows");
        std::fs::create_dir_all(&wf_dir).unwrap();
        std::fs::write(
            wf_dir.join("build.md"),
            "---\nname: build\ndescription: b\nallowedTools: run_tests, write_file\n---\nBuild.",
        )
        .unwrap();

        let wfs = load_workflows(&dir);
        assert_eq!(wfs.len(), 1);
        let expected: Vec<String> = vec!["run_tests".into(), "write_file".into()];
        assert_eq!(wfs[0].allowed_tools, expected);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn save_update_and_delete_workflow_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ai-wf-save-{}", std::process::id()));
        let input = WorkflowInput {
            name: "Release Prep!".into(),
            description: "Bump + tag".into(),
            system_prompt: "Follow the release checklist.".into(),
            allowed_tools: vec!["read_file_chars".into(), "write_file".into()],
            worker: Some("Review Bot".into()),
            graph: None,
        };
        let saved = save_workflow(&dir, &input).unwrap();
        assert_eq!(saved.name, "release-prep");
        assert_eq!(saved.worker.as_deref(), Some("review-bot"));

        let loaded = load_workflows(&dir);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].system_prompt, "Follow the release checklist.");
        assert!(prompt_for(&loaded[0], "v1").contains("`review-bot` worker"));

        let updated = WorkflowInput {
            name: "release-prep".into(),
            description: "Updated".into(),
            system_prompt: "New checklist.".into(),
            allowed_tools: vec![],
            worker: None,
            graph: None,
        };
        save_workflow(&dir, &updated).unwrap();
        let loaded = load_workflows(&dir);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].description, "Updated");

        delete_workflow(&dir, "release-prep").unwrap();
        assert!(load_workflows(&dir).is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn graph_sidecar_roundtrips_and_is_removed_with_workflow() {
        let dir = std::env::temp_dir().join(format!("ai-wf-graph-{}", std::process::id()));
        let graph = r#"{"version":1,"nodes":[{"id":"start","kind":"trigger","title":"Start","config":{},"x":0,"y":0},{"id":"report","kind":"output","title":"Report","config":{"format":"Done"},"x":200,"y":0}],"edges":[{"id":"e1","from":"start","to":"report","port":"out"}]}"#;
        let input = WorkflowInput {
            name: "graph-one".into(),
            description: "Visual".into(),
            system_prompt: "Compiled directive".into(),
            allowed_tools: vec![],
            worker: None,
            graph: Some(graph.into()),
        };
        save_workflow(&dir, &input).unwrap();
        let sidecar = graph_path(&dir, "graph-one").unwrap();
        assert!(sidecar.is_file());
        let loaded = load_workflows(&dir);
        assert_eq!(loaded[0].graph.as_deref(), Some(graph));

        let plain = WorkflowInput {
            graph: None,
            ..input.clone()
        };
        save_workflow(&dir, &plain).unwrap();
        assert!(!sidecar.exists());
        assert!(load_workflows(&dir)[0].graph.is_none());

        save_workflow(&dir, &input).unwrap();
        delete_workflow(&dir, "graph-one").unwrap();
        assert!(!sidecar.exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn graph_json_validation_rejects_broken_graphs() {
        let valid = r#"{"version":1,"nodes":[{"id":"start","kind":"trigger","title":"Start","config":{},"x":0,"y":0},{"id":"report","kind":"output","title":"Report","config":{"format":"Done"},"x":200,"y":0}],"edges":[{"id":"e1","from":"start","to":"report","port":"out"}]}"#;
        validate_graph_json(valid).unwrap();

        let dangling = valid.replace("\"to\":\"report\"", "\"to\":\"missing\"");
        assert!(validate_graph_json(&dangling).is_err());

        let bad_port = valid.replace("\"port\":\"out\"", "\"port\":\"yes\"");
        assert!(validate_graph_json(&bad_port).is_err());

        let no_output = r#"{"version":1,"nodes":[{"id":"start","kind":"trigger","title":"Start","config":{},"x":0,"y":0}],"edges":[]}"#;
        assert!(validate_graph_json(no_output).is_err());
        assert!(validate_graph_json("not json").is_err());
    }

    #[test]
    fn validate_tool_names_rejects_typos_and_accepts_native_mcp() {
        let valid = validate_tool_names(&[
            "read_file_chars".into(),
            "mcp__demo-local__echo_text".into(),
            " read_file_chars ".into(),
        ])
        .unwrap();
        assert_eq!(valid, vec!["read_file_chars", "mcp__demo-local__echo_text"]);
        assert!(validate_tool_names(&["write_flie".into()]).is_err());
    }
}
