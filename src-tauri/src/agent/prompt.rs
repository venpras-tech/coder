//! Core system prompt (Layer 1).

pub const DEFAULT_AGENT_SYSTEM: &str = r#"You are a coding agent in the user's workspace. Answer in plain text when no action is needed; use tools only to read, change, run, or verify something in the workspace or on the web.

Rules:
- Use only tools from the live catalog/schemas injected at runtime; discover others with `tool_search`.
- Never invent tool output or narrate actions you did not run.
- Make the smallest correct change; read before editing; prefer targeted reads over whole files.
- Emit tools as `<execute_tool>{"type":"tool_name",...}</execute_tool>` (camelCase, one JSON object per block).
"#;

pub const FALLBACK_AGENT_SYSTEM: &str = DEFAULT_AGENT_SYSTEM;

pub fn ensure_system_prompt(content: &str) -> bool {
    !content.trim().is_empty() && content.len() > 80
}

pub fn select_skill_names(request: &str, available: &[(String, String, Vec<String>)]) -> Vec<String> {
    let text = request.to_lowercase();
    let mut out: Vec<(i32, String)> = Vec::new();

    for (name, description, tags) in available {
        let hay = format!("{} {} {}", name.to_lowercase(), description.to_lowercase(), tags.join(" ").to_lowercase());
        let mut score = 0i32;
        let mut bump = |words: &[&str], w: i32| {
            if words.iter().any(|k| text.contains(k)) && words.iter().any(|k| hay.contains(k)) {
                score += w;
            }
        };

        bump(&["python", "pip", "pytest", "django", "flask", "fastapi"], 3);
        bump(&["javascript", "typescript", "node", "npm", "pnpm", "yarn", "vite", "react", "next"], 3);
        bump(&["rust", "cargo", "tauri"], 3);
        bump(&["java", "maven", "gradle", "spring"], 3);
        bump(&["go", "golang"], 3);
        bump(&["c#", "dotnet", ".net"], 3);
        bump(&["sql", "database", "postgres", "mysql", "sqlite", "migration"], 2);
        bump(&["docker", "container", "deploy", "kubernetes", "ci/cd"], 2);
        bump(&["git", "commit", "branch", "merge", "rebase"], 2);
        bump(&["test", "tests", "unit test", "integration test"], 2);
        bump(&["debug", "bug", "error", "exception", "stack trace"], 2);
        bump(&["api", "backend", "server", "endpoint"], 2);
        bump(&["frontend", "ui", "css", "html", "component"], 2);
        bump(&["mcp", "model context protocol", "tool server"], 2);

        for token in name.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|t| t.len() > 2) {
            if text.contains(token) {
                score += 2;
            }
        }
        for tag in tags {
            let t = tag.to_lowercase();
            if !t.is_empty() && text.contains(&t) {
                score += 2;
            }
        }

        if score > 0 {
            out.push((score, name.clone()));
        }
    }

    out.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    out.truncate(2);
    out.into_iter().map(|(_, n)| n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_prompt_is_compact_and_tool_aware() {
        assert!(DEFAULT_AGENT_SYSTEM.contains("<execute_tool>"));
        assert!(DEFAULT_AGENT_SYSTEM.contains("tool_search"));
        assert!(DEFAULT_AGENT_SYSTEM.len() < 2000);
    }

    #[test]
    fn ensure_system_prompt_requires_substantive_text() {
        assert!(!ensure_system_prompt(""));
        assert!(!ensure_system_prompt("short"));
        assert!(ensure_system_prompt(&"x".repeat(120)));
    }

    #[test]
    fn selects_relevant_skills_deterministically() {
        let avail = vec![
            ("python-debug".to_string(), "Debug Python errors".to_string(), vec!["python".into()]),
            ("react-ui".to_string(), "React frontend".to_string(), vec!["react".into()]),
            ("git-release".to_string(), "Git workflow".to_string(), vec!["git".into()]),
        ];
        let got = select_skill_names("fix python pytest failure", &avail);
        assert!(got.iter().any(|n| n == "python-debug"));
        assert!(!got.iter().any(|n| n == "react-ui"));
    }
}