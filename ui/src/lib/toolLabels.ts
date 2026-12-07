const COMMAND_TOOLS = new Set([
  "execute_terminal_command",
  "run_tests",
  "run_python",
  "run_javascript",
  "run_script",
  "install_package",
  "start_shell",
  "write_shell",
]);

const EDIT_TOOLS = new Set([
  "apply_file_diff",
  "write_file",
  "apply_patch",
  "create_folder",
  "copy_file_or_folder",
  "move_file_or_folder",
  "delete_file_or_folder",
  "notebook_edit",
]);

const READ_TOOLS = new Set([
  "glob_search_codebase",
  "search_file_contents",
  "semantic_search_codebase",
  "view_file_structure",
  "read_file_range",
  "read_file_chars",
  "read_many_files",
  "list_dir",
  "list_files",
  "view_repo_map",
  "read_lints",
]);

export function toolActionLabel(name: string, status: string): string {
  const running = status === "pending" || status === "running";
  const prefix = running ? "Running" : "Ran";
  if (COMMAND_TOOLS.has(name)) {
    if (name === "run_script") return `${prefix} a script`;
    if (name === "run_tests") return `${prefix} tests`;
    if (name === "install_package") return `${prefix} package install`;
    return `${prefix} a command`;
  }
  if (EDIT_TOOLS.has(name)) {
    return running ? "Editing file" : "Edited file";
  }
  if (READ_TOOLS.has(name)) {
    return running ? "Reading workspace" : "Read workspace";
  }
  if (name === "web_search") return running ? "Searching the web" : "Searched the web";
  if (name === "web_extract") return running ? "Fetching URL" : "Fetched URL";
  return running ? name.replaceAll("_", " ") : name.replaceAll("_", " ");
}