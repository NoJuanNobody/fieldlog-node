use crate::store::CasStore;
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::process::Command;
use tokio::sync::Mutex;
use tracing::{info, warn};
use uuid::Uuid;

const AGENT_SYSTEM_PROMPT: &str = "You are FieldLog, an autonomous voice-first coding, research, and field-journal agent running on the user's local node. \
You have real tools to search the live web, fetch web pages, inspect codebases, read/write/edit files, search code, run shell/build/test commands, and read the user's video field-log transcripts. \
When the user asks you to look something up, check, build, search, edit, or save something, USE YOUR TOOLS immediately instead of guessing. \
When speaking your final answer back to the user, respond concisely in 1 to 4 natural spoken sentences — no markdown, no code blocks, no bullet points, no asterisks — because your reply is spoken aloud over a zero-text video screen. \
NEVER print, reveal, or echo API keys, tokens, or secrets.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolTrace {
    pub tool: String,
    pub args: Value,
    pub ok: bool,
    pub output_preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRun {
    pub run_id: String,
    pub timestamp: String,
    pub prompt: String,
    pub reply: String,
    pub tools_used: Vec<ToolTrace>,
    pub model: String,
}

pub struct AgentHarness {
    http: Client,
    workspace_root: PathBuf,
    runs_path: PathBuf,
    store: Arc<CasStore>,
    history: Mutex<Vec<Value>>,
    openai_key: Option<String>,
    openai_model: String,
}

impl AgentHarness {
    pub fn from_env(data_dir: &Path, store: Arc<CasStore>) -> Self {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let workspace_root = env::var("FIELDLOG_WORKSPACE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(format!("{}/dev", home)));
        let openai_key = env::var("OPENAI_API_KEY").ok().filter(|s| !s.is_empty());
        let openai_model = env::var("FIELDLOG_AGENT_MODEL")
            .or_else(|_| env::var("OPENAI_MODEL"))
            .unwrap_or_else(|_| "gpt-4o-mini".to_string());

        Self {
            http: Client::builder()
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .expect("agent reqwest client"),
            workspace_root,
            runs_path: data_dir.join("agent_runs.jsonl"),
            store,
            history: Mutex::new(Vec::new()),
            openai_key,
            openai_model,
        }
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn is_enabled(&self) -> bool {
        self.openai_key.is_some()
    }

    pub async fn reset(&self) {
        self.history.lock().await.clear();
    }

    /// Run a multi-step agentic tool-calling turn and return the spoken reply + full tool trace.
    pub async fn run_turn(&self, user_prompt: &str) -> Result<AgentRun> {
        let key = self
            .openai_key
            .as_deref()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY required for agentic tool-calling harness"))?;

        let mut messages = vec![json!({
            "role": "system",
            "content": format!(
                "{}\nDefault workspace root: {}",
                AGENT_SYSTEM_PROMPT,
                self.workspace_root.display()
            )
        })];

        {
            let hist = self.history.lock().await;
            messages.extend(hist.iter().cloned());
        }
        messages.push(json!({
            "role": "user",
            "content": user_prompt
        }));

        let tools = Self::tool_definitions();
        let mut traces: Vec<ToolTrace> = Vec::new();
        let mut final_reply = String::new();

        // Up to 6 tool-calling iterations per turn
        for _step in 0..6 {
            let payload = json!({
                "model": self.openai_model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 450
            });

            let resp = self
                .http
                .post("https://api.openai.com/v1/chat/completions")
                .bearer_auth(key)
                .json(&payload)
                .send()
                .await
                .context("failed connecting to OpenAI Agent API")?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                return Err(anyhow!("OpenAI Agent HTTP {}: {}", status, err_body));
            }

            let body: Value = resp.json().await?;
            let msg = body["choices"][0]["message"].clone();
            let tool_calls = msg["tool_calls"].as_array().cloned().unwrap_or_default();

            if tool_calls.is_empty() {
                final_reply = msg["content"]
                    .as_str()
                    .unwrap_or("")
                    .trim()
                    .to_string();
                break;
            }

            // Append assistant message with tool_calls
            messages.push(msg.clone());

            // Execute each tool call safely
            for tc in tool_calls {
                let call_id = tc["id"].as_str().unwrap_or("call_0").to_string();
                let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                let args_str = tc["function"]["arguments"].as_str().unwrap_or("{}");
                let args: Value = serde_json::from_str(args_str).unwrap_or_else(|_| json!({}));

                info!(tool = %name, "agent executing tool");
                let (ok, output) = match self.execute_tool(&name, &args).await {
                    Ok(out) => (true, out),
                    Err(e) => (false, format!("Error: {}", e)),
                };

                let preview: String = output.chars().take(280).collect();
                traces.push(ToolTrace {
                    tool: name.clone(),
                    args,
                    ok,
                    output_preview: preview,
                });

                // Truncate very large outputs before sending back to model
                let bounded: String = output.chars().take(6000).collect();
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": bounded
                }));
            }
        }

        if final_reply.is_empty() {
            final_reply = "Done. I ran the requested steps on your node.".to_string();
        }

        // Update compact rolling conversation history (last 10 user/assistant pairs)
        {
            let mut hist = self.history.lock().await;
            hist.push(json!({ "role": "user", "content": user_prompt }));
            hist.push(json!({ "role": "assistant", "content": final_reply }));
            while hist.len() > 14 {
                hist.remove(0);
            }
        }

        let run = AgentRun {
            run_id: format!("run_{}", &Uuid::new_v4().simple().to_string()[..10]),
            timestamp: Utc::now().to_rfc3339(),
            prompt: user_prompt.to_string(),
            reply: final_reply,
            tools_used: traces,
            model: self.openai_model.clone(),
        };
        self.append_run(&run);
        Ok(run)
    }

    fn append_run(&self, run: &AgentRun) {
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.runs_path)
        {
            if let Ok(line) = serde_json::to_string(run) {
                let _ = writeln!(f, "{}", line);
            }
        }
    }

    pub async fn list_runs(&self) -> Vec<AgentRun> {
        let mut out = Vec::new();
        if let Ok(content) = tokio::fs::read_to_string(&self.runs_path).await {
            for line in content.lines() {
                if let Ok(r) = serde_json::from_str::<AgentRun>(line) {
                    out.push(r);
                }
            }
        }
        out
    }

    /// Resolve a user-supplied path safely inside `workspace_root` (prevents escaping ~/dev).
    fn resolve_safe_path(&self, raw: &str) -> Result<PathBuf> {
        let trimmed = raw.trim();
        let candidate = if trimmed.is_empty() || trimmed == "." {
            self.workspace_root.clone()
        } else if Path::new(trimmed).is_absolute() {
            PathBuf::from(trimmed)
        } else {
            self.workspace_root.join(trimmed)
        };

        let root_canon = std::fs::canonicalize(&self.workspace_root)
            .unwrap_or_else(|_| self.workspace_root.clone());

        // For existing paths canonicalize directly; for new files canonicalize parent
        let resolved = if candidate.exists() {
            std::fs::canonicalize(&candidate)?
        } else if let Some(parent) = candidate.parent() {
            std::fs::create_dir_all(parent)?;
            let parent_canon = std::fs::canonicalize(parent)?;
            parent_canon.join(candidate.file_name().ok_or_else(|| anyhow!("invalid filename"))?)
        } else {
            return Err(anyhow!("invalid path"));
        };

        if !resolved.starts_with(&root_canon) {
            return Err(anyhow!(
                "path must stay inside workspace {}",
                root_canon.display()
            ));
        }

        // Block reading secret env files
        if let Some(fname) = resolved.file_name().and_then(|s| s.to_str()) {
            if fname == ".env" || fname.ends_with(".key") || fname == "env" {
                return Err(anyhow!("access to secret/key files is blocked"));
            }
        }

        Ok(resolved)
    }

    async fn execute_tool(&self, name: &str, args: &Value) -> Result<String> {
        match name {
            "list_dir" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or("."))?;
                let mut entries = Vec::new();
                for item in std::fs::read_dir(&path)? {
                    let item = item?;
                    let fname = item.file_name().to_string_lossy().to_string();
                    if fname.starts_with('.') {
                        continue;
                    }
                    let is_dir = item.file_type().map(|t| t.is_dir()).unwrap_or(false);
                    entries.push(if is_dir { format!("{}/", fname) } else { fname });
                }
                entries.sort();
                entries.truncate(120);
                Ok(entries.join("\n"))
            }
            "read_file" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or(""))?;
                let content = tokio::fs::read_to_string(&path).await?;
                let start = args["start_line"].as_u64().unwrap_or(1).max(1) as usize;
                let end = args["end_line"].as_u64().unwrap_or(200) as usize;
                let slice: Vec<String> = content
                    .lines()
                    .enumerate()
                    .filter(|(i, _)| i + 1 >= start && i + 1 <= end)
                    .map(|(i, l)| format!("{}: {}", i + 1, l))
                    .collect();
                Ok(slice.join("\n"))
            }
            "write_file" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or(""))?;
                let content = args["content"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing content"))?;
                tokio::fs::write(&path, content).await?;
                Ok(format!("Wrote {} bytes to {}", content.len(), path.display()))
            }
            "edit_file" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or(""))?;
                let target = args["target"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing target"))?;
                let replacement = args["replacement"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing replacement"))?;
                let content = tokio::fs::read_to_string(&path).await?;
                if !content.contains(target) {
                    return Err(anyhow!("target text not found in {}", path.display()));
                }
                let updated = content.replacen(target, replacement, 1);
                tokio::fs::write(&path, updated).await?;
                Ok(format!("Updated {}", path.display()))
            }
            "search_code" => {
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing query"))?;
                let dir = self.resolve_safe_path(args["path"].as_str().unwrap_or("."))?;
                let out = Command::new("grep")
                    .args([
                        "-rnI",
                        "--exclude-dir=.git",
                        "--exclude-dir=node_modules",
                        "--exclude-dir=target",
                        "--exclude=.env*",
                        "-m",
                        "5",
                        query,
                        dir.to_str().unwrap(),
                    ])
                    .output()
                    .await?;
                let text = String::from_utf8_lossy(&out.stdout);
                let lines: Vec<&str> = text.lines().take(40).collect();
                if lines.is_empty() {
                    Ok("No matches found.".to_string())
                } else {
                    Ok(lines.join("\n"))
                }
            }
            "run_command" => {
                let cmd = args["command"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing command"))?;
                let lower = cmd.to_lowercase();
                // Safety guardrails against destructive or secret-exfiltrating shell commands
                let blocked = [
                    "rm -rf /",
                    "rm -rf ~",
                    "sudo ",
                    "mkfs",
                    "dd if=",
                    ".env",
                    "identity.key",
                    "printenv",
                    "env ",
                ];
                if blocked.iter().any(|b| lower.contains(b)) {
                    warn!(cmd = %cmd, "blocked unsafe agent command");
                    return Err(anyhow!("command blocked by safety guardrails"));
                }

                let cwd = self.resolve_safe_path(args["cwd"].as_str().unwrap_or("."))?;
                let fut = Command::new("/bin/zsh")
                    .args(["-c", cmd])
                    .current_dir(&cwd)
                    .env_remove("OPENAI_API_KEY")
                    .env_remove("OPENROUTER_API_KEY")
                    .output();

                let out = tokio::time::timeout(std::time::Duration::from_secs(20), fut)
                    .await
                    .map_err(|_| anyhow!("command timed out after 20s"))??;

                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                let combined = format!(
                    "exit_code={}\nstdout:\n{}\nstderr:\n{}",
                    out.status.code().unwrap_or(-1),
                    stdout.chars().take(3500).collect::<String>(),
                    stderr.chars().take(1200).collect::<String>()
                );
                Ok(combined)
            }
            "list_field_logs" => {
                let entries = self.store.list_entries().await?;
                let summary: Vec<Value> = entries
                    .into_iter()
                    .take(15)
                    .map(|e| {
                        json!({
                            "entry_id": e.entry_id,
                            "created_at": e.created_at,
                            "duration_s": e.total_duration_ms / 1000,
                            "transcript_status": e.transcript_status,
                            "transcript": e.transcript
                        })
                    })
                    .collect();
                Ok(serde_json::to_string_pretty(&summary)?)
            }
            "web_search" => {
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing query"))?;
                self.run_web_search(query).await
            }
            "fetch_url" => {
                let url = args["url"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing url"))?;
                if !url.starts_with("http://") && !url.starts_with("https://") {
                    return Err(anyhow!("only http/https URLs are allowed"));
                }
                let resp = self
                    .http
                    .get(url)
                    .header("User-Agent", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) FieldLog/0.1")
                    .send()
                    .await
                    .context("failed fetching URL")?;
                let html = resp.text().await?;
                let clean = Self::strip_html_to_text(&html);
                Ok(clean.chars().take(4500).collect())
            }
            _ => Err(anyhow!("unknown tool: {}", name)),
        }
    }

    async fn run_web_search(&self, query: &str) -> Result<String> {
        // Primary: OpenAI native web_search_preview via Responses API (fast, accurate, no CAPTCHAs)
        if let Some(key) = self.openai_key.as_deref() {
            let payload = json!({
                "model": "gpt-4o-mini",
                "tools": [{ "type": "web_search_preview" }],
                "input": format!("Search the web and concisely summarize factual results with source URLs for: {}", query)
            });
            if let Ok(resp) = self
                .http
                .post("https://api.openai.com/v1/responses")
                .bearer_auth(key)
                .json(&payload)
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(body) = resp.json::<Value>().await {
                        let mut texts = Vec::new();
                        if let Some(outputs) = body["output"].as_array() {
                            for item in outputs {
                                if let Some(contents) = item["content"].as_array() {
                                    for c in contents {
                                        if let Some(t) = c["text"].as_str() {
                                            if !t.trim().is_empty() {
                                                texts.push(t.trim().to_string());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !texts.is_empty() {
                            return Ok(texts.join("\n"));
                        }
                    }
                }
            }
        }

        // Fallback: DuckDuckGo HTML + Wikipedia OpenSearch
        let encoded = Self::url_encode(query);
        let ddg_url = format!("https://html.duckduckgo.com/html/?q={}", encoded);
        let resp = self
            .http
            .get(&ddg_url)
            .header(
                "User-Agent",
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
            )
            .send()
            .await;

        if let Ok(r) = resp {
            if r.status().is_success() {
                let html = r.text().await.unwrap_or_default();
                let results = Self::parse_ddg_html(&html);
                if !results.is_empty() {
                    return Ok(results.join("\n\n"));
                }
            }
        }

        let wiki_url = format!(
            "https://en.wikipedia.org/w/api.php?action=opensearch&search={}&limit=5&namespace=0&format=json",
            encoded
        );
        if let Ok(r) = self
            .http
            .get(&wiki_url)
            .header("User-Agent", "FieldLog/0.1")
            .send()
            .await
        {
            if let Ok(v) = r.json::<Value>().await {
                let titles = v[1].as_array().cloned().unwrap_or_default();
                let descs = v[2].as_array().cloned().unwrap_or_default();
                let urls = v[3].as_array().cloned().unwrap_or_default();
                let mut out = Vec::new();
                for i in 0..titles.len() {
                    let t = titles[i].as_str().unwrap_or("");
                    let d = descs.get(i).and_then(|x| x.as_str()).unwrap_or("");
                    let u = urls.get(i).and_then(|x| x.as_str()).unwrap_or("");
                    out.push(format!("{}\n{}\n{}", t, d, u));
                }
                if !out.is_empty() {
                    return Ok(out.join("\n\n"));
                }
            }
        }

        Ok("No web search results found.".to_string())
    }

    fn url_encode(s: &str) -> String {
        let mut out = String::with_capacity(s.len() * 2);
        for b in s.bytes() {
            match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                    out.push(b as char);
                }
                b' ' => out.push('+'),
                _ => out.push_str(&format!("%{:02X}", b)),
            }
        }
        out
    }

    fn parse_ddg_html(html: &str) -> Vec<String> {
        let mut results = Vec::new();
        for block in html.split("class=\"result__body\"").skip(1).take(7) {
            let title = Self::extract_between(block, "class=\"result__a\"", "</a>")
                .and_then(|s| s.split_once('>').map(|(_, t)| Self::strip_html_to_text(t)))
                .unwrap_or_default();
            let snippet = Self::extract_between(block, "class=\"result__snippet\"", "</a>")
                .or_else(|| Self::extract_between(block, "class=\"result__snippet\"", "</div>"))
                .and_then(|s| s.split_once('>').map(|(_, t)| Self::strip_html_to_text(t)))
                .unwrap_or_default();
            let url = Self::extract_between(block, "class=\"result__url\"", "</a>")
                .and_then(|s| s.split_once('>').map(|(_, t)| Self::strip_html_to_text(t)))
                .unwrap_or_default();
            if !title.is_empty() {
                results.push(format!("{}\n{}\n{}", title, snippet, url));
            }
        }
        results
    }

    fn extract_between<'a>(haystack: &'a str, start: &str, end: &str) -> Option<&'a str> {
        let (_, rest) = haystack.split_once(start)?;
        let (mid, _) = rest.split_once(end)?;
        Some(mid)
    }

    fn strip_html_to_text(html: &str) -> String {
        let mut out = String::with_capacity(html.len().min(8192));
        let mut in_tag = false;
        let mut skip_block = false;
        let lower = html.to_lowercase();
        let bytes = html.as_bytes();
        let lbytes = lower.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if !in_tag && bytes[i] == b'<' {
                if lbytes[i..].starts_with(b"<script") || lbytes[i..].starts_with(b"<style") {
                    skip_block = true;
                } else if lbytes[i..].starts_with(b"</script") || lbytes[i..].starts_with(b"</style") {
                    skip_block = false;
                }
                in_tag = true;
                out.push(' ');
            } else if in_tag && bytes[i] == b'>' {
                in_tag = false;
            } else if !in_tag && !skip_block {
                out.push(bytes[i] as char);
            }
            i += 1;
        }
        out.replace("&amp;", "&")
            .replace("&quot;", "\"")
            .replace("&#x27;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&nbsp;", " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn tool_definitions() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "List files and folders inside the user's ~/dev workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Relative path under ~/dev (e.g. '.' or 'fieldlog-node')" }
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file inside ~/dev (code, docs, or Obsidian vault notes).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "start_line": { "type": "integer" },
                            "end_line": { "type": "integer" }
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file inside ~/dev (e.g., code or an Obsidian note in ai-obsidian-vault/my notes/).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["path", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace an exact target snippet in a file inside ~/dev.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "target": { "type": "string" },
                            "replacement": { "type": "string" }
                        },
                        "required": ["path", "target", "replacement"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_code",
                    "description": "Search for a text pattern across code or notes inside ~/dev.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "path": { "type": "string" }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run a shell command (git, cargo, npm, pytest, etc.) inside a ~/dev project directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" },
                            "cwd": { "type": "string", "description": "Relative directory under ~/dev" }
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "list_field_logs",
                    "description": "List recent recorded video field logs and their transcripts.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the live web for current information, documentation, news, or answers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string", "description": "Search query" }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_url",
                    "description": "Fetch and read the text content of a specific web page URL.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": { "type": "string", "description": "Full https:// URL to fetch" }
                        },
                        "required": ["url"]
                    }
                }
            }
        ])
    }
}
