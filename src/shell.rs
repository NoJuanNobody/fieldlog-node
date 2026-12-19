use anyhow::{anyhow, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{broadcast, Mutex};
use tracing::{info, warn};
use uuid::Uuid;

const MAX_SCROLLBACK_BYTES: usize = 256 * 1024;

/// Tiny Python PTY bridge: allocates a real controlling PTY, launches /bin/zsh -l,
/// forwards stdin->pty and pty->stdout, and handles resize escape frames (\x1b]999;cols;rows\x07).
const PTY_BRIDGE_PY: &str = r#"
import fcntl, os, pty, select, signal, struct, sys, termios

shell = os.environ.get("SHELL") or "/bin/zsh"
cwd = os.environ.get("FIELDLOG_SHELL_CWD") or os.path.expanduser("~/dev")
if os.path.isdir(cwd):
    os.chdir(cwd)

pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    os.environ["COLORTERM"] = "truecolor"
    os.environ["CLICOLOR"] = "1"
    os.environ["PROMPT_EOL_MARK"] = ""
    os.execvp(shell, [shell, "-i"])

# Set initial size 120x32
try:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 120, 0, 0))
except Exception:
    pass

stdin_fd = sys.stdin.fileno()
stdout_fd = sys.stdout.fileno()
buf = b""

def handle_resize(seq):
    try:
        parts = seq.decode("ascii", "ignore").split(";")
        if len(parts) == 2:
            cols, rows = max(20, int(parts[0])), max(6, int(parts[1]))
            fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
            os.kill(pid, signal.SIGWINCH)
    except Exception:
        pass

while True:
    try:
        r, _, _ = select.select([fd, stdin_fd], [], [], 0.25)
    except InterruptedError:
        continue
    if fd in r:
        try:
            data = os.read(fd, 8192)
            if not data:
                break
            os.write(stdout_fd, data)
        except OSError:
            break
    if stdin_fd in r:
        try:
            inp = os.read(stdin_fd, 4096)
            if not inp:
                break
            buf += inp
            while b"\x1b]999;" in buf:
                pre, rest = buf.split(b"\x1b]999;", 1)
                if pre:
                    os.write(fd, pre)
                if b"\x07" in rest:
                    seq, buf = rest.split(b"\x07", 1)
                    handle_resize(seq)
                else:
                    buf = b"\x1b]999;" + rest
                    break
            if buf and not buf.startswith(b"\x1b]999;"):
                os.write(fd, buf)
                buf = b""
        except OSError:
            break
    try:
        wpid, _ = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            break
    except ChildProcessError:
        break
"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShellSessionInfo {
    pub id: String,
    pub title: String,
    pub cwd: String,
    pub pid: u32,
    pub alive: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShellChunk {
    pub data: String,
    pub eof: bool,
}

struct ShellSession {
    id: String,
    title: String,
    cwd: String,
    pid: u32,
    created_at: String,
    alive: Arc<Mutex<bool>>,
    stdin: Arc<Mutex<ChildStdin>>,
    child: Arc<Mutex<Child>>,
    scrollback: Arc<Mutex<VecDeque<u8>>>,
    tx: broadcast::Sender<ShellChunk>,
}

pub struct ShellManager {
    default_cwd: PathBuf,
    sessions: Mutex<HashMap<String, Arc<ShellSession>>>,
}

impl ShellManager {
    pub fn new(default_cwd: PathBuf) -> Self {
        Self {
            default_cwd,
            sessions: Mutex::new(HashMap::new()),
        }
    }

    pub async fn list_sessions(&self) -> Vec<ShellSessionInfo> {
        let map = self.sessions.lock().await;
        let mut out = Vec::with_capacity(map.len());
        for s in map.values() {
            let alive = *s.alive.lock().await;
            out.push(ShellSessionInfo {
                id: s.id.clone(),
                title: s.title.clone(),
                cwd: s.cwd.clone(),
                pid: s.pid,
                alive,
                created_at: s.created_at.clone(),
            });
        }
        out.sort_by(|a, b| a.created_at.cmp(&b.created_at));
        out
    }

    pub async fn create_session(
        &self,
        title: Option<String>,
        cwd: Option<String>,
        initial_cmd: Option<String>,
    ) -> Result<ShellSessionInfo> {
        let id = format!("sh_{}", &Uuid::new_v4().simple().to_string()[..8]);
        let resolved_cwd = match cwd {
            Some(c) if !c.trim().is_empty() => {
                let p = PathBuf::from(c.trim());
                if p.is_absolute() && p.is_dir() {
                    p
                } else {
                    let joined = self.default_cwd.join(c.trim());
                    if joined.is_dir() {
                        joined
                    } else {
                        self.default_cwd.clone()
                    }
                }
            }
            _ => self.default_cwd.clone(),
        };

        let existing_count = self.sessions.lock().await.len();
        let label = title
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| format!("Shell {}", existing_count + 1));

        let path_env = format!(
            "/opt/homebrew/bin:/usr/local/bin:{}/.local/bin:{}/bin:/usr/bin:/bin:{}",
            std::env::var("HOME").unwrap_or_default(),
            std::env::var("HOME").unwrap_or_default(),
            std::env::var("PATH").unwrap_or_default()
        );

        let mut cmd = Command::new("python3");
        cmd.arg("-u")
            .arg("-c")
            .arg(PTY_BRIDGE_PY)
            .env("PATH", path_env)
            .env("FIELDLOG_SHELL_CWD", resolved_cwd.display().to_string())
            .env("TERM", "xterm-256color")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn()?;
        let pid = child.id().unwrap_or(0);
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("failed to open shell stdin"))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("failed to open shell stdout"))?;

        let (tx, _rx) = broadcast::channel::<ShellChunk>(256);
        let scrollback = Arc::new(Mutex::new(VecDeque::with_capacity(8192)));
        let alive = Arc::new(Mutex::new(true));
        let stdin_arc = Arc::new(Mutex::new(stdin));

        let session = Arc::new(ShellSession {
            id: id.clone(),
            title: label.clone(),
            cwd: resolved_cwd.display().to_string(),
            pid,
            created_at: Utc::now().to_rfc3339(),
            alive: alive.clone(),
            stdin: stdin_arc.clone(),
            child: Arc::new(Mutex::new(child)),
            scrollback: scrollback.clone(),
            tx: tx.clone(),
        });

        // Background reader pumping PTY stdout into scrollback + SSE broadcast
        let alive_bg = alive.clone();
        let sb_bg = scrollback.clone();
        let tx_bg = tx.clone();
        let id_bg = id.clone();
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            loop {
                match stdout.read(&mut buf).await {
                    Ok(0) => break,
                    Ok(n) => {
                        let bytes = &buf[..n];
                        {
                            let mut sb = sb_bg.lock().await;
                            for &b in bytes {
                                sb.push_back(b);
                            }
                            while sb.len() > MAX_SCROLLBACK_BYTES {
                                sb.pop_front();
                            }
                        }
                        let text = String::from_utf8_lossy(bytes).to_string();
                        let _ = tx_bg.send(ShellChunk {
                            data: text,
                            eof: false,
                        });
                    }
                    Err(e) => {
                        warn!(session = %id_bg, error = %e, "shell stdout read error");
                        break;
                    }
                }
            }
            *alive_bg.lock().await = false;
            let _ = tx_bg.send(ShellChunk {
                data: "\r\n[shell exited]\r\n".to_string(),
                eof: true,
            });
            info!(session = %id_bg, "shell session ended");
        });

        self.sessions.lock().await.insert(id.clone(), session.clone());
        info!(session = %id, pid = pid, cwd = %session.cwd, "created interactive PTY shell");

        if let Some(init) = initial_cmd {
            if !init.trim().is_empty() {
                let mut w = stdin_arc.lock().await;
                let line = if init.ends_with('\n') {
                    init
                } else {
                    format!("{}\n", init)
                };
                let _ = w.write_all(line.as_bytes()).await;
                let _ = w.flush().await;
            }
        }

        Ok(ShellSessionInfo {
            id,
            title: label,
            cwd: session.cwd.clone(),
            pid,
            alive: true,
            created_at: session.created_at.clone(),
        })
    }

    pub async fn send_input(&self, id: &str, data: &str) -> Result<()> {
        let session = self
            .sessions
            .lock()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("shell session not found: {}", id))?;
        if !*session.alive.lock().await {
            return Err(anyhow!("shell session has exited"));
        }
        let mut stdin = session.stdin.lock().await;
        stdin.write_all(data.as_bytes()).await?;
        stdin.flush().await?;
        Ok(())
    }

    pub async fn resize(&self, id: &str, cols: u16, rows: u16) -> Result<()> {
        let seq = format!("\x1b]999;{};{}\x07", cols.max(20), rows.max(6));
        self.send_input(id, &seq).await
    }

    pub async fn subscribe(
        &self,
        id: &str,
    ) -> Result<(String, bool, broadcast::Receiver<ShellChunk>)> {
        let session = self
            .sessions
            .lock()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("shell session not found: {}", id))?;
        let rx = session.tx.subscribe();
        let snapshot = {
            let sb = session.scrollback.lock().await;
            let vec: Vec<u8> = sb.iter().copied().collect();
            String::from_utf8_lossy(&vec).to_string()
        };
        let alive = *session.alive.lock().await;
        Ok((snapshot, alive, rx))
    }

    pub async fn kill_session(&self, id: &str) -> Result<bool> {
        let removed = self.sessions.lock().await.remove(id);
        if let Some(session) = removed {
            *session.alive.lock().await = false;
            let mut child = session.child.lock().await;
            let _ = child.kill().await;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}
