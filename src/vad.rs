use anyhow::{anyhow, Result};
use std::env;
use std::path::PathBuf;
use std::process::Stdio;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tracing::{info, warn};

struct VadWorker {
    _child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

/// Manages the tiny local Silero VAD v5 (~2.1 MB ONNX) sidecar for sub-millisecond
/// neural speech detection and real-time audio ducking / barge-in.
pub struct NeuralVad {
    worker: Mutex<Option<VadWorker>>,
    python_bin: String,
    script_path: PathBuf,
    model_path: PathBuf,
    enabled: bool,
}

impl NeuralVad {
    pub fn from_env() -> Self {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());

        let python_bin = env::var("FIELDLOG_VAD_PYTHON").unwrap_or_else(|_| {
            let say_venv = format!("{}/.local/share/say/venv/bin/python", home);
            if PathBuf::from(&say_venv).exists() {
                say_venv
            } else {
                "python3".to_string()
            }
        });

        let script_path = env::var("FIELDLOG_VAD_SCRIPT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(format!("{}/dev/fieldlog-node/scripts/vad_worker.py", home))
            });

        let model_path = env::var("SILERO_VAD_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(format!("{}/.cache/fieldlog/silero_vad.onnx", home)));

        let enabled = script_path.exists() && model_path.exists();
        if enabled {
            info!(
                model = %model_path.display(),
                "Silero VAD v5 neural audio ducking ready"
            );
        } else {
            warn!(
                script = %script_path.display(),
                model = %model_path.display(),
                "Silero VAD model/script missing; falling back to energy VAD"
            );
        }

        Self {
            worker: Mutex::new(None),
            python_bin,
            script_path,
            model_path,
            enabled,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn spawn_worker(&self) -> Result<VadWorker> {
        let mut child = Command::new(&self.python_bin)
            .arg(&self.script_path)
            .env("SILERO_VAD_MODEL", &self.model_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;

        let stdin = child.stdin.take().ok_or_else(|| anyhow!("missing vad stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("missing vad stdout"))?;
        Ok(VadWorker {
            _child: child,
            stdin,
            stdout,
        })
    }

    /// Score a raw float32 16kHz mono PCM chunk via Silero VAD v5 (returns speech prob 0.0..1.0).
    pub async fn score_pcm_f32(&self, pcm_bytes: &[u8]) -> f32 {
        if !self.enabled || pcm_bytes.len() < 2048 {
            return Self::fallback_energy_prob(pcm_bytes);
        }

        let mut guard = self.worker.lock().await;
        if guard.is_none() {
            match self.spawn_worker() {
                Ok(w) => *guard = Some(w),
                Err(e) => {
                    warn!(error = %e, "failed spawning Silero VAD worker");
                    return Self::fallback_energy_prob(pcm_bytes);
                }
            }
        }

        if let Some(w) = guard.as_mut() {
            let len_u32 = pcm_bytes.len() as u32;
            let write_ok = w.stdin.write_all(&len_u32.to_le_bytes()).await.is_ok()
                && w.stdin.write_all(pcm_bytes).await.is_ok()
                && w.stdin.flush().await.is_ok();

            if write_ok {
                let mut out = [0u8; 4];
                if w.stdout.read_exact(&mut out).await.is_ok() {
                    return f32::from_le_bytes(out).clamp(0.0, 1.0);
                }
            }
            // Worker died; reset so next frame respawns cleanly
            *guard = None;
        }

        Self::fallback_energy_prob(pcm_bytes)
    }

    pub async fn reset(&self) {
        let mut guard = self.worker.lock().await;
        if let Some(w) = guard.as_mut() {
            let zero = 0u32.to_le_bytes();
            let mut out = [0u8; 4];
            if w.stdin.write_all(&zero).await.is_err()
                || w.stdin.flush().await.is_err()
                || w.stdout.read_exact(&mut out).await.is_err()
            {
                *guard = None;
            }
        }
    }

    fn fallback_energy_prob(pcm_bytes: &[u8]) -> f32 {
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for chunk in pcm_bytes.chunks_exact(4) {
            let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            sum += s * s;
            count += 1;
        }
        if count == 0 {
            return 0.0;
        }
        let rms = (sum / count as f32).sqrt();
        (rms * 18.0).clamp(0.0, 1.0)
    }
}
