import asyncio
import hmac
import os
import tempfile
import time
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from faster_whisper import WhisperModel

MODEL_NAME = os.getenv("WHISPER_MODEL", "small.en")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", str(max(1, (os.cpu_count() or 2)))))
NUM_WORKERS = int(os.getenv("WHISPER_NUM_WORKERS", "2"))
MAX_CONCURRENT = int(os.getenv("WHISPER_MAX_CONCURRENT", "2"))
AUTH_TOKEN = os.getenv("WHISPER_VM_TOKEN", "").strip()

app = FastAPI(title="FieldLog Whisper VM", version="1.0.0")

_model: Optional[WhisperModel] = None
_semaphore = asyncio.Semaphore(MAX_CONCURRENT)


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel(
            MODEL_NAME,
            device="cpu",
            compute_type=COMPUTE_TYPE,
            cpu_threads=CPU_THREADS,
            num_workers=NUM_WORKERS,
        )
    return _model


@app.on_event("startup")
def _warmup() -> None:
    get_model()


def verify_auth(authorization: Optional[str] = Header(default=None)) -> None:
    if not AUTH_TOKEN:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    provided = authorization[len("Bearer ") :].strip()
    if not hmac.compare_digest(provided, AUTH_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid bearer token")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": "cpu",
        "compute_type": COMPUTE_TYPE,
        "auth_enabled": bool(AUTH_TOKEN),
    }


def _transcribe_sync(
    file_path: str,
    language: Optional[str],
    temperature: float,
) -> dict:
    model = get_model()
    started = time.monotonic()
    segments_iter, info = model.transcribe(
        file_path,
        language=language,
        temperature=temperature,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        beam_size=1,
        condition_on_previous_text=False,
    )
    segments = []
    texts = []
    for idx, seg in enumerate(segments_iter):
        seg_text = (seg.text or "").strip()
        if seg_text:
            texts.append(seg_text)
        segments.append(
            {
                "id": idx,
                "start": float(seg.start),
                "end": float(seg.end),
                "text": seg.text or "",
                "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                "avg_logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                "compression_ratio": float(getattr(seg, "compression_ratio", 0.0) or 0.0),
            }
        )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    return {
        "task": "transcribe",
        "language": getattr(info, "language", language or "en"),
        "duration": float(getattr(info, "duration", 0.0) or 0.0),
        "text": " ".join(texts).strip(),
        "segments": segments,
        "elapsed_ms": elapsed_ms,
    }


@app.post("/v1/audio/transcriptions", dependencies=[Depends(verify_auth)])
async def transcribe(
    file: UploadFile = File(...),
    model: Optional[str] = Form(default=None),
    language: Optional[str] = Form(default=None),
    temperature: Optional[str] = Form(default="0"),
    response_format: Optional[str] = Form(default="verbose_json"),
) -> dict:
    del model  # Service always runs its loaded Whisper model
    lang = None
    if language and language.strip() and language.strip().lower() != "auto":
        lang = language.strip()
    try:
        temp = float(temperature) if temperature is not None else 0.0
    except ValueError:
        temp = 0.0

    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    data = await file.read()
    if not data:
        return {"text": "", "segments": []}

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        async with _semaphore:
            result = await asyncio.to_thread(_transcribe_sync, tmp_path, lang, temp)

        if response_format == "json":
            return {"text": result["text"]}
        return result
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
