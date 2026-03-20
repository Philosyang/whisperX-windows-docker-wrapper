"""Minimal FastAPI wrapper around WhisperX for drag-and-drop transcription."""

from __future__ import annotations

import asyncio
import os
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

app = FastAPI(title="WhisperX Web")

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
JOBS_DIR = DATA_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

MODEL = os.environ.get("WHISPERX_MODEL", "large-v3")
LANGUAGE = os.environ.get("WHISPERX_LANGUAGE", "")
DEVICE = os.environ.get("WHISPERX_DEVICE", "cuda")
COMPUTE_TYPE = os.environ.get("WHISPERX_COMPUTE_TYPE", "float16")
BATCH_SIZE = os.environ.get("WHISPERX_BATCH_SIZE", "16")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

_executor = ThreadPoolExecutor(max_workers=1)

_jobs: dict[str, dict] = {}


@app.get("/")
async def index():
    html = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.get("/defaults")
async def defaults():
    return {"model": MODEL, "language": LANGUAGE}


@app.post("/upload")
async def upload(
    file: UploadFile,
    model: str = Form(default=""),
    language: str = Form(default=""),
):
    if not file.filename:
        raise HTTPException(400, "No file provided")

    job_model = model or MODEL
    job_language = language or LANGUAGE

    job_id = uuid.uuid4().hex[:8]
    job_dir = JOBS_DIR / job_id
    input_dir = job_dir / "input"
    output_dir = job_dir / "output"
    input_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)

    input_path = input_dir / file.filename
    with open(input_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    _jobs[job_id] = {
        "status": "queued",
        "filename": file.filename,
        "model": job_model,
        "language": job_language,
        "error": None,
    }

    loop = asyncio.get_running_loop()
    loop.run_in_executor(
        _executor, _run_transcription, job_id, str(input_path), str(output_dir)
    )

    return {"job_id": job_id}


@app.get("/jobs")
async def list_jobs():
    return {
        jid: {"status": j["status"], "filename": j["filename"]}
        for jid, j in _jobs.items()
    }


@app.get("/jobs/{job_id}")
async def job_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")

    job = _jobs[job_id]
    result: dict = {"status": job["status"], "filename": job["filename"]}

    if job["status"] == "done":
        output_dir = JOBS_DIR / job_id / "output"
        result["files"] = sorted(f.name for f in output_dir.iterdir() if f.is_file())

    if job["error"]:
        result["error"] = job["error"]

    return result


@app.get("/jobs/{job_id}/files/{filename:path}")
async def download_file(job_id: str, filename: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")

    file_path = JOBS_DIR / job_id / "output" / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(404, "File not found")

    return FileResponse(file_path, filename=filename)


def _run_transcription(
    job_id: str, input_path: str, output_dir: str
) -> None:
    _jobs[job_id]["status"] = "processing"
    job = _jobs[job_id]
    try:
        cmd = [
            "whisperx",
            input_path,
            "--model", job["model"],
            "--device", DEVICE,
            "--compute_type", COMPUTE_TYPE,
            "--batch_size", BATCH_SIZE,
            "--output_dir", output_dir,
        ]

        if job["language"]:
            cmd.extend(["--language", job["language"]])

        if HF_TOKEN and HF_TOKEN != "your_token_here":
            cmd.extend(["--diarize", "--hf_token", HF_TOKEN])

        result = subprocess.run(cmd, capture_output=True, text=True, check=False)

        if result.returncode != 0:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = result.stderr[-2000:] if result.stderr else (
                f"whisperx exited with code {result.returncode}"
            )
        else:
            _jobs[job_id]["status"] = "done"

    except Exception as exc:
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"] = str(exc)
