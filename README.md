# WhisperX Docker Wrapper

Drag-and-drop web UI for [WhisperX](https://github.com/m-bain/whisperX)
transcription, running on your local GPU via Docker.

## Prerequisites

- **Docker Desktop** with WSL 2 backend
- **NVIDIA GPU drivers** installed on the Windows host
- Docker Desktop GPU support enabled (Settings > Resources > WSL integration)

## Quick start

```bash
# 1. Copy the example env and add your HuggingFace token (optional, for diarization)
cp .env.example .env

# 2. Build and run
docker compose up --build

# 3. Open http://localhost:8000 and drop a file
```

## Configuration

All settings go in `.env` or `docker-compose.yml` environment section:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | _(empty)_ | HuggingFace token for speaker diarization |
| `WHISPERX_MODEL` | `large-v3` | Whisper model (`tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`) |
| `WHISPERX_LANGUAGE` | _(empty = auto)_ | Language code (e.g. `zh`, `en`, `ja`); leave empty for auto-detect |
| `WHISPERX_COMPUTE_TYPE` | `float16` | `float16`, `int8`, or `float32` |
| `WHISPERX_BATCH_SIZE` | `16` | Batch size (lower if you hit VRAM limits) |

## Auto-restart

To keep the service running across host reboots (and recover from crashes),
add `restart: unless-stopped` to the compose service. This is already set in
`docker-compose.yml`. With this policy the container will:

- Start automatically when Docker Desktop launches
- Restart on crashes or unexpected exits
- Stay stopped if you manually `docker compose down` or `docker compose stop`

To make Docker Desktop itself launch at login, enable
**Settings > General > Start Docker Desktop when you sign in**.

With both of these in place, the service is available at `http://localhost:8000`
every time you boot your PC — no manual intervention needed.

To stop the service manually:

```bash
docker compose down      # stop and remove the container
docker compose stop      # stop but keep the container (faster next start)
```

## Volumes

- `./data` &mdash; uploaded files and transcription outputs (persists across restarts)
- `model-cache` &mdash; downloaded model weights (Docker named volume, survives rebuilds)
