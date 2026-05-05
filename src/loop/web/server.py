"""FastAPI server for the LOOP web UI.

Endpoints:
- GET /                  → static index.html
- GET /static/*          → CSS/JS assets
- GET /api/run           → SSE stream emitting events as the pipeline executes
- GET /api/status        → JSON status (idle / running)
- GET /api/health        → JSON health check
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from loop.web.instrumentation import EventBus, now_ms
from loop.web.pipeline_runner import run_pipeline_streaming

STATIC_DIR = Path(__file__).parent / "static"


# ============================================================
# State (single-process, single-run-at-a-time)
# ============================================================


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.is_running = False
        self.current_bus: EventBus | None = None
        self.current_thread: threading.Thread | None = None


state = AppState()


# ============================================================
# Lifespan
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    # On startup: try loading .env if present so ANTHROPIC_API_KEY is available.
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(env_path)
        except ImportError:
            pass
    yield
    # On shutdown: close any active bus
    if state.current_bus is not None:
        state.current_bus.close()


app = FastAPI(title="LOOP web UI", lifespan=lifespan)


# ============================================================
# Static files
# ============================================================


@app.get("/")
async def root():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=500, detail="index.html missing")
    return FileResponse(index)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ============================================================
# Health + status
# ============================================================


@app.get("/api/health")
async def health() -> dict:
    return {
        "ok": True,
        "ts": now_ms(),
        "api_key_set": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }


@app.get("/api/status")
async def status() -> dict:
    with state.lock:
        return {
            "is_running": state.is_running,
            "ts": now_ms(),
        }


@app.get("/api/runs")
async def list_runs(output_dir: str = Query(default="runs")) -> dict:
    """List every persisted pipeline run on disk.

    Each run lives under ``runs/<run_id>/`` with a ``MEMO-*.md`` and a
    ``MEMO-*.json``. Returns the most recent first so the UI can surface
    the latest run by default.
    """
    out = Path(output_dir)
    if not out.exists():
        return {"runs": []}
    items = []
    for d in sorted(out.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        memo_md = next(iter(d.glob("MEMO-*.md")), None)
        memo_json = next(iter(d.glob("MEMO-*.json")), None)
        if not memo_md or not memo_json:
            continue
        # Read just the title from the memo without parsing the whole JSON
        try:
            payload = json.loads(memo_json.read_text())
            title = payload.get("title", "")
            cluster = payload.get("cluster", {}) or {}
            impact = payload.get("impact", {}) or {}
            n_triggered = len(payload.get("triggered_actions", []) or [])
            n_pending = len(payload.get("pending_human_approval", []) or [])
            decision_count = len(payload.get("decision_trail", []) or [])
        except Exception:
            title, cluster, impact = "", {}, {}
            n_triggered = n_pending = decision_count = 0
        items.append({
            "run_id": d.name,
            "memo_id": memo_md.stem,
            "title": title,
            "cluster_id": cluster.get("cluster_id"),
            "root_cause": (cluster.get("root_cause") or {}).get("value")
                          if isinstance(cluster.get("root_cause"), dict)
                          else cluster.get("root_cause"),
            "severity": (cluster.get("severity") or {}).get("value")
                        if isinstance(cluster.get("severity"), dict)
                        else cluster.get("severity"),
            "direct_cost_usd": impact.get("direct_cost_usd"),
            "projected_30d_cost_usd": impact.get("projected_30d_cost_usd"),
            "n_triggered": n_triggered,
            "n_pending": n_pending,
            "n_decisions": decision_count,
            "memo_md_path": str(memo_md),
            "memo_json_path": str(memo_json),
        })
    return {"runs": items}


@app.get("/api/runs/{run_id}/memo")
async def get_run_memo(
    run_id: str,
    output_dir: str = Query(default="runs"),
) -> dict:
    """Return the full memo (markdown + structured JSON) for one run."""
    if "/" in run_id or ".." in run_id:
        raise HTTPException(status_code=400, detail="invalid run_id")
    d = Path(output_dir) / run_id
    if not d.is_dir():
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    memo_md = next(iter(d.glob("MEMO-*.md")), None)
    memo_json = next(iter(d.glob("MEMO-*.json")), None)
    if not memo_md or not memo_json:
        raise HTTPException(status_code=404, detail="memo not found")
    return {
        "run_id": run_id,
        "memo_id": memo_md.stem,
        "markdown": memo_md.read_text(),
        "payload": json.loads(memo_json.read_text()),
    }


# ============================================================
# Pipeline run via SSE
# ============================================================


@app.get("/api/run")
async def run(
    max_clusters: int = Query(default=1, ge=1, le=10),
    data_dir: str = Query(default="data"),
):
    """Trigger a pipeline run and stream events as Server-Sent Events.

    Only one run can execute at a time. Concurrent calls return 409.
    """
    with state.lock:
        if state.is_running:
            raise HTTPException(
                status_code=409,
                detail="A pipeline run is already in progress.",
            )
        bus = EventBus()
        state.is_running = True
        state.current_bus = bus

    def worker():
        try:
            run_pipeline_streaming(
                data_dir=Path(data_dir),
                bus=bus,
                max_clusters=max_clusters,
            )
        except Exception:
            # Errors already emitted as events inside run_pipeline_streaming.
            pass
        finally:
            bus.close()
            with state.lock:
                state.is_running = False
                state.current_bus = None

    thread = threading.Thread(target=worker, daemon=True, name="loop-pipeline")
    thread.start()
    state.current_thread = thread

    async def event_generator():
        loop = asyncio.get_event_loop()
        while True:
            event = await loop.run_in_executor(None, bus.next_event, 1.0)
            if event is None:
                break
            yield {"data": json.dumps(event, default=str)}
            if event.get("type") == "pipeline_complete":
                break

    return EventSourceResponse(event_generator())


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Programmatic entry point used by ``loop-web`` CLI."""
    import uvicorn

    uvicorn.run(
        "loop.web.server:app",
        host=host,
        port=port,
        log_level="info",
        reload=False,
    )
