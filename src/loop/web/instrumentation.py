"""Tracing wrappers for the LOOP pipeline.

These wrappers emit observability events as the existing agents execute,
WITHOUT modifying any agent code. The existing agent classes accept a
``client`` parameter (Anthropic instance) and a ``Dataset`` instance — we
inject custom variants of both that emit events.

Event shape:

    {
        "type": "agent_start" | "agent_complete" | "sql_query" | "llm_prompt"
              | "llm_response" | "tool_call" | "sub_agent_invoked"
              | "pipeline_start" | "pipeline_complete" | "error",
        "agent": "<agent_name_or_'pipeline'>",
        "ts": <unix_ms>,
        ...event-specific fields
    }

Threading model: the pipeline runs in a worker thread. The wrappers emit
events into a thread-safe queue. The FastAPI handler reads from the queue
and pushes them out via SSE.
"""

from __future__ import annotations

import contextvars
import json
import threading
import time
from typing import Any, Callable

# Context variable that tells the wrappers which agent is currently active.
# Set by the StreamingPipelineRunner around each agent call.
_current_agent: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_agent", default="pipeline"
)


def get_current_agent() -> str:
    return _current_agent.get()


def set_current_agent(name: str) -> contextvars.Token:
    return _current_agent.set(name)


def reset_current_agent(token: contextvars.Token) -> None:
    _current_agent.reset(token)


def now_ms() -> int:
    return int(time.time() * 1000)


# ============================================================
# Anthropic client wrapper
# ============================================================


class LoggingAnthropic:
    """Drop-in replacement for ``anthropic.Anthropic``.

    Forwards everything to a real client but emits ``llm_prompt`` and
    ``llm_response`` events around each ``messages.create()`` call.
    """

    def __init__(self, real_client: Any, emit: Callable[[dict], None]) -> None:
        self._real = real_client
        self._emit = emit
        self.messages = _LoggingMessages(real_client.messages, emit)

    def __getattr__(self, name: str) -> Any:
        # Delegate any other attribute to the real client.
        return getattr(self._real, name)


class _LoggingMessages:
    def __init__(self, real: Any, emit: Callable[[dict], None]) -> None:
        self._real = real
        self._emit = emit

    def create(self, **kwargs: Any) -> Any:
        agent = get_current_agent()
        prompt_event = {
            "type": "llm_prompt",
            "agent": agent,
            "ts": now_ms(),
            "model": kwargs.get("model", ""),
            "system": _truncate(kwargs.get("system", ""), 4000),
            "messages": _summarise_messages(kwargs.get("messages", [])),
            "tools": [t.get("name") for t in kwargs.get("tools", []) or []],
            "max_tokens": kwargs.get("max_tokens"),
        }
        self._emit(prompt_event)

        start = time.time()
        try:
            response = self._real.create(**kwargs)
        except Exception as exc:
            self._emit(
                {
                    "type": "error",
                    "agent": agent,
                    "ts": now_ms(),
                    "where": "anthropic.messages.create",
                    "message": str(exc),
                }
            )
            raise

        duration_ms = int((time.time() - start) * 1000)
        usage = getattr(response, "usage", None)
        in_tok = getattr(usage, "input_tokens", 0) if usage else 0
        out_tok = getattr(usage, "output_tokens", 0) if usage else 0

        # Extract human-readable summary from response blocks.
        text_blocks: list[str] = []
        tool_uses: list[dict] = []
        for block in getattr(response, "content", []) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_blocks.append(getattr(block, "text", ""))
            elif btype == "tool_use":
                tool_uses.append(
                    {
                        "name": getattr(block, "name", ""),
                        "input": _to_jsonable(getattr(block, "input", {})),
                    }
                )

        self._emit(
            {
                "type": "llm_response",
                "agent": agent,
                "ts": now_ms(),
                "duration_ms": duration_ms,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "stop_reason": getattr(response, "stop_reason", None),
                "model": getattr(response, "model", kwargs.get("model", "")),
                "text": _truncate("\n".join(text_blocks), 2000),
                "tool_uses": tool_uses,
            }
        )
        return response


# ============================================================
# Dataset wrapper
# ============================================================


class TracingDataset:
    """Wraps a ``Dataset`` instance, intercepting ``query`` and ``query_typed``.

    Delegates everything else via ``__getattr__`` so the existing agent code
    keeps working transparently.
    """

    def __init__(self, real_dataset: Any, emit: Callable[[dict], None]) -> None:
        self._dataset = real_dataset
        self._emit = emit

    def query(self, sql: str, params: list | None = None) -> list[dict]:
        agent = get_current_agent()
        start = time.time()
        try:
            result = self._dataset.query(sql, params)
        except Exception as exc:
            self._emit(
                {
                    "type": "error",
                    "agent": agent,
                    "ts": now_ms(),
                    "where": "Dataset.query",
                    "message": str(exc),
                    "sql": _truncate(sql, 500),
                }
            )
            raise
        duration_ms = int((time.time() - start) * 1000)
        self._emit(
            {
                "type": "sql_query",
                "agent": agent,
                "ts": now_ms(),
                "duration_ms": duration_ms,
                "query": _truncate(sql.strip(), 1500),
                "rows_returned": len(result),
                "params_count": len(params or []),
            }
        )
        return result

    def query_typed(
        self, sql: str, model: type, params: list | None = None
    ) -> list:
        agent = get_current_agent()
        start = time.time()
        try:
            result = self._dataset.query_typed(sql, model, params)
        except Exception as exc:
            self._emit(
                {
                    "type": "error",
                    "agent": agent,
                    "ts": now_ms(),
                    "where": "Dataset.query_typed",
                    "message": str(exc),
                    "sql": _truncate(sql, 500),
                }
            )
            raise
        duration_ms = int((time.time() - start) * 1000)
        self._emit(
            {
                "type": "sql_query",
                "agent": agent,
                "ts": now_ms(),
                "duration_ms": duration_ms,
                "query": _truncate(sql.strip(), 1500),
                "rows_returned": len(result),
                "params_count": len(params or []),
                "typed_as": model.__name__,
            }
        )
        return result

    # Delegate everything else to the real dataset.
    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)


# ============================================================
# Event bus
# ============================================================


class EventBus:
    """Thread-safe queue of events.

    The pipeline thread emits events; the SSE handler thread drains them.
    """

    SENTINEL = {"__sentinel__": True}

    def __init__(self) -> None:
        from queue import Queue

        self._q: Queue = Queue()
        self._closed = False
        self._lock = threading.Lock()

    def emit(self, event: dict) -> None:
        if self._closed:
            return
        # Defensive: ensure events are JSON-serialisable. Skip silently if not.
        try:
            json.dumps(event, default=str)
        except (TypeError, ValueError):
            return
        self._q.put(event)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._q.put(self.SENTINEL)

    def next_event(self, timeout: float = 1.0) -> dict | None:
        """Return the next event from the bus.

        Returns:
        - A real event dict (anything emitted via ``emit``)
        - A heartbeat dict if no event arrived within ``timeout`` seconds
        - ``None`` when the bus has been closed (signalling the consumer to stop)
        """
        from queue import Empty

        try:
            event = self._q.get(timeout=timeout)
        except Empty:
            return {"type": "heartbeat", "ts": now_ms()}
        if event is self.SENTINEL or (
            isinstance(event, dict) and event.get("__sentinel__")
        ):
            return None
        return event


# ============================================================
# Helpers
# ============================================================


def _truncate(s: str, n: int) -> str:
    if not isinstance(s, str):
        s = str(s)
    if len(s) <= n:
        return s
    return s[: n - 1] + "…"


def _summarise_messages(messages: list) -> list[dict]:
    """Reduce the messages payload to readable summary objects."""
    out: list[dict] = []
    for m in messages or []:
        role = m.get("role", "?")
        content = m.get("content", "")
        if isinstance(content, str):
            out.append({"role": role, "text": _truncate(content, 1500)})
        elif isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "text":
                        parts.append(block.get("text", ""))
                    elif btype == "tool_use":
                        parts.append(
                            f"[tool_use: {block.get('name','')} "
                            f"args={_to_jsonable(block.get('input', {}))}]"
                        )
                    elif btype == "tool_result":
                        c = block.get("content", "")
                        if isinstance(c, list):
                            c = json.dumps(_to_jsonable(c), default=str)
                        parts.append(f"[tool_result: {_truncate(str(c), 600)}]")
                    else:
                        parts.append(f"[{btype}]")
                else:
                    parts.append(str(block))
            out.append(
                {"role": role, "text": _truncate("\n".join(parts), 1500)}
            )
        else:
            out.append({"role": role, "text": _truncate(str(content), 1500)})
    return out


def _to_jsonable(obj: Any) -> Any:
    """Best-effort conversion of arbitrary objects to JSON-friendly forms."""
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        if hasattr(obj, "model_dump"):
            return obj.model_dump(mode="json")
        if isinstance(obj, dict):
            return {k: _to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_jsonable(v) for v in obj]
        return str(obj)
