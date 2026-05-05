"""CLI entry point for the web UI.

Usage:
    uv run loop-web                  # http://127.0.0.1:8000
    uv run loop-web --port 9000      # custom port
    uv run loop-web --host 0.0.0.0   # listen on all interfaces (use with care)
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="loop-web",
        description="Run the LOOP observability web UI.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    args = parser.parse_args()

    # Pre-flight: load .env if present so ANTHROPIC_API_KEY is available.
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(env_path)
        except ImportError:
            pass

    from loop.web.server import serve

    print(f"\n  LOOP web UI → http://{args.host}:{args.port}")
    print("  Press Ctrl+C to stop.\n")
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
