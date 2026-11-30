"""Launch FORGESCAN.

    python run.py                 # real mode (models offline until you plug them in)
    python run.py --demo          # simulated model outputs, to preview the full UI
    python run.py --port 9000 --reload
"""
import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="FORGESCAN forensics console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--demo", action="store_true", help="use simulated detectors (UI preview only)")
    parser.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    args = parser.parse_args()

    local = args.host in ("127.0.0.1", "localhost", "::1")
    if not local and os.getenv("FORGESCAN_COOKIE_SECURE", "").strip().lower() not in {"1", "true", "yes", "on"}:
        parser.error("refusing to listen on the network without HTTPS: put a TLS proxy in front and set FORGESCAN_COOKIE_SECURE=1")

    if args.demo:
        os.environ["FORGESCAN_DEMO"] = "1"

    print(f"\n  FORGESCAN console → http://{args.host}:{args.port}   (API docs: /docs)\n")
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
