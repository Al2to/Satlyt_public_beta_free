import argparse
import json
import sys
import requests


def _print(resp):
    try:
        data = resp.json()
        print(json.dumps(data, indent=2))
    except Exception:
        print(resp.text)


def main():
    p = argparse.ArgumentParser(description="Mission control CLI for CEN server.")
    p.add_argument("--base", default="http://127.0.0.1:8000", help="CEN base URL")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("start")
    sub.add_parser("stop")
    sub.add_parser("reset")

    cfg = sub.add_parser("config")
    cfg.add_argument("--tick-interval", type=float, required=True, help="Tick interval in seconds")

    load = sub.add_parser("load")
    load.add_argument("--path", required=True, help="Path to OEF/contact JSON")

    args = p.parse_args()
    base = args.base.rstrip("/")

    if args.cmd == "status":
        resp = requests.get(f"{base}/mission/status")
    elif args.cmd == "start":
        resp = requests.post(f"{base}/mission/start")
    elif args.cmd == "stop":
        resp = requests.post(f"{base}/mission/stop")
    elif args.cmd == "reset":
        resp = requests.post(f"{base}/mission/reset")
    elif args.cmd == "config":
        resp = requests.post(
            f"{base}/mission/config",
            json={"tick_interval_s": args.tick_interval},
        )
    elif args.cmd == "load":
        resp = requests.post(
            f"{base}/mission/load_scenario",
            json={"path": args.path},
        )
    else:
        print("Unknown command", file=sys.stderr)
        return 2

    _print(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
