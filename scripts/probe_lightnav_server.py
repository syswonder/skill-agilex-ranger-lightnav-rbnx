#!/usr/bin/env python3
"""Exercise the LightNav-0 WebSocket server (login / reset / next).

Standalone on purpose: it speaks the upstream protocol directly, so it keeps
working regardless of the robot-side ROS packages.

    python3 scripts/probe_lightnav_server.py --url ws://MODEL_HOST:8051

Without --image it sends a 1x1 black JPEG: the answers are meaningless, the
point is the wire protocol and the server latency. No ROS, CAN or wheels.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time

from websockets.sync.client import connect

SYNTHETIC_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0a"
    "HBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAA"
    "AAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AKp//2Q=="
)


def call(ws, message: dict) -> dict:
    ws.send(json.dumps(message, separators=(",", ":")))
    payload = json.loads(ws.recv(timeout=60))
    if not isinstance(payload, dict):
        raise RuntimeError("server reply is not a JSON object")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--instruction", default="Go to the chair and stop.")
    parser.add_argument("--image", default=None)
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args()

    if args.image:
        with open(args.image, "rb") as handle:
            image = handle.read()
    else:
        image = SYNTHETIC_JPEG
    encoded = base64.b64encode(image).decode("ascii")
    latencies = []

    try:
        with connect(args.url, open_timeout=10, max_size=64 * 1024 * 1024,
                     ping_interval=None) as ws:
            login = call(ws, {"action": "login", "data": {"clientId": "probe"}})
            if login.get("data", {}).get("rc", 0) != 0:
                print(f"login rejected: {login}")
                return 1
            reset = call(ws, {"action": "reset", "data": {}})
            if reset.get("data", {}).get("rc", 0) != 0:
                print(f"reset rejected: {reset}")
                return 1
            for index in range(args.frames):
                started = time.monotonic()
                reply = call(
                    ws,
                    {
                        "action": "next",
                        "data": {
                            "seq": index + 1,
                            "image": encoded,
                            "instruction": args.instruction,
                        },
                    },
                )
                round_trip = (time.monotonic() - started) * 1000.0
                data = reply.get("data") or {}
                if data.get("rc", 0) != 0:
                    print(f"frame {index}: rc={data.get('rc')} msg={data.get('msg')}")
                    return 1
                actions = (data.get("actions") or {}).get("actions") or []
                latency = data.get("latency_ms")
                if isinstance(latency, (int, float)):
                    latencies.append(float(latency))
                first = actions[0] if actions else None
                print(
                    f"frame {index}: rc=0 stop={data.get('stop')} "
                    f"visible={data.get('visible')} waypoints={len(actions)} "
                    f"latency_ms={latency!s:<8} round_trip_ms={round_trip:.0f} "
                    f"first={first}"
                )
    except Exception as error:  # noqa: BLE001 - probe, report and fail
        print(f"PROBE FAILED: {type(error).__name__}: {error}")
        return 1

    if latencies:
        latencies.sort()
        middle = latencies[len(latencies) // 2]
        print(f"PROBE OK: {args.frames} response(s), latency p50 {middle:.0f} ms")
    else:
        print(f"PROBE OK: {args.frames} response(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
