#!/usr/bin/env python3
"""Live view of the lidar guard decision, for field tuning.

Prints one line whenever the guard STATE or its detail changes, so
"is the model in charge, is the force cloud taking over, or is the model
itself stopping?" is answerable without reading a terminal scrollback.

    cd /root/deploy && python3 packages/lightnav_navigation/scripts/watch_guard.py
"""

from __future__ import annotations

import json
import sys

import rclpy
from std_msgs.msg import String


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("watch_guard")
    last = None

    def on_status(message: String) -> None:
        nonlocal last
        try:
            payload = json.loads(message.data)
        except ValueError:
            return
        guard = payload.get("lidar_guard") or {}
        if not guard:
            return
        key = (
            guard.get("state"),
            guard.get("detail"),
            bool(guard.get("fresh")),
            guard.get("points_in_band"),
        )
        if key == last:
            return
        last = key
        command = payload.get("command") or {}
        print(
            f"[{payload.get('mode')}] state={guard.get('state')} "
            f"fresh={guard.get('fresh')} age={guard.get('age_s')} "
            f"pts={guard.get('points_in_band')} "
            f"model=({command.get('vx')}, {command.get('wz')})"
        )
        detail = guard.get("detail")
        if detail:
            print(f"    {detail}")
        sys.stdout.flush()

    node.create_subscription(String, "/ranger/vln/status", on_status, 10)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
