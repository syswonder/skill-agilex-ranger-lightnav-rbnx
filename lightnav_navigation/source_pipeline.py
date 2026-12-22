"""LightNav-0's own ROS pipeline, owned by the Robonix provider.

Robonix must start everything from the manifest.  This module is the piece that
makes that true: the provider spawns upstream's ``vln_client`` and ``vln_mpc``
nodes (unmodified, from ``vendor/lightnav_robot_deploy``) when the component
activates, and terminates them when it deactivates.

The instruction sink below is what the Robonix ``vln/task`` capability drives:
``set`` publishes the text on upstream's ``vln/instruction`` topic and an
operator stop publishes an empty string (upstream's stop convention).
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

from std_msgs.msg import String


class SourceInstructionClient:
    """Instruction sink for upstream's vln_client (no WS client here)."""

    def __init__(self, node: Any, topic: str = "vln/instruction") -> None:
        self._node = node
        self._lock = threading.Lock()
        self._publisher = node.create_publisher(String, topic, 10)
        self._armed = False
        self._episode = 0
        self._instruction: str | None = None
        self._last_note = "source pipeline: waiting for an instruction"
        self._last_error: str | None = None
        self._last_command = None

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._armed

    @property
    def episode(self) -> int:
        with self._lock:
            return self._episode

    @property
    def instruction(self) -> str | None:
        with self._lock:
            return self._instruction

    @property
    def last_note(self) -> str:
        with self._lock:
            return self._last_note

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def healthy(self) -> bool:
        return True

    @property
    def consecutive_failures(self) -> int:
        return 0

    @property
    def memory_flushes(self) -> int:
        return 0

    @property
    def request_index(self) -> int:
        return 0

    @property
    def running(self) -> bool:
        with self._lock:
            return self._armed

    def set_instruction(self, instruction: str) -> None:
        text = " ".join(str(instruction or "").split())
        with self._lock:
            self._armed = True
            self._episode += 1
            self._instruction = text
            self._last_note = f"instruction published to vln_client: {text!r}"
            self._last_error = None
        self._publish(text)

    def clear_instruction(self, note: str = "operator stop") -> None:
        with self._lock:
            self._armed = False
            self._instruction = None
            self._last_note = note
        self._publish("")

    def set_executed_command(self, command) -> None:
        self._last_command = command

    def close(self) -> None:
        self._publish("")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "lightnav-source-pipeline",
                "armed": self._armed,
                "episode": self._episode,
                "instruction": self._instruction,
                "last_note": self._last_note,
                "last_error": self._last_error,
            }

    def _publish(self, text: str) -> None:
        message = String()
        message.data = text
        self._publisher.publish(message)


def vendor_root() -> Path:
    """Where the vendored upstream ROS packages live inside this skill package.

    They ship in the repository (vendor/vln_client, vendor/vln_mpc) rather than
    in a deployment-level directory, so the skill stays self-contained: a
    manifest that only names this repository gets a working pipeline.
    LIGHTNAV_VENDOR_ROOT overrides it, e.g. to run a patched upstream checkout.
    """
    env = os.environ.get("LIGHTNAV_VENDOR_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    # .../<package>/lightnav_navigation/source_pipeline.py -> .../<package>/vendor
    return here.parents[1] / "vendor"


def spawn_source_nodes(config: Any, log_dir: Path) -> list[subprocess.Popen]:
    """Start upstream vln_client and vln_mpc; returns the child processes."""
    root = vendor_root()
    client_dir = root / "vln_client"
    mpc_dir = root / "vln_mpc"
    if not (client_dir.is_dir() and mpc_dir.is_dir()):
        raise RuntimeError(f"vendored LightNav packages not found under {root}")

    log_dir.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ)
    base_env["RMW_IMPLEMENTATION"] = base_env.get(
        "RMW_IMPLEMENTATION", "rmw_zenoh_cpp"
    )

    client_env = dict(base_env)
    client_env["PYTHONPATH"] = (
        f"{client_dir}{os.pathsep}{base_env.get('PYTHONPATH', '')}"
    )
    mpc_env = dict(base_env)
    mpc_env["PYTHONPATH"] = f"{mpc_dir}{os.pathsep}{base_env.get('PYTHONPATH', '')}"

    client_log = (log_dir / "vln_client.log").open("ab")
    mpc_log = (log_dir / "vln_mpc.log").open("ab")
    processes: list[subprocess.Popen] = []
    try:
        processes.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "vln_client.vln_node",
                    "--ros-args",
                    "-p",
                    f"server_url:={config.server_url}",
                    "-p",
                    f"image_topic:={config.rgb_topic}",
                ],
                cwd=str(client_dir),
                env=client_env,
                stdout=client_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "vln_mpc.mpc_node",
                    "--ros-args",
                    "-p",
                    "enabled:=false",
                    "-p",
                    f"odom_topic:={config.odom_topic}",
                    "-p",
                    f"track_v_max:={config.mpc_v_max:g}",
                    "-p",
                    f"objnav_v_max:={config.mpc_v_max:g}",
                    "-p",
                    f"w_max:={config.mpc_w_max:g}",
                    "-p",
                    f"a_max_v:={config.mpc_a_max_v:g}",
                    "-p",
                    f"a_max_w:={config.mpc_a_max_w:g}",
                ],
                cwd=str(mpc_dir),
                env=mpc_env,
                stdout=mpc_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
    finally:
        client_log.close()
        mpc_log.close()
    return processes


def stop_source_nodes(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
    for process in processes:
        try:
            process.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
