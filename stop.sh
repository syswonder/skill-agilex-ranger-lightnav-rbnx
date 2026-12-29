#!/usr/bin/env bash
# SPDX-License-Identifier: MulanPSL-2.0
# Package-level cleanup entry. This does NOT replace the lifecycle Driver:
# `rbnx shutdown` still sends Driver(CMD_SHUTDOWN) first, and that is what zeroes
# the plan store and publishes the final zero Twist.
#
# What it adds is the case the lifecycle cannot cover: the vendored vln_client /
# vln_mpc are child processes started with `start_new_session=True`, so a
# provider that died without running close() leaves them in their own session,
# still holding the model WebSocket and the velocity topic. Sweep them by their
# exact module names so a restart cannot end up with two pipelines talking to the
# same server.
set -uo pipefail

for _ in $(seq 1 20); do
  pgrep -f 'vln_client\.vln_node|vln_mpc\.mpc_node' >/dev/null || break
  pkill -TERM -f 'vln_client\.vln_node|vln_mpc\.mpc_node' 2>/dev/null || true
  sleep 0.3
done
pkill -KILL -f 'vln_client\.vln_node|vln_mpc\.mpc_node' 2>/dev/null || true

exit 0
