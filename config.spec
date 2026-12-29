# Deployment config for the LightNav-0 navigation skill. Every key below is a
# field of lightnav_navigation.core.RuntimeConfig; an unknown or out-of-range
# value fails CMD_INIT instead of silently changing behaviour.
#
# Only the fields an integrator normally sets are documented here with their
# full semantics. Everything else in core.RuntimeConfig is tunable but has
# working defaults — see lightnav_navigation/core.py for the complete list.

config:
  # string, "dry-run" | "live", default: dry-run.
  # Sampling only. dry-run creates no velocity publisher at all (neither in the
  # node nor in the chassis guard) — status still updates, which is why it is
  # the right first step before arming a real base. Switch to live only after
  # the dry-run chain has been watched end to end.
  mode: dry-run

  # bool, default: true.
  # Run the upstream LightNav pipeline (vendored vln_client + vln_mpc) and
  # bridge its output. Must be true for this skill: the local client/worker
  # path is not part of the LightNav-0 deployment.
  source_pipeline: true

  # string, ROS topic, default: /camera/color/image_raw.
  # RGB stream the remote policy consumes. Must be wired to the camera the
  # model was calibrated against.
  rgb_topic: /camera/color/image_raw

  # string, ROS topic, default: /camera/depth/image_raw.
  # Depth stream used ONLY by the local proximity gate; never sent to the
  # model. Required when safety_gate_enabled is true.
  depth_topic: /camera/depth/image_raw

  # string, format ws://HOST:PORT, REQUIRED in practice (default points at
  # localhost). WebSocket root address of lightnav-serve, with no path. A URL
  # with credentials, wrong scheme, or a path fails CMD_INIT.
  server_url: ws://MODEL_HOST:8051

  # bool, default: true.
  # Boot idle: with no instruction in force the skill sends the model nothing
  # and holds zero velocity. get reports status="awaiting-instruction". Set
  # false only to restore "boot with `instruction` and start asking".
  require_instruction: true

  # string, default: "Go to the chair and stop."
  # Reference text reported in status; not a task that arms itself while
  # require_instruction is true. Make the instruction goal-shaped: the model
  # answers STOP when it judges the sentence's goal reached.
  instruction: "Go to the chair and stop."

  # bool, default: true.
  # Depth proximity reflex. Any surface inside the forward band nearer than
  # safety_gate_stop_m halts motion, reports status="blocked", and stops
  # model requests until the band clears (release at safety_gate_release_m).
  # Fail-closed: missing, stale or unusable depth also blocks.
  safety_gate_enabled: true

  # bool, default: true.
  # Refuse to move when depth is unavailable. Leave true on a real robot.
  safety_gate_require_depth: true

  # float, metres, default: 0.30.
  # Distance at or below which the depth gate closes.
  safety_gate_stop_m: 0.30

  # float, metres, default: 0.50.
  # Distance at which a closed gate reopens. Deliberately wider than the stop
  # distance to avoid pulsing at the threshold.
  safety_gate_release_m: 0.50

  # bool, default: false.
  # Lidar potential-field guard over the 3D point cloud: repels from nearby
  # points, steers and damps forward speed (never stops dead, never changes
  # the goal, never avoids obstacles). Off by default; enable and supply the
  # extrinsic fields when the robot carries a 3D lidar.
  lidar_guard_enabled: false
