---
description: Drive an AgileX Ranger Mini V3 toward a natural-language goal with a remote LightNav-0 policy; set blocks until the task ends, and local depth/lidar gates can halt or damp motion regardless of the model's answer.
---

# LightNav-0 language navigation skill

Provider ID: `lightnav_navigation`
Namespace: `robonix/skill/lightnav`

Initialization accepts the model server, camera, velocity, source-mux and
chassis-guard configuration and validates it through `RuntimeConfig`; an
invalid field fails initialization rather than being silently defaulted.

## Contracts

| Contract | IDL | Purpose |
| --- | --- | --- |
| `robonix/lifecycle/driver` | `lifecycle/srv/Driver.srv` | Shared Robonix lifecycle (init / activate / deactivate / shutdown); selected automatically, no per-package driver contract |
| `robonix/skill/lightnav/task` | `lightnav_skill_control/srv/VlnTask.srv` | `set` / `get` / `stop` the navigation instruction |

`driver` is the lifecycle interface, not a velocity topic. Velocity leaves this
skill over ROS topics like any other node.

## `lightnav/task`

```jsonc
// set -- blocks until this task ends
{"operation": "set", "instruction": "go to the chair and stop"}
// -> accepted=true, status="finished" | "stopped" | "running" (timeout),
//    running=false on a terminal state
//    accepted=false or status="held"/"rejected" answers immediately

// get -- never blocks
{"operation": "get"}
// -> running, status, detail   (detail carries armed=, episode= and bound=)
//    plus terminal_kind / terminal_at / terminal_instruction / finished_at

// stop
{"operation": "stop"}
```

Make the instruction a task with an end in it. LightNav-0 decides "am I there yet"
against the sentence and answers STOP once it judges the goal reached, so a
generic "walk forward along the path" can be called done on nearly any frame.

`set` **waits for the task to end** and `stop` queues. Handing the request to
the ROS side costs nothing — the handler records it in a process-global runtime
slot and the ROS node drains it on a 10 Hz timer — but the handler then blocks
until the episode
reaches a terminal state (`finished` or `stopped`) or `set_block_timeout_s`
elapses (default 900 s). The Robonix executor has no call timeout, so this is
what makes one plan node live as long as one navigation task instead of
returning in milliseconds and inviting a replan on every tick.

A plan is done when the episode is: after `finished`, a repeated `set` of the
same sentence within `finish_reissue_grace_s` (default 10 s) is answered
`status="finished"` and does not restart the walk; the same sentence while
running answers `already_running` and does not start a second episode. An
operator `stop` is terminal too (`terminal_kind="stopped"`), so stop-then-set of
the same words is a real re-run.

### Idle until asked

With `require_instruction: true` (the default) the stack boots idle: no
instruction in force means the client sends the model **nothing** and the
chassis gets zero velocity. `get` reports `status="awaiting-instruction"` (and
`armed=False` in `detail`) in that state, which is the honest reading — the
stack is not broken, it has nothing to plan about. An operator `stop` returns
it there: the plan is retired *and* the task is dropped, so the next camera
frame does not re-ask the model and drive off on its answer.

## Lifecycle and the shared runtime

`provider.py` owns exactly one ROS 2 context on one thread. On deactivate it
sets the stop event and joins with a 4 s budget; `LightNavNode.close()` zeroes
the plan store and publishes a final zero Twist before the client socket is
closed, so a deactivation cannot leave a live velocity command behind.

The instruction handoff is a module global (`vln_runtime.RUNTIME`) that
`provider.py` and `ros_node.py` both import. The node binds its client and plan
store into it on construction and unbinds on close.

## Safety gates

Two local gates sit between the model and the wheels, and neither asks the model
for permission. Both are configured per deployment; their package defaults are
`false` for the lidar guard and `true` for the depth gate.

| Gate | Behaviour | What it is not |
| --- | --- | --- |
| Depth proximity gate (`safety_gate.py`) | Publishes zero and reports `status="blocked"` while a surface inside the forward band is nearer than `safety_gate_stop_m`; releases at `safety_gate_release_m`. Fail-closed: a missing, stale or unusable depth frame also blocks. | Not obstacle avoidance — it never steers. |
| Lidar potential-field guard (`lidar_guard.py`) | Repels from points in the MID-360 cloud: the lateral component steers, the forward component damps speed down to `lidar_guard_min_speed_factor`. Zero velocity is never overridden. | Not path planning — it never changes the goal or picks a different route. |

The chassis guard (`chassis_guard*.py`) is the third layer and is always on when
`mode: live`: speed and acceleration limits, forward-only, command timeout, and a
turn-radius clamp so the Ranger cannot silently drop `linear.x` and pivot
instead.

## Command routing

The mux admits two sources, `navigation` and `vln`, exactly one of which is
selected. Only the selected source reaches `/cmd_vel_nav`; a stale or missing
selected source produces zero. `RangerChassisGuardNode` is the sole publisher of
`/cmd_vel` and applies the Ranger's Ackermann and steering-mode constraints.

`mode: dry-run` creates **no velocity publisher at all** — neither in this node
nor in the guard, which is not started. The status topic (`String`) and the
instruction subscription still run, which is what makes dry-run useful.

## Failure behaviour

| Condition | Result |
| --- | --- |
| Model returns a malformed body | that one plan is lost; the store expires normally |
| One request fails | same — one lost plan |
| `fault_after_failures` consecutive failures | `ModelUnavailableError`, and the node **clears the plan store** so a plan from a now-dead model stops being executed |
| Instruction changes mid-flight | in-flight answer discarded, one zero step emitted |
| Never any plan | zero |
| Plan older than `plan_hold_s` | zero |
| Chassis guard receives nothing for `guard_command_timeout_s` | zero |
