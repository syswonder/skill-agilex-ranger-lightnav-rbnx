"""LiDAR guard ("force cloud"): per-point repulsion -> vector average ->
yaw correction + speed damping.

Operator rules under test (2026-12-04):

* the cloud becomes a force cloud; the WEIGHTED VECTOR AVERAGE gives the
  resultant push, so several obstacles superpose and opposites cancel;
* dense surfaces push hard; sparse returns (leaf, mosquito) are ~weightless;
* the lateral part CORRECTS the model's yaw rate (yaw_gain = strength knob);
  the backward part damps forward speed with a creep floor -- never a stop;
* a zero model command is passed untouched (arrived at the goal);
* a missing/stale cloud fails open.
"""

from __future__ import annotations

import math
import types
import unittest

import numpy as np

from lightnav_navigation.lidar_guard import (
    LidarGuard,
    LidarGuardConfig,
    parse_pointcloud_xyz,
)


def make_guard(**overrides) -> LidarGuard:
    base = dict(
        enabled=True,
        timeout_s=0.5,
        extrinsic_x_m=0.0,
        extrinsic_y_m=0.0,
        extrinsic_z_m=0.0,
        extrinsic_yaw_deg=0.0,
        height_min_m=0.02,
        height_max_m=2.00,
        self_x_m=0.42,
        self_y_m=0.30,
        bins=72,
        influence_m=1.50,
        min_points=6,
        edge_band_m=0.35,
        force_cap=1.0,
        include_half_angle_deg=120.0,
        yaw_gain=0.35,
        yaw_cap_rps=0.18,
        v_gain=0.80,
        min_speed_factor=0.15,
        escape_trigger_m=0.90,
        escape_gain_rps=0.18,
        escape_yaw_max_rps=0.32,
        pivot_distance_m=0.45,
        escape_hysteresis=1.25,
        escape_hold_s=0.80,
        escape_release_m=1.20,
        forward_half_angle_deg=30.0,
        min_turn_radius_m=0.81,
        takeover_vx_max_mps=0.20,
        quiet_vx_mps=0.05,
    )
    base.update(overrides)
    return LidarGuard(LidarGuardConfig(**base))


def _grid(xs, ys, zs) -> np.ndarray:
    xx, yy, zz = np.meshgrid(
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(zs, dtype=np.float32),
        indexing="ij",
    )
    return np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)


def wall_ahead(x: float, *, y_span: float = 0.30, n: int = 80) -> np.ndarray:
    return _grid([x], np.linspace(-y_span, y_span, n), np.linspace(0.10, 0.40, 3))


def wall_side(y: float, *, x0: float = 0.35, x1: float = 1.20, n: int = 120) -> np.ndarray:
    return _grid(np.linspace(x0, x1, n), [y], np.linspace(0.10, 0.40, 2))


FAR = wall_ahead(2.5, y_span=0.5)


class PassthroughTests(unittest.TestCase):
    def test_clear_scene_passes_bit_exact(self) -> None:
        guard = make_guard()
        guard.observe_points(FAR)
        out = guard.supervise(0.18, 0.10, max_wz=0.30)
        self.assertEqual(out.state, "clear")
        self.assertEqual((out.vx, out.wz), (0.18, 0.10))

    def test_disabled_passes_through(self) -> None:
        guard = make_guard(enabled=False)
        guard.observe_points(wall_ahead(0.4))
        out = guard.supervise(0.18, 0.1, max_wz=0.30)
        self.assertEqual(out.state, "disabled")
        self.assertEqual((out.vx, out.wz), (0.18, 0.1))

    def test_stale_lidar_fails_open(self) -> None:
        guard = make_guard()
        guard.observe_points(wall_ahead(0.4), now=100.0)
        out = guard.supervise(0.18, 0.1, now=100.0 + 0.6, max_wz=0.30)
        self.assertEqual(out.state, "no_lidar")
        self.assertEqual((out.vx, out.wz), (0.18, 0.1))

    def test_parking_creep_is_untouched(self) -> None:
        # LightNav parks in small forward steps before STOP; steering around
        # the goal object in that band is the field's "arrival swaying".
        guard = make_guard()
        guard.observe_points(wall_ahead(0.40, y_span=0.10))
        out = guard.supervise(0.04, 0.05, max_wz=0.30)
        self.assertEqual(out.state, "vln_zero")
        self.assertEqual((out.vx, out.wz), (0.04, 0.05))

    def test_zero_model_speed_is_untouched(self) -> None:
        guard = make_guard()
        guard.observe_points(wall_ahead(0.4))
        out = guard.supervise(0.0, 0.25, max_wz=0.30)
        self.assertEqual(out.state, "vln_zero")
        self.assertEqual((out.vx, out.wz), (0.0, 0.25))


class HeightAndSelfFilterTests(unittest.TestCase):
    def test_only_the_floor_skin_is_ignored(self) -> None:
        # Operator rule: everything ABOVE the ground participates in the
        # force cloud, low obstacles included; only true floor returns (the
        # 2 cm skin) are skipped.
        guard = make_guard()
        floor = wall_ahead(0.60)  # outside the |x|<=0.55 self box
        floor[:, 2] = 0.01  # floor skin -> ignored
        guard.observe_points(floor)
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.state, "clear")

        low = wall_ahead(0.60)
        low[:, 2] = 0.03  # a 3 cm-high obstacle -> must push
        guard.observe_points(low)
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.state, "push")
        self.assertLessEqual(out.vx, 0.24 + 1e-9)

        tall = wall_ahead(0.60)
        tall[:, 2] = 0.90  # high returns are no longer discarded either
        guard.observe_points(tall)
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.state, "push")

    def test_self_returns_are_ignored(self) -> None:
        guard = make_guard()
        guard.observe_points(wall_ahead(0.20, y_span=0.05))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.state, "clear")


class ForceCloudTests(unittest.TestCase):
    def test_dense_wall_ahead_damps_and_escapes_to_a_side(self) -> None:
        # Head-on wall: almost no lateral force, so the escape layer must
        # pick the emptier side (tie -> deterministic left) and steer there
        # instead of crawling straight into it.
        guard = make_guard()
        guard.observe_points(wall_ahead(0.60))
        out = guard.supervise(0.18, 0.10, max_wz=0.30)
        self.assertEqual(out.state, "push")
        # The speed may be lifted back up to execute the escape arc, never
        # past the takeover ceiling; it is never below the creep floor.
        self.assertLessEqual(out.vx, 0.24 + 1e-9)
        self.assertGreaterEqual(out.vx, 0.18 * 0.15)  # creep floor
        self.assertGreater(out.wz, 0.15)               # model 0.10 + escape
        self.assertIn("escape", out.detail)

    def test_escape_prefers_the_emptier_side(self) -> None:
        # Frontal wall + a sparse left obstruction: left openness drops, so
        # the escape term steers right (negative yaw) even before the lateral
        # force alone would.
        guard = make_guard()
        guard.observe_points(np.vstack([wall_ahead(0.60), wall_side(0.75)]))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertLess(out.wz, -0.03)

    def test_centre_is_the_near_edge_not_the_far_end(self) -> None:
        # Operator rule: the centre must be where a collision would happen.
        # A surface stretching away must not drag the centre behind the
        # front face.
        def grid(xs, ys, zs):
            xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
            return np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

        guard = make_guard()
        guard.observe_points(
            grid(np.linspace(0.60, 2.00, 60), np.linspace(-0.3, 0.3, 30), [0.40])
        )
        self.assertEqual(len(guard._regions), 1)
        cx, cy = guard._regions[0]
        self.assertLess(cx, 0.90)          # near the front face, not mid-wall
        self.assertAlmostEqual(cy, 0.0, places=2)

        flat = make_guard()
        flat.observe_points(grid([0.60], np.linspace(-1, 1, 120), np.linspace(0.05, 0.6, 3)))
        self.assertAlmostEqual(flat._regions[0][0], 0.60, places=2)

    def test_corner_yields_two_regions(self) -> None:
        def grid(xs, ys, zs):
            xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
            return np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

        guard = make_guard()
        guard.observe_points(
            np.vstack([
                grid([0.90], np.linspace(-0.8, 0.8, 60), np.linspace(0.05, 0.6, 2)),
                grid(np.linspace(0.3, 2.5, 60), [0.80], np.linspace(0.05, 0.6, 2)),
            ])
        )
        self.assertEqual(len(guard._regions), 2)
        force = guard._force_resultant()
        self.assertLess(force[0], 0.0)   # pushed back
        self.assertLess(force[1], 0.0)   # and right (obstacle was on the left)

    def test_left_wall_pushes_yaw_right(self) -> None:
        guard = make_guard()
        guard.observe_points(wall_side(0.55))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.state, "push")
        self.assertLess(out.wz, -0.02)  # positive yaw is left; force pushes right

    def test_right_wall_pushes_yaw_left(self) -> None:
        guard = make_guard()
        guard.observe_points(wall_side(-0.55))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.state, "push")
        self.assertGreater(out.wz, 0.02)

    def test_two_symmetric_walls_cancel_laterally_and_damp(self) -> None:
        guard = make_guard()
        guard.observe_points(np.vstack([wall_side(0.55), wall_side(-0.55)]))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.state, "push")
        self.assertLess(abs(out.wz), 0.05)
        self.assertLess(out.vx, 0.18)

    def test_sparse_leaf_returns_are_ignored(self) -> None:
        # Fewer than min_points returns -> the bin never enters the force
        # cloud; a leaf must not move the robot at all.
        guard = make_guard()
        leaf = np.array(
            [[0.5, 0.03, 0.2], [0.5, 0.04, 0.21], [0.5, 0.02, 0.19]],
            dtype=np.float32,
        )
        guard.observe_points(leaf)
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.state, "clear")
        self.assertEqual((out.vx, out.wz), (0.18, 0.0))

    def test_force_grows_as_the_obstacle_approaches(self) -> None:
        # Pure damping (escape/takeover off): closer surface -> more damping.
        speeds = []
        for x in (1.20, 0.90, 0.60):
            guard = make_guard(
                self_x_m=0.15, self_y_m=0.10, escape_gain_rps=0.0
            )
            guard.observe_points(wall_ahead(x))
            out = guard.supervise(0.18, 0.0, max_wz=0.30)
            speeds.append(out.vx)
        self.assertGreater(speeds[0], speeds[1])
        self.assertGreater(speeds[1], speeds[2])

    def test_near_obstacle_keeps_escape_speed(self) -> None:
        # Operator rule: a steerable obstacle is not a reason to crawl.  With
        # an open side the speed is lifted to what the escape arc needs
        # instead of sinking to the damping floor.
        guard = make_guard(self_x_m=0.15, self_y_m=0.10)
        guard.observe_points(wall_ahead(0.60))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertGreater(out.vx, 0.18 * 0.15)   # above the old creep floor
        self.assertGreater(out.wz, 0.05)          # and actually steering
        # The escape arc is nearly executable at the Ranger's 0.81 m radius
        # (the chassis clamp may shave a few percent, not kill the turn).
        self.assertGreater(out.vx / 0.81, out.wz * 0.85)

    def test_close_obstacle_takes_over_the_models_yaw(self) -> None:
        # Operator rule: at the nose the force cloud owns the wheel.  The
        # model is asking for a hard right turn; a centered wall close ahead
        # (tie -> left) must flip the commanded yaw, not just nudge it.
        guard = make_guard(self_x_m=0.30, self_y_m=0.20)
        guard.observe_points(wall_ahead(0.35))
        out = guard.supervise(0.18, -0.30, max_wz=0.30)
        self.assertEqual(out.state, "push")
        self.assertGreater(out.wz, 0.02)   # sign flipped vs the model
        self.assertIn("escape", out.detail)

    def test_openness_decides_how_much_to_slow(self) -> None:
        # Same head-on wall, same model command: free space on the sides
        # keeps the robot rolling (it can arc around); a dead end damps it.
        open_guard = make_guard(self_x_m=0.30, self_y_m=0.20)
        open_guard.observe_points(wall_ahead(0.60))
        open_out = open_guard.supervise(0.18, 0.0, max_wz=0.30)

        dead_guard = make_guard(self_x_m=0.30, self_y_m=0.20)
        dead_guard.observe_points(
            np.vstack([wall_ahead(0.60), wall_side(0.50), wall_side(-0.50)])
        )
        dead_out = dead_guard.supervise(0.18, 0.0, max_wz=0.30)

        self.assertGreater(open_out.vx, dead_out.vx)
        # Even the dead end keeps the creep floor -- no full stop.
        self.assertGreaterEqual(
            dead_out.vx + 1e-9, 0.18 * 0.15
        )

    def test_takeover_is_latched_not_a_per_frame_vote(self) -> None:
        # Field bug: per-frame risk makes the robot fight itself -- the nose
        # swings, the cone clears, the model yaw comes back, repeat.  Once
        # risk engages the takeover must survive the cone clearing briefly.
        guard = make_guard()
        guard.observe_points(wall_ahead(0.60), now=10.0)
        first = guard.supervise(0.18, 0.0, now=10.0)
        self.assertIn("escape", first.detail)

        # The obstacle swings out of the forward cone but stays nearby: the
        # takeover must not flicker off for a few frames.
        guard.observe_points(wall_side(0.75), now=10.1)
        held = guard.supervise(0.18, 0.0, now=10.1)
        self.assertIn("escape", held.detail)  # still committed

        guard.observe_points(wall_ahead(1.40), now=10.95)  # beyond release
        released = guard.supervise(0.18, 0.0, now=10.95)
        self.assertNotIn("escape", released.detail)

    def test_takeover_ignores_the_model_yaw(self) -> None:
        # Inside the latched takeover the correction vector owns the wheel:
        # two opposite model yaws produce the same escape direction.
        # At the pivot distance the cloud priority is exactly 1: the model's
        # yaw has zero weight, whatever its sign.
        left = make_guard(self_x_m=0.30, self_y_m=0.20)
        left.observe_points(wall_ahead(0.35))
        out_l = left.supervise(0.18, +0.30, max_wz=0.30)
        right = make_guard(self_x_m=0.30, self_y_m=0.20)
        right.observe_points(wall_ahead(0.35))
        out_r = right.supervise(0.18, -0.30, max_wz=0.30)
        self.assertAlmostEqual(out_l.wz, out_r.wz, places=6)

    def test_escape_hysteresis_resists_side_flips(self) -> None:
        guard = make_guard()
        self.assertEqual(guard._escape_choice(2.0, 1.5), 1)    # left
        self.assertEqual(guard._escape_choice(2.0, 2.4), 1)    # 1.2x, kept
        self.assertEqual(guard._escape_choice(2.0, 2.6), -1)   # 1.3x, flips

    def test_dead_end_noise_does_not_flip_the_side(self) -> None:
        # Both sides walled in: centimetre noise must not chatter the wheel.
        guard = make_guard()
        self.assertEqual(guard._escape_choice(0.20, 0.22), -1)  # right, first
        self.assertEqual(guard._escape_choice(0.22, 0.20), -1)  # noise, kept
        self.assertEqual(guard._escape_choice(0.10, 0.60), -1)  # right is open

        # A genuinely open side still wins over a walled-off one.
        walled = make_guard()
        self.assertEqual(walled._escape_choice(0.80, 0.10), 1)   # left
        self.assertEqual(walled._escape_choice(0.10, 0.60), -1)  # flip right

    def test_light_correction_speed_is_lifted_to_keep_the_arc(self) -> None:
        # Field bug: damping a side obstacle to 0.05 m/s let the chassis clamp
        # the 0.30 rad/s correction to ~0.06 -- "the cloud has no effect".
        # Outside takeover the guard restores the model's own speed so the
        # arc it asks for is executable (never faster than the model wanted).
        guard = make_guard()
        guard.observe_points(wall_side(0.55))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertNotIn("escape", out.detail)
        self.assertLess(out.wz, -0.02)
        # The arc it asks for is executable (vx >= |wz| * 0.81) and the speed
        # never exceeds what the model wanted.
        self.assertGreaterEqual(out.vx + 1e-9, min(abs(out.wz) * 0.81, 0.18))
        self.assertLessEqual(out.vx, 0.18 + 1e-9)

    def test_yaw_gain_zero_keeps_the_models_direction(self) -> None:
        guard = make_guard(yaw_gain=0.0)
        guard.observe_points(wall_side(0.55))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertEqual(out.wz, 0.0)   # only speed damping remains
        self.assertLess(out.vx, 0.18)

    def test_yaw_correction_is_capped_and_clamped(self) -> None:
        # Light-correction mode (no takeover): the model cap holds.
        guard = make_guard(yaw_gain=10.0, yaw_cap_rps=0.30)
        guard.observe_points(wall_side(0.55))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertGreaterEqual(out.wz, -0.30 - 1e-9)

    def test_takeover_may_exceed_the_model_yaw_cap(self) -> None:
        # The model is capped at max_wz; an avoidance turn is not -- it uses
        # the chassis' own 0.40 rad/s ceiling.
        guard = make_guard(escape_gain_rps=0.80)
        guard.observe_points(wall_ahead(0.60))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertGreater(out.wz, 0.30)
        self.assertLessEqual(out.wz, 0.40 + 1e-9)

    def test_obstacle_at_the_nose_pivots_in_place(self) -> None:
        # Inside the 0.81 m turn radius no forward arc can clear the
        # obstacle: the guard drops to the chassis' spin band so it can
        # rotate away, instead of driving into it while "turning".
        guard = make_guard(self_x_m=0.30, self_y_m=0.20)
        guard.observe_points(wall_ahead(0.35, y_span=0.15))
        out = guard.supervise(0.18, 0.0, max_wz=0.30)
        self.assertIn("pivot", out.detail)
        self.assertLessEqual(out.vx, 0.02 + 1e-9)
        self.assertGreater(abs(out.wz), 0.15)


class PointCloudParsingTests(unittest.TestCase):
    def _fake_message(self, rows: list[tuple[float, float, float, float]]) -> types.SimpleNamespace:
        point_step = 32
        buffer = bytearray(point_step * len(rows))
        for index, (x, y, z, intensity) in enumerate(rows):
            base = index * point_step
            struct = np.array([x, y, z, intensity], dtype="<f4").tobytes()
            buffer[base : base + len(struct)] = struct
        fields = [
            types.SimpleNamespace(name="x", offset=0, datatype=7),
            types.SimpleNamespace(name="y", offset=4, datatype=7),
            types.SimpleNamespace(name="z", offset=8, datatype=7),
            types.SimpleNamespace(name="intensity", offset=12, datatype=7),
        ]
        return types.SimpleNamespace(
            data=bytes(buffer),
            fields=fields,
            point_step=point_step,
            width=len(rows),
            height=1,
        )

    def test_xyz_read_by_declared_offsets_with_extrinsic(self) -> None:
        message = self._fake_message(
            [(1.0, 0.0, 0.30, 0.0), (1.0, 0.5, 0.35, 0.0)]
        )
        xyz = parse_pointcloud_xyz(message, extrinsic=(0.18, 0.0, 0.425, 0.0))
        self.assertEqual(xyz.shape, (2, 3))
        self.assertAlmostEqual(float(xyz[0, 0]), 1.18, places=4)
        self.assertAlmostEqual(float(xyz[0, 2]), 0.725, places=4)
        self.assertAlmostEqual(float(xyz[1, 1]), 0.5, places=4)

    def test_non_finite_rows_are_dropped(self) -> None:
        message = self._fake_message(
            [(1.0, 0.0, 0.30, 0.0), (float("nan"), 0.0, 0.30, 0.0)]
        )
        xyz = parse_pointcloud_xyz(message)
        self.assertEqual(xyz.shape, (1, 3))


if __name__ == "__main__":
    unittest.main()
