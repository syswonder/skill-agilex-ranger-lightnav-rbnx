"""LiDAR safety guard for the LightNav source pipeline.

Design constraints (operator requirements, 2026-12-03):

* **Light correction at a distance, takeover up close.**  Far from anything
  the yaw rate passes through and the force cloud only nudges it; as an
  obstacle enters ``escape_trigger_m`` the model's yaw fades out and the
  escape steering takes the wheel, because a collision is closer than the
  next model step.
* **Never stop completely.**  The speed keeps a positive floor
  (``min_speed_factor``), and a blocked robot is lifted back up to the speed
  its commanded arc needs (``min_turn_radius_m``) instead of being damped
  into the chassis' no-steering dead band.
* **Ignore tiny obstacles.**  A bin only counts when it has enough returns
  and neighbourhood support, so a mosquito / a leaf / a few stray points
  cannot slow the robot down.
* **Never intervene when the model says zero.**  ``vx == 0`` (arrived /
  model STOP / turning in place) is passed through bit for bit -- the goal
  object itself is an obstacle and there is nothing left to avoid.
* **Fail open when the lidar is missing or stale**: the guard exists to
  protect the mission, not to replace it.

Input is a ``sensor_msgs/PointCloud2`` (Livox PointXYZRTLT fields; only x/y/z
are read).  The lidar->base extrinsic is a fixed configuration (the mount is
bolted); no TF lookup is involved.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LidarGuardConfig:
    enabled: bool = False
    # 10 Hz cloud; allow half a second of jitter before declaring it stale.
    timeout_s: float = 0.50
    # livox_frame -> base_link mount (reference URDF: 0.18, 0, 0.425, yaw 0).
    extrinsic_x_m: float = 0.18
    extrinsic_y_m: float = 0.0
    extrinsic_z_m: float = 0.425
    extrinsic_yaw_deg: float = 0.0
    # Height band in base_link.  Operator rule (2026-12-04): do NOT discard
    # points above the ground -- everything above the 2 cm floor skin counts,
    # low obstacles included; only true floor returns are skipped.
    height_min_m: float = 0.02
    height_max_m: float = 2.00
    # Anything inside the robot's own footprint (+margin) is self-return.
    # Keep it tight: returns inside the box are discarded, so an oversized
    # box blinds the guard in the near field.
    self_x_m: float = 0.42
    self_y_m: float = 0.30
    # 5-degree polar bins over the full circle.
    bins: int = 72
    # Small-object rejection: a bin needs this many returns AND this many in
    # the 3-bin neighbourhood before it can slow the robot.
    min_points_per_bin: int = 6
    min_cluster_points: int = 18
    # ------------------------------------------------ force cloud ("力云")
    # Every in-band point exerts a repulsion f(d) = min(cap, 1/d - 1/R);
    # a bin's weight saturates with its point count (dense surfaces push,
    # sparse returns -- leaf, mosquito -- are almost weightless).  The
    # resultant is a weighted VECTOR AVERAGE over the cloud, so several
    # obstacles superpose and opposite pushes cancel.
    influence_m: float = 1.80
    # Only the NEAR EDGE of a dense region is an obstacle: the part of the
    # surface within this depth band of its closest return.  A wall's far
    # end, or a table top stretching away, is not where a collision would
    # happen, and including it drags the region's centre deep behind the
    # surface (field review 2026-12-08).
    edge_band_m: float = 0.35
    # A bin must hold this many returns before it belongs to a dense region.
    # This is a validity gate only -- it rejects a leaf / mosquito; it does
    # NOT scale the force (operator rule 2026-12-08: the push depends on
    # DISTANCE alone, never on how big the obstacle looks).
    min_points: int = 6
    # Strength of one obstacle at zero distance.  The push is
    #   m(d) = force_cap * ((influence_m - d) / influence_m)^2
    # -> 0 at the influence radius, force_cap at the nose.  Several regions
    # superpose; the mapping onto yaw/speed is bounded downstream anyway.
    force_cap: float = 1.0
    include_half_angle_deg: float = 120.0
    # Mapping the resultant onto the command.  Yaw correction is the
    # operator's tuning knob ("纠偏力度"): wz' = wz + yaw_gain * R_y.
    yaw_gain: float = 0.80
    yaw_cap_rps: float = 0.30
    # Forward damping: vx' = vx * clamp(1 - v_gain * (-R_x), floor, 1).
    v_gain: float = 1.00
    min_speed_factor: float = 0.15
    # ------------------------------------------------ escape steering
    # A head-on obstacle produces almost no lateral force, so the plain
    # vector average would just crawl into it.  When the forward corridor is
    # pressed closer than escape_trigger_m, compare the openness of the left
    # and right sectors and actively steer toward the emptier side:
    #   wz_escape = side * escape_gain_rps * urgency * openness_blend
    # with hysteresis so the side choice cannot chatter between frames.
    # escape_gain_rps=0 disables this layer; yaw_gain=0 disables all steering.
    escape_trigger_m: float = 0.90
    # The takeover is LATCHED: reading risk per frame makes the robot fight
    # itself (turn a few degrees -> obstacle leaves the forward cone -> the
    # model yaw returns -> straight back into it).  Once triggered it stays
    # engaged for at least escape_hold_s and until the forward cone is clear
    # past escape_release_m; then the model gets the wheel back.
    escape_hold_s: float = 0.80
    escape_release_m: float = 1.20
    escape_gain_rps: float = 0.30
    # Takeover steering authority.  The model is capped at max_wz (0.30), but
    # an avoidance turn may use the chassis' own ceiling (0.40): the entire
    # point of the takeover is that the model's limits no longer bind.
    escape_yaw_max_rps: float = 0.40
    # Closer than this no forward arc can clear the obstacle at all (0.81 m
    # min radius), so the robot pivots in place: |vx| <= spin_vx_epsilon is
    # the chassis' genuine SPINNING mode and is exempt from the radius clamp.
    pivot_distance_m: float = 0.45
    escape_hysteresis: float = 1.25
    forward_half_angle_deg: float = 30.0
    # Field: when the obstacle is at the nose the force cloud must own the
    # wheel, not add to the model's yaw.  Inside escape_trigger_m the model's
    # yaw fades out with closeness (fully gone at zero) and the escape term
    # replaces it; the lateral force term fades with it.
    # ---------------------------------------------------------------- speed
    # The chassis clamps yaw to |vx| / min_turn_radius (a Ranger cannot arc
    # tighter than 0.81 m).  Damping speed to a crawl therefore also kills
    # steering: at 0.02 m/s the allowed yaw is 0.025 rad/s.  When escaping,
    # the speed is lifted to what the commanded arc needs, capped here.
    min_turn_radius_m: float = 0.81
    takeover_vx_max_mps: float = 0.20
    # Parking band: below this model speed the robot is arriving, not
    # driving.  LightNav stops in small forward steps before the real STOP,
    # and steering around the goal object in that band is the field's
    # "arrival swaying".  The cloud lets go entirely, exactly like vx == 0.
    quiet_vx_mps: float = 0.05

    def validate(self) -> "LidarGuardConfig":
        if not (0.0 < self.timeout_s <= 5.0):
            raise ValueError("lidar_guard_timeout_s must be in (0, 5]")
        if not (0.0 <= self.height_min_m < self.height_max_m <= 2.0):
            raise ValueError("lidar_guard height band must satisfy 0 <= min < max <= 2")
        if self.self_x_m <= 0.0 or self.self_y_m <= 0.0:
            raise ValueError("lidar_guard self box must be positive")
        if not (8 <= self.bins <= 720):
            raise ValueError("lidar_guard_bins must be in [8, 720]")
        if not (0.0 < self.influence_m <= 5.0):
            raise ValueError("lidar_guard_influence_m must be in (0, 5]")
        if self.min_points < 1:
            raise ValueError("lidar_guard_min_points must be >= 1")
        if not (0.0 < self.force_cap <= 100.0):
            raise ValueError("lidar_guard_force_cap must be in (0, 100]")
        if not (0.0 < self.include_half_angle_deg <= 180.0):
            raise ValueError("lidar_guard_include_half_angle_deg must be in (0, 180]")
        if not (0.0 <= self.yaw_gain <= 10.0):
            raise ValueError("lidar_guard_yaw_gain must be in [0, 10]")
        if not (0.0 <= self.yaw_cap_rps <= 1.5):
            raise ValueError("lidar_guard_yaw_cap_rps must be in [0, 1.5]")
        if not (0.0 <= self.v_gain <= 10.0):
            raise ValueError("lidar_guard_v_gain must be in [0, 10]")
        if not (0.0 < self.min_speed_factor <= 1.0):
            raise ValueError("lidar_guard_min_speed_factor must be in (0, 1]")
        if not (0.0 < self.escape_trigger_m <= 3.0):
            raise ValueError("lidar_guard_escape_trigger_m must be in (0, 3]")
        if not (0.0 <= self.escape_gain_rps <= 1.5):
            raise ValueError("lidar_guard_escape_gain_rps must be in [0, 1.5]")
        if self.escape_hysteresis < 1.0:
            raise ValueError("lidar_guard_escape_hysteresis must be >= 1.0")
        if not (0.0 < self.forward_half_angle_deg <= 90.0):
            raise ValueError("lidar_guard_forward_half_angle_deg must be in (0, 90]")
        if self.escape_release_m <= self.escape_trigger_m:
            raise ValueError(
                "lidar_guard_escape_release_m must exceed escape_trigger_m"
            )
        if not (0.0 <= self.escape_hold_s <= 10.0):
            raise ValueError("lidar_guard_escape_hold_s must be in [0, 10]")
        if not (0.0 <= self.escape_yaw_max_rps <= 1.5):
            raise ValueError("lidar_guard_escape_yaw_max_rps must be in [0, 1.5]")
        if not (0.0 < self.pivot_distance_m < self.escape_trigger_m):
            raise ValueError(
                "lidar_guard_pivot_distance_m must be in (0, escape_trigger_m)"
            )
        if not (0.05 <= self.min_turn_radius_m <= 5.0):
            raise ValueError("lidar_guard_min_turn_radius_m must be in [0.05, 5]")
        if not (0.0 < self.takeover_vx_max_mps <= 0.5):
            raise ValueError("lidar_guard_takeover_vx_max_mps must be in (0, 0.5]")
        if not (0.0 <= self.quiet_vx_mps <= 0.5):
            raise ValueError("lidar_guard_quiet_vx_mps must be in [0, 0.5]")
        if not (0.05 <= self.edge_band_m <= 2.0):
            raise ValueError("lidar_guard_edge_band_m must be in [0.05, 2]")
        return self


@dataclass(frozen=True)
class GuardedVelocity:
    vx: float
    wz: float
    state: str
    detail: str = ""


def parse_pointcloud_xyz(
    message: Any,
    *,
    extrinsic: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Extract an (N, 3) float32 base-frame point array from a PointCloud2.

    Reads the x/y/z fields by their declared offsets (Livox publishes
    PointXYZRTLT with extra fields and padding; position must not assume a
    packed layout).  Points are transformed into base_link with the fixed
    extrinsic.  Non-finite rows are dropped here.
    """

    fields = {field.name: (int(field.offset), int(field.datatype)) for field in message.fields}
    for name in ("x", "y", "z"):
        if name not in fields:
            raise ValueError(f"PointCloud2 has no {name!r} field")
    dtype_by_datatype = {7: "<f4", 8: "<f8"}
    point_step = int(message.point_step)
    count = int(message.width) * int(message.height)
    if count <= 0 or point_step <= 0:
        return np.empty((0, 3), dtype=np.float32)
    buffer = memoryview(message.data)

    def column(name: str) -> np.ndarray:
        offset, datatype = fields[name]
        np_dtype = dtype_by_datatype.get(datatype)
        if np_dtype is None:
            raise ValueError(f"PointCloud2 field {name!r} is not float32/float64")
        return np.ndarray(
            shape=(count,),
            dtype=np_dtype,
            buffer=buffer,
            offset=offset,
            strides=(point_step,),
        )

    xyz = np.stack([column("x"), column("y"), column("z")], axis=1).astype(
        np.float32, copy=False
    )
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    if extrinsic is not None:
        ex, ey, ez, yaw = extrinsic
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        bx = cos_yaw * xyz[:, 0] - sin_yaw * xyz[:, 1] + ex
        by = sin_yaw * xyz[:, 0] + cos_yaw * xyz[:, 1] + ey
        bz = xyz[:, 2] + ez
        xyz = np.stack([bx, by, bz], axis=1).astype(np.float32, copy=False)
    return xyz


class LidarGuard:
    """Polar clearance table + forward-speed damping (direction untouched)."""

    def __init__(self, config: LidarGuardConfig | None = None) -> None:
        self._config = (config or LidarGuardConfig()).validate()
        self._bins = np.full(self._config.bins, np.inf, dtype=np.float32)
        self._counts = np.zeros(self._config.bins, dtype=np.int32)
        # Per-bin centroid of its returns: the points of one dense region are
        # averaged into a single centre, and the force is computed from that
        # centre's distance (operator rule 2026-12-08).
        self._bin_cx = np.zeros(self._config.bins, dtype=np.float32)
        self._bin_cy = np.zeros(self._config.bins, dtype=np.float32)
        self._regions: list[tuple[float, float]] = []
        # Base-frame points of the last cloud, already filtered to the
        # in-band, non-self returns -- the collision band is picked from these.
        self._band_points = np.empty((0, 3), dtype=np.float32)
        self._stamp: float | None = None
        self._points = 0
        self._escape_side = 0  # +1 left / -1 right / 0 unchosen
        self._last_state = "init"
        self._last_detail = ""
        self._takeover_until = 0.0  # monotonic deadline of the latched takeover
        self._priority_last = 0.0   # last non-zero cloud priority (for the hold)
        half_pi = math.pi
        self._bin_width = (2.0 * half_pi) / self._config.bins

    @property
    def config(self) -> LidarGuardConfig:
        return self._config

    # ------------------------------------------------------------- inputs
    def observe_cloud(self, message: Any, now: float | None = None) -> None:
        cfg = self._config
        xyz = parse_pointcloud_xyz(
            message,
            extrinsic=(
                cfg.extrinsic_x_m,
                cfg.extrinsic_y_m,
                cfg.extrinsic_z_m,
                math.radians(cfg.extrinsic_yaw_deg),
            ),
        )
        self.observe_points(xyz, now=now)

    def observe_points(self, xyz_base: np.ndarray, now: float | None = None) -> None:
        cfg = self._config
        now = time.monotonic() if now is None else now
        points = np.asarray(xyz_base, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or points.size == 0:
            self._bins[:] = np.inf
            self._counts[:] = 0
            self._bin_cx[:] = 0.0
            self._bin_cy[:] = 0.0
            self._regions = []
            self._band_points = np.empty((0, 3), dtype=np.float32)
            self._points = 0
            self._stamp = now
            return

        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        keep = (
            (z >= cfg.height_min_m)
            & (z <= cfg.height_max_m)
            & ((np.abs(x) > cfg.self_x_m) | (np.abs(y) > cfg.self_y_m))
        )
        points = points[keep]
        self._points = int(points.shape[0])
        self._band_points = points

        bins = np.full(cfg.bins, np.inf, dtype=np.float32)
        counts = np.zeros(cfg.bins, dtype=np.int32)
        bin_cx = np.zeros(cfg.bins, dtype=np.float32)
        bin_cy = np.zeros(cfg.bins, dtype=np.float32)
        if points.shape[0]:
            x = points[:, 0]
            y = points[:, 1]
            ranges = np.hypot(x, y)
            bearings = np.arctan2(y, x)
            index = np.clip(
                ((bearings + math.pi) / self._bin_width).astype(np.int32),
                0,
                cfg.bins - 1,
            )
            for bin_index in np.unique(index):
                mask = index == bin_index
                counts[bin_index] = int(mask.sum())
                bins[bin_index] = float(ranges[mask].min())
                bin_cx[bin_index] = float(x[mask].mean())
                bin_cy[bin_index] = float(y[mask].mean())
        self._bins = bins
        self._counts = counts
        self._bin_cx = bin_cx
        self._bin_cy = bin_cy
        # Compute the collision-band centres once per cloud (10 Hz), not on
        # every dispatch tick.
        self._regions = self._regions_from_bins()
        self._stamp = now

    # ------------------------------------------------------------ lookups
    def _fresh(self, now: float) -> bool:
        return (
            self._stamp is not None
            and (now - self._stamp) <= self._config.timeout_s
        )

    def _regions_from_bins(self) -> list[tuple[float, float]]:
        """Collision-band centres of the dense regions, in the base frame.

        A dense bin holds at least ``min_points`` returns.  Adjacent dense
        bins are merged into one region, and -- critically -- only the region's
        NEAR EDGE is kept: the returns within ``edge_band_m`` behind the
        region's closest return.  The collapse point of a collision is that
        edge, not the middle of a wall or the far end of a long surface, so
        the centre is the mean of the edge points only (operator rule
        2026-12-08).  Point count decides membership, never the force.
        """

        cfg = self._config
        if self._bins is None or self._bins.size == 0:
            return []
        half_include = math.radians(cfg.include_half_angle_deg)
        centers = (
            np.arange(cfg.bins, dtype=np.float64) + 0.5
        ) * (2.0 * math.pi / cfg.bins) - math.pi
        dense = (
            np.isfinite(self._bins)
            & (self._counts >= cfg.min_points)
            & (np.abs(centers) <= half_include)
        )
        indices = np.flatnonzero(dense)
        if indices.size == 0:
            return []
        # Merge neighbouring bins (circularly: bin 0 neighbours bin N-1).
        groups: list[list[int]] = []
        for index in indices:
            if groups and (
                index - groups[-1][-1] <= 1
                or (index == 0 and groups[-1][-1] == cfg.bins - 1)
            ):
                groups[-1].append(int(index))
            else:
                groups.append([int(index)])
        if len(groups) > 1 and groups[0][0] == 0 and groups[-1][-1] == cfg.bins - 1:
            groups[0] = groups.pop() + groups[0]

        cloud = self._band_points
        if cloud.size == 0:
            return []
        bearings = np.arctan2(cloud[:, 1], cloud[:, 0])
        ranges = np.hypot(cloud[:, 0], cloud[:, 1])
        bin_index = np.clip(
            ((bearings + math.pi) / self._bin_width).astype(np.int32),
            0,
            cfg.bins - 1,
        )

        regions: list[tuple[float, float]] = []
        for group in groups:
            members = np.asarray(group, dtype=np.int64)
            mask = np.isin(bin_index, members)
            if not mask.any():
                # Empty group (e.g. the prefix after a circular merge).
                continue
            edge_ranges = ranges[mask]
            nearest = float(edge_ranges.min())
            band = mask.copy()
            band[mask] = edge_ranges <= nearest + cfg.edge_band_m
            edge = cloud[band]
            # Fall back to the closest returns if the band came out empty.
            if edge.shape[0] == 0:
                edge = cloud[mask][edge_ranges <= nearest + 1e-3]
            if edge.shape[0] == 0:
                continue
            regions.append(
                (float(edge[:, 0].mean()), float(edge[:, 1].mean()))
            )
        return regions

    @staticmethod
    def _region_magnitude(distance: float, influence: float, cap: float) -> float:
        """Smooth push: 0 at the influence radius, ``cap`` at zero distance."""

        remaining = max(0.0, influence - distance) / max(influence, 1e-6)
        return cap * remaining * remaining

    def _force_resultant(self) -> tuple[float, float] | None:
        """Sum of the per-region repulsion vectors ("force cloud").

        Each dense region contributes one vector, pointing from the region's
        centre back to the robot, with magnitude set by the CENTRE's distance
        alone:

            v_i = m(d_i) * unit(robot - centre_i)
            m(d) = force_cap * ((influence_m - d) / influence_m)^2

        The resultant is the plain vector sum, so several obstacles
        superpose and opposite pushes cancel.  Returns (R_forward, R_left) in
        the base frame, or None when no region qualifies.
        """

        cfg = self._config
        regions = self._regions
        r_forward = 0.0
        r_left = 0.0
        for cx, cy in regions:
            distance = math.hypot(cx, cy)
            if distance > cfg.influence_m:
                continue
            magnitude = self._region_magnitude(
                distance, cfg.influence_m, cfg.force_cap
            )
            if distance <= 1e-6:
                # A centre on top of the robot: push straight back.
                r_forward -= magnitude
                continue
            r_forward += magnitude * (-cx / distance)
            r_left += magnitude * (-cy / distance)
        if not regions:
            return None
        return r_forward, r_left

    def _openness(self) -> tuple[float, float]:
        """(left, right) openness: mean clearance in the side sectors.

        A bin that returned nothing (fewer than min_points) is fully open --
        that is exactly what "toward the empty side" means here.  Values are
        capped at influence_m so a distant wall and free space look alike.
        """

        cfg = self._config
        centers = (np.arange(cfg.bins, dtype=np.float64) + 0.5) * (
            2.0 * math.pi / cfg.bins
        ) - math.pi
        window = math.radians(15.0)
        outer = math.radians(min(89.0, cfg.include_half_angle_deg))
        clear = np.where(
            np.isfinite(self._bins) & (self._counts >= cfg.min_points),
            np.minimum(np.nan_to_num(self._bins, nan=cfg.influence_m), cfg.influence_m),
            cfg.influence_m,
        )

        def side(left_positive: bool) -> float:
            if left_positive:
                mask = (centers >= window) & (centers <= outer)
            else:
                mask = (centers <= -window) & (centers >= -outer)
            if not mask.any():
                return cfg.influence_m
            return float(clear[mask].mean())

        return side(True), side(False)

    def _forward_distance(self) -> float | None:
        """Nearest qualifying return inside the forward cone, or None."""

        cfg = self._config
        if self._bins is None or self._bins.size == 0:
            return None
        centers = (np.arange(cfg.bins, dtype=np.float64) + 0.5) * (
            2.0 * math.pi / cfg.bins
        ) - math.pi
        mask = (
            np.isfinite(self._bins)
            & (self._counts >= cfg.min_points)
            & (np.abs(centers) <= math.radians(cfg.forward_half_angle_deg))
        )
        values = self._bins[mask]
        if values.size == 0:
            return None
        return float(values.min())

    def _escape_choice(self, left_open: float, right_open: float) -> int:
        """Pick the emptier side, with hysteresis against frame-to-frame flips."""

        cfg = self._config
        candidate = 1 if left_open >= right_open else -1
        if self._escape_side == 0:
            self._escape_side = candidate
            return candidate
        if candidate == self._escape_side:
            return candidate
        current_open = left_open if self._escape_side > 0 else right_open
        candidate_open = right_open if self._escape_side > 0 else left_open
        # Two conditions, both needed: hysteresis alone at small clearance
        # values (a dead end, openness < 0.35 m on both sides) flips on
        # centimetre noise -- 25% of 0.10 m is 2.5 cm -- which is the other
        # half of the field's "stuggling in place".  A flip must also win by
        # an absolute margin, unless the current side is genuinely walled
        # off and the other side is genuinely open.
        if (
            candidate_open > current_open * cfg.escape_hysteresis
            and candidate_open - current_open >= 0.15
        ) or (current_open < 0.35 and candidate_open > 0.45):
            self._escape_side = candidate
        return self._escape_side

    def _priority(self, forward: float | None, now: float) -> float:
        """Cloud priority over the chassis command, as a CONTINUOUS weight.

        0 = the model owns the controls, 1 = the force cloud owns them.
        The operator's rule: the closer the obstacle, the more the cloud
        dominates and the less the model does.  The ramp is linear from the
        trigger (0.4 at 0.9 m) to the pivot radius (1.0 at 0.45 m); the
        release band and the hold deadline keep it from flickering when the
        nose swings and the forward cone briefly clears.
        """

        cfg = self._config
        span = max(1e-6, cfg.escape_release_m - cfg.pivot_distance_m)

        def ramp(distance: float) -> float:
            return min(1.0, max(0.0, (cfg.escape_release_m - distance) / span))

        if forward is not None and forward < cfg.escape_trigger_m:
            self._takeover_until = max(
                self._takeover_until, now + cfg.escape_hold_s
            )
            priority = ramp(forward)
            self._priority_last = priority
            return priority
        if now < self._takeover_until:
            # Latched: the cone looks clear for a moment, but the robot is
            # mid-avoidance -- keep the priority instead of snapping back.
            return self._priority_last
        # Only an ALREADY engaged priority may extend through the release
        # band; a fresh obstacle at 1.1 m is not a reason to seize the wheel.
        if (
            self._takeover_until > 0.0
            and forward is not None
            and forward < cfg.escape_release_m
        ):
            self._takeover_until = now + cfg.escape_hold_s
            priority = ramp(forward)
            self._priority_last = priority
            return priority
        self._takeover_until = 0.0
        self._priority_last = 0.0
        return 0.0

    def snapshot(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        return {
            "enabled": self._config.enabled,
            "fresh": self._fresh(now),
            "age_s": None if self._stamp is None else round(now - self._stamp, 3),
            "points_in_band": self._points,
            # Last decision, so "why did it stop/steer?" is answerable from
            # the status topic instead of the operator's terminal scrollback.
            "state": self._last_state,
            "detail": self._last_detail,
        }

    def supervise(
        self,
        vx: float,
        wz: float,
        *,
        now: float | None = None,
        max_wz: float = 0.30,
    ) -> GuardedVelocity:
        """Public entry: run one decision and remember it for the status."""

        result = self._supervise(vx, wz, now=now, max_wz=max_wz)
        self._last_state = result.state
        self._last_detail = result.detail
        return result

    def _supervise(
        self,
        vx: float,
        wz: float,
        *,
        now: float | None = None,
        max_wz: float = 0.30,
    ) -> GuardedVelocity:
        cfg = self._config
        now = time.monotonic() if now is None else now
        if not cfg.enabled:
            return GuardedVelocity(vx, wz, "disabled")
        # Operator rule: the model said zero (arrived / STOP / pure rotation)
        # -- the goal object is an obstacle by definition, nothing to avoid.
        # LightNav parks in small forward creep before the real STOP, so the
        # whole parking band is passed through untouched: steering around
        # the goal object in it is the field's "arrival swaying".
        if vx <= max(1e-3, cfg.quiet_vx_mps):
            return GuardedVelocity(vx, wz, "vln_zero")
        if not self._fresh(now):
            # Fail open: a missing lidar must not stop a working mission.
            return GuardedVelocity(vx, wz, "no_lidar")

        force = self._force_resultant()
        if force is None:
            return GuardedVelocity(vx, wz, "clear")
        r_forward, r_left = force

        # ---- priority: continuous, not a switch ----
        # Operator rule: the closer the obstacle, the higher the point
        # cloud's priority over the chassis and the lower the model's.
        # priority 0 = model owns the controls, 1 = cloud owns them; the
        # blend below mixes the two vectors with weights (1-p) and p.
        priority = 0.0
        forward: float | None = None
        open_ratio = 0.0
        side = 0
        escape_note = ""
        if cfg.escape_gain_rps > 0.0 and cfg.yaw_gain > 0.0:
            forward = self._forward_distance()
            priority = self._priority(forward, now)
            if priority > 0.0:
                left_open, right_open = self._openness()
                side = self._escape_choice(left_open, right_open)
                open_ratio = min(
                    1.0,
                    max(left_open, right_open) / max(cfg.influence_m, 1e-3),
                )

        if priority > 0.0:
            # The cloud's steering: the lateral force (always full strength)
            # plus the escape turn toward the emptier side, which fades in
            # with the priority.  The model's yaw is the only term that
            # fades OUT, so the cloud's authority grows monotonically with
            # closeness and never dips at the moment of engagement.
            cloud_yaw = (
                cfg.yaw_gain * r_left
                + side
                * cfg.escape_gain_rps
                * (0.6 + 0.4 * priority)
                * (0.5 + 0.5 * open_ratio)
            )
            # Continuous fusion: the model's share (1-p) goes to zero at the
            # pivot radius; the cloud's steering does not shrink with p.
            yaw = (1.0 - priority) * wz + cloud_yaw
            # The cloud's share may use the chassis ceiling, not the model cap.
            authority = max(cfg.yaw_cap_rps, cfg.escape_yaw_max_rps)
            yaw = max(-authority, min(authority, yaw))
            escape_note = (
                f"; escape p={priority:.2f} "
                f"{'left' if side > 0 else 'right'} "
                f"open={open_ratio:.2f}"
            )
        else:
            # Distant obstacle: light correction only -- the operator's
            # "breeze" mode, the model stays in charge of the direction.
            yaw_add = cfg.yaw_gain * r_left
            yaw_add = max(-cfg.yaw_cap_rps, min(cfg.yaw_cap_rps, yaw_add))
            yaw = max(-max_wz, min(max_wz, wz + yaw_add))

        # ---- speed ----
        back = max(0.0, -r_forward)
        if priority > 0.0:
            # An open escape route means the obstacle is steerable, not a
            # reason to crawl; in a dead end the damping stays in full.
            effective_back = back * (1.0 - 0.75 * open_ratio)
        else:
            effective_back = back
        factor = 1.0 - cfg.v_gain * effective_back
        factor = min(1.0, max(cfg.min_speed_factor, factor))
        speed = vx * factor
        pivot = (
            priority >= 0.999
            and forward is not None
            and forward < cfg.pivot_distance_m
        )
        if pivot:
            # No forward arc can clear this: rotate in place.  0.02 m/s is
            # the chassis guard's spin band (|vx| <= spin_vx_epsilon), where
            # the chassis pivots instead of clamping the yaw to a radius.
            speed = min(speed, 0.02)
            escape_note += "; pivot"
        elif abs(yaw) > 1e-3:
            # FEASIBILITY, not decoration: the chassis clamps yaw to
            # |vx| / min_turn_radius, so a command of (0.05 m/s, 0.30 rad/s)
            # executes as 0.06 rad/s -- the field's "force has no effect".
            # Whenever the guard steers, it lifts the speed to what the
            # commanded arc needs (capped), so the correction is not silently
            # eaten by the chassis.
            needed = abs(yaw) * cfg.min_turn_radius_m
            if priority > 0.0:
                needed *= open_ratio
                cap = cfg.takeover_vx_max_mps
            else:
                # Outside the engagement the model's own speed is the intent:
                # undo what the damping did to steering, never exceed it.
                cap = min(cfg.takeover_vx_max_mps, max(vx, 0.0))
            speed = max(speed, min(needed, cap))

        changed = factor < 0.999 or abs(yaw - wz) > 1e-3
        return GuardedVelocity(
            speed,
            yaw,
            "push" if changed else "clear",
            f"force=(fwd {r_forward:+.2f}, left {r_left:+.2f}); "
            f"speed {speed:.3f} (x{factor:.2f}), yaw {yaw:+.3f}{escape_note}",
        )
