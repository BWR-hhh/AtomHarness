"""Harness primitives: guarded set-down onto a MEASURED support, put-back, carry, enclosed insert,
top-down grasp from the measured top / rim, and the fixture / push primitives (pull / push a drawer along the measured face
normal from the measured handle, push a door about the measured hinge, turn the measured knob by the demonstrated angle,
slide a plate). PrimResult.ok_mech = the mechanical sequence ran as designed, NOT a verdict.

Every geometric input is MEASURED (Measurement: origin = bottom centre, top_z, extents; fixture part models of
fixtures.py: handle, face normal, extension, cavity polygon / floor, hinge, door width, knob top, burner) or comes from the
training demos (goals.end_state / goals.fixture_prior: pull travel, knob turn angle, wrists of the demonstrated operate
starts relative to the measured facing) or from the robot model; no asset constant (ring diameter, knob fin height, plate
level, rack top, cavity box, the microwave insert start and drawer-push numbers, class origins) is used.

Registry writes follow the table: only set_down / put_back / insert_enclosed release, set_down refreshes the held offset;
no primitive writes HELD or a fixture part. Every FixtureModel received is the STORED model (ctx.reg.get(id).fixture).
Never imports methods.py or skill.py. A hand found empty while holding (open, or the maybe_empty width) returns "dropped", a
suspicion the caller confirms with a look; the gripper is never opened on it. Every primitive does its own approach
 and returns "start_unreachable" when that approach is not reached.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.spatial.transform import Rotation

from robots.libero.atomharness import config, fixtures, geometry, goals, motion, perception, registry  # noqa: F401  (run-time edges)
from robots.libero.atomharness.schema import (Camera, FixtureModel, Look, MethodContext, PredKind, PrimResult, Region, StartPose,
                                     TargetRef, to_jsonable)

REACH_TOL_M, REACH_TOL_DEG = 0.01, 7.0   # own approach reached: the start rule (err <= max(tol_m, 0.01), tol_deg 5 + 2)
TOPPLE_FRAC = 0.6               # [dd] a standing object is pushed over at this fraction of its height (above its centre of mass)
TOPPLE_STANDOFF = 0.04          # [dd] the fist starts this far off the object
TOPPLE_PUSH_M = 0.08            # [dd] the push runs this far past the object's near side (past its tipping point)
TOPPLE_DIRS = 16                # [dd] directions tried around the object
TOPPLE_FACE_CLEAR = 0.03        # [dd] the fist's start stays this far off the cabinet face
SWING_BACK_M = 0.15             # [dd] how far the arm backs off the edge of its reach before it turns the held object
TRAVEL_TOL_M = 0.02             # [dd] a holding travel further off -> "start_unreachable" (the descent servos the rest of xy)
APPROACH_VMAX = 0.01            # [dd] m goal step of the final approach / contact servos (half of FREE_STEP)
HOLD_SERVO_STEPS = 375          # servo max_steps x2.5 while holding (travel rule)
SEAT_STEPS = 6                  # [dd] pushes against the stop after a stall, 0.02 m goal each
RISE_M = 0.08                   # [dd] rise after set_down / knob_turn / push_slide
PUSH_STANDOFF = 0.045           # [dd] a face push starts this far in front of the measured face (handle front)
PUSH_OVER = 0.03                # [dd] a close push runs this far past the measured extension (it ends on the stall)
PULL_MAX = 0.25                 # [robot] fallback pull length without a pull-travel prior: ends on the drawer's outer stall
PULL_OVER = 0.01                # [dd] a pull runs this far past the demonstrated pull travel (p95)
HANDLE_HALF = 0.05              # [dd] half length of a drawer handle whose length is unmeasured (overhang column)
PINCH_REAR_M = 0.05             # [dd] the open top-down pinch (fingers along front) reaches this far behind / beside the handle
OVERHANG_DZ = 0.02              # [dd] another drawer's bar this far above the handle lies in the top-down descent column
SIDE_HOLD_TILT_DEG = 30.0       # [robot] a hold tilted less than this is top-down: its hand cannot pass under a cavity roof
CAVITY_CLEAR = 0.01             # [dd] clearance of a held object above a cavity floor / below its roof / to its walls
OUT_EXTRA = 0.03                # [dd] the hand backs out of a cavity this much farther than it went in
KNOB_ON_RAD = 1.05              # [demo-p] fallback world wrist-yaw turn of "turn on the stove" (demos +57-60 deg)
KNOB_OFF_OVER = 1.5             # [dd] turn-off rotates 1.5 x the on angle the other way: it ends on the knob's stop
KNOB_PINCH_DZ = (0.015, 0.025)  # [dd] pinch depth below the measured knob top (variant 0 / 1)
DOOR_RADIUS_FRAC = 0.7          # [dd] door push contact at this fraction of the MEASURED door width from the hinge
DOOR_RATIO_MIN, DOOR_RATIO_MAX = 0.4, 0.9   # [phys] the push contact must lie on the measured door (a demo ratio is clipped)
DOOR_STANDOFF = 0.055           # [dd] the fist starts this far off the door line on the pushing side (half door + 4 cm)
DOOR_PAST = 0.02                # [dd] push_close_door pushes the door line to 0.02 rad past closed (ends on the stall)
RIM_N, RIM_IN, RIM_FREE_M, RIM_FINGER_HALF, HANDLE_EXCL_DEG = 16, 0.012, 0.06, 0.02, 40.0   # rim candidates [dd]
RIM_EDGE_M, RIM_MIN_PTS, HAND_CLEAR_M = 0.01, 3, 0.10   # [dd] look obstacles: beyond the mask edge, >= 3 points, not the hand
LIFT_M, LIFT_SLACK = 0.03, 0.005   # grasp_topdown lift + the servo's 0.004 reach tol, so a reached lift shows L
SLIDE_CONTACT = 0.01            # [dd] push_slide: fingers this far behind the plate's measured trailing edge
SLIDE_MIN_Z = 0.008             # [robot] fingertip clearance above the plate's support while sliding
ZONE_STOP_M = 0.01              # [dd] push_slide / plate_in_zone stop margin inside the measured zone
# Reach-aware place: the carry clearance of carry_z (held bottom 0.03 above an obstacle top), the set_down
# pre-descent height above the support (z_contact 0.002 + 0.05) and the carry cap (home_z + 0.20) as named numbers [dd]
CARRY_CLEAR, PRE_DESCENT_DZ, CARRY_CAP_DZ = 0.03, 0.052, 0.20
# [robot] the open finger separation (0.078-0.080) and the rim grasp depth of a bowl / mug wall: the grip site RIM_PAD below
# the rim top, half the 0.03 m grip-site-to-palm distance (the pads straddle the wall, the palm stays above the rim)
GRIPPER_OPEN_M, RIM_PAD = 0.078, 0.015
# [robot] Panda joint ranges (rad; Franka spec), evidence only (joint margins logged at a stalled approach)
PANDA_Q_LIMITS = ((-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698), (-2.8973, 2.8973),
                  (-0.0175, 3.7525), (-2.8973, 2.8973))


# ---------------------------------------------------------------------------------------------------------------- helpers

class _Run:
    """Step counter + evidence of one primitive run."""

    def __init__(self, ctx: MethodContext, name: str):
        self.ctx, self.name, self.t0, self.ev = ctx, name, ctx.robot.env_steps, {}

    def out(self, ok: bool, stop: str, **ev) -> PrimResult:
        self.ev.update(ev)
        if stop == "start_unreachable":             # diagnostics: where the arm stands when it cannot get there
            q = getattr(self.ctx.robot, "joints", None)
            self.ev["q"] = None if q is None else [round(float(x), 3) for x in q]
        return PrimResult(self.name, bool(ok), stop, int(self.ctx.robot.env_steps - self.t0), to_jsonable(self.ev))


def _heading(v) -> float:
    return math.atan2(float(v[1]), float(v[0]))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _lat(f: np.ndarray) -> np.ndarray:
    return np.array([-f[1], f[0]])          # z x front


def _xyz(xy, z) -> np.ndarray:
    return np.array([float(xy[0]), float(xy[1]), float(z)])


def _vec(v, n: int) -> np.ndarray | None:
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return a[:n].copy() if len(a) >= n and np.all(np.isfinite(a[:n])) else None


def _front(fx: FixtureModel) -> np.ndarray | None:
    return None if fx.front is None else _unit(fx.front)


def _part_normal(fx: FixtureModel, part: str) -> np.ndarray | None:
    """Measured outward normal of a part's face (P: extra "face_normal"), else the fixture's measured front."""
    ps = fx.parts.get(part)
    n = _vec(ps.extra.get("face_normal") if ps is not None else None, 2)
    if n is not None and np.linalg.norm(n) > 1e-9:
        return _unit(n)
    return _front(fx)


def _handle(fx: FixtureModel, part: str) -> np.ndarray:
    """Measured handle centre of a drawer part (extra "handle", else its ref_point)."""
    ps = fx.parts[part]
    h = _vec(ps.extra.get("handle"), 3)
    return h if h is not None else np.asarray(ps.ref_point, dtype=np.float64).copy()


def _extension(ps) -> float | None:
    e = ps.extra.get("extension")
    if e is None and ps.joint is not None:
        e = -float(ps.joint)
    return None if e is None else float(e)


def _wrist(tilt: float, yaw: float, az: float | None = None) -> Rotation:
    return geometry.rot_from_tilt_yaw_az(tilt, yaw, az)


def _nearest_twin(rot: Rotation, ref: Rotation) -> Rotation:
    """rot or rot turned pi about its own approach axis (the same open gripper), whichever is nearer to `ref`."""
    twin = rot * Rotation.from_euler("z", math.pi)
    return min((rot, twin), key=lambda r: float((r * ref.inv()).magnitude()))


def _yaw_near(h: float, ref: float = 0.0) -> float:
    """h or h + pi (gripper twins), whichever is nearer to `ref`."""
    h = geometry.wrap(h)
    return h if abs(geometry.wrap(h - ref)) <= math.pi / 2 else geometry.wrap(h + math.pi)


def _demo_wrist(ctx: MethodContext, target_kind: str, facing: np.ndarray, *, min_tilt_deg: float | None = None,
                max_tilt_deg: float | None = None) -> tuple[Rotation | None, str | None]:
    """The demonstrated operate wrist of the labels whose labels.json target_kind is `target_kind` (contracts.json "operate"
    StartStat: world wrist_quat_xyzw + ref_facing_deg = the demo's measured facing), turned about z by (measured facing -
    demo facing): the demos' wrist relative to the measured face; only wrists whose tilt lies in [min, max] deg (the
    approach the primitive makes); the label with most demos wins. (None, None) without such a contract."""
    labels = (ctx.labels or {}).get("labels", ctx.labels or {}) if isinstance(ctx.labels, dict) else {}
    best = None
    for lab in sorted(labels):
        e = labels[lab]
        if not isinstance(e, dict) or e.get("target_kind") != target_kind:
            continue
        h = (ctx.contracts or {}).get((lab, "operate"))
        q = getattr(h, "wrist_quat_xyzw", None)
        fd = getattr(h, "ref_facing_deg", None)
        if q is None or fd is None:
            continue
        tilt = math.degrees(geometry.tilt_of(Rotation.from_quat(np.asarray(q, dtype=np.float64)).as_matrix()))
        if (min_tilt_deg is not None and tilt < min_tilt_deg) or (max_tilt_deg is not None and tilt > max_tilt_deg):
            continue
        if best is None or int(getattr(h, "n", 0)) > int(getattr(best[0], "n", 0)):
            best = (h, lab)
    if best is None:
        return None, None
    h, lab = best
    dz = _heading(facing) - math.radians(float(h.ref_facing_deg))
    return Rotation.from_euler("z", dz) * Rotation.from_quat(np.asarray(h.wrist_quat_xyzw, dtype=np.float64)), lab


def _size_model(ctx: MethodContext, iid: int):
    """What perception.measure takes as `cls`: Registry.size_model(iid) when present, else the class prior."""
    f = getattr(ctx.reg, "size_model", None)
    if callable(f):
        try:
            return f(int(iid))
        except (KeyError, TypeError, ValueError):
            return None
    return ctx.classes.get(ctx.reg.get(iid).cls)


def _height(ctx: MethodContext, iid: int) -> float | None:
    """Measured standing height: Registry.height, else the stored measurement, else the class prior's measured median."""
    f = getattr(ctx.reg, "height", None)
    if callable(f):
        try:
            h = f(int(iid))
            if h is not None:
                return float(h)
        except (KeyError, TypeError, ValueError):
            pass
    inst = ctx.reg.get(iid)
    if inst.meas is not None and not inst.meas.lying:
        return float(inst.meas.top_z - inst.meas.bottom_z)
    size = getattr(ctx.classes.get(inst.cls), "size", None)
    return float(size[2]) if size else None


def _hang(ctx: MethodContext, iid: int) -> float:
    """eef z - held object's bottom: the registry's measured hang, else the measured height (the object cannot hang lower
    than its full height below the fingers [phys]), else 0.15 [dd]."""
    inst = ctx.reg.get(iid)
    if inst.hang is not None:
        return float(inst.hang)
    h = _height(ctx, iid)
    return float(h) if h is not None else 0.15


def _radius(ctx: MethodContext, iid: int) -> float:
    """Object horizontal radius 0.5 * max(measured footprint); the class prior's measured size; else 0.05 [dd]."""
    inst = ctx.reg.get(iid)
    if inst.meas is not None:
        return 0.5 * float(max(inst.meas.extents))
    size = getattr(ctx.classes.get(inst.cls), "size", None)
    return 0.5 * float(max(size[0], size[1])) if size else 0.05


def _holds(ctx: MethodContext, iid: int) -> bool:
    """iid is the registry's HELD instance. held() names the live ID; a step may still carry an ID that a same_as merge made
    an alias of it, so the comparison goes through get(iid).id."""
    h = ctx.reg.held()
    try:
        return h is not None and ctx.reg.get(iid).id == h
    except (KeyError, TypeError, ValueError):
        return False


def _off(ctx: MethodContext, iid: int) -> np.ndarray:
    o = ctx.reg.get(iid).held_offset_xy
    return np.zeros(2) if o is None else np.asarray(o, dtype=np.float64)[:2].copy()


def _maybe_dropped(ctx: MethodContext, iid: int) -> bool:
    """hand.open or maybe_empty (HandState) while holding iid: a suspicion only (DROPPED)."""
    robot, inst = ctx.robot, ctx.reg.get(iid)
    w = float(robot.gripper_width)
    if w >= config.OPEN_W:
        return True
    ew = config.empty_w(ctx.classes.get(inst.cls))
    ws = list(getattr(robot, "width_hist", ()))[-2:] or [w]
    return all(x <= ew for x in ws) and (inst.hold_w is None or w < inst.hold_w - 0.002)


def _blocked(width: float, cls) -> bool:
    return config.empty_w(cls) < width < config.OPEN_W


def _joints(robot) -> dict:
    """robot0_joint_pos (one raw_obs read) and each joint's margin to its Panda limit, for the evidence of a stalled approach
    (a joint-7 stop was inferred, never logged); {} when unreadable."""
    try:
        q = np.asarray(robot.safe_raw_obs()["robot0_joint_pos"], dtype=np.float64).reshape(-1)[:7]
    except (AttributeError, KeyError, TypeError, ValueError):
        return {}
    lo, hi = np.asarray(PANDA_Q_LIMITS, dtype=np.float64).T
    return {"q": q, "q_margin": np.minimum(q - lo, hi - q)}


def _approach_twins(ctx: MethodContext, xyz, rot: Rotation, *, pre) -> tuple[bool, dict, Rotation]:
    """_approach with `rot` = the wrist twin nearest the HOME wrist (joint 7 mid-range); when the orientation is reached but
    the position stalled (a joint at its limit), back to `pre`, the home wrist, and the other twin. Returns (reached,
    evidence incl. joint positions at a stall, the wrist used)."""
    robot = ctx.robot
    ok, ev = _approach(ctx, xyz, rot, pre=pre)
    if ok or robot.done:
        return ok, ev, rot
    ev.update(_joints(robot))
    if not (ev["approach_ori_deg"] <= REACH_TOL_DEG and ev["approach_err_m"] > REACH_TOL_M):
        return ok, ev, rot
    twin = rot * Rotation.from_euler("z", math.pi)
    back = np.asarray(xyz, dtype=np.float64) + np.array([0.0, 0.0, 0.06]) if pre is None else np.asarray(pre, dtype=np.float64)
    motion.servo(robot, back, gripper=-1.0)
    if not robot.done:
        motion.orient(robot, robot.home_rot, gripper=-1.0)
    ok2, ev2 = _approach(ctx, xyz, twin, pre=pre)
    if not ok2:
        ev2.update(_joints(robot))
    return ok2, {**ev2, "twin_retry": ev}, twin


def _approach(ctx: MethodContext, xyz, rot: Rotation, *, pre=None, gripper: float = -1.0) -> tuple[bool, dict]:
    """Own approach of a primitive: travel (free hand) to `pre` (default xyz), orient, final servo to xyz."""
    robot = ctx.robot
    xyz = np.asarray(xyz, dtype=np.float64)
    pre = xyz if pre is None else np.asarray(pre, dtype=np.float64)
    motion.travel(robot, pre, holding=False, safe_z=ctx.perc.safe_z)
    if not robot.done:
        motion.orient(robot, rot, gripper=gripper)
    s = motion.servo(robot, xyz, rot=rot, gripper=gripper, vmax=APPROACH_VMAX)
    ok = s.err_m <= REACH_TOL_M and s.ori_err_deg <= REACH_TOL_DEG
    return ok, {"approach_err_m": s.err_m, "approach_ori_deg": s.ori_err_deg, "pre": pre}


def _rise(robot, dz: float, *, gripper: float = -1.0, max_steps: int = 60):
    p = np.asarray(robot.eef_pos, dtype=np.float64)
    return motion.servo(robot, p + np.array([0.0, 0.0, dz]), gripper=gripper, max_steps=max_steps)


def _seat(robot, dir_fn, rot: Rotation, gripper: float, n: int = SEAT_STEPS) -> None:
    """n steps pushing on along dir_fn(eef_xy) after a stall (0.02 m goal per step, z held, rot servoed)."""
    for _ in range(n):
        if robot.done:
            return
        a = np.zeros(7)
        a[:2] = np.clip(_unit(dir_fn(np.asarray(robot.eef_pos, dtype=np.float64)[:2])) * 0.02 / config.POS_UNIT, -1.0, 1.0)
        a[3:6] = motion.rot_action(robot, rot)
        a[6] = gripper
        robot.step(a)


# ---------------------------------------------------------------------------------------------------------- carry / place

def carry_z(ctx: MethodContext, iid: int) -> float:
    """Height of every holding travel: max(safe_z, measured scene_top + hang + 0.03), capped at home_z + 0.20."""
    perc = ctx.perc
    z = float(perc.safe_z)
    if perc.scene_top is not None:
        z = max(z, float(perc.scene_top) + _hang(ctx, iid) + CARRY_CLEAR)
    return float(min(z, float(ctx.robot.home_pos[2]) + CARRY_CAP_DZ))


def _live_ids(reg) -> list[int]:
    """Registry.ids() (live IDs, aliases excluded); a registry stand-in without it: its iteration, else none."""
    ids = getattr(reg, "ids", None)
    if callable(ids):
        return list(ids())
    try:
        return [int(i.id) for i in reg]
    except TypeError:
        return []


def _part_points(fx: FixtureModel) -> tuple[list[np.ndarray], float]:
    """xy points of a fixture's measured BODY parts (support / opening polygons and their ref points; never a drawer,
    door or knob: an opened drawer or door protrudes from the body and is where the hand must go, as the class box of
    the closed body never counted it) and the highest measured part level (z, rim_z, ref point z)."""
    pts, top = [], -np.inf
    for name, ps in fx.parts.items():
        if name.endswith("_drawer") or name in ("door", "knob"):
            continue
        for key in ("polygon",):
            p = ps.extra.get(key)
            a = None if p is None else np.asarray(p, dtype=np.float64)
            if a is not None and a.ndim == 2 and a.shape[1] >= 2 and len(a):
                a = a[:, :2]
                pts.append(a[np.isfinite(a).all(axis=1)])
        r = np.asarray(ps.ref_point, dtype=np.float64).reshape(-1)
        if len(r) >= 3 and np.all(np.isfinite(r[:3])):
            pts.append(r[None, :2])
            top = max(top, float(r[2]))
        for key in ("z", "rim_z"):
            v = ps.extra.get(key)
            if v is not None and math.isfinite(float(v)):
                top = max(top, float(v))
    return pts, top


def obstacle_boxes(ctx: MethodContext, iid: int) -> list[tuple]:
    """(centre_xy, R (2x2), half_xy, top_z, sigma_xy, id, kind "fixture" | "measured", sigma_yaw) of every registered
    instance except iid (the held one), all MEASURED: a fitted fixture as the min-area box of its measured footprint (its
    instance measurement's box joined with its measured part polygons / points), top = the highest of its measured top and
    its parts' levels; every other measured instance as its measured box (centre, extents, yaw, top_z). No class box."""
    reg, out = ctx.reg, []
    me = reg.get(iid).id
    for j in _live_ids(reg):
        inst = reg.get(j)
        if inst.id == me:
            continue
        m, fx = inst.meas, inst.fixture
        mtop = float(m.top_z) if m is not None else -np.inf
        if fx is not None:
            pts, ptop = _part_points(fx)
            if m is not None:
                yaw = 0.0 if m.yaw is None else float(m.yaw)
                R = geometry.rotz(yaw)[:2, :2]
                h = 0.5 * np.asarray(m.extents, dtype=np.float64)[:2]
                pts.append(np.asarray(m.centre_xy, dtype=np.float64)[:2] + np.array(
                    [[sx * h[0], sy * h[1]] for sx in (-1, 1) for sy in (-1, 1)]) @ R.T)
            if pts:
                P = np.concatenate(pts)
                c, a, (L, W) = geometry.min_area_rect(P)
                out.append((np.asarray(c, dtype=np.float64), geometry.rotz(a)[:2, :2], np.array([L / 2, W / 2]),
                            max(mtop, ptop), float(fx.sigma_xy), inst.id, "fixture", float(fx.sigma_yaw)))
            continue
        if m is not None:
            yaw = 0.0 if m.yaw is None else float(m.yaw)
            out.append((np.asarray(m.centre_xy, dtype=np.float64)[:2], geometry.rotz(yaw)[:2, :2],
                        0.5 * np.asarray(m.extents, dtype=np.float64)[:2], mtop, float(m.sigma_xy), inst.id, "measured", 0.0))
    return out


def _seg_box_dist(a, b, c, R, h) -> float:
    """Distance (xy) from the segment a-b to the box (centre c, axes R, half sizes h); 0 when they intersect."""
    A, B = R.T @ (np.asarray(a, dtype=np.float64)[:2] - c), R.T @ (np.asarray(b, dtype=np.float64)[:2] - c)
    d = B - A
    t0, t1 = 0.0, 1.0                                     # Liang-Barsky clip of the segment to the box
    for k in range(2):
        if abs(d[k]) < 1e-12:
            if abs(A[k]) > h[k]:
                t0, t1 = 1.0, 0.0
                break
            continue
        u, v = (-h[k] - A[k]) / d[k], (h[k] - A[k]) / d[k]
        t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
    if t0 <= t1:
        return 0.0

    def pt_seg(p):
        L2 = float(d @ d)
        t = 0.0 if L2 < 1e-12 else float(np.clip((p - A) @ d / L2, 0.0, 1.0))
        return float(np.linalg.norm(A + t * d - p))

    corners = [np.array([sx * h[0], sy * h[1]]) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    return min(float(np.linalg.norm(np.maximum(np.abs(A) - h, 0.0))), float(np.linalg.norm(np.maximum(np.abs(B) - h, 0.0))),
               *(pt_seg(k) for k in corners))


def _path_top(ctx: MethodContext, iid: int, a_xy, b_xy) -> tuple[float | None, list[int]]:
    """Highest top among the registered obstacles ON the held object's path a -> b (object xy): a footprint of
    obstacle_boxes within the held object's measured radius + the held prediction sigma (registry SIGMA_HELD) + 2 sigma of
    its own estimate of the segment (the swept corridor). (None, []) when nothing lies on the path."""
    r = _radius(ctx, iid) + float(getattr(registry, "SIGMA_HELD", 0.02))
    top, ids = None, []
    for c, R, h, t, s, j, *_ in obstacle_boxes(ctx, iid):
        if _seg_box_dist(a_xy, b_xy, c, R, h) <= r + 2.0 * s:
            top = t if top is None else max(top, t)
            ids.append(int(j))
    return top, sorted(set(ids))


def _path_carry_z(ctx: MethodContext, iid: int, a_xy, b_xy) -> tuple[float, dict]:
    """set_down's carry height on the path a -> b: carry_z(iid), raised to path top + hang + CARRY_CLEAR when an
    obstacle on the path comes within CARRY_CLEAR / 2 of the held bottom at carry_z, capped at home_z + 0.20."""
    cz = carry_z(ctx, iid)
    top, ids = _path_top(ctx, iid, a_xy, b_xy)
    ev = {"path_top": top, "path_ids": ids, "carry_z0": cz}
    if top is not None:
        hang = _hang(ctx, iid)
        if top + hang + 0.5 * CARRY_CLEAR > cz:
            cz = max(cz, min(top + hang + CARRY_CLEAR, float(ctx.robot.home_pos[2]) + CARRY_CAP_DZ))
            ev["raised"] = True
    return float(cz), ev


def _shift_budget(ctx: MethodContext, iid: int, spot: np.ndarray, region: Region) -> float:
    """How far the spot may move toward the robot base and the object still count as placed ("low"): a disc region only,
    its acceptance radius - the region's own sigma (the expected placement error) - the spot's offset from the centre, and
    at most the target's measured radius (half[0]) - the object's (the object keeps resting on it); 0 otherwise."""
    if region.kind != "disc" or region.radius is None:
        return 0.0
    b = float(region.radius) - float(region.sigma) - float(np.linalg.norm(spot - np.asarray(region.centre)[:2]))
    if region.half is not None and float(region.half[0]) > 0:
        b = min(b, float(region.half[0]) - _radius(ctx, iid))
    return max(0.0, b)


def _servo_line(robot, xyz, *, max_steps: int = HOLD_SERVO_STEPS):
    """Holding servo along the straight line to xyz in legs <= MAX_LEG_XY (as motion.travel's across legs), no rise first."""
    tgt = np.asarray(xyz, dtype=np.float64)
    cur = np.asarray(robot.eef_pos, dtype=np.float64)
    n = max(1, math.ceil(float(np.linalg.norm(tgt[:2] - cur[:2])) / config.MAX_LEG_XY))
    for i in range(1, n):
        motion.servo(robot, cur + (tgt - cur) * (i / n), gripper=1.0, vmax=config.HOLD_STEP, tol=motion.WAYPOINT_TOL,
                     settle=1, max_steps=max_steps)
        if robot.done:
            break
    return motion.servo(robot, tgt, gripper=1.0, vmax=config.HOLD_STEP, max_steps=max_steps)


def _low_approach(ctx: MethodContext, iid: int, spot: np.ndarray, off: np.ndarray, hang: float, support: float,
                  region: Region) -> tuple[bool, dict, np.ndarray]:
    """set_down's "low" fallback, run only after the carry_z travel stopped > TRAVEL_TOL_M short: from where it stopped,
    a straight holding line to (spot + off, z_low), z_low = max(the pre-descent height support + hang + 0.052, the top of
    the registered obstacles on the remaining path + hang + CARRY_CLEAR) (capped home_z + 0.20): the arm reaches further
    at a lower height. Below z_low it rises first. Still short: the spot moves toward the robot base by at most
    _shift_budget. Returns (reached, evidence, spot)."""
    robot = ctx.robot
    eef = np.asarray(robot.eef_pos, dtype=np.float64)
    top, ids = _path_top(ctx, iid, eef[:2] - off, spot)
    z_low = support + hang + PRE_DESCENT_DZ
    if top is not None:
        z_low = max(z_low, top + hang + CARRY_CLEAR)
    z_low = float(min(z_low, float(robot.home_pos[2]) + CARRY_CAP_DZ))
    ev: dict = {"from": eef, "z_low": z_low, "path_top": top, "path_ids": ids}
    if eef[2] < z_low - motion.WAYPOINT_TOL:
        motion.servo(robot, _xyz(eef[:2], z_low), gripper=1.0, vmax=config.HOLD_STEP, max_steps=HOLD_SERVO_STEPS)
    s = _servo_line(robot, _xyz(spot + off, z_low))
    ev["err_m"] = s.err_m
    if s.err_m > TRAVEL_TOL_M and not robot.done:
        budget = _shift_budget(ctx, iid, spot, region)
        need = float(np.linalg.norm(spot + off - np.asarray(robot.eef_pos, dtype=np.float64)[:2]))
        sh = min(budget, need)
        ev["shift_budget_m"] = budget
        if sh > 0.002:
            spot = spot + sh * _unit(np.asarray(robot.robot_base, dtype=np.float64)[:2] - spot)
            s = motion.servo(robot, _xyz(spot + off, z_low), gripper=1.0, vmax=config.HOLD_STEP, max_steps=HOLD_SERVO_STEPS)
            ev.update(shift_m=sh, spot=spot, err_m=s.err_m)
    return s.err_m <= TRAVEL_TOL_M, ev, spot


def carry_up(ctx: MethodContext, iid: int) -> PrimResult:
    """Travel holding to carry_z(iid) above the current xy, nothing else (no lift, no set_held); hand.open during the travel ->
    "dropped" (a suspicion the caller confirms)."""
    run, robot = _Run(ctx, "carry_up"), ctx.robot
    cz = carry_z(ctx, iid)
    z, mv = float(robot.eef_pos[2]), None
    while True:                                  # in legs; the rise ends where the elbow is about to lock straight
        q = getattr(robot, "elbow", None)
        if q is not None and float(q) >= config.ELBOW_STRAIGHT and z < cz:
            config.rule("carry_up", z=round(z, 3), carry_z=round(cz, 3))
            ev = {"carry_z": cz, "err_m": 0.0, "width": robot.gripper_width}
            return run.out(False, "dropped", **ev) if _maybe_dropped(ctx, iid) else run.out(True, "reach_limit", **ev)
        z = min(z + config.CARRY_RISE_LEG, cz) if q is not None else cz
        mv = motion.travel(robot, _xyz(robot.eef_pos, z), holding=True, safe_z=z)
        if not mv.ok or z >= cz:
            break
    ev = {"carry_z": cz, "err_m": mv.err_m, "width": robot.gripper_width}
    if _maybe_dropped(ctx, iid):
        return run.out(False, "dropped", **ev)
    return run.out(mv.ok, mv.stopped_by, **ev)


def _in_fingers(ctx: MethodContext, iid: int, off: np.ndarray, hang: float, region: Region) -> tuple[bool, dict]:
    """Cheap look after a "hand_empty" descent stop: the object is still between the fingers when it is seen where the
    hand holds it (xy within 0.03 m of eef - off, bottom at most 0.015 m below eef - hang [dd]); else resting below / beside.
    keep = the object and the place target (region.contact_with), the keep rule of a PLACE."""
    robot = ctx.robot
    keep = (iid,) if region.contact_with is None else (iid, int(region.contact_with))
    look = ctx.perc.cheap_look(purpose="set_down:drop_check")
    m = ctx.perc.measure(look, ctx.reg.predict(iid, robot)[0], _size_model(ctx, iid),
                         exclude=ctx.reg.exclude_points(keep=keep))
    if m is None:
        return False, {"drop_look": look.look_id, "drop_seen": False}
    eef = np.asarray(robot.eef_pos, dtype=np.float64)
    dxy = float(np.linalg.norm(np.asarray(m.centre_xy)[:2] - (eef[:2] - off)))
    held = dxy <= 0.03 and m.bottom_z >= eef[2] - hang - 0.015
    return held, {"drop_look": look.look_id, "drop_seen": True, "drop_dxy": dxy, "drop_bottom_z": m.bottom_z}


def swing_turn(off, spot_xy, base, q7: float | None, z: float) -> tuple[float, float] | None:
    """(world turn about +z in rad, stretch after it) that puts the hand on the base's side of a held object whose place
    at `spot_xy` is out of the arm's reach only because the hand holds it on the far side; None when in reach, when joint 7
    cannot make the turn or when it gains too little. A hand-down wrist: joint 7 runs against a world turn."""
    off, spot = np.asarray(off, dtype=np.float64)[:2], np.asarray(spot_xy, dtype=np.float64)[:2]
    b = np.asarray(base, dtype=np.float64)
    s0 = geometry.arm_stretch(np.r_[spot + off, z], b)
    if q7 is None or s0 <= config.REACH_MAX or float(np.linalg.norm(off)) < 1e-6:
        return None
    way = _unit(b[:2] - spot)
    th = math.atan2(way[1], way[0]) - math.atan2(off[1], off[0])
    th = (th + math.pi) % (2.0 * math.pi) - math.pi
    fits = [t for t in (th, th - 2.0 * math.pi, th + 2.0 * math.pi) if abs(float(q7) - t) <= config.WRIST_LIMIT]
    if not fits:
        return None
    th = min(fits, key=abs)
    s1 = geometry.arm_stretch(np.r_[spot + rot2(off, th), z], b)
    return (th, s1) if s1 <= s0 - config.SWING_MIN_GAIN else None


def rot2(v, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _swing_held(ctx: MethodContext, iid: int, spot: np.ndarray, off: np.ndarray, z: float, carry: float, ev: dict) -> np.ndarray:
    """When swing_turn asks for it, back the arm off the edge of its reach, turn the wrist there at the carry height (the
    held object swings around the tool axis) and turn the registry's held offset with it (set_down re-measures it before the
    descent). The new offset, or `off`."""
    robot = ctx.robot
    t = swing_turn(off, spot, robot.robot_base, getattr(robot, "wrist_joint", None), z)
    if t is None:
        return off
    th, s1 = t
    config.rule("swing", turn=round(th, 3), off=[round(float(x), 3) for x in off], stretch=round(s1, 3))
    eef = np.asarray(robot.eef_pos, dtype=np.float64)
    back = eef[:2] + _unit(np.asarray(robot.robot_base, dtype=np.float64)[:2] - eef[:2]) * SWING_BACK_M
    motion.travel(robot, _xyz(back, carry), holding=True, safe_z=carry)
    if robot.done or _maybe_dropped(ctx, iid):
        return off
    motion.turn_wrist(robot, -th, gripper=1.0)
    new = ctx.reg.turn_held(iid, th)
    ev.update(swing={"turn": th, "stretch": s1, "off": new})
    return new


def set_down(ctx: MethodContext, iid: int, spot_xy: np.ndarray, region: Region, *, reason: str = "place",
             container: tuple[int, str] | None = None) -> PrimResult:
    """Holding iid: travel to (spot + held offset, carry_z), guarded servo to the MEASURED support + hang + 0.052 (stops where
    the held object meets something), measure_held + refresh_held (re-servo xy if > 0.008 m), descend_until_contact
    ("hand_empty" -> cheap look: "dropped" or continue; never open in free air), release(reason), rise 0.08,
    set_released at (eef - offset, support) (origin = bottom centre; container = (fixture id, part))."""
    run, robot, reg = _Run(ctx, "set_down"), ctx.robot, ctx.reg
    if not _holds(ctx, iid):
        return run.out(False, "not_held", held=reg.held())
    if _maybe_dropped(ctx, iid):                # hand.open (or shut on nothing): the caller confirms a drop
        return run.out(False, "dropped", width=robot.gripper_width)
    inst = reg.get(iid)
    cls = ctx.classes.get(inst.cls)
    spot = np.asarray(spot_xy, dtype=np.float64)[:2]
    support = float(region.support_top_z) if region.support_top_z is not None else float(region.centre[2])
    off, hang = _off(ctx, iid), _hang(ctx, iid)
    run.ev.update(spot=spot, support_z=support, reason=reason, off0=off, hang0=hang, region_source=region.source)
    if region.support_top_z is None:
        run.ev["support_fallback"] = "region_centre"
    cz, cev = _path_carry_z(ctx, iid, np.asarray(robot.eef_pos, dtype=np.float64)[:2] - off, spot)
    run.ev.update(carry=cev)
    off = _swing_held(ctx, iid, spot, off, support + hang + PRE_DESCENT_DZ, cz, run.ev)
    if robot.done:
        return run.out(False, "done")
    tgt = spot + off
    mv = motion.travel(robot, _xyz(tgt, cz), holding=True, safe_z=cz)
    if robot.done:
        return run.out(False, "done")
    if _maybe_dropped(ctx, iid):
        return run.out(False, "dropped", width=robot.gripper_width)
    if mv.err_m > TRAVEL_TOL_M:
        ok, lev, spot = _low_approach(ctx, iid, spot, off, hang, support, region)
        run.ev.update(low=lev, travel_err_m=mv.err_m)
        if robot.done:
            return run.out(False, "done")
        if _maybe_dropped(ctx, iid):
            return run.out(False, "dropped", width=robot.gripper_width)
        if not ok:
            return run.out(False, "start_unreachable")
        tgt = spot + off
    # the move to the pre-descent pose is guarded: it stops where the held object meets something
    pre = motion.servo_guarded(robot, _xyz(tgt, support + hang + PRE_DESCENT_DZ), gripper=1.0, vmax=config.HOLD_STEP,
                               max_steps=HOLD_SERVO_STEPS)
    pre_contact = pre.stopped_by == "stall" and pre.err_m > motion.WAYPOINT_TOL
    if pre_contact:
        run.ev["pre_contact"] = {"err_m": pre.err_m, "z": float(robot.eef_pos[2])}
    if robot.done:
        return run.out(False, "done")
    if _maybe_dropped(ctx, iid):
        return run.out(False, "dropped", width=robot.gripper_width)
    # in-hand re-measure at the pre-descent pose (refresh_held): replaces the dead-reckoned offset
    look = ctx.perc.look(Camera.AGENT, 1024, purpose="set_down:held")
    eef = np.asarray(robot.eef_pos, dtype=np.float64)
    m = ctx.perc.measure_held(look, inst, _size_model(ctx, iid), pred_origin=reg.predict(iid, robot)[0],
                              exclude=reg.exclude_points(keep=(iid,), near_xy=eef[:2], r=0.20))
    run.ev["held_look"] = look.look_id
    if m is not None:
        run.ev["held_residual"] = reg.refresh_held(iid, m, eef=eef, env_step=robot.env_steps)
    off, hang = _off(ctx, iid), _hang(ctx, iid)
    z_contact = support + hang + 0.002
    floor = region.floor_z if region.floor_z is not None else support - 0.01
    if float(np.linalg.norm(spot + off - tgt)) > 0.008 and not pre_contact:   # no lateral drag of an object in contact
        tgt = spot + off
        motion.servo(robot, _xyz(tgt, robot.eef_pos[2]), gripper=1.0, vmax=config.HOLD_STEP, max_steps=HOLD_SERVO_STEPS)
        run.ev["xy_corrected"] = True
    z0 = float(robot.eef_pos[2])
    c = motion.descend_until_contact(robot, tgt, z_contact=z_contact, z_floor=floor + hang, gripper=1.0, rot=None,
                                     hold_w=reg.get(iid).hold_w, empty_w=config.empty_w(cls))
    run.ev.update(stopped_by=c.stopped_by, z_contact=z_contact, contact_err_m=c.z - z_contact, off=off, hang=hang,
                  descent_m=z0 - c.z, z_floor=floor + hang)
    if c.stopped_by == "done" or robot.done:
        return run.out(False, "done")
    if c.stopped_by == "hand_empty":
        held, ev = _in_fingers(ctx, iid, off, hang, region)
        run.ev.update(ev)
        if not held:
            return run.out(False, "dropped")
        run.ev["stopped_by"] = "stall"          # still between the fingers: continue as a contact
    elif c.stopped_by not in ("stall", "width_change", "floor"):
        return run.out(False, "no_contact")     # never open in free air ([api])
    rel = motion.release(robot, reason=reason)
    eef = np.asarray(robot.eef_pos, dtype=np.float64)
    # let go inside a container part, the object rests on its measured floor (support), not where the hand
    # stopped: a stall above the floor would leave the
    # estimate too high; registry.predict(IN_FIXTURE) uses it (insert_enclosed already stores the floor)
    z_rel = support if container else eef[2] - hang
    reg.set_released(iid, est_origin=_xyz(eef[:2] - off, z_rel), sigma=0.02,
                     container_id=container[0] if container else None, env_step=robot.env_steps,
                     container_part=container[1] if container else None)
    if not robot.done:
        _rise(robot, RISE_M)
    return run.out(True, "released", release_ok=rel.ok, release_xyz=eef, container=list(container) if container else None)


def put_back(ctx: MethodContext, iid: int, *, avoid: TargetRef | None = None) -> PrimResult:
    """set_down (reason "put_back") at d = ctx.reg.put_back_origin(iid, avoid, ...) (a bottom centre; None ->
    pre_grasp_origin, evidence no_spot) on a disc Region at d; done once released."""
    reg, robot = ctx.reg, ctx.robot
    ev: dict = {"avoid": None if avoid is None else {"id": avoid.id, "part": avoid.part}}
    d = reg.put_back_origin(iid, avoid, robot_base=robot.robot_base, table_z=ctx.perc.table_z)
    if d is None:
        d = reg.pre_grasp_origin(iid)
        ev["no_spot"] = True
    if d is None:                               # no RESTING history either: straight down where it is held, onto the table
        p = reg.predict(iid, robot)[0]
        d = _xyz(p, ctx.perc.table_z if ctx.perc.table_z is not None else p[2])
        ev["no_origin"] = True
    d = np.asarray(d, dtype=np.float64)
    sup = float(d[2])
    region = Region(kind="disc", centre=d.copy(), R=np.eye(3), half=np.array([0.05, 0.05, 0.0]), z_window=None, radius=0.05,
                    support_top_z=sup, floor_z=sup - 0.01, contact_with=None, sigma=0.02, source="fallback:put_back")
    r = set_down(ctx, iid, d[:2], region, reason="put_back")
    return PrimResult("put_back", r.ok_mech, r.stopped_by, r.steps, to_jsonable({**r.evidence, **ev, "dest": d}))


# ---------------------------------------------------------------------------------------------------------- enclosed insert

def _footprint(ctx: MethodContext, iid: int) -> tuple[float, float]:
    """Measured footprint (long, short) of an object; the class prior's measured size; else 0.1 x 0.1 [dd]."""
    inst = ctx.reg.get(iid)
    if inst.meas is not None:
        return float(max(inst.meas.extents)), float(min(inst.meas.extents))
    size = getattr(ctx.classes.get(inst.cls), "size", None)
    return (float(max(size[0], size[1])), float(min(size[0], size[1]))) if size else (0.1, 0.1)


def _box_room(region: Region, foot: tuple[float, float]) -> tuple[bool, dict]:
    """Does a measured footprint (long, short) fit in the region's measured opening box (long side along its long side,
    CAVITY_CLEAR each side)? An unmeasured box (half 0) is never refused."""
    h = np.sort(np.asarray(region.half, dtype=np.float64)[:2])[::-1]
    ok = True if float(np.min(h)) <= 0 else bool(foot[0] <= 2 * h[0] - 2 * CAVITY_CLEAR and foot[1] <= 2 * h[1] - 2 * CAVITY_CLEAR)
    return ok, {"opening_half": h, "footprint": list(foot)}


def insert_enclosed(ctx: MethodContext, iid: int, region: Region, fixture: FixtureModel, part: str, *, fixture_id: int) -> PrimResult:
    """Place into an enclosed MEASURED target. Drawer: set_down at the measured cavity centre on its measured floor ("no_room"
    when the object's measured footprint does not fit the cavity or its height exceeds the measured clearance under the
    drawer ceiling, goals.drawer_ceiling); an unmeasured cavity uses the part's interior estimate and lets the descent find
    the floor. Caddy compartment: set_down at the compartment centre (a footprint that does not fit is still set down:
    evidence "fits"). Microwave: a side hold is required
    ("needs_side_grasp"), horizontal guarded insertion along -front at the measured cavity floor, release, back out, rise.
    Released into container (fixture_id, part)."""
    if fixture.kind == "cabinet":
        return _insert_drawer(ctx, iid, region, fixture, part, fixture_id)
    if fixture.kind == "microwave":
        return _insert_microwave(ctx, iid, region, fixture, part, fixture_id)
    if fixture.kind == "caddy":
        # a footprint that does not fit the compartment is still set down (a perch on its walls; the
        # relation decides), never refused here
        ok, ev = _box_room(region, _footprint(ctx, iid))
        sup = region.support_top_z
        r = set_down(ctx, iid, np.asarray(region.centre)[:2], region if sup is not None else dataclasses.replace(
            region, support_top_z=float(region.centre[2])), reason="place", container=(fixture_id, part))
        return PrimResult("insert_enclosed", r.ok_mech, r.stopped_by, r.steps,
                          to_jsonable({**r.evidence, "kind": "caddy", "support_z": sup, "part": part, "fits": ok, **ev}))
    return _Run(ctx, "insert_enclosed").out(False, "no_fixture_model", kind=fixture.kind, part=part)


def _insert_drawer(ctx, iid, region, fixture, part, fixture_id) -> PrimResult:
    run = _Run(ctx, "insert_enclosed")
    ps = fixture.parts.get(part)
    if ps is None:
        return run.out(False, "no_fixture_model", part=part)
    ok, ev = _box_room(region, _footprint(ctx, iid))
    run.ev.update(kind="drawer", part=part, extension=_extension(ps), region_source=region.source, **ev)
    if not ok:
        return run.out(False, "no_room")
    floor = region.support_top_z
    h = _height(ctx, iid)
    ceil = goals.drawer_ceiling(fixture, part)
    if floor is not None and ceil is not None and h is not None:
        run.ev.update(clearance=ceil - floor, height=h)
        if h > ceil - floor + CAVITY_CLEAR:        # taller than the opening: stands in the open drawer, laid down before the close
            config.rule("tall", height=round(h, 3), clearance=round(ceil - floor, 3))
    spot = np.asarray(region.centre, dtype=np.float64)[:2]
    if too_tall(ctx, iid, fixture, part) is not None:
        f = _part_normal(fixture, part)
        size = getattr(ctx.classes.get(ctx.reg.get(iid).cls), "size", None)
        r = 0.5 * float(size[0]) if size else 0.5 * _footprint(ctx, iid)[0]
        if f is not None:
            spot = tall_spot(ps.extra["cavity_polygon"], spot, f, ctx.robot.robot_base, r)
            run.ev.update(tall_spot=spot)
    if floor is None:                              # cavity unseen: descend from the estimate until the floor stalls it
        tz = ctx.perc.table_z if ctx.perc.table_z is not None else float(region.centre[2]) - 0.3
        reg2 = dataclasses.replace(region, support_top_z=float(region.centre[2]), floor_z=float(tz))
    else:
        reg2 = region
    r = set_down(ctx, iid, spot, reg2, reason="place", container=(fixture_id, part))
    return PrimResult("insert_enclosed", r.ok_mech, r.stopped_by, r.steps, to_jsonable({**r.evidence, **run.ev}))


def _insert_microwave(ctx, iid, region, fixture, part, fixture_id) -> PrimResult:
    run, robot, reg = _Run(ctx, "insert_enclosed"), ctx.robot, ctx.reg
    f = _front(fixture) if _front(fixture) is not None else _part_normal(fixture, part)
    if f is None:
        return run.out(False, "facing_unknown", part=part)
    if not _holds(ctx, iid):
        return run.out(False, "not_held", held=reg.held())
    tilt = math.degrees(geometry.tilt_of(robot.eef_rot.as_matrix()))
    run.ev.update(kind="microwave", part=part, tilt_deg=tilt, region_source=region.source)
    if tilt < SIDE_HOLD_TILT_DEG:
        return run.out(False, "needs_side_grasp")
    floor = region.support_top_z
    h_box = np.asarray(region.half, dtype=np.float64)[:2]
    if floor is None or float(np.min(h_box)) <= 0:
        return run.out(False, "no_fixture_model")
    r_obj, hang = _radius(ctx, iid), _hang(ctx, iid)
    h_obj = _height(ctx, iid)
    roof = goals._pf(fixture.parts.get(part), "ceiling_z")           # the measured cavity roof; else the body top (outer
    if roof is None:                                                  # roof: an upper bound only) -- never the opening's
        roof = goals._pf(fixture.parts.get("top"), "z")               # lower rim

    lat = _lat(f)
    R2 = np.asarray(region.R, dtype=np.float64)[:2, :2]
    yaw = math.atan2(R2[1, 0], R2[0, 0])
    d_al = goals._half_along(2 * h_box, yaw, f)              # cavity half depth along the front normal
    d_lat = goals._half_along(2 * h_box, yaw, lat)
    run.ev.update(cavity_half_depth=d_al, cavity_half_width=d_lat, r_obj=r_obj, roof=roof, floor=floor)
    if d_al - CAVITY_CLEAR < r_obj or d_lat - CAVITY_CLEAR < r_obj:
        return run.out(False, "no_room")
    if roof is not None and h_obj is not None and floor + h_obj + 2 * CAVITY_CLEAR > roof:
        return run.out(False, "no_room")
    c = np.asarray(region.centre, dtype=np.float64)[:2]
    off = _off(ctx, iid)
    # object centre target: the cavity centre; start: the object centre (d_al + r_obj + 0.03) outside the cavity centre
    obj_start = c + f * (d_al + r_obj + 0.03)
    z = floor + hang + CAVITY_CLEAR
    start = _xyz(obj_start + off, z)
    push = float((obj_start - c) @ f)
    run.ev.update(start=start, push_m=push, off=off)
    mv = motion.travel(robot, start, holding=True, safe_z=carry_z(ctx, iid))
    if robot.done:
        return run.out(False, "done")
    if _maybe_dropped(ctx, iid):
        return run.out(False, "dropped")
    if mv.err_m > TRAVEL_TOL_M:
        return run.out(False, "start_unreachable", travel_err_m=mv.err_m)
    p = motion.push_along(robot, start[:2], -f, push, z=start[2], rot=robot.eef_rot, gripper=1.0)
    run.ev.update(push_stop=p.stopped_by, pushed_m=p.travelled)
    if robot.done:
        return run.out(False, "done")
    if _maybe_dropped(ctx, iid):
        return run.out(False, "dropped")
    rel = motion.release(robot, reason="place")
    eef = np.asarray(robot.eef_pos, dtype=np.float64)
    reg.set_released(iid, est_origin=_xyz(eef[:2] - off, floor), sigma=0.02, container_id=fixture_id,
                     env_step=robot.env_steps, container_part=part)
    if not robot.done:
        q = np.asarray(robot.eef_pos, dtype=np.float64)
        motion.push_along(robot, q[:2], f, float(p.travelled) + OUT_EXTRA, z=q[2], rot=robot.eef_rot, gripper=-1.0)
    if not robot.done:
        _rise(robot, 0.10)
    return run.out(True, "released", release_ok=rel.ok, release_xyz=eef, container=[fixture_id, part])


# ---------------------------------------------------------------------------------------------------------- top-down grasp

def _object_points(ctx: MethodContext, look: Look, pred: np.ndarray, height: float | None, size: float | None,
                   support: float, exclude: list) -> tuple[np.ndarray, np.ndarray | None]:
    """World points of the instance under a point prompt at its predicted top (pred = bottom centre + measured height),
    above its support, minus the other instances' stored footprints within 1.5 cm (as `measure`); and its mask."""
    h = float(height) if height is not None else 0.15
    top = pred + np.array([0.0, 0.0, h if height is not None else 0.0])
    rc = ctx.perc.nearest_pixel(look, top, height=h)
    mk = None if rc is None else ctx.perc.point_mask(look, rc)
    if mk is None:
        return np.zeros((0, 3)), None
    mask = np.asarray(mk.mask, dtype=bool)
    pts = np.asarray(look.world, dtype=np.float64)[mask]
    pts = pts[np.isfinite(pts).all(1)]
    gate = 0.6 * float(size) if size is not None else 0.15
    pts = pts[(np.linalg.norm(pts[:, :2] - pred[:2], axis=1) <= gate) & (pts[:, 2] > support + 0.004)]
    ex = [np.asarray(e, dtype=np.float64).reshape(-1, 3) for e in exclude if len(e)]
    if ex and len(pts):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(np.concatenate(ex)).query(pts, k=1)
        pts = pts[d > 0.015]
    return pts, mask


def _look_obstacles(look: Look, mask: np.ndarray, c: np.ndarray, reach: float, support: float, top: float) -> np.ndarray:
    """xy of the look's points that are not the object's (outside its mask), stand above its support (+0.004) and below the
    fingers' path (top + 0.10 [dd]), within `reach` of c; the hand's own points (within 0.10 m of the eef) dropped."""
    W = np.asarray(look.world, dtype=np.float64)
    if W.shape[:2] != mask.shape:
        return np.zeros((0, 2))
    p = W[np.isfinite(W).all(-1) & ~mask]
    p = p[(p[:, 2] > support + 0.004) & (p[:, 2] <= top + 0.10) & (np.linalg.norm(p[:, :2] - c, axis=1) <= reach)]
    p = p[np.linalg.norm(p - np.asarray(look.eef_pos, dtype=np.float64)[:3], axis=1) > HAND_CLEAR_M]
    return p[:, :2]


def _rim_circle(xy: np.ndarray, c0: np.ndarray) -> tuple[np.ndarray, float, np.ndarray | None]:
    """Circle of the body outline (the farthest point of each 10 deg bin; bins reaching > 0.02 m beyond the circle are a
    handle, the elongated part beyond the fitted circle) and the handle direction (None below 10 points beyond R + 0.015)."""
    c, R = np.asarray(c0, dtype=np.float64)[:2], None
    for _ in range(4):
        d = xy - c
        rad, ang = np.linalg.norm(d, axis=1), np.arctan2(d[:, 1], d[:, 0])
        b = ((ang + math.pi) / (2 * math.pi) * 36).astype(int) % 36
        edge = np.array([i[np.argmax(rad[i])] for i in (np.flatnonzero(b == k) for k in np.unique(b))])
        ref = R if R is not None else float(np.median(rad[edge]))
        edge = edge[rad[edge] <= ref + 0.02]
        if len(edge) < 5:
            break
        cc, rr = geometry.circle_fit(xy[edge])
        c, R = np.asarray(cc, dtype=np.float64)[:2], float(rr)
    if R is None:
        return c, float(np.percentile(np.linalg.norm(xy - c, axis=1), 95)), None
    d = xy - c
    far = d[np.linalg.norm(d, axis=1) > R + 0.015]
    return c, R, (_unit(far.mean(0)) if len(far) >= 10 else None)


def grasp_topdown_prepose(ctx: MethodContext, iid: int, variant: int, *, look: Look | None = None) -> StartPose:
    """The one pre-descent pose of grasp_topdown (look None -> own look_from_above, agent 1024 if None; no other motion), all
    from the fresh (else stored) MEASUREMENT: a plate / pan (class prior shape), and a standing open-top bowl / mug whose
    measured footprint is wider than the open gripper - 1 cm (grasp z RIM_PAD under the measured rim top) -> best of 16 rim
    candidates on the measured outline circle, finger axis radial; else the measured top centre, x along the measured long
    axis, grasp z = top - min(0.025, height / 2); xyz = (grasp xy, top_z + 0.06), tilt 0, notes["grasp_z"]. Variant 1: rim
    point rotated 90 deg (centre: wrist + 90 deg, not for a lying object); 2: grasp_z + 0.005."""
    reg, perc = ctx.reg, ctx.perc
    inst = reg.get(iid)
    cls = ctx.classes.get(inst.cls)
    shape = getattr(cls, "shape", None)
    pred = np.asarray(reg.predict(iid, ctx.robot)[0], dtype=np.float64)        # the predicted BOTTOM centre
    h0 = _height(ctx, iid)
    if look is None:
        top0 = inst.meas.top_z if inst.meas is not None else pred[2] + (h0 if h0 is not None else 0.05)
        look = perc.look_from_above(pred[:2], top0, purpose="grasp_topdown")
        if look is None:
            look = perc.look(Camera.AGENT, 1024, purpose="grasp_topdown")
    sup_id = reg.support_of(iid)
    excl = reg.exclude_points(keep=(iid,) if sup_id is None else (iid, sup_id))
    m = perc.measure(look, pred, _size_model(ctx, iid), exclude=excl)
    meas = m if m is not None else inst.meas
    if meas is not None:
        support = float(meas.extra.get("support_z", meas.bottom_z))
        top, centre = float(meas.top_z), np.asarray(meas.centre_xy, dtype=np.float64)[:2]
        ext = (float(meas.extents[0]), float(meas.extents[1]))
    else:
        support = float(pred[2])
        top, centre = support + (h0 if h0 is not None else 0.05), pred[:2].copy()
        size = getattr(cls, "size", None)
        ext = (float(size[0]), float(size[1])) if size else (0.08, 0.08)
    pts, omask = _object_points(ctx, look, pred, top - support, max(ext[0], ext[1], top - support), support, excl)
    lying = bool(meas is not None and meas.lying)
    notes: dict = {"look_id": look.look_id, "n_points": len(pts), "lying": lying, "extents": ext}
    # an open-top body (bowl, mug) wider than the open gripper cannot be straddled by a centre grasp: rim mode, across its
    # wall [robot: GRIPPER_OPEN_M]; a flat dish / pan: rim pinch at its support
    open_top = (shape in ("bowl", "mug") and not lying and float(min(ext)) > GRIPPER_OPEN_M - 0.01) or \
        bool(meas is not None and meas.extra.get("open_top") and not lying and float(min(ext)) > GRIPPER_OPEN_M - 0.01)
    if shape in ("plate", "pan") or open_top:
        if len(pts) >= 30:
            c, R, hdir = _rim_circle(pts[:, :2], centre)
            top = float(np.percentile(pts[:, 2], 95))
        else:
            c, R, hdir = centre, 0.5 * min(ext), None
        hm = meas.extra.get("handle_axis") if meas is not None else None
        if hdir is None and hm is not None:
            hdir = _unit(hm)
        hdir = hdir if shape in ("pan", "mug", "pot") or hm is not None else None    # the handle: no rim candidate near it
        ex = [np.asarray(e, dtype=np.float64).reshape(-1, 3) for e in excl if len(e)]
        obst = np.concatenate(ex)[:, :2] if ex else np.zeros((0, 2))
        lobs = np.zeros((0, 2)) if omask is None else \
            _look_obstacles(look, omask, c, R + RIM_FREE_M + RIM_FINGER_HALF + 0.01, support, top)
        notes["n_look_obstacles"] = len(lobs)
        to_base = _unit(np.asarray(ctx.robot.robot_base, dtype=np.float64)[:2] - c)

        def band(q: np.ndarray, u: np.ndarray, a0: float) -> np.ndarray:
            dq = q - (c + R * u)
            al, ac = dq @ u, np.abs(dq @ _lat(u))
            return (al >= a0) & (al <= RIM_FREE_M) & (ac <= RIM_FINGER_HALF)

        def score(a: float) -> float | None:
            """free space outward of the rim + 0.5 x facing the robot base; None within 40 deg of the handle."""
            u = np.array([math.cos(a), math.sin(a)])
            if hdir is not None and math.degrees(math.acos(float(np.clip(u @ hdir, -1.0, 1.0)))) < HANDLE_EXCL_DEG:
                return None
            free = not band(obst, u, 0.0).any() and int(band(lobs, u, RIM_EDGE_M).sum()) < RIM_MIN_PTS
            return float(free) + 0.5 * float(u @ to_base)

        cands = [(s, a) for a in (2 * math.pi * k / RIM_N for k in range(RIM_N)) if (s := score(a)) is not None]
        a_best = max(cands, key=lambda t: t[0])[1] if cands else 0.0
        if variant == 1:
            rot90 = [(s, a) for a in (a_best + math.pi / 2, a_best - math.pi / 2) if (s := score(a)) is not None]
            a_best = max(rot90, key=lambda t: t[0])[1] if rot90 else a_best
        u = np.array([math.cos(a_best), math.sin(a_best)])
        # a dish / pan: the pads close on the rim at its support (+6 mm); a bowl / mug wall: RIM_PAD below the measured rim
        gxy, gz = c + (R - RIM_IN) * u, (top - RIM_PAD) if open_top else support + 0.006
        yaw = _yaw_near(a_best + math.pi / 2)    # finger axis (eef y) radial -> x heading = radial + 90 deg, twin nearest 0
        mode = "prim:grasp_topdown_rim"
        notes.update(rim_xy=gxy, centre_xy=c, radius=R, rim_deg=math.degrees(geometry.wrap(a_best)),
                     handle_deg=None if hdir is None else math.degrees(_heading(hdir)), open_top=open_top)
    else:
        if meas is None and len(pts) >= 30:
            centre, top = np.median(pts[:, :2], axis=0), float(np.percentile(pts[:, 2], 95))
        gxy, gz = centre, top - min(0.025, max(top - support, 0.0) / 2)
        long_yaw = meas.yaw if meas is not None and meas.yaw is not None else 0.0
        # x along the long axis; variant 1 across it, except for a lying object (across a toppled bottle the 0.08 m
        # opening cannot close)
        yaw = _yaw_near(long_yaw + (math.pi / 2 if variant == 1 and not lying else 0.0))
        mode = "prim:grasp_topdown_centre"
        notes["centre_xy"] = gxy
    if variant == 2:
        gz += 0.005
    notes["grasp_z"] = float(gz)
    return StartPose(xyz=_xyz(gxy, top + 0.06), rot=_wrist(0.0, yaw), gripper=-1.0, approach="above", tol_m=0.006,
                     tol_deg=5.0, mode=mode, variant=variant, notes=to_jsonable(notes))


def grasp_topdown(ctx: MethodContext, iid: int, variant: int) -> PrimResult:
    """p = grasp_topdown_prepose(ctx, iid, variant); travel to p.xyz (above), orient to p.rot, descend to p.notes["grasp_z"],
    close, require blocked, lift 0.03 (+ the servo slack) at HOLD_STEP, require blocked. Evidence z_close (eef z right after
    the close) and lift_m, from which methods.check_grasp measures L."""
    run, robot = _Run(ctx, "grasp_topdown"), ctx.robot
    cls = ctx.classes.get(ctx.reg.get(iid).cls)
    p = grasp_topdown_prepose(ctx, iid, variant)
    run.ev.update(mode=p.mode, prepose=p.xyz, yaw_deg=math.degrees(geometry.yaw_of(p.rot.as_matrix())), **p.notes)
    motion.travel(robot, p.xyz, holding=False, safe_z=ctx.perc.safe_z)
    if not robot.done:
        motion.orient(robot, p.rot, gripper=-1.0)
    s = motion.servo(robot, p.xyz, rot=p.rot, gripper=-1.0, vmax=APPROACH_VMAX)
    run.ev.update(approach_err_m=s.err_m, approach_ori_deg=s.ori_err_deg)
    if robot.done:
        return run.out(False, "done")
    if s.err_m > max(p.tol_m, REACH_TOL_M) or s.ori_err_deg > p.tol_deg + 2:
        return run.out(False, "start_unreachable")
    motion.servo(robot, _xyz(p.xyz, p.notes["grasp_z"]), rot=p.rot, gripper=-1.0, vmax=config.HOLD_STEP, tol=0.003)
    if robot.done:
        return run.out(False, "done")
    w = motion.close_gripper(robot)
    z_close = float(robot.eef_pos[2])           # methods.check_grasp measures L from it (proprio, not assumed)
    run.ev.update(width_close=w, z_close=z_close)
    if not _blocked(w, cls):
        return run.out(False, "closed_on_nothing" if w <= config.empty_w(cls) else "no_close")
    mv = motion.lift(robot, LIFT_M + LIFT_SLACK, holding=True)
    w = float(robot.gripper_width)
    run.ev.update(width_lift=w, lift_m=float(robot.eef_pos[2]) - z_close, lift_stop=mv.stopped_by)
    if robot.done:
        return run.out(False, "done")
    return run.out(True, "grasped") if _blocked(w, cls) else run.out(False, "dropped")


# ---------------------------------------------------------------------------------------------------------------- fixtures

def _overhang(fixture: FixtureModel, part: str, f: np.ndarray) -> list[str]:
    """The other MEASURED drawers of `fixture` in the column a top-down pinch of `part`'s handle b descends through: handle
    more than OVERHANG_DZ above b, laterally within its half length (measured "handle_len", else HANDLE_HALF) + PINCH_REAR_M,
    and its front (measured "handle_front", else the handle) less than PINCH_REAR_M behind b along -front. Unmeasured
    drawers are not guessed."""
    b = _handle(fixture, part)
    u = _lat(f)
    out = []
    for name in sorted(n for n in fixture.parts if n.endswith("_drawer") and n != part):
        ps = fixture.parts[name]
        c = _handle(fixture, name)
        front = _vec(ps.extra.get("handle_front"), 3)
        front = c if front is None else front
        hl = ps.extra.get("handle_len")
        half = 0.5 * float(hl) if hl is not None else HANDLE_HALF
        if (c[2] - b[2] > OVERHANG_DZ and abs(float(u @ (c[:2] - b[:2]))) <= half + PINCH_REAR_M
                and float(f @ (front[:2] - b[:2])) > -PINCH_REAR_M):
            out.append(name)
    return out


def pull_length(fixture: FixtureModel) -> tuple[float, str]:
    """How far pull_open_drawer pulls: the demonstrated pull travel (fixture_priors.json "pull_travel" p90 / max) + 1 cm, else
    the open demos' end-state extension p95 + 1 cm, else PULL_MAX (the pull then ends on the drawer's outer stall)."""
    st = goals.fixture_prior(fixture, "pull_travel_stats")
    pt = st.get("p90") if isinstance(st, dict) else None
    if pt is None:
        pt = goals._q(goals.fixture_prior(fixture, "pull_travel"), -1)
    if pt is not None:
        return float(pt) + PULL_OVER, "prior"
    es = goals.end_state(PredKind.OPEN_DRAWER, None)
    if es is not None and es.get("extension") is not None:
        return float(es["extension"][2]) + PULL_OVER, "demo"
    return PULL_MAX, "fallback"


def pull_open_drawer(ctx: MethodContext, fixture: FixtureModel, part: str, variant: int) -> PrimResult:
    """Pinch the MEASURED drawer handle top-down or horizontally along -normal (the measured face normal); close, require
    blocked, push_along(+normal, pull_length, gripper=+1) to the stall, release("fixture"), retreat 0.03 along the normal
    and 0.10 up. Variant 0 is the approach that reaches the handle by geometry: top-down, unless another measured drawer
    overhangs the handle (`_overhang`), then horizontal; variant 1 is the other approach. The horizontal wrist is the
    demonstrated open-drawer operate wrist relative to the measured facing (`_demo_wrist`), else a [dd] 60 deg tilt
    coming in along -normal."""
    run, robot = _Run(ctx, "pull_open_drawer"), ctx.robot
    if part not in fixture.parts:
        return run.out(False, "no_fixture_model", part=part)
    f = _part_normal(fixture, part)
    if f is None:
        return run.out(False, "facing_unknown", part=part)
    b = _handle(fixture, part)
    over = _overhang(fixture, part, f)
    order = ("horizontal", "pinch_topdown") if over else ("pinch_topdown", "horizontal")
    approach = order[1] if variant == 1 else order[0]
    dist, dsrc = pull_length(fixture)
    run.ev.update(approach=approach, overhang=over, pull_m=dist, pull_source=dsrc)
    if approach == "horizontal":
        rot, lab = _demo_wrist(ctx, "open_drawer", f, min_tilt_deg=SIDE_HOLD_TILT_DEG)
        if rot is None:
            rot = _wrist(math.radians(60.0), _heading(f), _heading(-f))
        run.ev["wrist_from"] = lab or "geometric"
        start = b + np.r_[0.06 * f, 0.0]
        ok, ev = _approach(ctx, start, rot)
    else:               # top-down pinch, finger axis along the normal; the twin nearest the HOME wrist (joint-7 headroom)
        rot = _wrist(0.0, _yaw_near(_heading(f) + math.pi / 2, geometry.yaw_of(robot.home_rot.as_matrix())))
        start = b + np.array([0.0, 0.0, 0.06])
        ok, ev, rot = _approach_twins(ctx, start, rot, pre=None)
    run.ev.update(part=part, handle=b, normal=f, start=start, **ev)
    if robot.done:
        return run.out(False, "done")
    if not ok:
        return run.out(False, "start_unreachable")
    motion.servo(robot, b, rot=rot, gripper=-1.0, vmax=APPROACH_VMAX, tol=0.003)
    w = motion.close_gripper(robot)
    run.ev["width_close"] = w
    if robot.done:
        return run.out(False, "done")
    if not _blocked(w, None):
        motion.release(robot, reason="fixture")
        _rise(robot, 0.10)
        return run.out(False, "no_grip")
    q = np.asarray(robot.eef_pos, dtype=np.float64)
    p = motion.push_along(robot, q[:2], f, dist, z=q[2], rot=rot, gripper=1.0)
    run.ev.update(push_stop=p.stopped_by, pulled_m=p.travelled, stall_s=p.stall_s)
    if robot.done:
        return run.out(False, "done")
    motion.release(robot, reason="fixture")
    q = np.asarray(robot.eef_pos, dtype=np.float64)
    motion.servo(robot, q + np.r_[0.03 * f, 0.0], rot=rot, gripper=-1.0, max_steps=60)
    _rise(robot, 0.10)
    return run.out(p.stopped_by in ("stall", "distance"), p.stopped_by)


def _ray_room(poly: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """Distance from c along unit d to the far edge of the outline poly (0: no edge that way)."""
    room = 0.0
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        e, w = b - a, a - c
        den = float(d[0] * e[1] - d[1] * e[0])
        if abs(den) < 1e-9:
            continue
        t, s = float(w[0] * e[1] - w[1] * e[0]) / den, float(w[0] * d[1] - w[1] * d[0]) / den
        if t > 0.0 and 0.0 <= s <= 1.0:
            room = max(room, t)
    return room


def topple_direction(poly, c, front, standoff: float) -> tuple[np.ndarray, float] | None:
    """(unit direction, room) to lay an object at c down in the drawer outline poly: the direction with the most room whose
    pushing side leaves the fist clear of the cabinet face (the outline's edge deepest along -front); None without one."""
    poly, c, f = np.asarray(poly, dtype=np.float64)[:, :2], np.asarray(c, dtype=np.float64)[:2], np.asarray(front, dtype=np.float64)[:2]
    face = float(np.min(poly @ f))
    best = None
    for a in np.arange(TOPPLE_DIRS) * 2.0 * math.pi / TOPPLE_DIRS:
        d = np.array([math.cos(a), math.sin(a)])
        if float((c - standoff * d) @ f) < face + TOPPLE_FACE_CLEAR:
            continue
        room = _ray_room(poly, c, d)
        if best is None or room > best[1]:
            best = (d, room)
    return best


def too_tall(ctx: MethodContext, iid: int, fixture: FixtureModel, part: str) -> tuple[float, float] | None:
    """(floor, height) of an object whose height exceeds the drawer's opening, by the measured cavity; None otherwise (a
    low object, a cavity or a ceiling not measured). The height is the larger of the stored measurement and the class prior:
    inside a drawer only the object's top is seen, and an occluded view can only shrink it."""
    ps = fixture.parts.get(part)
    floor = None if ps is None else ps.extra.get("cavity_floor_z", ps.extra.get("floor_z"))
    ceil, h = goals.drawer_ceiling(fixture, part), _standing_height(ctx, iid)
    if ps is None or ps.extra.get("cavity_polygon") is None or floor is None or ceil is None or h is None:
        return None
    return (float(floor), float(h)) if h > ceil - float(floor) + CAVITY_CLEAR else None


def stands_too_tall(ctx: MethodContext, iid: int, fixture: FixtureModel, part: str, centre_xy) -> tuple[float, float] | None:
    """too_tall, for an object at `centre_xy` inside the drawer's measured cavity (an object left outside it is no case)."""
    t = too_tall(ctx, iid, fixture, part)
    if t is None:
        return None
    p, c = np.asarray(fixture.parts[part].extra["cavity_polygon"], dtype=np.float64)[:, :2], np.asarray(centre_xy, dtype=np.float64)[:2]
    inside = all(_ray_room(p, c, d) > 0.0 for d in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)))
    config.rule("check", height=t[1], floor=t[0], inside=inside, centre=[round(float(x), 3) for x in c])
    return t if inside else None


def tall_spot(poly, centre_xy, front, base_xy, r: float) -> np.ndarray:
    """Where a too tall object stands in the drawer outline: at the lateral end of the cavity on the robot's side, so that it
    falls across the drawer's width. Along the drawer it would jam: tipped at the cabinet face it stands up like a ladder as the
    drawer closes, and the pulled-out length is shorter than the object."""
    p, c, f, b = (np.asarray(x, dtype=np.float64) for x in (poly, centre_xy, front, base_xy))
    u = _lat(f[:2])
    s = p[:, :2] @ u
    ends = (float(s.min()) + r + 2.0 * CAVITY_CLEAR, float(s.max()) - r - 2.0 * CAVITY_CLEAR)
    spots = [c[:2] + (e - float(c[:2] @ u)) * u for e in ends]
    return min(spots, key=lambda q: float(np.linalg.norm(q - b[:2])))


def _standing_height(ctx: MethodContext, iid: int) -> float | None:
    """The larger of the instance's stored height and its class prior's height; None without either."""
    size = getattr(ctx.classes.get(ctx.reg.get(iid).cls), "size", None)
    hs = [h for h in (_height(ctx, iid), size[2] if size else None) if h is not None]
    return float(max(hs)) if hs else None


def topple_in_drawer(ctx: MethodContext, iid: int, fixture: FixtureModel, part: str, centre_xy, floor: float, h: float) -> PrimResult:
    """An object standing in an open drawer and taller than the opening cannot ride in (the drawer jams it on the cabinet
    face): lay it down first. A fist at TOPPLE_FRAC of its height above the cavity floor pushes it over along the
    direction with the most room in the measured cavity, the side away from the cabinet face; fist open, rise."""
    run, robot = _Run(ctx, "topple_in_drawer"), ctx.robot
    ps = fixture.parts.get(part)
    f = _part_normal(fixture, part)
    poly = None if ps is None else ps.extra.get("cavity_polygon")
    if poly is None or f is None:
        return run.out(False, "no_model", part=part)
    c = np.asarray(centre_xy, dtype=np.float64)[:2]
    size = getattr(ctx.classes.get(ctx.reg.get(iid).cls), "size", None)
    r = 0.5 * float(size[0]) if size else 0.5 * _footprint(ctx, iid)[0]     # a look into a drawer often fuses it with the wall
    t = topple_direction(poly, c, f, r + TOPPLE_STANDOFF)
    if t is None:
        return run.out(False, "no_direction", part=part)
    d, room = t
    z, start, top = floor + TOPPLE_FRAC * h, c - d * (r + TOPPLE_STANDOFF), floor + h
    run.ev.update(direction=d, room=room, height=h, radius=r, z_push=z, start=start, centre=c)
    config.rule("topple", d=[round(float(x), 3) for x in d], room=round(room, 3), height=round(h, 3))
    mv = motion.travel(robot, _xyz(start, top + 0.06), holding=False, safe_z=max(float(ctx.perc.safe_z), top + 0.06))
    if robot.done:
        return run.out(False, "done")
    if mv.err_m > TRAVEL_TOL_M:
        return run.out(False, "start_unreachable", travel_err_m=mv.err_m)
    motion.close_gripper(robot)                      # fist
    s = motion.servo(robot, _xyz(start, z), gripper=1.0, vmax=config.HOLD_STEP, max_steps=HOLD_SERVO_STEPS)
    if robot.done:
        return run.out(False, "done")
    if s.err_m > TRAVEL_TOL_M:                       # something under the fist: no push
        motion.release(robot, reason="fixture")
        return run.out(False, "start_unreachable", descent_err_m=s.err_m)
    p = motion.push_along(robot, start, d, r + TOPPLE_STANDOFF + TOPPLE_PUSH_M, z=z, rot=robot.eef_rot, gripper=1.0)
    run.ev.update(push_stop=p.stopped_by, pushed_m=p.travelled)
    if robot.done:
        return run.out(False, "done")
    motion.release(robot, reason="fixture")          # open the fist (nothing held)
    _rise(robot, 0.12)
    return run.out(True, p.stopped_by)


def push_close_drawer(ctx: MethodContext, fixture: FixtureModel, part: str, variant: int) -> PrimResult:
    """Push a drawer shut along -normal (the MEASURED face normal) from the measured face (handle front) at the measured
    handle height: stage PUSH_STANDOFF in front of it, push_along(-normal, extension + 0.03) to the stall (closed = pushed
    to the mechanical stop), 6 seat steps, back off 0.06, rise 0.10, orient home. Wrist: the demonstrated close-drawer
    operate wrist relative to the measured facing, else a closed fist pointing down with the fingers side by side along
    the face; the twin nearest the home wrist (joint-7 headroom). Variant 1: z + 0.02; 2: beside the handle (its measured
    half length, else HANDLE_HALF)."""
    run, robot = _Run(ctx, "push_close_drawer"), ctx.robot
    ps = fixture.parts.get(part)
    if ps is None:
        return run.out(False, "no_fixture_model", part=part)
    f = _part_normal(fixture, part)
    if f is None:
        return run.out(False, "facing_unknown", part=part)
    e = _extension(ps)
    if e is None:
        pl, _ = pull_length(fixture)
        e, esrc = pl, "pull_length"                                     # unmeasured: push up to the full travel (stall ends it)
    else:
        esrc = "measured"
    u = _lat(f)
    hc = _handle(fixture, part)
    hf = _vec(ps.extra.get("handle_front"), 3)
    F = (hf if hf is not None else hc)[:2]
    z_push = float(hc[2]) + (0.02 if variant == 1 else 0.0)
    hl = ps.extra.get("handle_len")
    lat = (0.5 * float(hl) if hl is not None else HANDLE_HALF) if variant == 2 else 0.0
    line = F + lat * u
    stage = _xyz(line + PUSH_STANDOFF * f, z_push)
    rot, lab = _demo_wrist(ctx, "close_drawer", f)
    if rot is None:
        rot = _wrist(0.0, _heading(f))
    rot = _nearest_twin(rot, robot.home_rot)
    ok, ev, rot = _approach_twins(ctx, stage, rot, pre=_xyz(stage, max(float(ctx.perc.safe_z), z_push + 0.15)))
    run.ev.update(part=part, e=e, e_source=esrc, front_xy=F, z_push=z_push, stage=stage, lateral=lat, normal=f,
                  wrist_from=lab or "geometric", **ev)
    if robot.done:
        return run.out(False, "done")
    if not ok:
        return run.out(False, "start_unreachable")
    p = motion.push_along(robot, line, -f, e + PUSH_OVER, z=z_push, rot=rot, gripper=-1.0)
    run.ev.update(push_stop=p.stopped_by, pushed_m=p.travelled, stall_s=p.stall_s)
    if p.stopped_by == "stall":
        s0 = float(np.asarray(robot.eef_pos)[:2] @ f)
        _seat(robot, lambda xy: -f, rot, -1.0)
        run.ev["seat_m"] = s0 - float(np.asarray(robot.eef_pos)[:2] @ f)
    if robot.done:
        return run.out(False, "done")
    q = np.asarray(robot.eef_pos, dtype=np.float64)
    motion.servo(robot, q + np.r_[0.06 * f, 0.0], rot=rot, gripper=-1.0, max_steps=60)
    _rise(robot, 0.10)
    if not robot.done:
        motion.orient(robot, robot.home_rot, gripper=-1.0)
    return run.out(p.stopped_by in ("stall", "distance"), p.stopped_by)


def door_geometry(fixture: FixtureModel) -> dict | None:
    """Measured door: hinge xy ("hinge"), opened door-line heading (hinge -> measured free edge "door_free_edge", else the
    closed line turned by the measured theta), closed heading (the line in the front plane: front +- 90 deg, the one the
    door swings from), width (measured "width", else |free edge - hinge|), handle z; None when the hinge or the front /
    free edge is unmeasured."""
    ps = fixture.parts.get("door")
    f = _front(fixture)
    if ps is None or f is None:
        return None
    H = _vec(ps.extra.get("hinge"), 2)
    fe = _vec(ps.extra.get("door_free_edge"), 3)
    if H is None:
        return None
    theta = ps.extra.get("theta")
    if theta is None and ps.joint is not None:
        theta = -float(ps.joint)
    cands = [geometry.wrap(_heading(f) + math.pi / 2), geometry.wrap(_heading(f) - math.pi / 2)]
    if fe is not None and np.linalg.norm(fe[:2] - H) > 0.02:
        a_open = _heading(fe[:2] - H)
        # the closed door lies along the front face from the hinge across the body [phys]: the candidate pointing
        # from the hinge toward the body's centre (the nearest candidate to the open line was the wrong one for a door
        # opened past 90 deg: the push went to the open stop)
        cb = np.asarray(fixture.origin, dtype=np.float64)[:2] - H
        closed = max(cands, key=lambda a: math.cos(a) * float(cb[0]) + math.sin(a) * float(cb[1]))
        width = float(ps.extra.get("width") or np.linalg.norm(fe[:2] - H))
        z = float(fe[2])
    else:
        return None
    if theta is None:
        theta = abs(geometry.wrap(a_open - closed))
    return {"hinge": H, "a_open": a_open, "a_closed": closed, "theta": float(theta), "width": width, "z": z, "front": f}


def push_close_door(ctx: MethodContext, fixture: FixtureModel, variant: int) -> PrimResult:
    """Fist DOOR_STANDOFF off the MEASURED door line on its pushing side, at DOOR_RADIUS_FRAC (or the demo prior
    "door_radius_ratio") x the measured door width from the measured hinge and the measured handle height; arc_push about the
    hinge with the DOOR LINE headings (measured opening -> 0.02 rad past closed) to the stall (closed = at the stop), 6
    seat steps, open the fist, retreat 0.05 along the front, rise. Wrist: the demonstrated close-microwave operate wrist
    relative to the measured facing, else a vertical fist. Variant 1: radius x 0.85; 2: z + 0.03."""
    run, robot = _Run(ctx, "push_close_door"), ctx.robot
    g = door_geometry(fixture)
    if g is None:
        return run.out(False, "no_fixture_model")
    H, a_from, closed, f = g["hinge"], g["a_open"], g["a_closed"], g["front"]
    sgn = 1.0 if geometry.wrap(closed - a_from) >= 0 else -1.0           # closing rotation sense
    a_to = geometry.wrap(closed + sgn * DOOR_PAST)
    ratio = goals.fixture_prior(fixture, "door_radius_ratio")
    ratio = DOOR_RADIUS_FRAC if ratio is None else float(np.clip(float(ratio), DOOR_RATIO_MIN, DOOR_RATIO_MAX))
    r = float(g["width"]) * ratio * (0.85 if variant == 1 else 1.0)
    radial = np.array([math.cos(a_from), math.sin(a_from)])
    tangent = sgn * np.array([-radial[1], radial[0]])                   # motion of a door point while closing
    z = float(g["z"]) + (0.03 if variant == 2 else 0.0)
    start = _xyz(H + r * radial - DOOR_STANDOFF * tangent, z)
    rot, lab = _demo_wrist(ctx, "close_microwave", f)
    if rot is None:
        rot = _wrist(0.0, _heading(tangent))
    ok, ev = _approach(ctx, start, rot, pre=start + np.array([0.0, 0.0, 0.06]))
    run.ev.update(theta=g["theta"], hinge=H, radius=r, start=start, arc=[a_from, a_to], wrist_from=lab or "geometric", **ev)
    if robot.done:
        return run.out(False, "done")
    if not ok:
        return run.out(False, "start_unreachable")
    motion.close_gripper(robot)                      # fist
    p = motion.arc_push(robot, H, float(np.linalg.norm(start[:2] - H)), a_from, a_to, z=z, rot=rot, gripper=1.0)
    run.ev.update(push_stop=p.stopped_by, pushed_m=p.travelled, stall_s=p.stall_s)
    if p.stopped_by == "stall":
        _seat(robot, lambda xy: sgn * _lat(_unit(xy - H)), rot, 1.0)    # on along the closing tangent
    if robot.done:
        return run.out(False, "done")
    motion.release(robot, reason="fixture")          # open the fist (nothing held)
    q = np.asarray(robot.eef_pos, dtype=np.float64)
    motion.servo(robot, q + np.r_[0.05 * f, 0.0], rot=rot, gripper=-1.0, max_steps=60)
    _rise(robot, 0.10)
    return run.out(p.stopped_by in ("stall", "distance"), p.stopped_by)


def knob_angle(fixture_or_cls, direction: int) -> float:
    """World wrist-yaw change (rad, signed) of a knob turn: on = the demonstrated "turn on the stove" twist
    (fixture_priors.json "knob_turn" "on"; KNOB_ON_RAD [demo-p] without it); off = the prior's "off", else KNOB_OFF_OVER x
    the on angle the other way (it ends on the knob's mechanical stop: "off" = turned to the stop)."""
    kt = goals.fixture_prior(fixture_or_cls, "knob_turn")
    on = float(kt["on"]) if isinstance(kt, dict) and kt.get("on") is not None else KNOB_ON_RAD
    if direction >= 0:
        return on
    off = KNOB_OFF_OVER * abs(on)                    # "off" = to the stop: at least 1.5 x the on twist, back the other way
    if isinstance(kt, dict) and kt.get("off") is not None:
        off = max(off, abs(float(kt["off"])))
    return -math.copysign(off, on)


def knob_turn(ctx: MethodContext, fixture: FixtureModel, direction: int, variant: int, *, angle: float | None = None) -> PrimResult:
    """Pinch the MEASURED knob (extra "fin_top", else the knob ref_point = its measured top) from 0.02 above, close, turn the
    world wrist yaw by `angle` (default knob_angle(fixture, direction): the demonstrated twist, off = to the stop),
    release("fixture"), rise 0.08 (`angle` = a magnitude override, the sign stays the direction's). Wrist: the demonstrated
    turn-on operate wrist relative to the measured facing, else
    vertical with yaw = front + 180 deg (front unmeasured: the knob -> burner direction, else toward the robot base).
    stopped_by "knob_stall" (orient ended by max_steps / stall with ori_err >= KNOB_STALL_DEG while closed: the
    mechanical stop) | "turned" | "no_grip"; variants 1: 0.01 lower, 2: wrist yaw + 90 deg."""
    run, robot = _Run(ctx, "knob_turn"), ctx.robot
    ps = fixture.parts.get("knob")
    if ps is None:
        return run.out(False, "no_fixture_model")
    k = _vec(ps.extra.get("fin_top"), 3)
    k = np.asarray(ps.ref_point, dtype=np.float64).copy() if k is None else k
    f = _front(fixture)
    if f is None:
        bg = goals._burner_geom(fixture)
        f = _unit(k[:2] - bg[0]) if bg is not None and np.linalg.norm(k[:2] - bg[0]) > 0.02 else \
            _unit(np.asarray(robot.robot_base, dtype=np.float64)[:2] - k[:2])
    d = 1 if direction >= 0 else -1
    ang = knob_angle(fixture, d)                     # signed world yaw change; `angle` overrides its magnitude only
    if angle is not None:
        ang = math.copysign(abs(float(angle)), ang)
    rot, lab = _demo_wrist(ctx, "turn_on", f)
    if rot is None:
        rot = _wrist(0.0, geometry.wrap(_heading(f) + math.pi))
    if variant == 2:
        rot = Rotation.from_euler("z", math.pi / 2) * rot
    start = k + np.array([0.0, 0.0, 0.02])
    ok, ev = _approach(ctx, start, rot, pre=start + np.array([0.0, 0.0, 0.06]))
    run.ev.update(knob_top=k, direction=d, angle=ang, wrist_from=lab or "geometric",
                  yaw_deg=math.degrees(geometry.yaw_of(rot.as_matrix())), **ev)
    if robot.done:
        return run.out(False, "done")
    if not ok:
        return run.out(False, "start_unreachable")
    motion.servo(robot, k + np.array([0.0, 0.0, -KNOB_PINCH_DZ[1] if variant == 1 else -KNOB_PINCH_DZ[0]]), rot=rot,
                 gripper=-1.0, vmax=APPROACH_VMAX, tol=0.003)
    w = motion.close_gripper(robot)
    run.ev["width_close"] = w
    if robot.done:
        return run.out(False, "done")
    if w < config.empty_w(None):
        motion.release(robot, reason="fixture")
        _rise(robot, RISE_M)
        return run.out(False, "no_grip")
    r0 = robot.eef_rot
    mv = motion.orient(robot, Rotation.from_euler("z", ang) * r0, gripper=1.0)   # world-frame yaw change
    turned = math.degrees(geometry.wrap(geometry.yaw_of(robot.eef_rot.as_matrix()) - geometry.yaw_of(r0.as_matrix())))
    stall = mv.stopped_by in ("max_steps", "stall") and mv.ori_err_deg >= config.KNOB_STALL_DEG and \
        float(robot.gripper_width) >= config.empty_w(None)
    run.ev.update(ori_err_deg=mv.ori_err_deg, turned_deg=turned, width_turn=robot.gripper_width)
    if robot.done:
        return run.out(False, "done")
    motion.release(robot, reason="fixture")
    _rise(robot, RISE_M)
    return run.out(True, "knob_stall" if stall else "turned")


# -------------------------------------------------------------------------------------------------------------------- push

def plate_in_zone(ctx: MethodContext, iid: int, zone: Region, pred_origin: np.ndarray) -> tuple[str | None, dict]:
    """push_slide's / skill's stop test: the object measured on a cheap look at `pred_origin` (exclude_points(keep=(iid,)))
    lies inside the MEASURED zone with margin >= ZONE_STOP_M (goals.zone_margin; no LIBERO site geometry)."""
    look = ctx.perc.cheap_look(purpose="push_slide")
    m = ctx.perc.measure(look, pred_origin, _size_model(ctx, iid), exclude=ctx.reg.exclude_points(keep=(iid,)))
    if m is None:
        return None, {"look_id": look.look_id}
    margin = float(goals.zone_margin(np.asarray(m.centre_xy, dtype=np.float64)[:2], zone))
    return ("plate_in_zone" if margin >= ZONE_STOP_M else None), {"look_id": look.look_id, "margin": margin}


def push_slide(ctx: MethodContext, iid: int, zone: Region, variant: int) -> PrimResult:
    """Open gripper SLIDE_CONTACT behind the object's MEASURED trailing edge (centre - u (measured half extent along u +
    0.01)), at the measured support + max(0.5 x measured height, SLIDE_MIN_Z), finger axis across u, down from 0.08 above;
    push_along(u, |zone centre - object| + 0.02) with the cheap-look in-zone stop; rise 0.08. Variant 1: contact 5 mm
    higher."""
    run, robot = _Run(ctx, "push_slide"), ctx.robot
    inst = ctx.reg.get(iid)
    p0 = np.asarray(ctx.reg.predict(iid, robot)[0], dtype=np.float64)          # bottom centre
    c0 = np.asarray(inst.meas.centre_xy, dtype=np.float64)[:2] if inst.meas is not None else p0[:2]
    u = _unit(np.asarray(zone.centre)[:2] - c0)
    if inst.meas is not None:
        half_u = goals.edge_along(inst.meas, u)
        support = float(inst.meas.bottom_z)
    else:
        half_u, support = _radius(ctx, iid), float(p0[2])
    h = _height(ctx, iid)
    z = support + max(0.5 * (h if h is not None else 0.02), SLIDE_MIN_Z) + (0.005 if variant == 1 else 0.0)
    contact = c0 - u * (half_u + SLIDE_CONTACT)
    dist = float(np.linalg.norm(np.asarray(zone.centre)[:2] - c0)) + 0.02
    rot = _wrist(0.0, _heading(u))                      # x along u: the fingers (eef y) side by side across the push
    rot = _nearest_twin(rot, robot.home_rot)
    start = _xyz(contact, z)
    ok, ev = _approach(ctx, start, rot, pre=start + np.array([0.0, 0.0, 0.08]))
    run.ev.update(obj=c0, u=u, contact=start, distance=dist, half_u=half_u, **ev)
    if robot.done:
        return run.out(False, "done")
    if not ok:
        return run.out(False, "start_unreachable")
    margins: list = []

    def stop(rb) -> str | None:
        # the stored centre is the pre-push one: shift it by the hand's travel beyond the contact slack
        s = float((np.asarray(rb.eef_pos, dtype=np.float64)[:2] - contact) @ u)
        res, ev2 = plate_in_zone(ctx, iid, zone, p0 + np.r_[u * max(0.0, s - SLIDE_CONTACT), 0.0])
        margins.append(ev2.get("margin"))
        return res

    p = motion.push_along(robot, contact, u, dist, z=z, rot=rot, gripper=-1.0, stop_fn=stop)
    run.ev.update(push_stop=p.stopped_by, pushed_m=p.travelled, n_checks=len(margins),
                  last_margin=next((x for x in reversed(margins) if x is not None), None))
    if robot.done:
        return run.out(False, "done")
    _rise(robot, RISE_M)
    return run.out(p.stopped_by in ("plate_in_zone", "distance"), p.stopped_by)
