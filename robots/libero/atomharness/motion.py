"""Scripted arm motion: servo / orient / travel / descend-until-contact / release / push, all
through Robot.step (held orientation, no zero-action coasting, stall relative to the commanded speed, gripper as
given).

This module reads no scene geometry at all. Its numbers are the robot's own control law [robot] (action units,
OSC ramp, leg length), design defaults [dd] (stall windows, push look-ahead) and one demo-proprio quantity [demo-p]
(DEMO_MIN_RADIUS, the drift guard). Every target, direction and distance comes from the caller (measured geometry).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from robots.libero.atomharness import config, geometry
from robots.libero.atomharness import robot as robot_mod  # noqa: F401  (run-time edge; every `robot` argument is a Robot)
from robots.libero.atomharness.config import EMPTY_W, FREE_STEP, HOLD_STEP, MM_PER_STEP, OPEN_W, POS_UNIT
from robots.libero.atomharness.schema import ContactResult, MoveResult, PushResult

if TYPE_CHECKING:
    from robots.libero.atomharness.robot import Robot  # noqa: F401

RELEASE_REASONS = ("place", "put_back", "fixture")
ROT_STEP, ROT_UNIT = 0.08, 0.10     # rotation law: at most 0.08 rad of error per step, 0.10 rad = one action unit [api]
TRAVEL_STEPS = 150                  # servo max_steps of a free-hand travel leg; x2.5 while holding [api]
WAYPOINT_TOL = 0.01                 # rise / across-leg waypoints of travel (the final target uses `tol`)
DESCEND_XY_VMAX = 0.004             # descend_until_contact: xy servo step
DESCEND_RAMP = 6                    # steps at the current z command before the stall test (~5-step ramp [api])
SERVO_STALL_WINDOW = 10             # [dd] servo no-progress exit, tested once DESCEND_RAMP + this many steps ran
SERVO_STALL_M, SERVO_STALL_DEG = 0.001, 0.5   # progress that counts over the window: position error OR orientation error
PUSH_LATERAL = 0.004                # push_along / arc_push: lateral (radial) correction per step
PUSH_Z = 0.004                      # z hold correction per step
PUSH_STALL_AFTER, PUSH_STALL_PROGRESS, PUSH_STALL_LAG = 8, 0.0005, 0.015
STOP_FN_EVERY = 4                   # [dd] push_along calls stop_fn every 4 steps
DIST_TOL = 0.001                    # [dd] "distance" within 1 mm: the virtual target stops AT distance, so the hand only nears it
CLOSE_STABLE = 0.001                # close_gripper: width change per step that counts as stopped (blocked or shut)
DEMO_MIN_RADIUS = 0.2576            # min xy distance of the eef from the robot base over every training-demo frame
                                    # (LeRobot `state`, base = first-frame eef - ROBOT_HOME_IN_BASE);
                                    # a holding travel starts no closer


def _unit2(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)[:2]
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("motion: zero direction")
    return v / n


def _ori_err_deg(robot, rot: Rotation) -> float:
    return float(np.degrees((rot * robot.eef_rot.inv()).magnitude()))


def _pos_action(e, vmax: float) -> np.ndarray:
    """a[:k] = clip(e * min(1, vmax/|e|) / POS_UNIT, -1, 1) (servo law)."""
    e = np.asarray(e, dtype=np.float64)
    n = float(np.linalg.norm(e))
    return np.clip(e * min(1.0, vmax / n) / POS_UNIT if n > 1e-12 else 0.0 * e, -1.0, 1.0)


def rot_action(robot, rot: Rotation) -> np.ndarray:
    """a[3:6] toward `rot` by the law a = err * min(1, 0.08 / |err|) / 0.10 (err = world axis-angle)."""
    err = (rot * robot.eef_rot.inv()).as_rotvec()
    n = float(np.linalg.norm(err))
    if n < 1e-12:
        return np.zeros(3)
    return np.clip(err * min(1.0, ROT_STEP / n) / ROT_UNIT, -1.0, 1.0)


def _action(robot, pos_a, rot: Rotation, gripper: float) -> np.ndarray:
    a = np.zeros(7, dtype=np.float32)
    a[:3] = pos_a
    a[3:6] = rot_action(robot, rot)
    a[6] = gripper
    return a


def _move_result(robot, xyz, rot: Rotation, steps: int, stopped_by: str) -> MoveResult:
    eef = robot.eef_pos
    return MoveResult(stopped_by == "reached", float(np.linalg.norm(np.asarray(xyz, dtype=np.float64) - eef)),
                      _ori_err_deg(robot, rot), steps, stopped_by, eef.copy())


def servo(robot, xyz, *, rot: Rotation | None = None, gripper: float = -1.0, vmax: float = FREE_STEP,
          tol: float = 0.004, ori_tol_deg: float = 3.0, max_steps: int = 150, settle: int = 2) -> MoveResult:
    """Servo the eef to `xyz` holding `rot` (default: the orientation at entry): a[:3] = clip(e * min(1, vmax/|e|) / POS_UNIT);
    "reached" after `settle` steps within tol / ori_tol_deg, else "max_steps" / "stall" / "done".
    "stall": outside the tolerances, after the DESCEND_RAMP-step ramp, neither the position error fell by
    SERVO_STALL_M nor the orientation error by SERVO_STALL_DEG over the last SERVO_STALL_WINDOW steps (an unreachable
    target). Like "max_steps" it is not ok; at the step limit "max_steps" wins."""
    return _servo(robot, xyz, rot=rot, gripper=gripper, vmax=vmax, tol=tol, ori_tol_deg=ori_tol_deg, max_steps=max_steps,
                  settle=settle, guard=False)


def servo_guarded(robot, xyz, *, gripper: float, vmax: float, max_steps: int = 150, tol: float = 0.004) -> MoveResult:
    """servo (the same action law and exits, orientation held at entry) that also stops on CONTACT (set_down's
    move to the pre-descent pose): while the commanded step is saturated (|e| > vmax, no deceleration) and after the
    DESCEND_RAMP-step ramp, DESCEND_STALL_STEPS consecutive steps whose progress along the commanded direction is below
    DESCEND_STALL_FRAC x the commanded speed (|a| x MM_PER_STEP, descend_until_contact's rule) -> "stall". In free air the
    arm tracks >= 90 % of the commanded speed after the ramp, so the motion is servo's step for step; a held object that
    meets something (a support that yields and slides, which servo's no-progress exit never sees) stops it there."""
    return _servo(robot, xyz, rot=None, gripper=gripper, vmax=vmax, tol=tol, ori_tol_deg=3.0, max_steps=max_steps,
                  settle=2, guard=True)


def _servo(robot, xyz, *, rot, gripper, vmax, tol, ori_tol_deg, max_steps, settle, guard: bool) -> MoveResult:
    xyz = np.asarray(xyz, dtype=np.float64).reshape(3)
    rot = robot.eef_rot if rot is None else rot
    steps, inside, stopped = 0, 0, "max_steps"
    hist: list[tuple[float, float]] = []        # (position m, orientation deg) error after 0, 1, ... steps
    slow = 0                                    # guard: consecutive steps below DESCEND_STALL_FRAC of the commanded speed
    while True:
        if robot.done:
            stopped = "done"
            break
        e = xyz - robot.eef_pos
        pe, oe = float(np.linalg.norm(e)), _ori_err_deg(robot, rot)
        hist.append((pe, oe))
        inside = inside + 1 if pe < tol and oe < ori_tol_deg else 0
        if inside >= max(1, settle):
            stopped = "reached"
            break
        if steps >= max_steps:
            break
        if inside == 0 and steps >= DESCEND_RAMP + SERVO_STALL_WINDOW:
            p0, o0 = hist[steps - SERVO_STALL_WINDOW]
            if p0 - pe < SERVO_STALL_M and o0 - oe < SERVO_STALL_DEG:
                stopped = "stall"
                break
        pa = _pos_action(e, vmax)
        p_before = robot.eef_pos.copy() if guard else None
        if not robot.step(_action(robot, pa, rot, gripper)):   # keeps servoing while settling (no coasting)
            stopped = "done"
            break
        steps += 1
        if guard:
            if pe > vmax and steps > DESCEND_RAMP:
                cmd = float(np.linalg.norm(pa)) * MM_PER_STEP
                prog = float((robot.eef_pos - p_before) @ (e / pe))
                slow = slow + 1 if prog < config.DESCEND_STALL_FRAC * cmd else 0
                if slow >= config.DESCEND_STALL_STEPS:
                    stopped = "stall"
                    break
            else:
                slow = 0
    return _move_result(robot, xyz, rot, steps, stopped)


def orient(robot, rot: Rotation, *, gripper: float, tol_deg: float = 3.0, max_steps: int = 120) -> MoveResult:
    """Servo to the entry position with `rot`, gripper as given (fixes orient_wrist forcing -1). servo's "stall" exit
    counts the orientation error's fall as progress, so a rotation in place is not cut while it turns."""
    return servo(robot, robot.eef_pos, rot=rot, gripper=gripper, ori_tol_deg=tol_deg, max_steps=max_steps)


def unwind_wrist(robot, rot: Rotation | None, *, gripper: float) -> int:
    """Only when the wrist target `rot` is out of joint 7's reach from here: turn the hand in place about the tool axis back
    to its home angle, in stages, and return the steps taken (0 otherwise). Past the limit the wrist motion is taken up by the
    whole arm: it swung 1.2 m behind the base or stalled 26 cm short. A wrist in range, a target
    the joint can still reach, or no target at all (rot None: the wrist is kept) are left alone."""
    q = getattr(robot, "wrist_joint", None)
    if rot is None or q is None or abs(float(q)) < config.WRIST_WOUND:
        return 0
    v = (robot.eef_rot.inv() * rot).as_rotvec()          # tool frame: +z turns joint 7 up
    far = math.degrees(float(np.linalg.norm(v))) >= config.WRIST_FLIP_DEG
    toward = abs(float(q) + float(v[2])) > abs(float(q)) + config.WRIST_TURN_MIN     # the target turns it towards the limit
    if not far and not (toward and abs(float(q) + float(v[2])) >= config.WRIST_LIMIT):
        return 0
    d = config.WRIST_NEUTRAL - float(q)
    config.rule("unwind", q7=round(float(q), 3), turn=round(float(v[2]), 3), far=far)
    return turn_wrist(robot, d, gripper=gripper)


def turn_wrist(robot, d: float, *, gripper: float) -> int:
    """Turn the hand in place by `d` rad about the tool axis (joint 7 goes up by d), in stages; the steps taken."""
    n = max(1, math.ceil(abs(d) / config.WRIST_UNWIND_STEP))
    rot0, p0 = robot.eef_rot, np.array(robot.eef_pos, dtype=np.float64)
    steps = 0
    for i in range(1, n + 1):
        r = servo(robot, p0, rot=rot0 * Rotation.from_rotvec([0.0, 0.0, d * i / n]), gripper=gripper, vmax=HOLD_STEP, tol=0.01,
                  ori_tol_deg=5.0, max_steps=70, settle=1)
        steps += r.steps
        if r.stopped_by == "done":
            break
    return steps


def reach_capped(robot, tgt, z_lo: float) -> np.ndarray:
    """`tgt` lowered to the hand-down reach over its xy (geometry.z_at_stretch at REACH_STRETCH), never below z_lo;
    unchanged when within reach, without a robot base, or when the xy is beyond that reach at every height (the
    cap was then z_at_stretch's fallback 1.036, still out of reach, and it only lowered a carry over the stove's knob)."""
    tgt = np.asarray(tgt, dtype=np.float64).reshape(3)
    base = getattr(robot, "robot_base", None)
    if base is None:
        return tgt
    z_reach = geometry.z_at_stretch(tgt[:2], base, config.REACH_STRETCH)
    if geometry.arm_stretch(np.r_[tgt[:2], z_reach], base) > config.REACH_STRETCH + 1e-6:
        return tgt                     # xy beyond the reach at every height (z_at_stretch's fallback): no z helps
    z = max(z_reach, float(z_lo))
    if z >= float(tgt[2]) - 1e-3:
        return tgt
    config.rule("move_cap", z=round(float(tgt[2]), 3), capped=round(z, 3))
    return np.r_[tgt[:2], z]


def _posture_locked(robot) -> bool:
    """A joint at its limit, the elbow's straight stop excepted (that one is the reach of the arm: no posture extends it)."""
    q = getattr(robot, "joints", None)
    if q is None:
        return False
    q, m = np.asarray(q, dtype=np.float64), config.JOINT_LOCK_MARGIN
    lo, hi = np.asarray(config.JOINT_LO), np.asarray(config.JOINT_HI)
    locked = (q - lo < m) | (hi - q < m)
    locked[3] = q[3] - lo[3] < m
    return bool(locked.any())


def recover_posture(robot, *, gripper: float) -> int:
    """Take a limit-locked arm back to its home joints and return the steps taken (0: not done). A Cartesian move cannot
    leave such a posture (folded, or the wrist turned over: the servo presses the joint on its stop and the hand stalls 17-47 cm
    short, training scenes), so the way is a straight line in joint space, followed as the eef poses of its waypoints (robot
    kinematics; the eef site on the flange is calibrated from the current pose). The line itself: holding the hand's height
    along it leaves the joint on its stop (folded, training scenes). None when it would take the hand down to the work surface."""
    q0, qh = robot.joints, getattr(robot, "home_q", None)
    if q0 is None or qh is None:
        return 0
    base = robot.robot_base
    now = np.eye(4)
    now[:3, :3], now[:3, 3] = robot.eef_rot.as_matrix(), robot.eef_pos
    site = np.linalg.inv(geometry.panda_flange(q0, base)) @ now
    n = max(1, math.ceil(float(np.abs(qh - q0).max()) / config.POSTURE_JOINT_STEP))
    way = [geometry.panda_flange(q0 + (qh - q0) * i / n, base) @ site for i in range(1, n + 1)]
    z_min = min(float(T[2, 3]) for T in way)
    config.rule("recover", q=[round(float(x), 3) for x in q0], n=n, z_min=round(z_min, 3))
    if z_min < float(base[2]) + config.POSTURE_FLOOR_M:
        return 0
    steps = 0
    for T in way:
        r = servo(robot, T[:3, 3], rot=Rotation.from_matrix(T[:3, :3]), gripper=gripper, vmax=FREE_STEP, tol=0.012, ori_tol_deg=6.0,
                  max_steps=config.POSTURE_WP_STEPS, settle=1)
        steps += r.steps
        if r.stopped_by == "done":
            break
    return steps


def travel(robot, xyz, *, rot: Rotation | None = None, holding: bool, safe_z: float, tol: float = 0.004) -> MoveResult:
    """Lateral > 0.04 m: rise to max(safe_z, cur.z, target.z), cross in legs <= MAX_LEG_XY, descend; else one servo. Holding:
    vmax HOLD_STEP, gripper +1, max_steps x2.5; holding callers pass safe_z = carry_z(iid). Not holding: gripper -1, which
    opens an empty shut fist; on a blocked / HELD hand Robot refuses that opening and the arm moves with the fingers
    held, so a caller with something in the hand travels holding=True or not at all. A free hand stalled on a joint
    limit goes home by recover_posture and travels again, once."""
    r = _travel(robot, xyz, rot=rot, holding=holding, safe_z=safe_z, tol=tol)
    if r.ok or r.stopped_by == "done" or r.err_m <= config.POSTURE_STALL_M:
        return r
    locked = _posture_locked(robot)
    q = getattr(robot, "joints", None)
    config.rule("stall", err=round(float(r.err_m), 3), holding=holding, locked=locked,
                q=None if q is None else [round(float(x), 3) for x in q])
    if holding or not locked:
        return r
    steps = recover_posture(robot, gripper=-1.0)
    if not steps:
        return r
    again = _travel(robot, xyz, rot=rot, holding=holding, safe_z=safe_z, tol=tol)
    return MoveResult(again.ok, again.err_m, again.ori_err_deg, r.steps + steps + again.steps, again.stopped_by, again.final_pos)


def _travel(robot, xyz, *, rot: Rotation | None, holding: bool, safe_z: float, tol: float) -> MoveResult:
    tgt = np.asarray(xyz, dtype=np.float64).reshape(3)
    unwound = unwind_wrist(robot, rot, gripper=1.0 if holding else -1.0)
    rot = robot.eef_rot if rot is None else rot
    kw = {"rot": rot, "gripper": 1.0 if holding else -1.0, "vmax": HOLD_STEP if holding else FREE_STEP,
          "max_steps": int(TRAVEL_STEPS * 2.5) if holding else TRAVEL_STEPS}
    cur = robot.eef_pos
    lateral = float(np.linalg.norm(tgt[:2] - cur[:2]))
    waypoints = []
    out = _outward(robot, cur) if holding else None
    if out is not None:                         # radially out to the demos' minimum radius first, at the current z
        waypoints.append(out)
        cur = out
        lateral = float(np.linalg.norm(tgt[:2] - cur[:2]))
    if lateral > 0.04:
        z_up = max(float(safe_z), float(cur[2]), float(tgt[2]))
        base = getattr(robot, "robot_base", None)
        if base is not None:                    # not higher than the arm reaches at either end of the crossing
            reach = min(geometry.z_at_stretch(p[:2], base, config.REACH_STRETCH) for p in (cur, tgt))
            capped = max(min(z_up, reach), float(tgt[2]))
            if capped < z_up - 1e-3:
                config.rule("travel", z_up=round(z_up, 3), capped=round(capped, 3))
            z_up = capped
        if z_up - cur[2] > WAYPOINT_TOL:
            waypoints.append(np.array([cur[0], cur[1], z_up]))
        n = max(1, math.ceil(lateral / config.MAX_LEG_XY))   # legs <= MAX_LEG_XY (OSC flips beyond 0.30 m [api])
        waypoints += [np.r_[cur[:2] + (tgt[:2] - cur[:2]) * (i / n), z_up] for i in range(1, n + 1)]
    steps = unwound
    for wp in waypoints:
        r = servo(robot, wp, tol=WAYPOINT_TOL, settle=1, **kw)
        steps += r.steps
        if r.stopped_by == "done":
            return MoveResult(False, float(np.linalg.norm(tgt - robot.eef_pos)), r.ori_err_deg, steps, "done", r.final_pos)
    r = servo(robot, tgt, tol=tol, **kw)
    return MoveResult(r.ok, r.err_m, r.ori_err_deg, steps + r.steps, r.stopped_by, r.final_pos)


def _outward(robot, cur) -> np.ndarray | None:
    """A holding eef closer (xy) to the robot base than DEMO_MIN_RADIUS (the minimum over every training-demo frame)
    first moves radially out to it at its height (closer than that the elbow is almost fully
    folded and a holding travel stalls); None otherwise."""
    base = getattr(robot, "robot_base", None)
    if base is None:
        return None
    d = np.asarray(cur, dtype=np.float64)[:2] - np.asarray(base, dtype=np.float64)[:2]
    r = float(np.linalg.norm(d))
    if r >= DEMO_MIN_RADIUS or r < 1e-6:
        return None
    return np.r_[np.asarray(base, dtype=np.float64)[:2] + d / r * DEMO_MIN_RADIUS, float(cur[2])]


def descend_until_contact(robot, xy, *, z_contact: float, z_floor: float, gripper: float, rot: Rotation | None,
                          fast_a: float = 0.4, slow_a: float = 0.12, slow_from: float = 0.04, max_steps: int = 260,
                          hold_w: float | None = None, empty_w: float = EMPTY_W) -> ContactResult:
    """Descend at -fast_a, then -slow_a below z_contact + slow_from, servoing xy; stops on "stall" (relative to the commanded
    speed), "width_change", "floor", "hand_empty" (a suspicion; hold_w / empty_w from set_down), "max_steps" or "done"."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1)[:2]
    rot = robot.eef_rot if rot is None else rot
    w0 = robot.gripper_width
    z_prev = float(robot.eef_pos[2])
    a_prev, at_cmd, stalled_run, width_run, empty_run = None, 0, 0, 0, 0
    steps, stopped = 0, "max_steps"
    while True:
        if robot.done:
            stopped = "done"
            break
        eef = robot.eef_pos
        if eef[2] <= z_floor:
            stopped = "floor"
            break
        if steps >= max_steps:
            break
        a_z = -(fast_a if eef[2] > z_contact + slow_from else slow_a)
        if a_z != a_prev:
            a_prev, at_cmd = a_z, 0
        a = _action(robot, 0.0, rot, gripper)
        a[:2] = _pos_action(xy - eef[:2], DESCEND_XY_VMAX)
        a[2] = a_z
        if not robot.step(a):
            stopped = "done"
            break
        steps, at_cmd = steps + 1, at_cmd + 1
        z, w = float(robot.eef_pos[2]), robot.gripper_width
        stalled = at_cmd >= DESCEND_RAMP and z_prev - z < config.DESCEND_STALL_FRAC * abs(a_z) * MM_PER_STEP
        z_prev = z
        stalled_run = stalled_run + 1 if stalled else 0
        width_run = width_run + 1 if stalled and abs(w - w0) >= config.DESCEND_WIDTH_CHANGE else 0
        empty_run = empty_run + 1 if gripper > 0 and w <= empty_w else 0   # the maybe_empty rule
        if empty_run >= 2 and (hold_w is None or w < hold_w - 0.002):
            stopped = "hand_empty"
        elif width_run >= 2:
            stopped = "width_change"
        elif stalled_run >= config.DESCEND_STALL_STEPS:
            stopped = "stall"
        elif z <= z_floor:
            stopped = "floor"
        else:
            continue
        break
    eef = robot.eef_pos
    return ContactResult(stopped, float(eef[2]), steps, float(robot.gripper_width - w0), eef.copy())


def release(robot, *, reason: str, max_steps: int = 15) -> MoveResult:
    """Open the gripper holding pose (reason in "place" / "put_back" / "fixture"); stops when width >= OPEN_W for 2 steps
    or at max_steps. The only scripted opening of a holding hand: robot.release_reason = reason while it runs, so Robot's
    guard lets its a[6] = -1 through (every other opening of a blocked / HELD hand is refused there)."""
    if reason not in RELEASE_REASONS:
        raise ValueError(f"motion.release: reason {reason!r} not in {RELEASE_REASONS}")
    hold, rot = robot.eef_pos, robot.eef_rot
    steps, open_run, stopped = 0, 0, "max_steps"
    prev_reason = getattr(robot, "release_reason", None)
    robot.release_reason = reason
    try:
        while steps < max_steps:
            if not robot.step(_action(robot, _pos_action(hold - robot.eef_pos, FREE_STEP), rot, -1.0)):
                stopped = "done"
                break
            steps += 1
            open_run = open_run + 1 if robot.gripper_width >= OPEN_W else 0
            if open_run >= 2:
                stopped = "reached"
                break
    finally:
        robot.release_reason = prev_reason
    if robot.done and stopped == "max_steps":
        stopped = "done"
    return _move_result(robot, hold, rot, steps, stopped)


def close_gripper(robot, *, max_steps: int = 12) -> float:
    """Close the gripper in place; returns the final width."""
    hold, rot = robot.eef_pos, robot.eef_rot
    w_prev, still = robot.gripper_width, 0
    for _ in range(max_steps):
        if not robot.step(_action(robot, _pos_action(hold - robot.eef_pos, FREE_STEP), rot, 1.0)):
            break
        w = robot.gripper_width
        still = still + 1 if abs(w - w_prev) <= CLOSE_STABLE else 0
        w_prev = w
        if still >= 2 and w < OPEN_W:                # blocked by an object or shut: the fingers stopped
            break
    return robot.gripper_width


def lift(robot, dz: float, *, holding: bool) -> MoveResult:
    """Raise the eef by `dz` (holding speed when holding), not past what the arm reaches over this spot."""
    base = getattr(robot, "robot_base", None)
    if base is not None:
        z = float(robot.eef_pos[2])
        capped = min(z + float(dz), max(z, geometry.z_at_stretch(robot.eef_pos[:2], base, config.REACH_STRETCH)))
        if capped < z + float(dz) - 1e-3:
            config.rule("rise", z=round(z, 3), capped=round(capped, 3))
        dz = capped - z
    return servo(robot, robot.eef_pos + np.array([0.0, 0.0, float(dz)]), gripper=1.0 if holding else -1.0,
                 vmax=HOLD_STEP if holding else FREE_STEP,
                 max_steps=int(TRAVEL_STEPS * 2.5) if holding else TRAVEL_STEPS)


def _stall(k: int, progress: float, lag: float) -> bool:
    """Stall step. `lag` is measured to the UNCAPPED virtual target (it is never capped): against the target capped
    at `distance` a stop less than PUSH_STALL_LAG before `distance` could never stall (the push pressed on it to max_steps)."""
    return k >= PUSH_STALL_AFTER and progress < PUSH_STALL_PROGRESS and lag >= PUSH_STALL_LAG


def push_along(robot, start_xy, direction, distance, *, z, rot, gripper, ahead: float = 0.003, max_ahead: float = 0.02,
               lateral_line=None, stall_steps: int = 4, max_steps: int = 220, stop_fn=None) -> PushResult:
    """Bounded push along `direction` (virtual target ahead <= max_ahead of the hand, z held, rot servoed); stops on "stall"
    (lag to the uncapped target), "distance", "max_steps", "done" or the string of stop_fn(robot) (called every
    4 steps).
    s = progress along `direction` from `start_xy`; `lateral_line` = a point (xy) of the push line (None: start_xy);
    PushResult.travelled = s at the end, stall_s = s at the stall."""
    d = _unit2(direction)
    u = np.array([-d[1], d[0]])
    s0 = np.asarray(start_xy, dtype=np.float64).reshape(-1)[:2]
    line = s0 if lateral_line is None else np.asarray(lateral_line, dtype=np.float64).reshape(-1)[:2]
    rot = robot.eef_rot if rot is None else rot
    distance = float(distance)

    def s_of() -> float:
        return float((robot.eef_pos[:2] - s0) @ d)

    s_hand = s_of()
    s_free, stall, k, stopped, stall_s = s_hand, 0, 0, "max_steps", None
    while True:
        if robot.done:
            stopped = "done"
            break
        if s_hand >= distance - DIST_TOL:
            stopped = "distance"
            break
        if k >= max_steps:
            break
        c = robot.eef_pos
        s_free = min(s_free + ahead, s_hand + max_ahead)
        s_t = min(s_free, distance)     # == min(s_t + ahead, s_hand + max_ahead, distance)
        lat = float(np.clip((line - c[:2]) @ u, -PUSH_LATERAL, PUSH_LATERAL))
        a = _action(robot, 0.0, rot, gripper)
        a[:2] = np.clip((d * (s_t - s_hand) + u * lat) / POS_UNIT, -1.0, 1.0)
        a[2] = float(np.clip(np.clip(float(z) - c[2], -PUSH_Z, PUSH_Z) / POS_UNIT, -1.0, 1.0))
        if not robot.step(a):
            stopped = "done"
            break
        k += 1
        s_new = s_of()
        stall = stall + 1 if _stall(k - 1, s_new - s_hand, s_free - s_new) else 0
        s_hand = s_new
        if stall >= stall_steps:
            stopped, stall_s = "stall", s_hand
            break
        if stop_fn is not None and k % STOP_FN_EVERY == 0:
            r = stop_fn(robot)
            if r:
                stopped = str(r)
                break
    return PushResult(stopped, s_hand, k, robot.eef_pos.copy(), stall_s)


def arc_push(robot, centre_xy, radius, a_from, a_to, *, z, rot, gripper, speed: float = 0.005, max_ahead: float = 0.02,
             stall_steps: int = 4, max_steps: int = 260) -> PushResult:
    """The push_along law along an arc around `centre_xy` (tangential virtual target), for the microwave door.
    a_from / a_to: world polar angles (rad, about centre_xy) of the PUSHED LINE, i.e. the door line through the hinge in its
    start (opened) and end (past closed) positions, as arc_push(H, r, theta, -0.02 rad) gives them in door angles;
    NOT the hand's angles. The hand, on the circle of `radius`, may start off that line (behind a_from: s < 0, it moves free
    until the contact) and trails the door by its standoff, so with a_to past the stop the push ends on "stall".
    Direction and length come from wrap(a_to - a_from) (an arc shorter than pi; inputs may straddle +-pi).
    s = arc length of the hand from a_from toward a_to (PushResult.travelled / stall_s); "distance" = the hand reached a_to."""
    cx = np.asarray(centre_xy, dtype=np.float64).reshape(-1)[:2]
    radius, a_from = float(radius), float(a_from)
    arc = geometry.wrap(float(a_to) - a_from)
    sgn = 1.0 if arc >= 0 else -1.0
    total = abs(arc) * radius
    rot = robot.eef_rot if rot is None else rot

    def polar() -> tuple[float, float]:
        v = robot.eef_pos[:2] - cx
        return sgn * geometry.wrap(math.atan2(v[1], v[0]) - a_from) * radius, float(np.linalg.norm(v))

    s_hand, _ = polar()
    s_free, stall, k, stopped, stall_s = s_hand, 0, 0, "max_steps", None
    while True:
        if robot.done:
            stopped = "done"
            break
        if s_hand >= total - DIST_TOL:
            stopped = "distance"
            break
        if k >= max_steps:
            break
        c = robot.eef_pos
        s_hand, r_hand = polar()
        s_free = min(s_free + speed, s_hand + max_ahead)
        s_t = min(s_free, total)
        phi = a_from + sgn * s_hand / radius
        radial = np.array([math.cos(phi), math.sin(phi)])
        tangent = sgn * np.array([-radial[1], radial[0]])
        mv = tangent * (s_t - s_hand) + radial * float(np.clip(radius - r_hand, -PUSH_LATERAL, PUSH_LATERAL))
        a = _action(robot, 0.0, rot, gripper)
        a[:2] = np.clip(mv / POS_UNIT, -1.0, 1.0)
        a[2] = float(np.clip(np.clip(float(z) - c[2], -PUSH_Z, PUSH_Z) / POS_UNIT, -1.0, 1.0))
        if not robot.step(a):
            stopped = "done"
            break
        k += 1
        s_new, _ = polar()
        stall = stall + 1 if _stall(k - 1, s_new - s_hand, s_free - s_new) else 0
        s_hand = s_new
        if stall >= stall_steps:
            stopped, stall_s = "stall", s_hand
            break
    return PushResult(stopped, s_hand, k, robot.eef_pos.copy(), stall_s)


def go_home(robot, *, holding: bool, safe_z: float) -> MoveResult:
    """Travel back to the home pose (holding callers pass safe_z = carry_z(iid)).
    The home wrist is restored only with an empty hand; a held object keeps its wrist (no re-orientation while holding)."""
    return travel(robot, robot.home_pos, rot=None if holding else robot.home_rot, holding=holding, safe_z=safe_z)
