"""Start-state contracts: the StartStat table of data/contracts.json (the only file read here) and the StartPose
builder of every VLA start, the multi-mode choice and the two full-start chain checks. No motion, no looks.

A contract is "where the demonstrated segment started relative to a MEASURED reference point" (the data builder
re-measures every demo segment with perception on its re-rendered RGB-D frame, eef from proprio): ref "object" = the
object's measured top centre, "target" = the target's measured top / opening centre (a fixture target: its part ref_point),
"part:<name>" = a fixture part ref_point (the harness always uses the TARGET part, so a stand-in trained on another drawer
starts at the target drawer), "home" = the robot's home pose. No asset geometry, no sim object pose, no task identity.

Fallback: no contracts.json, or no entry for a (label, sub) -> that VLA method / entry is not
applicable ("no_contract"); the ladder then runs its harness primitives. Never a sim pose.

robot_base everywhere = robot.home_pos - config.ROBOT_HOME_IN_BASE (proprioception at reset, never the simulator's).
"""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from robots.libero.atomharness import config, geometry
from robots.libero.atomharness.schema import (VLA_GRASP_METHODS, VLA_PLACE_METHODS, Attempt, ClassInfo, NotApplicable, StartPose,
                                     StartStat, TargetRef)

if TYPE_CHECKING:
    from robots.libero.atomharness.robot import Robot

GRASP_TOL = (0.006, 5.0)            # tol_m, tol_deg of every start [dd]
ACCEPT_MAX_M = 0.02                  # cap of the spread-based start acceptance (StartPose.notes["accept_m"])
REACH_XY = 0.80                     # [robot] reach test: |xyz - robot_base|_xy <= this ...
REACH_Z = (0.02, 0.45)              # ... and z in table_z + this band [robot + dd]
PUSH_REACH_Z_LO = 0.01              # a push start may sit lower (open fingers just above the table) [dd]
FACING_PAD_DEG = 15.0               # [dd] trained facing window = demo facing +- (spread + this)
HOME_XY_M, HOME_FRONT_DEG = 0.05, 10.0   # [dd] a "home" start only within this of a demonstrated reference pose
VARIANT_DZ = 0.01                   # [dd] minimum z step of the high / low variants (else the contract's z spread)
LOW_FLOOR = 0.015                   # [dd] a low variant keeps the start this far above the reference when the median does
UP = {"insert_up2cm": 0.02, "operate_v1": 0.01}   # [dd] z lift of these variant entries
TOWARD = {"operate_v2": 0.01}       # [dd] xy step toward the reference point of these entries
VERTICAL_TILT_DEG = 10.0            # [dd] a wrist tilted less than this comes down from above
_R_HOME = Rotation.from_matrix(np.diag([1.0, -1.0, -1.0]))   # nominal home wrist (tilt 0, yaw 0) [robot]


# ---- table
def _vec(v, n: int, name: str, where: str) -> tuple:
    if v is None or len(v) != n:
        raise ValueError(f"contracts.json {where}: {name} must have {n} numbers")
    return tuple(float(x) for x in v)


def _stat(label: str, sub: str, e: dict) -> StartStat:
    where = f"{label}|{sub}"
    for k in ("kind", "ref", "start_minus_ref"):
        if k not in e:
            raise ValueError(f"contracts.json {where}: missing key {k!r}")
    q = e.get("wrist_quat_xyzw")
    modes = []
    for m in e.get("modes") or ():
        modes.append({"start_minus_ref": _vec(m.get("start_minus_ref"), 3, "modes.start_minus_ref", where),
                      "wrist_quat_xyzw": None if m.get("wrist_quat_xyzw") is None else
                      _vec(m["wrist_quat_xyzw"], 4, "modes.wrist_quat_xyzw", where),
                      "spread": _vec(m.get("spread") or e.get("spread") or (0.0, 0.0, 0.0), 3, "modes.spread", where),
                      "next_kind": m.get("next_kind"), "n": int(m.get("n", 0) or 0),
                      "contact_minus_ref": dict(m.get("contact_minus_ref") or {})})   # the mode's own contact
    g = e.get("gripper_at_start", -1)
    return StartStat(label=label, sub=sub, kind=str(e["kind"]), ref=str(e["ref"]),
                     start_minus_ref=_vec(e["start_minus_ref"], 3, "start_minus_ref", where),
                     spread=_vec(e.get("spread") or (0.0, 0.0, 0.0), 3, "spread", where),
                     wrist_quat_xyzw=None if q is None else _vec(q, 4, "wrist_quat_xyzw", where),
                     gripper=1.0 if float(g) > 0 else -1.0, chunk_cap=int(e.get("chunk_cap", 0) or 0),
                     end_state=dict(e.get("end_state") or {}), n=int(e.get("n", 0) or 0), modes=tuple(modes),
                     ref_facing_deg=None if e.get("ref_facing_deg") is None else float(e["ref_facing_deg"]),
                     ref_facing_spread_deg=(None if e.get("ref_facing_spread_deg") is None
                                            else float(e["ref_facing_spread_deg"])),
                     ref_xy_demo=tuple(tuple(float(x) for x in p[:2]) for p in (e.get("ref_xy_demo") or ())),
                     alt_home=bool((e.get("alt_refs") or {}).get("home")), ref_part=e.get("ref_part"),
                     contact_minus_ref=dict(e.get("contact_minus_ref") or {}))


@lru_cache(maxsize=None)
def _table() -> dict[tuple[str, str], StartStat]:
    out = {}
    for label, subs in config.contracts_raw()["handovers"].items():
        for sub, e in (subs or {}).items():
            if e.get("start_minus_ref") is None:          # n == 0: no measured demo start (= no contract, D's convention)
                continue
            out[(label, sub)] = _stat(label, sub, e)
    return out


def load_table() -> dict[tuple[str, str], StartStat]:
    """contracts.json "handovers" as {(label, sub): StartStat}; {} while the file is absent, and a (label, sub) whose
    demos gave no measured start (start_minus_ref null) is left out (fallback: that VLA method is not applicable)."""
    return dict(_table())


# ---- helpers
def _heading(v) -> float:
    return math.atan2(float(v[1]), float(v[0]))


def _unit2(v) -> np.ndarray | None:
    v = np.asarray(v, dtype=float).reshape(-1)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _tilt_deg(rot: Rotation) -> float:
    return math.degrees(math.acos(float(np.clip(-rot.as_matrix()[2, 2], -1.0, 1.0))))


def check_reach(xyz: np.ndarray, robot_base, table_z: float, z_lo: float = REACH_Z[0]) -> None:
    """[robot] reach box of a start: NotApplicable("unreachable") beyond REACH_XY from the base or outside the z band."""
    xyz = np.asarray(xyz, dtype=float)
    dxy = float(np.linalg.norm(xyz[:2] - np.asarray(robot_base, dtype=float)[:2]))
    if dxy > REACH_XY or not table_z + z_lo <= xyz[2] <= table_z + REACH_Z[1]:
        raise NotApplicable("unreachable", f"xy {dxy:.3f} m from the base, z {xyz[2] - table_z:+.3f} m over the table")


# ---- modes (multi-mode grasps)
def modes(h: StartStat) -> list[dict]:
    """The demonstrated start modes of h: h.modes, else h itself as the one mode."""
    if h.modes:
        return [dict(m) for m in h.modes]
    return [{"start_minus_ref": h.start_minus_ref, "wrist_quat_xyzw": h.wrist_quat_xyzw, "spread": h.spread,
             "next_kind": None, "n": h.n}]


def _mode(h: StartStat, mode: str) -> dict:
    ms = modes(h)
    if not mode:
        return ms[0]
    k = int(mode[1:]) if mode.startswith("m") and mode[1:].isdigit() else -1
    if not 0 <= k < len(ms):
        raise ValueError(f"{h.label}: mode {mode!r} not in 0..{len(ms) - 1}")
    return ms[k]


def choose_mode(h: StartStat, next_kind: str | None) -> str:
    """Grasp mode ("" for one mode, else "m<k>"): the mode whose demos were followed by a place of next_kind (most demos);
    none matches -> the mode whose wrist is nearest the home wrist (the smaller wrist rotation from home, a joint-7 headroom
    proxy [robot]). Selected by the observable next step only (no task text)."""
    if not h.modes:
        return ""
    ms = modes(h)
    hits = [k for k, m in enumerate(ms) if next_kind is not None and m.get("next_kind") == next_kind]
    if hits:
        return f"m{max(hits, key=lambda k: (ms[k]['n'], -k))}"

    def turn(k: int) -> float:
        q = ms[k].get("wrist_quat_xyzw")
        return 0.0 if q is None else float((Rotation.from_quat(q) * _R_HOME.inv()).magnitude())
    return f"m{min(range(len(ms)), key=lambda k: (turn(k), k))}"


# ---- facing (fixture / push / fixture-target place starts)
def facing_delta(h: StartStat, live_deg: float | None) -> float:
    """Rotation (rad, about z) that carries the demonstrated reference facing onto the live one: 0 when h records no facing;
    NotApplicable("facing_unknown") when h does and the live facing is unmeasured, ("yaw_out_of_range") when the difference
    exceeds the demo spread + FACING_PAD_DEG."""
    if h.ref_facing_deg is None:
        return 0.0
    if live_deg is None:
        raise NotApplicable("facing_unknown", f"{h.label}|{h.sub}: live facing unmeasured")
    d = geometry.wrap(math.radians(float(live_deg) - h.ref_facing_deg))
    lim = float(h.ref_facing_spread_deg or 0.0) + FACING_PAD_DEG
    if abs(math.degrees(d)) > lim:
        raise NotApplicable("yaw_out_of_range", f"{h.label}|{h.sub}: facing {math.degrees(d):+.1f} deg from the demos "
                                                f"(window +-{lim:.1f})")
    return d


# ---- the one start builder
def start_pose(h: StartStat, ref_xyz, entry: str, *, mode: str = "", live_facing_deg: float | None = None,
               pose_mode: str | None = None, variant: int = 0) -> StartPose:
    """StartPose of contract h at the measured reference ref_xyz: xyz = ref + start_minus_ref (of `mode`), wrist = the demo
    wrist, both rotated about z by facing_delta(h, live_facing_deg); the variant entry adjusts it (median / insert / operate:
    as demonstrated; high / low: z +- max(spread z, VARIANT_DZ), low kept >= LOW_FLOOR above the reference when the median
    is; insert_up2cm / operate_v1: up 2 / 1 cm; operate_v2: 1 cm toward the reference in xy). Gripper as in the demo start;
    approach "above" for a grasp or a near-vertical wrist, "front" (notes["front"] = the live facing) for a tilted start in
    front of a faced reference, else "direct". Raises NotApplicable (facing) before anything else."""
    m = _mode(h, mode)
    d = facing_delta(h, live_facing_deg)
    ref = np.asarray(ref_xyz, dtype=float).reshape(3)
    off = np.asarray(m["start_minus_ref"], dtype=float).copy()
    off[:2] = _rot2(d) @ off[:2]
    dz_step = max(float(m["spread"][2]) if m.get("spread") is not None else 0.0, VARIANT_DZ)
    if entry == "high":
        off[2] += dz_step
    elif entry == "low":
        floor = min(off[2], LOW_FLOOR)
        off[2] = max(off[2] - dz_step, floor)
    off[2] += UP.get(entry, 0.0)
    if entry in TOWARD:
        u = _unit2(-off[:2])
        if u is not None:
            off[:2] += TOWARD[entry] * u
    q = m.get("wrist_quat_xyzw")
    rot = (Rotation.from_euler("z", d) * Rotation.from_quat(q)) if q is not None else _R_HOME
    xyz = ref + off
    tilt = _tilt_deg(rot)
    notes = {"contract": [h.label, h.sub, mode], "ref": [round(float(v), 4) for v in ref], "ref_kind": h.ref,
             "offset": [round(float(v), 4) for v in off], "facing_delta_deg": round(math.degrees(d), 2),
             "n": int(m.get("n") or h.n), "wrist_default": q is None, "entry": entry}
    if m.get("spread") is not None:      # acceptance only (the servo still aims at xyz): half the demo start spread
        notes["accept_m"] = round(min(ACCEPT_MAX_M, 0.5 * float(np.linalg.norm(np.asarray(m["spread"], float)))), 4)
    approach = "above" if tilt < VERTICAL_TILT_DEG or h.kind == "grasp" else "direct"   # a grasp start: from above
    if tilt >= VERTICAL_TILT_DEG and live_facing_deg is not None and off[2] < 0.05:
        f = np.array([math.cos(math.radians(live_facing_deg)), math.sin(math.radians(live_facing_deg))])
        if float(off[:2] @ f) > 0.02:                       # in front of the faced reference: come in along -front
            approach = "front"
            notes["front"] = [round(float(f[0]), 4), round(float(f[1]), 4)]
    kind_mode = pose_mode or {"grasp": f"grasp:{mode or 'top'}", "place": "insert", "fixture": "operate",
                              "push": "operate"}.get(h.kind, h.sub)
    return StartPose(xyz=xyz, rot=rot, gripper=float(h.gripper), approach=approach, tol_m=GRASP_TOL[0],
                     tol_deg=GRASP_TOL[1], mode=kind_mode, variant=variant, notes=notes)


def home_start(robot: Robot, h: StartStat, live_ref_xy, live_facing_deg: float | None) -> StartPose:
    """Home start (robot.home_pos / home_rot) of a contract whose demos start at home (ref "home" or alt_refs.home):
    only when the live measured reference lies within HOME_XY_M of one demonstrated reference position (h.ref_xy_demo) and,
    when both facings are known, within HOME_FRONT_DEG of the demo facing; else NotApplicable("layout_differs")."""
    if not (h.ref == "home" or h.alt_home) or not h.ref_xy_demo or live_ref_xy is None:
        raise NotApplicable("layout_differs", f"{h.label}|{h.sub}: no demonstrated reference pose to compare")
    xy = np.asarray(live_ref_xy, dtype=float).reshape(-1)[:2]
    d_xy = min(float(np.linalg.norm(xy - np.asarray(p, dtype=float))) for p in h.ref_xy_demo)
    d_front = None
    if h.ref_facing_deg is not None and live_facing_deg is not None:
        d_front = abs(math.degrees(geometry.wrap(math.radians(float(live_facing_deg) - h.ref_facing_deg))))
    if d_xy > HOME_XY_M or (d_front is not None and d_front > HOME_FRONT_DEG):
        raise NotApplicable("layout_differs", f"{h.label}: reference {d_xy:.3f} m / "
                                              f"{'?' if d_front is None else f'{d_front:.1f}'} deg from the demos")
    return StartPose(xyz=np.array(robot.home_pos, dtype=float), rot=robot.home_rot, gripper=float(h.gripper),
                     approach="direct", tol_m=GRASP_TOL[0], tol_deg=GRASP_TOL[1], mode="home", variant=0,
                     notes={"contract": [h.label, h.sub, ""], "d_xy_m": round(d_xy, 4),
                            "d_front_deg": None if d_front is None else round(d_front, 2)})


# ---- the open hand vs fixture boxes (robot hand geometry only [robot])
HAND_HALF_XY = (0.031, 0.103)       # Panda hand body footprint half sizes along eef x / eef y (the finger axis) [robot]
HAND_FACE_ABOVE = 0.035             # its lower face this far above the grip site [robot]
FINGER_TIP_BELOW = 0.0095           # the open fingertips this far below the grip site [robot]
FINGER_HALF_XY = (0.011, 0.0645)    # the open fingers' footprint [robot]
MIRROR_TURNS = (math.pi, math.pi / 2, -math.pi / 2)   # the start turned about a yaw-symmetric object, in order [dd]


def _obb_overlap(c1, R1, h1, c2, R2, h2) -> bool:
    """2-D oriented boxes (centre, 2x2 axes, half sizes) overlap (separating axis test)."""
    d = np.asarray(c2, dtype=float) - np.asarray(c1, dtype=float)
    for R in (R1, R2):
        for k in range(2):
            ax = R[:, k]
            r1 = sum(abs(float(ax @ R1[:, j])) * h1[j] for j in range(2))
            r2 = sum(abs(float(ax @ R2[:, j])) * h2[j] for j in range(2))
            if abs(float(ax @ d)) > r1 + r2:
                return False
    return True


def fixture_margin(half_xy, sigma_xy: float, sigma_yaw: float) -> float:
    """The 1-sigma growth of a measured fixture box: its centre sigma and its yaw sigma times the half diagonal, in
    quadrature."""
    return float(math.hypot(float(sigma_xy), float(np.hypot(*np.asarray(half_xy, dtype=float)[:2])) * float(sigma_yaw)))


def hand_hits(p: StartPose, boxes, *, pad: float = 0.0) -> list[int]:
    """Ids of the FIXTURE boxes (primitives.obstacle_boxes tuples (centre_xy, R 2x2, half_xy, top_z, sigma_xy, id, kind,
    sigma_yaw), measured footprints) that the OPEN hand at the start pose p would meet (hand body over a box whose top is
    above its lower face, or the fingers over a box whose top is above the fingertips), each box grown by its 1-sigma
    fixture_margin + pad."""
    yaw = geometry.yaw_of(p.rot.as_matrix())
    Rh = _rot2(yaw)
    z, out = float(p.xyz[2]), []
    for b in boxes:
        c, R, h, top, s, j = b[:6]
        if len(b) > 6 and b[6] != "fixture":
            continue
        g = np.asarray(h, dtype=float) + fixture_margin(h, s, b[7] if len(b) > 7 else 0.0) + pad
        if (top > z + HAND_FACE_ABOVE and _obb_overlap(p.xyz[:2], Rh, HAND_HALF_XY, c, R, g)) or \
                (top > z - FINGER_TIP_BELOW and _obb_overlap(p.xyz[:2], Rh, FINGER_HALF_XY, c, R, g)):
            out.append(int(j))
    return out


def turned_start(p: StartPose, centre_xy, turn: float) -> StartPose:
    """The start p turned by `turn` rad about the vertical through the object's centre (offset and wrist together: the
    same grasp of a yaw-symmetric object from the other side); notes["turned_deg"]."""
    c = np.asarray(centre_xy, dtype=float).reshape(-1)[:2]
    xy = c + _rot2(turn) @ (np.asarray(p.xyz, dtype=float)[:2] - c)
    return dataclasses.replace(p, xyz=np.array([xy[0], xy[1], float(p.xyz[2])]), rot=Rotation.from_euler("z", turn) * p.rot,
                               notes={**p.notes, "turned_deg": round(math.degrees(turn), 1)})


def mirrored_start(p: StartPose, centre_xy, cls: ClassInfo | None, boxes) -> StartPose | None:
    """Extra grasp start for a yaw-symmetric class (measured ClassInfo.symmetric_yaw) whose contract start p puts the open
    hand on a fixture box: the first of MIRROR_TURNS whose turned start is clear; None when p is clear, the class is not
    yaw-symmetric, or no turn clears it."""
    if cls is None or not cls.symmetric_yaw or not hand_hits(p, boxes):
        return None
    for t in MIRROR_TURNS:
        q = turned_start(p, centre_xy, t)
        if not hand_hits(q, boxes):
            return q
    return None


# ---- full-start chains
def full_start_ok(h: StartStat | None, last: Attempt | None, target: TargetRef, eef: np.ndarray) -> bool:
    """Close full start allowed: the last attempt was a VLA place into the same fixture, its part maps to target.part by
    CLOSE_AFTER_PLACE, it stopped "released", and the eef moved < 0.02 m since (h unused: the start is the eef)."""
    return (last is not None and last.method in VLA_PLACE_METHODS and last.target is not None
            and last.target.id == target.id and config.CLOSE_AFTER_PLACE.get(last.target.part) == target.part
            and last.stop == "released" and float(np.linalg.norm(np.asarray(eef) - last.eef_end)) < 0.02)


def place_full_ok(h: StartStat | None, last: Attempt | None, obj_id: int, eef: np.ndarray) -> bool:
    """Place full start allowed: the last attempt was a VLA grasp of obj_id that stopped "grasped" with outcome ok, and the
    eef moved < 0.05 m since (h unused: the start is the eef)."""
    return (last is not None and last.method in VLA_GRASP_METHODS and last.obj == obj_id and last.stop == "grasped"
            and last.outcome.ok and float(np.linalg.norm(np.asarray(eef) - last.eef_end)) < 0.05)
