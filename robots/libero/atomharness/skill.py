"""VLA runner: the chunk loop (per-chunk proprio), the per-kind stop rules (each a
schema.StopRule), and the VLA end / retreat moves. Chunk caps: config.chunk_cap (the
contract's seg_len / 5 + 4). The loop ends on robot.done only (the step guard); no stop rule reads env.terminated,
no LIBERO zone / predicate geometry (push: goals.zone_margin on the measured zone), demo numbers from fixture_priors.json.

"pushed_to_stop" / "door_stalled" are in config.STALL_STOPS (at_limit evidence).

The `trace` dict a StopRule receives (one per run_vla call): "widths", "zs", "close_frac", "eef" ((3,) per chunk), "env_steps"
(robot.env_steps after each chunk), "eef_start", "width_start", "steps_start", "cmd_start" (robot.gripper_cmd at the run
start); a rule keeps its own per-run state under its own key ("grasp", "place", "open", "red", "push"; "guard",
"twist") and nothing else.

The chunk stop rules (arrive / lower / close / lift / open / holding / travel-stall / twist-stall,
any_stop) take every number from their caller (chunks.py: chunks.json demo statistics around a measured anchor).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from robots.libero.atomharness import config, fixtures, geometry, motion, perception  # noqa: F401  (run-time edges)
from robots.libero.atomharness import robot as robot_mod  # noqa: F401
from robots.libero.atomharness.schema import ClassInfo, FixtureModel, PredKind, Region, StopRule, Tri, VlaResult

if TYPE_CHECKING:
    from robots.libero.atomharness.perception import Perception
    from robots.libero.atomharness.registry import Registry
    from robots.libero.atomharness.robot import Robot

FIXTURE_OPS = ("open", "close", "turn_on", "turn_off")   # Step.op values
GRASP_LIFT_M = 0.03             # grasp: lifted >= this above z_min of the closed chunks
NOTHING_LIFT_M = 0.01           # closed_on_nothing: not lifting (below this)
RELEASE_OPEN_M = 0.012          # place: opened this far past the held width [api]
DROP_BELOW_HOLD_M = 0.002       # place: dropped iff below hold_w - this
ZONE_MARGIN_M = 0.01            # [dd] push: origin this far inside the zone box
FIXTURE_RETREAT_M = 0.05        # fixture_end: back along -approach_axis
PLACE_RISE_M = 0.08             # [dd] place_retreat: drawer / caddy / rack / flat targets
MW_PULL_OUT_M = 0.15            # place_retreat: microwave, out along +front at the release height
TURN_ON_WRIST_RAD = 1.05        # [demo] the demos' wrist yaw turn of "turn on the stove" (+57-60 deg); used only when
                                # fixture_priors.json has no knob_turn "on" for the stove class (turn_on_wrist_rad)
# p99 over the training demos (grasp segments, LeRobot `state`, 10 fps) of the eef's lateral (xy) displacement
# from the close (finger width 1 cm below open) to the lift of 0.03 m. A label not listed (literal / off-vocabulary prompts): the all-label p99.
GRASP_DRIFT_P99 = {"pick up the alphabet soup": 0.0207, "pick up the bbq sauce": 0.0335, "pick up the black bowl": 0.0550,
                   "pick up the book": 0.0320, "pick up the butter": 0.0437, "pick up the chocolate pudding": 0.0786,
                   "pick up the cream cheese": 0.0424, "pick up the ketchup": 0.0260, "pick up the milk": 0.0304,
                   "pick up the moka pot": 0.0378, "pick up the orange juice": 0.0318, "pick up the salad dressing": 0.0308,
                   "pick up the tomato sauce": 0.0294, "pick up the white mug": 0.0600, "pick up the wine bottle": 0.0420,
                   "pick up the yellow and white mug": 0.0647}
GRASP_DRIFT_ALL_P99 = 0.0547


# ---- the chunk loop
def run_vla(robot: Robot, label: str, kind: str, *, max_chunks: int, stop: StopRule) -> VlaResult:
    """For c < max_chunks: "done" once the robot's step guard is set (robot.done: env ended / truncated / step cap; the
    success flag is never read apart from it), else a = robot.vla_chunk(label), append width, eef z and mean(a[:, 6] > 0),
    r = stop(c, robot, a, trace), break on r; "budget" when the chunks run out. VlaResult.terminated = robot.done."""
    eef0, steps0 = np.array(robot.eef_pos, dtype=float), int(robot.env_steps)
    trace: dict = {"widths": [], "zs": [], "close_frac": [], "eef": [], "env_steps": [], "eef_start": eef0,
                   "width_start": float(robot.gripper_width), "steps_start": steps0, "cmd_start": float(robot.gripper_cmd)}
    result, n = "budget", 0
    for c in range(max_chunks):
        if robot.done:
            result = "done"
            break
        a = robot.vla_chunk(label)
        if a is None:                                         # Robot refuses once done
            result = "done"
            break
        a, n = np.asarray(a, dtype=float), c + 1
        eef = np.array(robot.eef_pos, dtype=float)
        trace["widths"].append(float(robot.gripper_width))
        trace["zs"].append(float(eef[2]))
        trace["close_frac"].append(float(np.mean(a[:, 6] > 0)))
        trace["eef"].append(eef)
        trace["env_steps"].append(int(robot.env_steps))
        r = stop(c, robot, a, trace)
        if r:
            result = r
            break
    return VlaResult(label=label, kind=kind, chunks=n, stop=result, widths=list(trace["widths"]), zs=list(trace["zs"]),
                     close_frac=list(trace["close_frac"]), eef_start=eef0, eef_end=np.array(robot.eef_pos, dtype=float),
                     terminated=bool(robot.done), env_steps=int(robot.env_steps) - steps0)


# ---- helpers of the stop rules
def _g(trace: dict) -> tuple[float, float]:
    """(width of this chunk, width of the previous chunk or at the start)."""
    w = trace["widths"]
    return w[-1], (w[-2] if len(w) > 1 else trace["width_start"])


def _closed_cmd(a: np.ndarray) -> bool:
    return bool(np.all(np.asarray(a)[:, 6] > 0))


def _unit2(v) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(-1)[:2]
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("front_xy must be a non-zero horizontal vector")
    return v / n


def _path(trace: dict) -> tuple[list[np.ndarray], list[int]]:
    return [trace["eef_start"], *trace["eef"]], [trace["steps_start"], *trace["env_steps"]]


def _slow(pts: list[np.ndarray], steps: list[int]) -> bool:
    """Mean eef speed over the last CLOSE_STOP_CHUNKS chunks < CLOSE_STOP_SPEED (m/step)."""
    k = config.CLOSE_STOP_CHUNKS
    if len(pts) <= k:
        return False
    ds = steps[-1] - steps[-1 - k]
    return ds > 0 and float(np.linalg.norm(pts[-1] - pts[-1 - k])) / ds < config.CLOSE_STOP_SPEED


# ---- stop rules (exact)
def grasp_drift_max(label: str | None) -> float:
    """The label's demo p99 lateral displacement close -> lift 0.03 (GRASP_DRIFT_P99), else the all-label p99."""
    return float(GRASP_DRIFT_P99.get((label or "").strip().lower(), GRASP_DRIFT_ALL_P99))


def grasp_stop(empty_w: float) -> StopRule:
    """"grasped" iff all-close command, lifted >= 0.03 above z_min of the closed chunks, g < OPEN_W and (blocked or g <= empty_w);
    "closed_on_nothing" iff g <= empty_w in 2 consecutive closed chunks with lift < 0.01. No descent rule, no width-vs-class gate.
    Drift guard: a closed, holding hand (g < OPEN_W, blocked or g <= empty_w) whose eef xy left the xy of the first
    all-close chunk by more than GRASP_DRIFT_ALL_P99 (grasp_stop_label: the label's own p99) is "grasped" too: the VLA stops
    before it drags the object sideways; the identity check lifts and decides."""
    return _grasp_rule(empty_w, GRASP_DRIFT_ALL_P99)


def grasp_stop_label(empty_w: float, label: str | None) -> StopRule:
    """grasp_stop with the drift limit of the label's demos (grasp_drift_max(label))."""
    return _grasp_rule(empty_w, grasp_drift_max(label))


def _grasp_rule(empty_w: float, lim: float) -> StopRule:
    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        st = trace.setdefault("grasp", {"z_min": None, "nothing": 0, "xy_close": None})
        g, g_prev = _g(trace)
        z, closed = trace["zs"][-1], _closed_cmd(a)
        if closed:
            st["z_min"] = z if st["z_min"] is None else min(st["z_min"], z)
        lift = 0.0 if st["z_min"] is None else z - st["z_min"]
        blocked = empty_w < g < config.OPEN_W and abs(g - g_prev) <= config.STABLE_W
        holding = g < config.OPEN_W and (blocked or g <= empty_w)
        # a thin hold (bbq cap, bowl rim) reads like a shut hand: a lifted closed hand goes to the identity check
        if closed and lift >= GRASP_LIFT_M and holding:
            return "grasped"
        if closed:
            xy = np.asarray(trace["eef"][-1], dtype=float)[:2]
            if st.get("xy_close") is None:
                st["xy_close"] = xy
            elif holding and float(np.linalg.norm(xy - st["xy_close"])) > lim:
                st["drift"] = round(float(np.linalg.norm(xy - st["xy_close"])), 4)
                return "grasped"
        st["nothing"] = st["nothing"] + 1 if (closed and g <= empty_w and lift < NOTHING_LIFT_M) else 0
        return "closed_on_nothing" if st["nothing"] >= 2 else None
    return rule


def place_stop(empty_w: float, hold_w: float) -> StopRule:
    """"released" iff the fingers were blocked and now g >= min(OPEN_W, w_min + 0.012) and g > g_prev; "dropped" (a suspicion)
    iff, before any release, g <= empty_w and g < hold_w - 0.002 in 2 consecutive closed-command chunks. A place starts
    holding: a closed command with g < OPEN_W at the run start counts as blocked, a thin hold (<= empty_w) included."""
    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        w0 = trace["width_start"]
        # a thin hold (bowl rim, bbq cap) reads <= empty_w and never meets the per-chunk blocked test (grasp)
        holding = w0 < config.OPEN_W and trace.get("cmd_start", 1.0) > 0
        st = trace.setdefault("place", {"blocked": holding, "w_min": w0, "drop": 0})
        g, g_prev = _g(trace)
        if empty_w < g < config.OPEN_W and abs(g - g_prev) <= config.STABLE_W:
            st["blocked"] = True
        st["w_min"] = min(st["w_min"], g)
        if st["blocked"] and g >= min(config.OPEN_W, st["w_min"] + RELEASE_OPEN_M) and g > g_prev:
            return "released"
        dropping = _closed_cmd(a) and g <= empty_w and g < hold_w - DROP_BELOW_HOLD_M
        st["drop"] = st["drop"] + 1 if dropping else 0
        return "dropped" if st["drop"] >= 2 else None
    return rule


def pull_travel(fixture_cls: str | None) -> float | None:
    """[demo] p10 of the demonstrated drawer pull travel of the fixture class (fixture_priors.json "pull_travel": a number or
    [p10, p50, p90]); None without a prior."""
    v = (config.fixture_priors().get(fixture_cls or "") or {}).get("pull_travel")
    if v is None:
        return None
    return float(v[0] if isinstance(v, (list, tuple)) else v)


def turn_on_wrist_rad(fixture_cls: str | None) -> float:
    """[demo] wrist yaw turn of the demonstrated turn-on (fixture_priors.json knob_turn "on", absolute), else TURN_ON_WRIST_RAD."""
    kt = (config.fixture_priors().get(fixture_cls or "") or {}).get("knob_turn") or {}
    v = kt.get("on")
    return abs(float(v)) if v is not None else TURN_ON_WRIST_RAD


def open_drawer_stop(front_xy: np.ndarray, perc: Perception, model: FixtureModel, part: str, *, full: bool,
                     pull_m: float | None = None) -> StopRule:
    """"pulled" iff the eef moved >= the pull travel (pull_m = the demo pull travel p10 [demo], else OPEN_PULL_M [dd]) along
    +front from its minimum, or a cheap look every 2 chunks measures drawer_extension(part) >= it (OPEN_EXT_M without a
    prior; stop test only, never stored); a `full` segment that started at home (full) also stops "overrun" after "pulled"
    became possible: back >= OVERRUN_BACK_M along -front or > OVERRUN_DROP_M below the pull height (generic for every
    drawer level, no per-label rule)."""
    overrun = full
    f = _unit2(front_xy)
    pull = float(pull_m) if pull_m is not None else config.OPEN_PULL_M
    ext_min = float(pull_m) if pull_m is not None else config.OPEN_EXT_M

    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        st = trace.get("open")
        if st is None:
            p0 = trace["eef_start"]
            st = trace["open"] = {"s_min": float(f @ p0[:2]), "s_peak": float(f @ p0[:2]), "pulling": False, "z_pull": None,
                                  "ext": []}
        p = trace["eef"][-1]
        s = float(f @ p[:2])
        if s < st["s_min"]:                                   # still approaching the handle: the pull starts from here
            st.update(s_min=s, s_peak=s, pulling=False, z_pull=None)
        st["s_peak"] = max(st["s_peak"], s)
        if s - st["s_min"] >= pull:
            return "pulled"
        if c % 2 == 1:                                        # one cheap look every 2 chunks (the fingers are never used)
            r = fixtures.drawer_extension(model, part, perc.cheap_look(purpose="open_drawer_stop"))
            st["ext"].append(None if r is None else round(float(r[0]), 4))
            if r is not None and r[0] >= ext_min:
                return "pulled"
        if overrun:
            # once the pull has begun (the eef moved OVERRUN_BACK_M out from its minimum; its z then = the pull height: the
            # hand may still come down onto the bar after the along-front minimum), a move back or a descent ends the run
            if not st["pulling"] and st["s_peak"] - st["s_min"] >= config.OVERRUN_BACK_M:
                st.update(pulling=True, z_pull=float(p[2]))
            if st["pulling"] and (st["s_peak"] - s >= config.OVERRUN_BACK_M or p[2] < st["z_pull"] - config.OVERRUN_DROP_M):
                return "overrun"
        return None
    return rule


def close_drawer_stop(front_xy: np.ndarray) -> StopRule:
    """"pushed_to_stop" iff the eef displacement along -front >= CLOSE_STOP_TRAVEL_M and the speed < CLOSE_STOP_SPEED (m/step)
    over the last CLOSE_STOP_CHUNKS chunks."""
    f = _unit2(front_xy)

    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        pts, steps = _path(trace)
        s = [float(f @ p[:2]) for p in pts]
        # measured from the most-forward point: a full start (above the open drawer) first comes out in front of the handle
        if max(s) - s[-1] >= config.CLOSE_STOP_TRAVEL_M and _slow(pts, steps):
            return "pushed_to_stop"
        return None
    return rule


def _red(perc: Perception, look, burner_xy, level: float, exclude, radius: float | None):
    """perc.red_count with the measured burner radius when perception takes it, else without."""
    if radius is not None:
        try:
            return perc.red_count(look, burner_xy, level, exclude=exclude, radius=radius)
        except TypeError:
            pass
    return perc.red_count(look, burner_xy, level, exclude=exclude)


def turn_on_stop(perc: Perception, burner_xy: np.ndarray, plate_level: float, *, exclude: list[np.ndarray] = (),
                 radius: float | None = None, turn_rad: float = TURN_ON_WRIST_RAD) -> StopRule:
    """"lit" after perc.red_count(perc.cheap_look(...), burner_xy, plate_level, exclude=exclude) read on == TRUE on the burner
    disc (one safe_raw_obs per chunk until then), at the earliest one chunk later (the old stop), and then only once the turn
    reached the demonstrated end (red fires just past the knob's 0.5, LIBERO's on threshold, and the undamped
    joint drifted back across it after the release; the demos end at q 0.87-0.90): the VLA commanded the gripper open
    (its own release, the demos' end) in a chunk since the red reading, or the wrist yaw turned >= TURN_ON_WRIST_RAD since
    the pinch (the first all-close chunk), or as many chunks after the red reading as the pinch -> red part took (min 1;
    the rest of the turn, 0.5 -> 0.88, is shorter than 0 -> 0.5)."""
    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        st = trace.setdefault("red", {"counts": [], "on_at": None, "pinch_at": None, "yaw0": None, "opened": False})
        if st["pinch_at"] is None and _closed_cmd(a):
            st["pinch_at"], st["yaw0"] = c, _yaw(robot)
        if st["on_at"] is not None:
            st["opened"] = st["opened"] or bool(np.any(np.asarray(a)[:, 6] <= 0))
            turned = None if st["yaw0"] is None else geometry.wrap(_yaw(robot) - st["yaw0"])
            st["turned"] = None if turned is None else round(float(turned), 4)
            k = max(1, st["on_at"] - (st["pinch_at"] if st["pinch_at"] is not None else st["on_at"]))
            if st["opened"] or (turned is not None and abs(turned) >= turn_rad) or c - st["on_at"] >= k:
                return "lit"
            return None
        rc = _red(perc, perc.cheap_look(purpose="turn_on_stop"), burner_xy, plate_level, exclude, radius)
        st["counts"].append([int(rc.red_px), int(rc.region_px)])
        if rc.on == Tri.TRUE:
            st["on_at"] = c
        return None
    return rule


def _yaw(robot) -> float | None:
    rot = getattr(robot, "eef_rot", None)
    return None if rot is None else float(geometry.yaw_of(rot.as_matrix()))


def close_door_stop() -> StopRule:
    """"door_stalled" iff the eef path length >= CLOSE_STOP_TRAVEL_M and the speed < CLOSE_STOP_SPEED (m/step) over the last
    CLOSE_STOP_CHUNKS chunks."""
    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        pts, steps = _path(trace)
        length = float(sum(np.linalg.norm(q - p) for p, q in zip(pts[:-1], pts[1:])))
        return "door_stalled" if length >= config.CLOSE_STOP_TRAVEL_M and _slow(pts, steps) else None
    return rule


def push_stop(perc: Perception, registry: Registry, plate_id: int, plate_cls: ClassInfo, zone: Region, every: int = 4) -> StopRule:
    """Every `every` chunks: m = perc.measure(cheap look, registry.predict(plate_id)[0], plate_cls,
    exclude=registry.exclude_points(keep=(plate_id,))); "plate_in_zone" iff m's centre lies inside the MEASURED zone with
    margin >= ZONE_MARGIN_M (goals.zone_margin, G; no LIBERO site geometry)."""
    from robots.libero.atomharness import goals as _goals          # lazy: goals is a later layer than skill (no import cycle)

    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        if (c + 1) % every:
            return None
        st = trace.setdefault("push", {"margins": []})
        m = perc.measure(perc.cheap_look(purpose="push_stop"), registry.predict(plate_id)[0], plate_cls,
                         exclude=registry.exclude_points(keep=(plate_id,)))
        if m is None:
            st["margins"].append(None)
            return None
        margin = float(_goals.zone_margin(np.asarray(m.centre_xy, dtype=float)[:2], zone))
        st["margins"].append(round(margin, 4))
        return "plate_in_zone" if margin >= ZONE_MARGIN_M else None
    return rule


# ---- chunk stop rules: one factory per chunk kind; every number comes from the caller (chunks.py:
# the chunk's demo statistics of chunks.json around the MEASURED anchor, and config's [dd] rules). Proprio only.
def _speed(trace: dict) -> float:
    """eef speed (m per env step) over the last chunk of the run."""
    pts, steps = _path(trace)
    ds = steps[-1] - steps[-2]
    return float(np.linalg.norm(pts[-1] - pts[-2])) / ds if ds > 0 else 0.0


def demo_frame(v, yaw: float) -> np.ndarray:
    """A live world offset (3,) expressed in the demos' frame: its xy rotated by -yaw about z (yaw = the facing delta that
    carries the demonstrated reference facing onto the live one, contracts.facing_delta)."""
    v = np.asarray(v, dtype=float).reshape(3).copy()
    c, s = np.cos(-yaw), np.sin(-yaw)
    v[:2] = np.array([[c, -s], [s, c]]) @ v[:2]
    return v


def arrive_stop(anchor, lo, hi, *, yaw: float = 0.0, v_arrive: float, overshoot_z: float) -> StopRule:
    """move_* / carry_above: "overshoot" once the eef z is below overshoot_z (the end box floor - CHUNK_OVERSHOOT_M: the policy
    went on to the next behaviour); "arrived" once eef - anchor, in the demos' frame (demo_frame), lies inside [lo, hi] on every
    axis and the eef moved slower than v_arrive (m per env step) over the last chunk."""
    a0, lo, hi = (np.asarray(x, dtype=float).reshape(3) for x in (anchor, lo, hi))

    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        p = np.asarray(trace["eef"][-1], dtype=float)
        if p[2] < overshoot_z:
            return "overshoot"
        d = demo_frame(p - a0, yaw)
        if bool(np.all(d >= lo) and np.all(d <= hi)) and _speed(trace) < v_arrive:
            return "arrived"
        return None
    return rule


def lower_stop(anchor, xy_tol: float, *, z_arrive: float, stall_dz: float, moved_m: float, stall_chunks: int = 2) -> StopRule:
    """lower_to / lower_onto: "at_anchor" once the eef z <= anchor z + z_arrive with the eef xy within xy_tol of the anchor;
    "gripper_flip" when the chunk commanded the gripper against the run start's command (a close of an open hand, an opening
    of a closed one: the policy began the next behaviour); "stalled" once the eef fell less than stall_dz over the last stall_chunks
    chunks after it moved >= moved_m since the run started."""
    a0 = np.asarray(anchor, dtype=float).reshape(3)

    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        p = np.asarray(trace["eef"][-1], dtype=float)
        if p[2] <= a0[2] + z_arrive and float(np.linalg.norm(p[:2] - a0[:2])) <= xy_tol:
            return "at_anchor"
        g = np.asarray(a)[:, 6]
        closed0 = float(trace.get("cmd_start", -1.0)) > 0
        if (not closed0 and bool(np.any(g > 0))) or (closed0 and bool(np.any(g < 0))):
            return "gripper_flip"
        pts, _ = _path(trace)
        moved = max(float(np.linalg.norm(q - pts[0])) for q in pts) >= moved_m
        w = max(1, int(stall_chunks))
        if moved and len(pts) >= w + 1 and float(pts[-1][2] - pts[-1 - w][2]) > -stall_dz:
            return "stalled"
        return None
    return rule


def close_stop(settle_w: float) -> StopRule:
    """grasp / grasp_part: "closed" once the chunk commanded the gripper shut (every action) and the finger width changed less
    than settle_w over it."""
    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        g, g_prev = _g(trace)
        return "closed" if _closed_cmd(a) and abs(g - g_prev) < settle_w else None
    return rule


def _elbow_straight(robot) -> bool:
    """Joint 4 near its upper limit (proprioception); False without a reading."""
    q = getattr(robot, "elbow", None)
    return q is not None and float(q) >= config.ELBOW_STRAIGHT


def lift_stop(z_ref: float, dz_lo: float, dz_hi: float, empty_w: float, *, v_arrive: float) -> StopRule:
    """lift: "dropped" when the finger width is at or below empty_w (nothing left between the fingers); "lifted" once the eef
    rose >= dz_hi above z_ref (the eef z at the close), or >= dz_lo and moved slower than v_arrive over the last chunk, or
    >= LIFT_MIN_DZ with the elbow nearly straight."""
    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        if trace["widths"][-1] <= empty_w:
            return "dropped"
        dz = float(trace["zs"][-1]) - float(z_ref)
        if dz >= dz_hi or (dz >= dz_lo and _speed(trace) < v_arrive):
            return "lifted"
        if dz >= config.LIFT_MIN_DZ and _elbow_straight(robot):   # off the table; further up the arm locks straight
            config.rule("lift", dz=round(dz, 3))
            return "lifted"
        return None
    return rule


def open_stop(hold_w: float, settle_w: float) -> StopRule:
    """release / release_part: "released" once the finger width >= min(OPEN_W, hold_w + RELEASE_OPEN_M) and changed less than
    settle_w over the last chunk (settled)."""
    need = min(config.OPEN_W, float(hold_w) + RELEASE_OPEN_M)

    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        g, g_prev = _g(trace)
        return "released" if g >= need and abs(g - g_prev) < settle_w else None
    return rule


def holding_stop(rule: StopRule, empty_w: float) -> StopRule:
    """`rule` for a chunk that carries something in the hand (carry_above / lower_onto): first "dropped" when the width read
    <= empty_w with an all-close command in 2 consecutive chunks (place_stop's drop suspicion)."""
    def guarded(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        st = trace.setdefault("guard", {"empty": 0})
        st["empty"] = st["empty"] + 1 if _closed_cmd(a) and trace["widths"][-1] <= empty_w else 0
        if st["empty"] >= 2:
            return "dropped"
        return rule(c, robot, a, trace)
    return guarded


def travel_stall_stop(p_ref, travel_min: float) -> StopRule:
    """pull: "travel_stalled" once the eef moved >= travel_min (xy) from p_ref (the eef where the chunk began) and has slowed
    below CLOSE_STOP_SPEED over the last CLOSE_STOP_CHUNKS chunks (`_slow`)."""
    p0 = np.asarray(p_ref, dtype=float).reshape(3)

    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        pts, steps = _path(trace)
        if float(np.linalg.norm(pts[-1][:2] - p0[:2])) >= travel_min and _slow(pts, steps):
            return "travel_stalled"
        return None
    return rule


TWIST_STALL_DEG = 2.0           # [dd] turn: a wrist that turned less than this over CLOSE_STOP_CHUNKS chunks has stopped


def twist_stall_stop(rot0, twist_min_deg: float) -> StopRule:
    """turn: "twist_stalled" once the wrist turned >= twist_min_deg from rot0 (the wrist where the chunk began) and turned
    less than TWIST_STALL_DEG over the last CLOSE_STOP_CHUNKS chunks."""
    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        st = trace.setdefault("twist", {"deg": []})
        rot = getattr(robot, "eef_rot", None)
        if rot is None or rot0 is None:
            return None
        st["deg"].append(float(np.degrees((rot * rot0.inv()).magnitude())))
        k = config.CLOSE_STOP_CHUNKS
        if st["deg"][-1] >= twist_min_deg and len(st["deg"]) > k and st["deg"][-1] - st["deg"][-1 - k] < TWIST_STALL_DEG:
            return "twist_stalled"
        return None
    return rule


def any_stop(*rules: StopRule) -> StopRule:
    """The first stop any of `rules` returns; every rule is called on every chunk (each keeps its own per-run state)."""
    def rule(c: int, robot, a: np.ndarray, trace: dict) -> str | None:
        out = [r(c, robot, a, trace) for r in rules]
        return next((x for x in out if x), None)
    return rule


# ---- end / retreat moves
def _moved(out: dict, key: str, r) -> None:
    out[key] = {"stopped_by": r.stopped_by, **({"err_m": round(float(r.err_m), 4)} if hasattr(r, "err_m") else {})}


def fixture_end(robot: Robot, op: str, approach_axis: np.ndarray, *, safe_z: float) -> dict:
    """End sequence after a VLA fixture stop (op = Step.op, ValueError otherwise): closed fingers -> release("fixture") in
    place first, for every op; then retreat 0.05 m along -approach_axis and rise to safe_z."""
    if op not in FIXTURE_OPS:
        raise ValueError(f"fixture_end: op {op!r} is not a Step.op {FIXTURE_OPS}")
    steps0 = int(robot.env_steps)
    out: dict = {"op": op, "released": False}
    closed = robot.gripper_width < config.OPEN_W or robot.gripper_cmd > 0
    if closed and not robot.done:
        # no motion while the fingers are shut: lifting a pinched knob drags it back, and the retreat of a close whose fist
        # ends on the handle drags the drawer / door open again (a close pushes, it holds nothing to keep)
        _moved(out, "release", motion.release(robot, reason="fixture"))
        out["released"] = True
    grip = -1.0 if out["released"] or robot.gripper_cmd <= 0 else 1.0   # never opens outside a release
    ax = np.zeros(3)
    v = np.asarray(approach_axis, dtype=float).reshape(-1)
    ax[:len(v[:3])] = v[:3]
    n = float(np.linalg.norm(ax))
    if n > 1e-9 and not robot.done:
        _moved(out, "retreat", motion.servo(robot, np.array(robot.eef_pos, dtype=float) - FIXTURE_RETREAT_M * ax / n,
                                            gripper=grip))
    p = np.array(robot.eef_pos, dtype=float)
    if p[2] < safe_z and not robot.done:
        _moved(out, "rise", motion.servo(robot, np.array([p[0], p[1], safe_z]), gripper=grip))
    out.update(eef_end=[round(float(v), 4) for v in robot.eef_pos], steps=int(robot.env_steps) - steps0,
               done=bool(robot.done))
    return out


def place_retreat(robot: Robot, target_kind: PredKind, front: np.ndarray | None, *, safe_z: float) -> dict:
    """Retreat after a VLA place that ended "released" (not called when methods.full_close_next holds): microwave ->
    push_along(+front, 0.15, gripper=-1) at the release height, then rise; drawer, caddy, rack, flat targets -> rise 0.08."""
    steps0 = int(robot.env_steps)
    kind = PredKind(target_kind)
    out: dict = {"target_kind": kind.value}
    if robot.done:
        out["skipped"] = "done"
    elif kind is PredKind.IN_MICROWAVE:
        if front is None:                                     # rising inside the cavity would hit its ceiling: stay
            out["skipped"] = "front_unknown"
        else:
            p = np.array(robot.eef_pos, dtype=float)
            r = motion.push_along(robot, p[:2], _unit2(front), MW_PULL_OUT_M, z=float(p[2]), rot=robot.eef_rot, gripper=-1.0)
            out["pull_out"] = {"stopped_by": r.stopped_by, "travelled": round(float(r.travelled), 4)}
            p = np.array(robot.eef_pos, dtype=float)
            if p[2] < safe_z and not robot.done:
                _moved(out, "rise", motion.servo(robot, np.array([p[0], p[1], safe_z]), gripper=-1.0))
    else:
        _moved(out, "rise", motion.lift(robot, PLACE_RISE_M, holding=False))
    out.update(eef_end=[round(float(v), 4) for v in robot.eef_pos], steps=int(robot.env_steps) - steps0)
    return out
