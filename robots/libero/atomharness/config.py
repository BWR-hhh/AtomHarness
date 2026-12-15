"""Constants and the cached loaders of the data files (data/*.json).

No asset geometry, no simulator state, no task / suite / episode keyed rule, no number tuned on the evaluation episodes.
Every number here is tagged: [robot] the robot's own model, [sensor] sensor / calibration, [demo] measured on the training
demos (data/*.json), [phys] physical law, [dd] design default, [cal] a calibration first guess, derived on TRAINING
(base-suite) layouts only, [libero] a LIBERO predicate threshold.

ONE ladder per step kind: [the chunked method] + the harness primitives.
"""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from robots.libero.atomharness.schema import Budgets, ClassInfo, PredKind

_LOG = logging.getLogger(__name__)

# ---- paths
DATA_DIR = Path(__file__).resolve().parent / "data"

# ---- robot, actions, gripper [api]
POS_UNIT = 0.05                 # m of position-goal delta per action unit
MM_PER_STEP = 0.0124            # m/step steady eef speed per action unit (linear, ~5-step ramp)
FREE_STEP = 0.02                # m max goal delta per step, free hand
HOLD_STEP = 0.008               # m max goal delta per step, holding
MAX_LEG_XY = 0.25               # m per across-leg (OSC flips beyond 0.30)
OPEN_W = 0.072                  # gripper width at or above: open
EMPTY_W = 0.0035                # only the upper cap of the class-aware empty_w(cls)
STABLE_W = 0.002                # width change below this between two readings: the fingers are blocked
WORKSPACE = ((-0.7, 0.45), (-0.7, 0.7), (-0.1, 1.45))
SCAN_OFFSETS = ((0.0, 0.0), (0.25, -0.18), (0.25, 0.18))   # wrist scan looks at home + offset [api]
SCAN_DZ = 0.05                  # wrist scan height over home z
ROBOT_HOME_IN_BASE = (0.455, 0.0, 0.260)   # robot base = home_pos - this (never read from the simulator) [con]

# ---- VLA chunk caps (x5 env steps). ONE formula for every label, the contract's chunk_cap = demo segment
# length / 5 + 4 [demo] (contracts.json, StartStat.chunk_cap); these per-kind values are used only for a StartStat without
# a cap (chunk_cap <= 0) [dd]
CHUNKS: dict = {"grasp": 20, "place": 30, "fixture": 40, "push": 30}


def chunk_cap(h, kind: str) -> int:
    """VLA chunk cap of a run from contract h (StartStat | None): h.chunk_cap when positive, else CHUNKS[kind] [dd]."""
    cap = int(getattr(h, "chunk_cap", 0) or 0)
    return cap if cap > 0 else int(CHUNKS[kind])


# ---- chunk layer. The per-chunk numbers of the demos (lengths, end boxes, dz, travel, twist)
# come from data/chunks.json [demo]; these are the run-time rules around them
CHUNK_CAP_SCALE = 1.5           # [dd] VLA chunk cap of a chunk = ceil(len_p95 * this / 5) + CHUNK_CAP_ADD
CHUNK_CAP_ADD = 2               # [dd]
REACH_STRETCH = 0.69            # [robot + dd] geometry.arm_stretch a harness move stays under: 0.70 is the elbow straight (singular)
WRIST_LIMIT = 2.80              # [robot + dd] joint 7 stops at +-2.8973; a wrist target past this is out of its reach
WRIST_WOUND = 2.2               # [robot + dd] |joint 7| (rad) above this: wound up towards its limit (nothing to check below it)
WRIST_TURN_MIN = 0.05           # [dd] rad: a smaller turn towards the limit is no turn (the servo's tolerance)
WRIST_FLIP_DEG = 150.0          # [dd] a wrist target this far off has no reliable rotation direction
WRIST_NEUTRAL = 0.785           # [robot] joint 7 of the home pose
WRIST_UNWIND_STEP = 0.7         # [dd] rad of wrist rotation per unwind stage (keeps every stage's rotation path unambiguous)
JOINT_LO = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)   # [robot] Panda joint limits (rad)
JOINT_HI = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
JOINT_LOCK_MARGIN = 0.05        # [robot + dd] rad: a joint this close to a limit is locked
POSTURE_STALL_M = 0.03          # [dd] a travel ending further off than this has stalled
POSTURE_JOINT_STEP = 0.3        # [dd] rad of the largest joint per waypoint of the way home (0.15 gives the same result, training scenes)
POSTURE_WP_STEPS = 40           # [dd] servo steps per waypoint of the way home
REACH_MAX = 0.713               # [robot + dd] geometry.arm_stretch where a hand-down arm stops for good (training scene: r 0.80, hand free)
SWING_MIN_GAIN = 0.02           # [dd] m of stretch a turn of the held object must gain to be worth it
POSTURE_FLOOR_M = 0.05          # [dd] the way home keeps the hand this far above the arm's mount surface (robot_base z)
ELBOW_STRAIGHT = -0.90          # [robot + dd] joint 4 (rad) above this: 7 cm of stretch left (its limit -0.07 is a few cm of eef travel away: q4 moves fast there)
FRONT_DETOUR_M = 0.08           # [dd] a blocked approach of a fixture part stands off this far along the front normal (a handle sticks out ~3 cm, the hand ~5 cm)
ENTRY_CLEAR_M = 0.03           # [dd] a held object enters a box through its measured front from this far beyond its own
#                               footprint radius in front of the face (0.01 when that point is out of reach, REACH_MAX)
CARRY_RISE_LEG = 0.03           # [dd] m: a rise to the carry height checks the elbow this often
V_ARRIVE = 0.004                # [dd] m per env step: an eef slower than this over the last chunk has arrived
Z_ARRIVE = 0.01                 # [dd] a lower chunk is at its anchor at eef z <= anchor z + this
CHUNK_TOL_M = 0.02              # [dd] end-box tolerance added to the demos' p10 / p90 (plus the anchor's perception sigma)
CHUNK_TEMPLATE_VLA = True       # [dd] a template prompt (an unseen noun, not in chunk_labels.json) goes to the VLA (rung 2)
# Which executor runs a chunk kind first. The kinds whose success is reaching a harness anchor that the VLA does not
# see (the approaches move_above, move_front, move_behind) go to the harness micro first; the other kinds go to the
# VLA first. Each keeps the other executor as its fallback.
CHUNK_HARNESS_FIRST = frozenset({"move_above", "move_behind", "move_front"})
# High-level rule: the harness does what perception + geometry can compute (where to go, to
# whom, in what order); the VLA does only what the harness cannot do well. A piece = ONE action in a span of time (cut
# where the action changes; motions at the same time are one action). A descent is two
# actions: the descent that coordinates describe (the harness: descend_to /
# descend_onto, down to ALIGN_H above the anchor) and the last centimetres onto the contact, where the hand is looked
# into place (the VLA: align_to / align_onto). The withdrawal after a contact and the wrist turn toward a fixture are
# harness actions already (place_retreat / the fixture retreat; the travel's rot). One scheme for every task: nothing
# here names a task, a suite or a cell.
# Ownership: a harness piece runs its micro and nothing else (no VLA "rescue" of a failed harness piece: a piece the
# harness cannot do is the VLA's from the start); a VLA piece runs the VLA (retry, then its micro as before).
SPLIT_DESCENT = True
HARNESS_KINDS = frozenset({"move_above", "move_front", "move_behind", "move_beside", "move_out", "carry_above", "descend_to",
                        "descend_onto", "lift", "release"})
# "release" (an object's, after align_onto) is the harness's: opening the fingers where the hand is needs no
# looking. release_part (letting go of a handle / knob) stays the VLA's.
# [demo] align_h (1693 demos): the 90th percentile of the height above a descent's end at
# which the hand is for the last time more than 5 mm off its final xy; per chunk group
ALIGN_H = {"grasp": 0.0276, "place": 0.0349, "fixture": 0.0224}
# The align pieces have their own prompts ("align the gripper to the X", "align the X onto the Y": chunks.piece_prompt).
CHUNK_MIN_N = 10               # [dd] per-prompt chunk statistics are used from this many demos up, else the kind's
CHUNK_OVERSHOOT_M = 0.02        # [dd] a move chunk below its end box floor by more than this went on to the next behaviour
CHUNK_SETTLE_W = 0.001          # [dd] finger width change per chunk below this: the fingers settled (close / open chunks)
LOWER_STALL_DZ = 0.003          # [dd] a lower chunk that fell less than this over 2 chunks (after moving) has stalled
LOWER_STALL_CHUNKS = 2          # [dd] ... over this many chunks
LOWER_MOVED_M = 0.01            # [dd] ... "after moving": the eef moved this far since the chunk started
LOWER_XY_MIN = 0.015            # [dd] lower check: xy within max(the kind's end xy_r_p90, this) + sigma of the anchor
LOWER_Z_BAND = (-0.015, 0.025)  # [dd] lower check: eef z within anchor z + this band
LIFT_MIN_DZ = 0.03              # [dd] lift check: risen this far above the close (= methods._LIFTED, L)
CLOSED_W = 0.0                  # [robot] finger separation (|q0| + |q1|) of a fully shut hand
PART_GRIP_W = 0.002             # [dd] a part grasp closed on something: width > CLOSED_W + this


def chunk_vla_cap(len_p95: float | None) -> int:
    """VLA chunk cap of one chunk from its demo length p95 (10 fps frames = env steps, 5 actions per VLA chunk):
    ceil(len_p95 * CHUNK_CAP_SCALE / 5) + CHUNK_CAP_ADD; a missing length -> CHUNKS["fixture"] // 4 [dd]."""
    if not len_p95:
        return int(CHUNKS["fixture"]) // 4
    return int(-(-float(len_p95) * CHUNK_CAP_SCALE // 5)) + CHUNK_CAP_ADD


# ---- fixture-step vocabulary
OP_VERB = {"open": "open", "close": "close", "turn_on": "turnon", "turn_off": "turnoff"}   # Step.op -> labels.json verb
KIND_OP = {PredKind.OPEN_DRAWER: "open", PredKind.CLOSE_DRAWER: "close", PredKind.OPEN_MICROWAVE: "open",
           PredKind.CLOSE_MICROWAVE: "close", PredKind.TURN_ON: "turn_on", PredKind.TURN_OFF: "turn_off"}   # atom kind -> Step.op
CLOSE_AFTER_PLACE = {"top_drawer": "top_drawer", "middle_drawer": "middle_drawer", "bottom_drawer": "bottom_drawer",
                     "interior": "door"}   # part of a VLA place target -> part of the close that may use the full start [con]

# ---- LIBERO predicate threshold [libero]: read by recovery's ON_OBJECT re-seat estimate only (verification uses the
# perception relations with demo end-state thresholds, goals)
ON_OBJECT_R = 0.03              # strict <

# ---- perception
# RED [cal] (red_count, resolution-free fractions of the counted burner disc): on iff red_px >= on_frac * region_px and
# red_px >= on_min_px; off iff red_px <= off_frac * region_px; counted only if region_px >= min_region_px_1024 * (res/1024)^2
# (absolute thresholds at 1024: on >= 200, off <= 20, region >= 2000; lit-and-empty 8207 red px [api])
RED = {"on_frac": 0.04, "on_min_px": 8, "off_frac": 0.004, "min_region_px_1024": 2000,
       "min_visible_frac": 0.5}   # [dd] below half the disc visible, "no red" is no evidence of off (occluded)
FLAT_PIECE_H = 0.012            # an unnamed scan piece thinner than this near a burner is surface relief (not an occluder)
# SIGMA [cal]: 1-sigma xy of a measurement by view. Wrist top-down with the camera <= wrist_ref_m from the top: wrist,
# scaled by distance / wrist_ref_m beyond; agent 1024; cheap 256; x occluded_x when occluded
SIGMA = {"wrist": 0.006, "wrist_ref_m": 0.40, "agent": 0.015, "cheap": 0.025, "occluded_x": 2.0}
TABLE_Z_BIAS = 0.0              # [cal] m added to the refined table_z; measured-vs-collision top: kitchen 0.895 vs 0.900,
                                # living room 0.425 vs 0.4368 [api, con]
SCAN_POINTS_MAX = 5000          # points per scan instance (ScanItem.points, Instance.extra["scan_points"])
LOOK_CACHE = True               # Perception.look returns the cached look while (camera, res, robot.env_steps) is unchanged

# ---- placement (the paired spots are split from the measured supports, goals)
RESEAT_ACCEPT_D = 0.025         # [dd] m: an ON_OBJECT placement estimated within this is not re-seated at once ([pred] bounds)

# ---- at_limit
STALL_STOPS = frozenset({"stall", "pushed_to_stop", "door_stalled", "knob_stall"})   # "the mechanism hit its stop"
KNOB_STALL_DEG = 10.0           # knob_turn orient ended by max_steps with ori_err_deg >= this while closed -> "knob_stall"

# ---- [cal] first guesses named in the module sections (calibrated)
DESCEND_STALL_FRAC = 0.3        # descend_until_contact: a step is stalled if z_prev - z < this * v_cmd
DESCEND_STALL_STEPS = 3         # consecutive stalled steps -> "stall"
DESCEND_WIDTH_CHANGE = 0.003    # |width - width_at_start| (m) on >= 2 stalled steps -> "width_change"
# open-drawer stop "pulled" (skill.open_drawer_stop): eef moved >= the demo pull travel p10 (fixture_priors.json "pull_travel"
# [demo]) along +front, or a cheap look measures that extension; these two [dd] values only when no prior exists
OPEN_PULL_M = 0.13
OPEN_EXT_M = 0.15
OVERRUN_BACK_M = 0.02           # top-drawer full "overrun": eef back along -front >= this after "pulled" became possible ...
OVERRUN_DROP_M = 0.05           # ... or descended more than this below its pull height
CLOSE_STOP_TRAVEL_M = 0.08      # close drawer / door stop: displacement along -front (drawer) or path length (door) >= this
CLOSE_STOP_SPEED = 0.002        # ... and speed < this (m/step) ...
CLOSE_STOP_CHUNKS = 2           # ... over the last this many chunks -> "pushed_to_stop" / "door_stalled"

# ---- [dd] design defaults shared by executor / methods
E2_MIN_WALL_S = 120.0           # E2: no new method starts when less wall time (s) than this remains ...
E2_MIN_ENV_STEPS = 300          # ... or fewer env steps than this; the current verification finishes, then the result is written
NEIGHBOUR_R = 0.15              # m: instances checked by `presence` around the grasp point (identity) and around the eef
                                # (blocked hand with nothing registered, methods.resolve_blocked_hand)

# ---- decisions that stay (generic; no eval-informed alternative is built)
TIME_BUDGET_S = 1500.0          # --time-budget-s of the sweep
PRECONDITION_ATOMS_IN_GOAL = False   # precondition atoms excluded from the final check and the result's atoms
# planner answers. There is no "contradiction" query (it would be a read of the success flag); the final check runs a
# fixed number of rounds instead
GIVE_UP_ACTION = {"lost": "fail_atom", "no_method": "fail_atom"}
# AGENT: an online LLM agent takes over a goal atom whose step ran out of methods (agent.py); off unless
# run.py --agent-takeover. It has no budget of its own. What bounds a takeover is what bounds
# the episode: Episode.check_budget (wall time, env steps, method runs), checked before every turn.
# AGENT_NUDGE_M is not a budget: it is what a `nudge` is (a short straight-line move; `move` is the long one).
AGENT_NUDGE_M = 0.10
AGENT_VLA_CHUNKS = 40           # action chunks of one `vla` call at most (default 20). One chunk is 5 control steps
# On(object, object) is not accepted from a measurement of the object
# that is much lower than its class's measured height: the object fell over at the target (a bottle lying across a bowl) and
# such a blob's centre is not the object's. The value sits below every correct accept seen in the training scenes.
ON_OBJECT_MIN_HEIGHT_RATIO = 0.75
CONTINUE_ACTION = {"identity": "resume"}

# ---- budgets (the dataclass defaults of schema.Budgets). Read-only: derive with dataclasses.replace
BUDGETS = Budgets(wall_s=TIME_BUDGET_S)

# ---- execution-method variants: the UNCONDITIONAL entries ("home" / "full" / "mirrored" are added by Method.variants);
# the integer a start builder / primitive receives for an entry is METHOD_VARIANTS[mid].index(entry). VLA starts:
# median = the contract's median start; high / low = +- max(spread z, 1 cm) [demo + dd]; insert_up2cm / operate_v1 +2 / +1 cm
# up; operate_v2 1 cm closer to the reference in xy [dd]
METHOD_VARIANTS = {
    "vla_grasp": ["median", "high", "low"], "vla_grasp_standin": ["median", "high", "low"],
    "vla_grasp_template": ["median", "high", "low"], "grasp_topdown": ["best", "rim_rot90", "pads_up_5mm"], "set_down": ["spot"],
    "vla_place": ["insert", "insert_up2cm"], "vla_place_standin": ["insert", "insert_up2cm"],
    "insert_enclosed": ["centre"], "vla_fixture": ["operate", "operate_v1", "operate_v2"],
    "vla_fixture_standin": ["operate", "operate_v1", "operate_v2"], "pull_open_drawer": ["pinch_topdown", "horizontal"],
    "push_close_drawer": ["fx8", "z_up_2cm", "lateral_m27mm"], "push_close_door": ["arc"],
    "knob_turn": ["fin", "lower_1cm", "yaw_plus_90"], "vla_push": ["operate", "operate_v1"], "push_slide": ["trailing_rim"],
    "pick_place": ["expand"], "put_back": ["old_spot"],
    # chunked methods: one entry each; the chunk loop retries inside the attempt
    "chunk_grasp": ["chunks"], "chunk_place": ["chunks"], "chunk_fixture": ["chunks"], "chunk_push": ["chunks"]}
# The generic label template (rung 4, unlabelled grasp classes only): the class description with any
# parenthesised note removed. One template, no per-class text
LABEL_TEMPLATE = "pick up the {noun}"


def empty_w(cls: ClassInfo | None) -> float:
    """Width at or below which a closed hand may be empty: min(EMPTY_W, p5 hold width - 1 mm); 0.0025 [dd] without widths.
    Raises only the maybe_empty suspicion; every consumer confirms by a look."""
    if cls is None or cls.grip_width is None:
        return 0.0025
    return min(EMPTY_W, cls.grip_width[0] - 0.001)


def template_label(cls: ClassInfo | None) -> str | None:
    """The generic label template for an unlabelled class: LABEL_TEMPLATE with the class description (text before any
    "(" note, lowercased, a leading article dropped); None without a description."""
    if cls is None or not (cls.description or "").strip():
        return None
    noun = re.sub(r"\s*\(.*$", "", cls.description).strip().lower()
    noun = re.sub(r"^(a|an|the)\s+", "", noun)
    return LABEL_TEMPLATE.format(noun=noun) if noun else None


# ---- loaders. classes.json / contracts.json / fixture_priors.json are built from the training demos and training
# layouts measured by our perception; labels.json is the label list of the training data (its BDDL "zone" field is
# informational only)
_FIXTURE_WORDS = ("cabinet", "stove", "microwave", "rack", "caddy", "basket")   # structural category words (vocabulary)


def _read(name: str) -> dict | None:
    path = DATA_DIR / name
    if not path.exists():
        return None
    with open(path) as f:
        d = json.load(f)
    if not isinstance(d, dict) or not isinstance(d.get("meta", {}), dict):
        raise ValueError(f"{name}: expected an object with a meta object")
    return d


def _fixture_kind(key: str, e: dict) -> str | None:
    """Fixture category: the entry's "fixture_kind" (or fixture_priors.json[key]["kind"]), else the first category word in the
    class key, else in the description; None for movables."""
    if e.get("kind") != "fixture":
        return None
    fk = e.get("fixture_kind") or (fixture_priors().get(key) or {}).get("kind")
    if fk in _FIXTURE_WORDS:
        return fk
    for text in (key, str(e.get("description", ""))):
        for w in _FIXTURE_WORDS:
            if w in text.lower():
                return w
    return None


def _tuple(v):
    return None if v is None else tuple(float(x) for x in v)


@lru_cache(maxsize=None)
def _classes_file() -> dict:
    """classes.json. Required: there is no fallback."""
    d = _read("classes.json")
    if d is None:
        raise FileNotFoundError(f"{DATA_DIR / 'classes.json'}: missing")
    if not isinstance(d.get("classes"), dict):
        raise ValueError("classes.json: missing object 'classes'")
    return d


@lru_cache(maxsize=None)
def classes() -> dict[str, ClassInfo]:
    """classes.json "classes" as ClassInfo (measured priors; JSON lists -> tuples; grasp_label from labels.json)."""
    grasp = {e.get("obj_cls"): lab for lab, e in labels()["labels"].items() if e.get("kind") == "grasp"}
    out = {}
    for key, e in _classes_file()["classes"].items():
        out[key] = ClassInfo(
            key=key, kind=str(e.get("kind", "movable")), fixture_kind=_fixture_kind(key, e),
            description=str(e.get("description", key.replace("_", " "))), shape=str(e.get("shape", "other")),
            size=_tuple(e.get("size")), size_p10=_tuple(e.get("size_p10")), size_p90=_tuple(e.get("size_p90")),
            symmetric_yaw=bool(e.get("symmetric_yaw", False)), grip_width=_tuple(e.get("grip_width")),
            n=int(e.get("n", 0) or 0), source=str(e.get("source", "classes")), grasp_label=grasp.get(key))
    return out


@lru_cache(maxsize=None)
def synonyms() -> dict[str, str]:
    """classes.json "synonyms": lowercased phrase -> class key (planner.parse_plan / parse_query)."""
    return {str(k).lower(): v for k, v in (_classes_file().get("synonyms") or {}).items()}


@lru_cache(maxsize=None)
def contracts_raw() -> dict:
    """Raw contracts.json ({"handovers": {label: {sub: {...}}}}); {"meta": {"absent": True}, "handovers": {}} while
    the file is absent: then every VLA method is not applicable ("no_contract") and the ladders run their primitives."""
    d = _read("contracts.json")
    if d is None:
        _LOG.warning("config: data/contracts.json absent -> no VLA start (every vla_* method not applicable)")
        return {"meta": {"absent": True}, "handovers": {}}
    if not isinstance(d.get("handovers"), dict):
        raise ValueError("contracts.json: missing object 'handovers'")
    return d


@lru_cache(maxsize=None)
def fixture_priors() -> dict:
    """Raw fixture_priors.json (fixture class -> priors measured on demos / training layouts); {} absent."""
    d = _read("fixture_priors.json") or {}
    return {k: v for k, v in d.items() if k != "meta"}


_CHUNK_LABEL_KEYS = ("label", "kind", "skill_kind", "skill", "obj", "target", "prep", "part", "n")


@lru_cache(maxsize=None)
def place_radius() -> dict:
    """place_radius.json: the training demos' p95 end offset of an object on an object; {} while absent."""
    return _read("place_radius.json") or {}


@lru_cache(maxsize=None)
def chunk_labels() -> dict:
    """chunk_labels.json (the 149 fine chunk prompts):
    {"labels": [{label, kind, skill_kind, skill, obj, target, prep, part, n}, ...]}."""
    d = _read("chunk_labels.json")
    if d is None or not isinstance(d.get("labels"), list):
        raise ValueError("chunk_labels.json: missing list 'labels'")
    for e in d["labels"]:
        for k in _CHUNK_LABEL_KEYS:
            if k not in e:
                raise ValueError(f"chunk_labels.json: {e.get('label')!r} misses key {k!r}")
    return d


@lru_cache(maxsize=None)
def chunk_data() -> dict:
    """chunks.json: {"kinds": {"<skill_kind>:<kind>": stats}, "labels": {prompt: stats}}; stats =
    n, len_p50 / len_p95 (10 fps frames), start_minus_anchor / end_minus_anchor (median, p10, p90 per axis, xy_r_p90), dz,
    travel_xy, twist_deg, dw, w_end (median, p10, p90)."""
    d = _read("chunks.json")
    if d is None or not isinstance(d.get("kinds"), dict) or not isinstance(d.get("labels"), dict):
        raise ValueError("chunks.json: missing objects 'kinds' / 'labels'")
    return d


@lru_cache(maxsize=None)
def labels() -> dict:
    """labels.json (the 46 coarse labels in machine form); "zone" is informational only."""
    d = _read("labels.json")
    if d is None or not isinstance(d.get("labels"), dict):
        raise ValueError("labels.json: missing object 'labels'")
    for lab, e in d["labels"].items():
        for k in ("kind", "subs", "verb", "obj_cls", "target_kind", "part", "modes"):
            if k not in e:
                raise ValueError(f"labels.json.labels.{lab}: missing key {k!r}")
    return d


def rule(name: str, **kw) -> None:
    """One line in the episode's python.log when a narrow rule acts, nothing else."""
    logging.getLogger("robots.libero.atomharness.rules").info("RULE %s %s", name, kw)
