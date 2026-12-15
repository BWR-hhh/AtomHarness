"""Every cross-module type of the harness (ClassInfo = measured class prior,
StartStat = contracts.json handover): dataclasses, enums, exceptions, Protocols, TypedDicts and the
frozen method / reason vocabularies. No logic beyond `to_jsonable` / `to_json` and `Verdict.closes_atom`.

Run-time imports: numpy, scipy.spatial.transform and the standard library only; the service classes named in annotations
(Robot, Perception, Registry, Receipts, ArtifactWriter) are imported under TYPE_CHECKING.
"""
from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:                                   # annotations only: no run-time import, no cycle
    from robots.libero.atomharness.robot import Robot
    from robots.libero.atomharness.perception import Perception
    from robots.libero.atomharness.registry import Registry
    from robots.libero.atomharness.log import Receipts, ArtifactWriter


class _ToJson:
    """Mixin of every dataclass except Look, Mask, ScanItem and ScanResult."""

    def to_json(self) -> dict:
        return to_jsonable(self)


class Tri(str, enum.Enum):
    TRUE = "true"; FALSE = "false"; UNKNOWN = "unknown"


@dataclass(frozen=True)
class Verdict(_ToJson):
    value: Tri
    margin: float | None = None     # signed; >0 inside/satisfied. metres, or rad / px for joint & red tests
    tol: float | None = None        # tolerance the margin was compared with
    at_limit: bool = False          # UNKNOWN because the LIBERO threshold is below resolution but the mechanism hit its stop
    reason: str = ""
    evidence: dict = field(default_factory=dict)   # frozen keys used across modules: IN_MICROWAVE "dr_inside": bool and
                                                   # "dr_margin": float (m, signed)
    meas: dict = field(default_factory=dict, compare=False, repr=False)
        # dict[int, Measurement]: every fresh measurement of a RESTING / IN_FIXTURE instance taken to reach this verdict.
        # Read ONLY by the executor (registry.update once, when it receives the verdict); never serialized. No HELD instance.
    parts: dict = field(default_factory=dict, compare=False, repr=False)
        # PartsMap: fixture id -> part name -> the fresh PartState (made only by fixtures.refresh_part) of every
        # fixture part this verification measured. Read ONLY by the executor (registry.set_part); never serialized.

    @property
    def closes_atom(self) -> bool: return self.value is Tri.TRUE or (self.value is Tri.UNKNOWN and self.at_limit)


class Camera(str, enum.Enum):
    AGENT = "agentview"; WRIST = "robot0_eye_in_hand"


@dataclass
class Look:
    look_id: int                    # monotonically increasing per episode
    camera: Camera
    res: int                        # 256 (cheap) / 512 / 1024
    env_step: int
    rgb: np.ndarray                 # (H,W,3) uint8, natural orientation
    world: np.ndarray               # (H,W,3) float32 world xyz, NaN where invalid
    K: np.ndarray                   # 3x3 for this resolution
    T_cam2world: np.ndarray         # 4x4
    eef_pos: np.ndarray             # eef at capture
    # (a Look may be passed as an ARGUMENT across modules; it is never stored in a serialized dataclass or a free dict)
    purpose: str
    cheap: bool = False             # from raw_obs (256) instead of a render
    saved: dict = field(default_factory=dict)   # artifact name -> path when persisted


@dataclass
class Mask:
    look_id: int
    mask: np.ndarray                # (H,W) bool
    score: float
    n_px: int
    prompt_rc: tuple[int, int]      # (row, col) of the point prompt


@dataclass
class Measurement(_ToJson):
    origin: np.ndarray              # (3,) LIBERO body-origin estimate (class rule)
    top_z: float
    bottom_z: float
    centre_xy: np.ndarray           # (2,) middle of the p2-p98 extents in the principal frame
    yaw: float | None               # principal-axis heading, rad (mod pi unless polarity known)
    extents: tuple[float, float]    # (along principal axis, across) p2-p98, metres
    sigma_xy: float
    sigma_z: float
    n_points: int
    look_id: int
    lying: bool = False             # toppled (height < 0.6 x nominal and long side > 0.8 x nominal height)
    occluded: bool = False
    # (no support field: "stands on" is Registry.support_of(iid))
    extra: dict = field(default_factory=dict)   # FROZEN keys, all optional:
    # "support_z": float, "support_kind": "table"|"instance"|"fixture"|"flat_level", "fallback": "depth_component",
    # "side_bottom": bool, "new_support_rc": [row, col]; handle classes (moka pot; mugs the first three only): "handle_xy",
    # "body_xy", "handle_axis" (unit, signed toward the handle), "handle_px", "handle_axis_dark", "handle_from"


class InstStatus(str, enum.Enum):
    RESTING = "resting"; HELD = "held"; IN_FIXTURE = "in_fixture"; LOST = "lost"; UNKNOWN = "unknown"


@dataclass
class PartState(_ToJson):
    name: str                       # PART NAME: "top_drawer" | "middle_drawer" | "bottom_drawer" | "top" | "burner" |
                                    # "knob" | "door" | "interior" | "back_compartment"
    ref_point: np.ndarray           # world reference point of the contracts [con  fixture table]
    joint: float | None             # drawer: LIBERO qpos estimate (= -extension, m); door: hinge qpos estimate (rad, <=0); None if n/a
    joint_sigma: float | None
    measured_step: int
    extra: dict = field(default_factory=dict)   # FROZEN keys: "fin_top", "handle_front", "door_free_edge", "extension",
                                    # "theta", "site_centre"; region parts: "source", "sigma_xy"


PartsMap = dict[int, dict[str, PartState]]   # fixture instance id -> part name -> fresh PartState: the ONE type of
                                             # Verdict.parts, StartResult.parts and goals.region_for(parts=...)


@dataclass
class FixtureModel(_ToJson):
    kind: str                       # "cabinet" | "stove" | "microwave" | "rack" | "caddy" | "basket"
    cls: str                        # class key, e.g. "wooden_cabinet"
    origin: np.ndarray              # LIBERO body origin estimate (3,)
    yaw: float                      # body yaw (local x heading), rad
    front: np.ndarray | None        # (2,) unit, None = unknown
    facing_source: str              # "measured" | "demo_prior" | "unknown"
    sigma_xy: float
    sigma_yaw: float
    parts: dict[str, PartState]
    look_ids: list[int]
    fitted_step: int


@dataclass
class Instance(_ToJson):
    id: int
    cls: str                        # class key from data/classes.json, "unknown" before naming, "other" if unclassified
    name: str                       # planner phrase ("" before naming)
    large: bool                     # scan blob > 0.15 m extent or > 0.15 m tall (fixture candidate)
    meas: Measurement | None
    status: InstStatus
    pred_origin: np.ndarray         # predicted origin for association
    pred_sigma: float
    last_seen_step: int
    fixture: FixtureModel | None = None
    held_offset_xy: np.ndarray | None = None   # eef_xy - origin_xy (while HELD), refreshed by refresh_held
    hang: float | None = None                  # eef_z - bottom_z (while HELD), same refresh
    hold_w: float | None = None                # gripper width when the hold was confirmed (drop detection)
    container_id: int | None = None             # IN_FIXTURE: fixture instance id
    container_part: str | None = None           # IN_FIXTURE: the place step's target.part; set with container_id
    crop_png: bytes | None = None
    aliases: list[int] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)   # {env_step, origin, status, why, look_id}
    extra: dict = field(default_factory=dict)   # "scan_points": (N,3) float32, N <= 5000 (the only array; skipped by to_json,
                                                # used by fixtures.fit); "provisional": True for REOBSERVE-born IDs


class PredKind(str, enum.Enum):
    ON_OBJECT = "on_object"         # On(a, movable b): LIBERO ObjectState.check_ontop (3 cm rule)
    IN_BASKET = "in_basket"
    ON_BURNER = "on_burner"
    ON_CAB_TOP = "on_cabinet_top"
    ON_RACK = "on_rack"
    ON_ZONE = "on_table_zone"
    IN_DRAWER = "in_drawer"
    IN_MICROWAVE = "in_microwave"
    IN_CADDY = "in_caddy"           # the one spelling
    OPEN_DRAWER = "open_drawer"
    CLOSE_DRAWER = "close_drawer"
    OPEN_MICROWAVE = "open_microwave"
    CLOSE_MICROWAVE = "close_microwave"
    TURN_ON = "turn_on"
    TURN_OFF = "turn_off"


TRANSPORT_KINDS = {PredKind.ON_OBJECT, PredKind.IN_BASKET, PredKind.ON_BURNER, PredKind.ON_CAB_TOP, PredKind.ON_RACK,
                   PredKind.ON_ZONE, PredKind.IN_DRAWER, PredKind.IN_MICROWAVE, PredKind.IN_CADDY}


@dataclass(frozen=True)
class TargetRef(_ToJson):
    id: int | None = None           # instance id (object or fixture)
    part: str | None = None         # ALWAYS the canonical part of the atom kind (column "part"), set by goals.normalize
    rel: str | None = None          # "front" | "behind" | "left" | "right" (table zone)
    ref: int | None = None          # reference instance of rel


@dataclass
class GoalAtom(_ToJson):
    idx: int
    kind: PredKind
    obj: int | None
    target: TargetRef
    manner: str | None              # "push" | None
    source: str                     # "planner" | "precondition" | "keep" | "revised"
    raw: dict                       # planner / revised atoms: the ParsedAtom as parsed, incl. raw["pos"]; keep atoms: {};
                                    # precondition atoms: {"e_need": float, "parent_sid": int}
    verdict: Verdict | None = None  # the atom's latest logged verdict: written ONLY by the executor
    status: str = "pending"         # "pending" | "done" | "done_at_limit" | "unresolved" | "failed" | "skipped"
    reseats: int = 0                # RESEATs pushed for this atom (budget reseats_per_atom)
    regrasps: int = 0               # drops of this atom's object = REGRASPs pushed (budget regrasps_after_drop)
    wrong_instance: int = 0         # WRONG_INSTANCE outcomes of this atom's GRASPs; 2 -> ASK_PLANNER("identity")
    final_tries: int = 0            # repairs made by the final check (F-rules)
    pre_count: dict = field(default_factory=dict)  # per-ATOM precondition counter: "clear:<target id>" -> times inserted
# Atom numbering: every function that creates GoalAtoms numbers its new atoms len(atoms), len(atoms)+1, ...; the executor
# appends them at once, in order. So atoms[i].idx == i always, and every `order` list holds GoalAtom.idx values.


@dataclass
class Region(_ToJson):
    kind: str                       # "disc" (3 cm rule) | "box" (LIBERO in_box) | "under" (LIBERO site under) | "zone" (table zone)
    centre: np.ndarray              # (3,) world
    R: np.ndarray                   # 3x3 site world rotation (LIBERO xmat convention)
    half: np.ndarray                # (3,) LIBERO site size (half sizes, local)
    z_window: tuple[float, float] | None   # for "under"/"zone": (lo, hi) of q.z / (pos.z - zone_z)
    radius: float | None            # for "disc"
    support_top_z: float | None     # physical surface the placed object's bottom rests on (region_for)
    floor_z: float | None           # lowest the placed object's bottom may go (descent floor; target bottom + 0.005)
    contact_with: int | None        # instance id whose contact LIBERO requires (proxy only)
    sigma: float                    # 1-sigma xy uncertainty of the region estimate (s_r)
    source: str                     # "measured:<how>" | "fallback:<rule>"
    polygon: np.ndarray | None = None   # (N, 2) measured xy outline of the support / opening


class StepKind(str, enum.Enum):
    GRASP = "grasp"; PLACE = "place"; PUSH = "push"; FIXTURE = "fixture"; PUT_BACK = "put_back"


@dataclass
class Step(_ToJson):
    sid: int
    kind: StepKind
    atom: int | None                # GoalAtom.idx served; None ONLY for the steps of put_back_steps
    obj: int | None
    target: TargetRef | None        # PUT_BACK: the target the object must be moved OFF, None = back to its pre-grasp origin
    op: str | None = None           # FIXTURE: "open" | "close" | "turn_on" | "turn_off" = config.KIND_OP[atom kind];
                                    # the label verb is ALWAYS config.OP_VERB[op], never op itself
    next_atom: int | None = None    # GRASP: the transport atom it serves (mode selection, pairing)
    origin: str = "plan"            # "plan" | "precondition" | "recovery" | "final_check" | "revised"
    attempts: list = field(default_factory=list)   # list[Attempt]
    status: str = "pending"         # "pending" | "done" | "failed" | "skipped" | "expanded"
    pre_count: dict = field(default_factory=dict)  # "open:..." precondition key -> times inserted for this step (at most 1;
                                                   # drawer open 2); "clear:..." is counted per atom (GoalAtom.pre_count)


@dataclass(frozen=True)
class MethodSpec(_ToJson):
    mid: str                        # one of METHOD_IDS
    rung: int                       # 1 exact label, 2 stand-in label, 3 harness primitive, 4 = generic label template
    label: str | None = None        # VLA prompt for VLA methods
    contract: tuple[str, str] | None = None   # (label, sub) key in contracts.json
    mode: str = ""                  # grasp mode: "" (one mode) or "m<k>" = StartStat.modes[k] (chosen by the next place kind)
    params: dict = field(default_factory=dict)


@dataclass
class StartPose(_ToJson):
    xyz: np.ndarray
    rot: Rotation
    gripper: float                  # -1 open / +1 closed
    approach: str                   # "above" (come down vertically) | "front" (come in along -front) | "direct"
    tol_m: float
    tol_deg: float
    mode: str                       # "home" | "full" | "operate" | "insert" | "grasp:<mode>" | "prim:<name>"
    variant: int
    notes: dict = field(default_factory=dict)


class Fail(str, enum.Enum):
    MISSED = "missed"               # fingers shut on nothing
    NO_CLOSE = "no_close"           # policy never closed / chunk budget out with the hand open
    NOT_LIFTED = "not_lifted"       # closed on something, no lift
    WRONG_INSTANCE = "wrong_instance"
    DISTURBED = "disturbed"         # hand empty, target moved > 2 cm or toppled
    DROPPED = "dropped"             # hand became empty during lift/carry/insert
    OFF_REGION = "off_region"       # placed, verdict FALSE
    NOT_SEATED = "not_seated"       # placed, verdict UNKNOWN (margin inside the tolerance band)
    NOT_RELEASED = "not_released"   # VLA place never opened
    ON_TOP = "on_top"               # landed on an enclosure roof / wrong level
    LOST = "lost"                   # object not found after local search
    NO_EFFECT = "no_effect"         # fixture state unchanged
    PARTIAL = "partial"             # fixture moved but not past the threshold
    UNMEASURABLE = "unmeasurable"
    WRONG_DIRECTION = "wrong_direction"
    START_UNREACHABLE = "start_unreachable"
    TIMEOUT = "timeout"
    NO_METHOD = "no_method"


@dataclass
class HandState(_ToJson):
    width: float
    cmd: float                      # last gripper command sent (+1 close / -1 open)
    blocked: bool                   # cmd == +1 and empty_w(cls) < width < OPEN_W and |width - width_prev| <= STABLE_W
    open: bool                      # width >= OPEN_W (nothing can be held)
    maybe_empty: bool               # cmd == +1 and width <= config.empty_w(cls) for >= 2 steps: a SUSPICION only
    eef: np.ndarray
    held_id: int | None             # registry belief
    identity: Tri                   # evidence that held_id is what is in the hand


@dataclass
class Outcome(_ToJson):
    ok: bool                        # postcondition closed (verdict.closes_atom, or grasp identity TRUE/UNKNOWN + held)
    verdict: Verdict
    fail: Fail | None
    hand: HandState
    terminated: bool
    detail: dict = field(default_factory=dict)


@dataclass
class Attempt(_ToJson):             # built ONLY by executor.run_step, which then sets ctx.last_attempt = it
    n: int
    method: str
    variant: int                    # = StartResult.variant: index into StepCounters.variants[method]
    obj: int | None                 # step.obj
    target: TargetRef | None        # step.target (id + part): full_start_ok / place_full_ok compare it
    label: str | None               # VLA prompt used (None for primitives)
    mode: str | None                # StartPose.mode
    start_err_m: float | None
    env_steps: int
    wall_s: float
    stop: str | None                # VlaResult.stop, or PrimResult.stopped_by; "start_unreachable" when start() failed
    eef_end: np.ndarray             # robot.eef_pos when the attempt is appended (after postcheck)
    outcome: Outcome
    chunks: list = field(default_factory=list)     # one {"kind", "source", "ok"} per chunk attempt (result.json)


@dataclass
class Budgets(_ToJson):
    max_llm_calls: int = 8
    max_queries: int = 4            # semantic queries after the plan
    wall_s: float = 1500.0
    env_steps: int = 9000           # server horizon is 10000 [api]
    attempts_per_method: int = 4
    reseats_per_atom: int = 2
    regrasps_after_drop: int = 3
    total_method_runs: int = 30
    final_rounds: int = 3


# ======================================================================================================================
# Cross-module types (section numbers name the producing module)

# ---- exceptions
class EnvRPCError(RuntimeError): ...        # robot.py: an env RPC failed after its one retry; the executor ends the episode with error
class NotApplicable(Exception): ...         # contracts.*_start / Method.start: args[0] = an NA_REASONS code, args[1] optional detail
class BudgetExceeded(Exception): ...        # executor.check_budget
class EpisodeAbort(Exception): ...          # executor: unrecoverable state


METHOD_IDS: tuple[str, ...] = ("vla_grasp", "vla_grasp_standin", "grasp_topdown", "vla_grasp_template", "set_down", "vla_place",
    "vla_place_standin", "insert_enclosed", "vla_fixture", "vla_fixture_standin", "pull_open_drawer", "push_close_drawer",
    "push_close_door", "knob_turn", "vla_push", "push_slide", "pick_place", "put_back", "chunk_grasp", "chunk_place",
    "chunk_fixture", "chunk_push")
VLA_METHODS = frozenset(m for m in METHOD_IDS if m.startswith("vla_"))   # coarse VLA methods: in no ladder
CHUNK_METHODS = frozenset(m for m in METHOD_IDS if m.startswith("chunk_"))   # chunked methods
VLA_GRASP_METHODS = frozenset({"vla_grasp", "vla_grasp_standin", "vla_grasp_template"})
VLA_PLACE_METHODS = frozenset({"vla_place", "vla_place_standin"})
# Closed list of not-applicable reason codes; the last two drop a conditional start entry ("home" / "full"),
# never a whole method.
NA_REASONS: tuple[str, ...] = ("disabled", "class_present", "standin_wrong_class", "no_place_accepts", "needs_side_grasp",
    "facing_unknown", "no_fixture_model", "yaw_out_of_range", "unreachable", "push_heading", "push_length",
    "layout_differs", "no_chain", "no_contract")    # "no_contract" = no contracts.json entry for the (label, sub)


# ---- config / data (classes.json; every number MEASURED by our perception on training layouts / demos)
@dataclass(frozen=True)
class ClassInfo(_ToJson):
    """Class prior (config.classes()): vocabulary + sizes measured by our perception on the training (base-suite)
    layouts. No asset geometry, no body origin: an object's origin is its measured BOTTOM CENTRE (P's convention).
    ClassPrior (perception) is the same type."""
    key: str
    kind: str                                   # "movable" | "fixture"
    fixture_kind: str | None                    # None | "cabinet" | "stove" | "microwave" | "rack" | "caddy" | "basket"
    description: str                            # planner CLASSES text and the generic label template's noun
    shape: str                                  # "bowl"|"plate"|"mug"|"can"|"box"|"bottle"|"pot"|"pan"|"book"|"other"
    size: tuple[float, float, float] | None     # median measured extents (l >= w, object-yaw frame; h), m
    size_p10: tuple[float, float, float] | None = None
    size_p90: tuple[float, float, float] | None = None
    symmetric_yaw: bool = False
    grip_width: tuple[float, float, float] | None = None   # (p5, median, p95) demo gripper width at close (proprio)
    n: int = 0                                  # measurements behind size
    source: str = "classes"                  # "classes" | "instance" (P: an instance-measured size model)
    grasp_label: str | None = None              # the exact labels.json grasp label of the class, None if untrained


ClassPrior = ClassInfo                          # perception's name for the same record


# ---- motion
@dataclass
class MoveResult(_ToJson): ok: bool; err_m: float; ori_err_deg: float; steps: int; stopped_by: str; final_pos: np.ndarray
    # stopped_by: "reached" | "max_steps" | "done"


@dataclass
class ContactResult(_ToJson): stopped_by: str; z: float; steps: int; width_change: float; eef: np.ndarray
    # stopped_by: "stall" | "width_change" | "floor" | "hand_empty" | "max_steps" | "done"


@dataclass
class PushResult(_ToJson): stopped_by: str; travelled: float; steps: int; end_pos: np.ndarray; stall_s: float | None
    # stopped_by: "stall" | "distance" | "max_steps" | "done" | <the string returned by stop_fn>


# ---- perception
@dataclass
class Proposal(_ToJson): look_id: int; row: int; col: int; xyz: np.ndarray; xy_range: tuple; n_px: int; height: float; level: int


@dataclass
class ScanItem:                                 # one deduplicated scan instance; NOT serialized
    meas: Measurement                           # class-agnostic (cls=None) measurement from the best look
    large: bool
    best_look_id: int                           # the look the crop is cut from (top-down wrist preferred)
    masks: dict[int, Mask]                      # look_id -> mask, ONLY the agent look and the best look (<= 2 masks)
    points: np.ndarray                          # (N, 3) float32 world points under its masks of every scan look, N <= 5000
                                                # (uniform subsample), robot points removed
    agent_rc: tuple[int, int]                   # projected visible top centre in the 1024 agent look (sort key)


@dataclass
class ScanResult:                               # NOT serialized; the executor drops it after the fixture fits
    items: list[ScanItem]                       # sorted by agent_rc (row, then col): this order = registry ID order
    looks: list[Look]                           # the 4 scan looks (agent 1024 + 3 wrist 1024)
    agent_look: Look
    table_z: float; scene_top: float; safe_z: float
    n_proposals: int


@dataclass
class RedCount(_ToJson):
    region_px: int
    red_px: int
    res: int
    on: Tri
    visible: float = 1.0             # region_px / the whole disc's projected pixel area (occlusion share, red_count)


# ---- registry
class Association(TypedDict):                       # Registry.associate (E) -> executor REOBSERVE / final check (K)
    assigned: dict[int, Measurement]                # instance id -> its detection (Hungarian, within the gate)
    ambiguous: list[tuple[int, list[int]]]          # (detection index, the same-class candidate ids it could be): NOT assigned
    unassociated: list[int]                         # detection indices with no candidate within the gate


# ---- the type of fixtures.fit's `prior` argument (fit ignores it)
@dataclass(frozen=True)
class FixturePrior(_ToJson): cls: str; xy: np.ndarray; yaw: float; front: np.ndarray | None


# ---- contracts (contracts.json, built from the training demos re-measured by perception)
@dataclass(frozen=True)
class StartStat(_ToJson):
    """One demonstrated handover of (label, sub): where the VLA's segment started relative to a MEASURED reference point.
    ref: "object" (the object's measured top centre) | "target" (the target's measured top / opening centre, a fixture
    target = its part ref_point) | "part:<name>" (a fixture part ref_point; the harness uses the TARGET part) | "home"."""
    label: str; sub: str; kind: str                 # kind "grasp" | "place" | "fixture" | "push"
    ref: str
    start_minus_ref: tuple[float, float, float]     # world-frame median eef start - ref, m
    spread: tuple[float, float, float]              # per-axis spread of start_minus_ref (D's statistic), m
    wrist_quat_xyzw: tuple[float, float, float, float] | None   # median world wrist at the start
    gripper: float                                  # -1 open / +1 closed at the start
    chunk_cap: int                                  # seg_len / 5 + 4 (one formula for every label)
    end_state: dict = field(default_factory=dict)   # demo end relation stats (G's success thresholds)
    n: int = 0
    modes: tuple = ()                               # optional: ({"start_minus_ref", "wrist_quat_xyzw", "spread",
                                                    #   "next_kind", "n"}, ...) of a multi-mode grasp; () = one mode
    ref_facing_deg: float | None = None             # optional: demo azimuth of the ref part's outward normal / push heading
    ref_facing_spread_deg: float | None = None
    ref_xy_demo: tuple = ()                         # optional: demonstrated ref xy ((x, y), ...): the home-start test
    alt_home: bool = False                          # the demos of this sub also start at home (contracts.json alt_refs.home)
    ref_part: str | None = None                     # optional: a place sub measured against this fixture PART's ref point
    contact_minus_ref: dict = field(default_factory=dict)   # optional: eef at the demo's contact event - ref ({"median", "p10",
                                                    #   "p90", "spread", "n"}; grasp / fixture / push subs): the chunk anchor


# ---- skill
@dataclass
class VlaResult(_ToJson):
    label: str; kind: str; chunks: int
    stop: str        # "grasped" | "closed_on_nothing" | "released" | "dropped" (suspicion) | "pulled" | "overrun" |
                     # "pushed_to_stop" | "lit" | "wrong_direction" | "door_stalled" | "plate_in_zone" | "budget" |
                     # "terminated" | "done"
    widths: list[float]; zs: list[float]; close_frac: list[float]; eef_start: np.ndarray; eef_end: np.ndarray
    terminated: bool; env_steps: int


StopRule = Callable[[int, "Robot", np.ndarray, dict], "str | None"]   # (chunk index, robot, executed actions (T,7), trace) -> stop


# ---- primitives
@dataclass
class PrimResult(_ToJson): name: str; ok_mech: bool; stopped_by: str; steps: int; evidence: dict


# ---- methods
@dataclass
class MethodContext(_ToJson):                       # built once by executor.Episode.__init__
    robot: Robot; perc: Perception; reg: Registry; scene: None     # always None (goals ignores it)
    atoms: list[GoalAtom]                           # THE episode's single atom list: extended IN PLACE by the executor only
    contracts: dict[tuple[str, str], StartStat]     # (label, sub) -> StartStat (contracts.load_table, contracts.json)
    classes: dict[str, ClassInfo]; assets: dict; labels: dict    # config loaders; assets always {} (no asset geometry)
    budgets: Budgets; receipts: Receipts; art: ArtifactWriter
    disabled: frozenset[str] = frozenset()          # --disable-methods
    last_attempt: Attempt | None = None             # written ONLY by executor.run_step
    next_step: Step | None = None                   # written ONLY by the executor: the agenda front right before each run_step
    vla_chunks: bool = True                         # False = run.py --no-vla-chunks (every chunk runs its micro fallback)


@dataclass
class StartResult(_ToJson):                         # returned by Method.start, passed to execute and postcheck
    ok: bool
    pose: StartPose | None                          # None for every harness-primitive method
    err_m: float | None
    ori_err_deg: float | None
    reason: str
    variant: int                                    # index into the `seq` passed to start() of the entry actually used
    label: str | None = None                        # VLA prompt (verbatim)
    contract: tuple[str, str, str] | None = None    # (label, sub, mode) used (mode "" or "m<k>")
    region: Region | None = None                    # PLACE / PUSH target region measured in start()
    spot_xy: np.ndarray | None = None               # set_down / pair spot (an ORIGIN target, pair_spots)
    insert: dict = field(default_factory=dict)      # insert_enclosed numbers: s_star, lo, hi, support_z, part
    eef_speed_mps: float | None = None              # at handover (deviation log)
    skipped: dict = field(default_factory=dict)     # conditional entries skipped at THIS start: entry -> NA_REASONS code
    parts: dict = field(default_factory=dict)       # PartsMap: the fresh PartStates of start() step (1); the
                                                    # executor applies them with registry.set_part before execute(); never serialized
    chunked: dict = field(default_factory=dict)     # chunked methods: {"plan": [chunks.Chunk], "anchor": chunks.Anchor, ...}


@dataclass
class ExecResult(_ToJson): mech: str; detail: dict; terminated: bool; vla: VlaResult | None = None; prim: PrimResult | None = None
    # mech: "ran" | "expand" (pick_place only; detail {} with NO steps); a primitive's own failure is prim.stopped_by,
    # a VLA run's is vla.stop


# ---- recovery
class Action(str, enum.Enum):
    DONE = "done"; RETRY_SAME = "retry_same"; RETRY_VARIANT = "retry_variant"; NEXT_METHOD = "next_method"
    PUT_BACK_THEN_RETRY = "put_back_then_retry"; REGRASP = "regrasp"; RESEAT = "reseat"; REOBSERVE = "reobserve"
    ACCEPT_UNKNOWN = "accept_unknown"; ASK_PLANNER = "ask_planner"; FAIL_ATOM = "fail_atom"; ABORT = "abort"
    RUN_ATOM_NOW = "run_atom_now"                   # WRONG_INSTANCE holding the object of pending atom j


@dataclass
class Decision(_ToJson):                            # intent only; the executor builds every Step
    action: Action
    qtype: str | None = None                        # ASK_PLANNER: "lost" | "no_method" | "identity" | "contradiction"
    reason: str = ""
    params: dict = field(default_factory=dict)      # {"k": iid}, {"atom": j, "k": k}, {"k": k, "grasp": True}; nothing else


@dataclass
class StepCounters(_ToJson): per_method_attempts: dict[str, int]; same_fail_run: int; last_fail: Fail | None; variant: int; method_idx: int; variants: dict[str, list[str]]
    # variants: method id -> its variant sequence for this step = Method.variants(step, ctx)[0], computed ONCE, before the
    # method's first start for the step; the SINGLE source of the variant index space


# ---- planner (and the dict layouts that cross the registry / planner / goals / executor boundaries)
class TableRow(TypedDict):                          # Registry.table_rows() (E) -> prompts.plan_request / query_request (J)
    id: int
    cls: str                                        # class key, "unknown" before naming / for provisional IDs
    name: str                                       # planner phrase, "" before naming
    size_cm: list[float]                            # [w, d, h]: Measurement.extents (along, across) and top_z - bottom_z, cm
    xyz: list[float]                                # [x, y, z] last stored origin (meas.origin, else pred_origin), m
    top_z: float                                    # Measurement.top_z, m
    stands_on: int | None                           # Registry.support_of(id) (None = table / floor)
    status: str                                     # InstStatus value
    notes: str                                      # "" or comma-separated tokens of {"large", "lying", "occluded",
                                                    # "provisional", "alias_of:<id>"}


class ParsedTarget(TypedDict, total=False):         # exactly one of the two forms
    id: int; part: str | None                       # an instance (part None, or a canonical part name)
    rel: str; ref: int                              # a table zone: rel in {"front", "behind", "left", "right"}


class ParsedAtom(TypedDict):                        # parse_plan / parse_query (J) -> goals.normalize (F); canonical spellings
    pos: int                                        # 0-based position in the reply's "goal" list (kept when atoms are dropped)
    pred: str                                       # "On" | "In" | "OnRegion" | "Open" | "Close" | "TurnOn" | "TurnOff"
    obj: int | None                                 # None for Open / Close / TurnOn / TurnOff
    target: ParsedTarget                            # an ID-only planner target becomes {"id": id, "part": None}
    manner: str | None                              # "push" | None


class NamedObject(TypedDict):                       # PlanResult.objects, QueryAnswer.relabel -> Registry.apply_naming (E)
    id: int; cls: str; name: str                    # cls = a CLASSES key after case / synonym normalization (config.synonyms())


class QueryExtra(TypedDict):                        # executor (K) -> Planner.query / prompts.query_request (J)
    event: str                                      # the generated QUESTION text: event, IDs, classes, names, what was tried
    ids: list[int]                                  # the IDs concerned (their crops are the images 2..)


@dataclass
class PlanResult(_ToJson): ok: bool; objects: list[NamedObject]; goal: list[ParsedAtom]; order: list[int]; ambiguity: str; problems: list[str]; raw: dict | None
    # order: planner POSITIONS (ParsedAtom.pos values); goals.fix_order maps them to GoalAtom.idx


@dataclass
class QueryAnswer(_ToJson): answer: str; goal: list[ParsedAtom] | None; order: list[int] | None; relabel: list[NamedObject]; same_as: dict[int, int]; reason: str; raw: dict; atom: int | None = None
    # atom: GoalAtom.idx of a skip_atom answer; None for every other answer. order: positions of `goal`
# history argument of Planner.query / query_request = Receipts.tail(10): the receipt dicts as written


# ---- what Robot needs from robots.libero.tools.LiberoPrimitives
class EnvLike(Protocol):
    terminated: bool; truncated: bool; return_all_frames: bool
    def chunk_step(self, actions, *, return_all_frames: bool | None = None) -> tuple: ...
    def raw_obs(self) -> dict: ...
    def render_camera(self, camera_name: str = "agentview", height: int = 1024, width: int = 1024, depth: bool = False): ...
    def get_camera_meta(self, camera_name: str = "agentview", height: int = 256, width: int = 256) -> dict | None: ...
    def get_task_language(self) -> str | None: ...


class ModelLike(Protocol):
    def predict(self, env_obs: dict, options: dict | None = None) -> np.ndarray: ...   # (chunk, 7) after the batch strip


class PrimitivesLike(Protocol):
    env: EnvLike; model: ModelLike
    _last_obs: dict; _last_obs_eef_pos: np.ndarray; _last_obs_gripper: float
    def _step_env(self, action) -> None: ...
    def set_obs(self, obs: dict) -> None: ...
    def reset(self) -> tuple: ...


# ---- what Perception needs from rpent.robots.components.sam3_client.Sam3Client
class Sam3Like(Protocol):
    def segment(self, image: bytes | np.ndarray, *, text_prompt: str | None = None, point: list[int] | None = None,
                min_score: float = 0.2) -> Any: ...
    # exactly one prompt kind (passes only point=[row, col], perception always passes min_score explicitly); the result
    # has attributes found: bool, score: float | None, box: list | None, mask: (H, W) bool ndarray | None, mask_shape, reason


# ======================================================================================================================
# Serialization

_NOT_SERIALIZED = (Look, Mask, ScanItem, ScanResult)    # referred to by look_id only
_SKIP_FIELDS = {Verdict: ("meas", "parts"), StartResult: ("parts",)}


def _json_key(k: Any) -> Any:
    if isinstance(k, enum.Enum):
        return k.value
    if isinstance(k, tuple):                    # e.g. MethodContext.contracts (label, sub, mode) -> "label|sub|mode"
        return "|".join(str(_json_key(x)) for x in k)
    if isinstance(k, np.integer):
        return int(k)
    return k if k is None or isinstance(k, (str, int, float, bool)) else str(k)


def to_jsonable(obj: Any) -> Any:
    """numpy -> lists, enums -> values, floats rounded to 4 decimals. Raises ValueError on an ndarray with more than 64
    elements and on a Look / Mask / ScanItem / ScanResult; skips Verdict.meas / .parts, StartResult.parts and
    Instance.extra["scan_points"]."""
    if isinstance(obj, enum.Enum):
        return to_jsonable(obj.value)
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 4)
    if isinstance(obj, np.ndarray):
        if obj.size > 64:
            raise ValueError(f"to_jsonable: ndarray of {obj.size} elements (shape {obj.shape}) is not data")
        return to_jsonable(obj.tolist())
    if isinstance(obj, Rotation):
        return to_jsonable(obj.as_quat())       # xyzw (scipy order)
    if isinstance(obj, (bytes, bytearray)):
        return f"<{len(obj)} bytes>"
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if isinstance(obj, _NOT_SERIALIZED):
            raise ValueError(f"to_jsonable: {type(obj).__name__} is never serialized (refer to it by look_id)")
        skip = _SKIP_FIELDS.get(type(obj), ())
        out = {}
        for f in dataclasses.fields(obj):
            if f.name in skip:
                continue
            v = getattr(obj, f.name)
            if isinstance(obj, Instance) and f.name == "extra":
                v = {k: x for k, x in v.items() if k != "scan_points"}
            out[f.name] = to_jsonable(v)
        return out
    if isinstance(obj, dict):
        return {_json_key(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [to_jsonable(x) for x in sorted(obj, key=str)]
    return f"<{type(obj).__name__}>"            # service objects (MethodContext.robot, ...), callables
