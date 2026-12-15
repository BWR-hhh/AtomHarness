"""Execution methods: the per-step method
ladder and one Method class per METHOD_IDS entry it holds (applicable / variants / start / execute / postcheck), the grasp
identity check, the hand state and the two chain predicates that own "the next step uses the full start".

Ladders (one per step kind, no run mode): [the chunked method] + the harness primitives of the step kind:
GRASP chunk_grasp > grasp_topdown (a lying object: grasp_topdown first); PLACE chunk_place > insert_enclosed / set_down;
FIXTURE chunk_fixture (only for an (op, part) with a chunk plan) > pull_open_drawer / push_close_drawer / push_close_door /
knob_turn; PUSH chunk_push > push_slide > pick_place (push iff a push label exists for the object's class); PUT_BACK put_back.
The coarse VLA methods (vla_grasp*, vla_place*, vla_fixture*, vla_push) are in no ladder (the VLA gets fine labels
only). A chunked method runs the chunk loop of chunks.py from its own re-observation (no StartPose move) and
maps a failed chunk to the Fail code of the step kind; a plan that ran through ends with the postcheck (check_grasp,
the place / fixture / push verdict rows), so identity, drops, registry writes and recovery are the ones. The labels.json
index (label_index, _rung1, the fixture stand-in rule) only names the contracts.json entry whose measured offsets anchor the
chunks; the chunk prompts come from chunks.py. Nothing is keyed to a task, suite, cell, BDDL instance or instruction.

applicable() and variants() are pure. start() re-observes first and returns its fresh fixture parts in StartResult.parts
(the executor stores them); every postcheck returns its fresh measurements / parts in outcome.verdict. No method
writes a receipt (the chunk records travel in ExecResult.detail and the executor logs them);
a Method keeps no per-attempt state in instance attributes.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

# run-time edges of the deps column
from robots.libero.atomharness import chunks, config, contracts, fixtures, goals, motion, primitives, skill
from robots.libero.atomharness.schema import (TRANSPORT_KINDS, VLA_GRASP_METHODS, VLA_METHODS, VLA_PLACE_METHODS, Camera,  # noqa: F401
                                     ExecResult, Fail, HandState, InstStatus, MethodContext, MethodSpec, NotApplicable,
                                     Outcome, PredKind, PrimResult, StartResult, Step, StepKind, Tri, Verdict)

GRASP_METHODS = VLA_GRASP_METHODS | {"grasp_topdown", "chunk_grasp"}
_ENCLOSED = frozenset({PredKind.IN_DRAWER, PredKind.IN_MICROWAVE, PredKind.IN_CADDY})   # released with a container
_CLOSE_KINDS = frozenset({PredKind.CLOSE_DRAWER, PredKind.CLOSE_MICROWAVE})
_OPEN_KINDS = frozenset({PredKind.OPEN_DRAWER, PredKind.OPEN_MICROWAVE})
_SIDE_TILT_DEG = 30.0               # insert_enclosed: a held tilt >= 30 deg is a side grasp
_LIFTED = 0.03                      # L: eef rose >= 3 cm since the close
_IDENTITY_LIFT = 0.06               # steps 1-2
_TOWARD_HOME = 0.10                 # retry
_MOVED = 0.02                       # P: the target moved > 2 cm
_HELD_DZ = 0.02                     # [dd] a bottom this far below the in-hand bottom: resting, not between the fingers
_GRIP_MISS = 0.005                  # [dd] a closed width this far below the class's minimum hold width holds nothing of it
_I30_TILT = 15.0                    # a hand that may still hold a grasp tilted > 15 deg is not re-oriented for a look
_DOWN = Rotation.from_matrix(np.diag([1.0, -1.0, -1.0]))   # tilt 0, yaw 0 (the home wrist)
_PUSH_MOVED = 0.01                  # [dd] plate displacement below this: the push had no effect
_J_MOVED = {"drawer": 0.01, "door": 0.05}   # FIXTURE "J unchanged": < 0.01 m / < 0.05 rad
_NOT_FOUND = frozenset({"object_unmeasured", "not_found"})   # verify reasons read as "the object was not found" (LOST)
_ON_TOP = frozenset({"on_roof"})                    # verify reasons read as "landed on an enclosure roof" (ON_TOP)
_MW_FACE_MARGIN = 0.03              # [dd] a grip site this close in front of a microwave's front face counts as in its cavity
_MW_CLEAR = 0.05                    # [dd] the cavity exit ends with the grip site this far in front of the face
_MW_PULL_MAX = 0.30                 # [dd] cap of the exit pull (body depth 0.22 + _MW_CLEAR, with margin)
_PUT_BACK_NEAR = 0.05               # put_back: resting within 0.05 m of its destination d
_DROP_FIT = (1.25, 0.01, 0.5)       # [dd] drop-look measurement vs its class: each sorted dimension <= 1.25 x the class's
                                    # + 0.01 m, the height >= 0.5 x the class's smallest dimension


# ---------------------------------------------------------------------------------------------------------------- labels
_REL_WORDS = {"front": "front", "back": "behind", "behind": "behind", "left": "left", "right": "right"}


def _rows(ctx: MethodContext) -> dict:
    d = ctx.labels or {}
    return d.get("labels", d)


def _syn_cls(text: str) -> str | None:
    """The class key a noun phrase names (config.synonyms(), longest phrase first); None if none."""
    t = " " + " ".join(text.lower().replace("_", " ").split()) + " "
    for phrase, cls in sorted(config.synonyms().items(), key=lambda kv: -len(kv[0])):
        if f" {phrase} " in t:
            return cls
    return None


def _parse_target(label: str) -> tuple[str | None, str | None, str | None]:
    """(target class, relation, reference class) named by a place / push label's text after its object: "... on / in / on
    top of the <target>" -> (target class, None, None); "... to the <rel> of the <ref>" -> (None, rel, ref class). Vocabulary
    only (the label's own words and the class synonyms)."""
    t = " ".join(label.lower().split())
    for rel_word, rel in _REL_WORDS.items():
        key = f" to the {rel_word} of the "
        if key in t:
            return None, rel, _syn_cls(t.split(key, 1)[1])
    for prep in (" on top of the ", " on the ", " in the ", " into the "):
        if prep in t:
            return _syn_cls(t.split(prep, 1)[1]), None, None
    return None, None, None


def label_index(ctx: MethodContext) -> list[dict]:
    """labels.json rows with the parsed target fields: {"label", "kind", "verb", "obj_cls", "target_kind", "part",
    "target_cls", "rel", "ref_cls"} (target_cls / rel / ref_cls from the label text; labels.json "zone" is not read)."""
    out = []
    for lab, e in _rows(ctx).items():
        tc, rel, ref = _parse_target(lab) if e.get("kind") in ("place", "push") else (None, None, None)
        out.append({"label": lab, "kind": e.get("kind"), "verb": e.get("verb"), "obj_cls": e.get("obj_cls"),
                    "target_kind": e.get("target_kind"), "part": e.get("part"), "target_cls": tc, "rel": rel,
                    "ref_cls": ref})
    return out


def _place_key(ctx: MethodContext, atom) -> dict:
    """The target type of a place atom: target kind, part, and the target class (ON_OBJECT: what it is put on) or the
    relation + reference class (ON_ZONE)."""
    t = atom.target
    return {"target_kind": atom.kind.value, "part": t.part,
            "target_cls": _cls_name(ctx, t.id) if atom.kind is PredKind.ON_OBJECT and t.id is not None else None,
            "rel": t.rel, "ref_cls": _cls_name(ctx, t.ref) if t.ref is not None else None}


def _same_target(row: dict, key: dict) -> bool:
    """Same target type: target kind, and the target class (ON_OBJECT) / relation + reference class (ON_ZONE)."""
    if row["target_kind"] != key["target_kind"]:
        return False
    if key["target_kind"] == PredKind.ON_OBJECT.value:
        return row["target_cls"] == key["target_cls"]
    if key["target_kind"] == PredKind.ON_ZONE.value:
        return (row["rel"], row["ref_cls"]) == (key["rel"], key["ref_cls"])
    return True


def _rung1(ctx: MethodContext, kind: str, *, cls=None, key: dict | None = None, verb=None, part=None) -> str | None:
    """Rung-1 (exact) label: grasp by object class; place by object class + target type + part; fixture by verb + part;
    push by object class + relation + reference class."""
    for r in label_index(ctx):
        if r["kind"] != kind:
            continue
        if kind == "grasp" and r["obj_cls"] == cls:
            return r["label"]
        if kind == "place" and r["obj_cls"] == cls and r["part"] == key["part"] and _same_target(r, key):
            return r["label"]
        if kind == "fixture" and (r["verb"], r["part"]) == (verb, part):
            return r["label"]
        if kind == "push" and r["obj_cls"] == cls and (r["rel"], r["ref_cls"]) == (key["rel"], key["ref_cls"]):
            return r["label"]
    return None


def class_distance(a, b) -> float:
    """Measured-class dissimilarity: |log h| + |log l| + |log w| ratios of the measured class sizes
    (classes.json, our perception on training layouts) + 0.5 if the measured shape words differ; a missing size costs 1.0
    (the shape term still ranks). a / b: ClassInfo | None."""
    if a is None or b is None:
        return 9.0
    d = 0.5 if a.shape != b.shape else 0.0
    if a.size is None or b.size is None:
        return d + 1.0
    return d + sum(abs(math.log(max(float(x), 1e-3) / max(float(y), 1e-3))) for x, y in zip(a.size, b.size))


def _present(ctx: MethodContext, cls: str | None, *, besides: int | None) -> bool:
    """A registered instance of class cls other than `besides` (the step's own object) exists in the scene."""
    if not cls:
        return False
    own = ctx.reg.get(besides).id if besides is not None else None
    return any(inst.cls == cls and inst.id != own for inst in ctx.reg)


def _standin(ctx: MethodContext, kind: str, *, cls: str | None, obj: int | None, key: dict | None = None,
             verb: str | None = None, part: str | None = None) -> str | None:
    """The generic stand-in rule: among the labels of the same kind and verb and the same target type (grasp: any;
    place: _same_target; fixture: the same part type, i.e. another drawer level for a drawer), skip every label whose
    object class is present in the scene (the policy conditions on the named object and may act on it), then take the
    most similar measured object class (class_distance; fixture: the nearest level), ties by demo count (contracts.json n)
    and label text. None when nothing qualifies. An object class with an exact label never gets here."""
    rows, mine = label_index(ctx), ctx.classes.get(cls) if cls else None
    cand = []
    for r in rows:
        if r["kind"] != kind:
            continue
        if kind == "grasp" and r["obj_cls"] not in (None, cls):
            pass
        elif kind == "place" and r["obj_cls"] != cls and _same_target(r, key):
            pass
        elif kind == "fixture" and r["verb"] == verb and r["part"] != part and _part_type(r["part"]) == _part_type(part):
            pass
        else:
            continue
        if kind != "fixture" and _present(ctx, r["obj_cls"], besides=obj):
            continue
        cand.append(r)
    if not cand:
        return None

    def rank(r):
        n = max((h.n for (lab, _), h in ctx.contracts.items() if lab == r["label"]), default=0)
        if kind == "fixture":
            d = abs(_LEVELS.get(r["part"], 0) - _LEVELS.get(part, 0))
        else:
            d = class_distance(mine, ctx.classes.get(r["obj_cls"]))
            if kind == "place" and r["part"] != (key or {}).get("part"):
                d += 0.25                                       # [dd] another part of the same target type ranks after
        return (d, -n, r["label"])
    return min(cand, key=rank)["label"]


_LEVELS = {"top_drawer": 0, "middle_drawer": 1, "bottom_drawer": 2}


def _part_type(part: str | None) -> str | None:
    return "drawer" if part and part.endswith("_drawer") else part


def _atom(step, ctx: MethodContext, idx: int | None = None):
    i = step.atom if idx is None else idx
    return ctx.atoms[i] if i is not None and 0 <= i < len(ctx.atoms) else None


def _cls_name(ctx: MethodContext, iid: int | None) -> str | None:
    return None if iid is None else ctx.reg.get(iid).cls


def _info(ctx: MethodContext, iid: int | None):
    return None if iid is None else ctx.classes.get(ctx.reg.get(iid).cls)


def _model(ctx: MethodContext, fid: int | None):
    return None if fid is None else ctx.reg.get(fid).fixture


def _is_fixture_cls(ctx: MethodContext, cls: str | None) -> bool:
    c = ctx.classes.get(cls) if cls else None
    return c is not None and c.fixture_kind is not None


def _movable(ctx: MethodContext, inst) -> bool:
    """A movable instance with a stored pose (presence candidate): never a fixture / basket; unknown classes unless large."""
    if inst.meas is None or inst.status not in (InstStatus.RESTING, InstStatus.IN_FIXTURE):
        return False
    c = ctx.classes.get(inst.cls)
    return (not inst.large) if c is None else c.fixture_kind is None


def _vi(mid: str, entry: str) -> int:
    """The integer a contract builder / primitive receives = the entry's index among the unconditional entries."""
    return config.METHOD_VARIANTS[mid].index(entry)


def _tilt_deg(rot) -> float:
    R = rot.as_matrix()
    return math.degrees(math.acos(float(np.clip(-R[2, 2], -1.0, 1.0))))


def _unit(v) -> np.ndarray | None:
    v = np.asarray(v, float)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _first_applicable(step, ctx: MethodContext):
    return next((m for m in ladder(step, ctx) if m.applicable(step, ctx)[0]), None)


def _place_view(obj: int | None, atom) -> SimpleNamespace:
    """The PLACE a transport GRASP feeds, as a read-only view for the grasp-place compatibility test: methods.py
    builds no Step and the view never reaches the agenda."""
    return SimpleNamespace(sid=-1, kind=StepKind.PLACE, atom=atom.idx, obj=obj, target=atom.target, op=None, next_atom=None,
                           origin="plan", attempts=[], status="pending", pre_count={})


def _facing_deg(front) -> float | None:
    """Azimuth (deg) of a measured outward front / heading vector; None if unknown."""
    f = _unit(front) if front is not None else None
    return None if f is None else math.degrees(math.atan2(float(f[1]), float(f[0])))


def _held_side_grasp(step, ctx: MethodContext) -> bool:
    """Is the object in the hand held by a side grasp (wrist tilt >= 30 deg)? From the wrist (proprio)."""
    return _tilt_deg(ctx.robot.eef_rot) >= _SIDE_TILT_DEG


def _identity_deferred(step, ctx: MethodContext) -> bool:
    """The grasp of step.obj left its identity to this place, or an earlier attempt of this place left it
    pending (not released)."""
    la = ctx.last_attempt
    if la is None:
        return False
    if la.method in GRASP_METHODS and la.obj == step.obj:
        return bool(la.outcome.detail.get("deferred_identity"))
    return any(a is la for a in step.attempts) and bool(la.outcome.detail.get("deferred_identity_pending"))


# ---------------------------------------------------------------------------------------------------------------- hand
def hand_state(ctx: MethodContext) -> HandState:
    """HandState from proprio (robot.width_hist, gripper_cmd, config.empty_w) and the registry belief; no RPC."""
    r = ctx.robot
    w = float(r.gripper_width)
    hist = [float(x) for x in r.width_hist] or [w]
    prev = hist[-2] if len(hist) >= 2 else w
    held = ctx.reg.held()
    ew = config.empty_w(_info(ctx, held))
    closed = float(r.gripper_cmd) > 0
    ident = Tri.UNKNOWN
    la = ctx.last_attempt
    if held is not None and la is not None and la.outcome.hand.held_id == held:
        ident = la.outcome.hand.identity          # the belief carried from the attempt that made it HELD
    return HandState(width=w, cmd=float(r.gripper_cmd),
                     blocked=closed and ew < w < config.OPEN_W and abs(w - prev) <= config.STABLE_W,
                     open=w >= config.OPEN_W, maybe_empty=closed and len(hist) >= 2 and max(hist[-2:]) <= ew,
                     eef=np.array(r.eef_pos, float), held_id=held, identity=ident)


# ---------------------------------------------------------------------------------------------------------------- looks
def _look_at(ctx: MethodContext, xyz, top_z: float, purpose: str, *, holding: int | None = None):
    """Wrist look from above xyz (height rule of look_from_above), else an agent 1024 look after parking."""
    perc = ctx.perc
    xyz = np.asarray(xyz, float)
    cz = primitives.carry_z(ctx, holding) if holding is not None else None
    look = perc.look_from_above(xyz[:2], float(top_z), purpose=purpose, holding=holding is not None, carry_z=cz)
    if look is None:
        perc.park_arm_if_occluding(xyz[None, :], holding_iid=holding, carry_z=cz)
        look = perc.look(Camera.AGENT, 1024, purpose=purpose)
    return look


def _measure_obj(ctx: MethodContext, iid: int, purpose: str, *, write: bool, look=None, pred=None):
    """Fresh class-rule measurement of a resting instance at its prediction (exclude by the keep rule).
    write=True: registry.update (start() only, table); a postcheck returns it in Verdict.meas instead."""
    reg, robot = ctx.reg, ctx.robot
    inst = reg.get(iid)
    info = ctx.classes.get(inst.cls)
    pred = np.asarray(reg.predict(iid, robot)[0] if pred is None else pred, float)
    if look is None:
        top = inst.meas.top_z if inst.meas is not None else pred[2] + (info.size[2] if info and info.size else 0.05)
        look = _look_at(ctx, pred, top, purpose)
    sup = reg.support_of(iid)
    m = ctx.perc.measure(look, pred, info, exclude=reg.exclude_points(keep=(iid,) if sup is None else (iid, sup)))
    if m is not None and write:
        reg.update(iid, m, why=purpose, env_step=robot.env_steps)
    return look, m


def _measure_start(ctx: MethodContext, iid: int, purpose: str):
    """A VLA start's fresh measurement: `_measure_obj` (wrist from above, else agent 1024 after parking): when that
    measure fails, one agent 1024 look after parking the arm off the object (hand open before a grasp / push start)
    before refusing. (look, Measurement | None); the agent look when it was taken."""
    look, m = _measure_obj(ctx, iid, purpose, write=True)
    if m is not None or look is None or getattr(look, "camera", None) is Camera.AGENT:
        return look, m
    park, take = getattr(ctx.perc, "park_arm_if_occluding", None), getattr(ctx.perc, "look", None)
    if park is None or take is None:
        return look, m
    inst = ctx.reg.get(iid)
    p = np.asarray(ctx.reg.predict(iid, ctx.robot)[0], float).copy()
    if inst.meas is not None:
        p[2] = float(inst.meas.top_z)
    park(p[None, :])
    agent = take(Camera.AGENT, 1024, purpose=f"{purpose}:agent")
    if agent is None:
        return look, None
    return _measure_obj(ctx, iid, purpose, write=True, look=agent)


def _refresh_part(ctx: MethodContext, fid: int, part: str, purpose: str, *, holding: int | None = None):
    """fixtures.refresh_part (the only PartState producer); holding: the look is taken here, with the hand holding."""
    model = _model(ctx, fid)
    if model is None:
        return None
    if part not in model.parts:
        # a part the fit missed but the goal needs: one dedicated look may find it (fixtures.REMEASURABLE); never with a
        # closed hand (the look would move it)
        if holding is None and fixtures.remeasurable(model.kind, part):
            return fixtures.refresh_part(model, part, ctx.perc, purpose=purpose)
        return None
    if holding is None:
        return fixtures.refresh_part(model, part, ctx.perc, purpose=purpose)
    ps = model.parts[part]
    c = np.asarray(ps.extra.get("site_centre", ps.ref_point), float)
    look = _look_at(ctx, c, float(c[2]), purpose, holding=holding)
    return fixtures.refresh_part(model, part, ctx.perc, purpose=purpose, look=look)


def _observe_target(step, ctx: MethodContext, purpose: str) -> dict:
    """"before the GRASP of a transport atom": a look at the target region. A movable target is measured and written
    (registry.update); a fixture target part goes to StartResult.parts."""
    atom = _atom(step, ctx, step.next_atom)
    if atom is None or atom.kind not in TRANSPORT_KINDS or atom.target.id is None:
        return {}
    tid = atom.target.id
    inst = ctx.reg.get(tid)
    if inst.fixture is not None:
        ps = _refresh_part(ctx, tid, atom.target.part, purpose) if atom.target.part else None
        return {tid: {ps.name: ps}} if ps is not None else {}
    if inst.meas is not None and inst.status is InstStatus.RESTING and not _is_fixture_cls(ctx, inst.cls):
        _measure_obj(ctx, tid, purpose, write=True)
    return {}


# ---------------------------------------------------------------------------------------------------------------- motion
_MW_DEPTH = 0.25                    # [dd] cavity depth behind the opening when its polygon is unmeasured
_MW_HALF_W = 0.12                   # [dd] cavity half width about the opening centre when its polygon is unmeasured


def _cavity_exit(ctx: MethodContext) -> tuple[int, np.ndarray, float] | None:
    """(microwave id, unit +front, pull distance) when the grip site is inside a registered microwave with a measured front:
    within its MEASURED cavity (interior part polygon; else _MW_DEPTH x 2 _MW_HALF_W behind the interior ref point) or up
    to _MW_FACE_MARGIN in front of its face, below its measured top; the distance brings it _MW_CLEAR in front of the face.
    Pure (proprio and the stored part models); None otherwise. No asset box."""
    eef = np.asarray(ctx.robot.eef_pos, float)
    for inst in ctx.reg:
        m = inst.fixture
        if m is None or m.kind != "microwave" or m.front is None or "interior" not in m.parts:
            continue
        f = _unit(m.front)
        if f is None:
            continue
        lat = np.array([-f[1], f[0]])
        ps = m.parts["interior"]
        ref = np.asarray(ps.ref_point, float)
        top = m.parts.get("top")
        roof = float(np.asarray(top.ref_point, float)[2]) if top is not None else ps.extra.get("ceiling_z")
        if roof is None or not float(m.origin[2]) - 0.02 < eef[2] < float(roof):      # above the roof: a rise is free
            continue
        poly = ps.extra.get("polygon")
        if poly is not None and len(poly) >= 3:
            P = np.asarray(poly, float)[:, :2]
            face, back = float(np.max(P @ f)), float(np.min(P @ f))
            lo, hi = float(np.min(P @ lat)), float(np.max(P @ lat))
        else:
            face = float(ref[:2] @ f)
            back = face - _MW_DEPTH
            lo, hi = float(ref[:2] @ lat) - _MW_HALF_W, float(ref[:2] @ lat) + _MW_HALF_W
        s_f, s_l = float(eef[:2] @ f), float(eef[:2] @ lat)
        if not back <= s_f <= face + _MW_FACE_MARGIN or not lo <= s_l <= hi:
            continue
        return inst.id, f, min(face + _MW_CLEAR - s_f, _MW_PULL_MAX)
    return None


def _leave_cavity(ctx: MethodContext) -> dict | None:
    """The exit move out of a microwave cavity when nothing else pulled the hand out (place_retreat runs only after a
    "released" stop without the close chain): push_along(+front) at the current height, gripper as commanded (closed while
    holding, never an opening), before any motion that rises (travel's z_up waypoint, look_from_above, park)."""
    robot = ctx.robot
    ex = None if robot.done else _cavity_exit(ctx)
    if ex is None:
        return None
    fid, f, dist = ex
    p = np.array(robot.eef_pos, float)
    g = 1.0 if float(robot.gripper_cmd) > 0 else -1.0
    r = motion.push_along(robot, p[:2], f, dist, z=float(p[2]), rot=robot.eef_rot, gripper=g)
    return {"fixture": fid, "distance": round(float(dist), 4), "gripper": g, "stopped_by": r.stopped_by,
            "travelled": round(float(r.travelled), 4)}


# ---------------------------------------------------------------------------------------------------------------- outcomes
def _outcome(ctx: MethodContext, ok: bool, v: Verdict, fail: Fail | None, detail: dict | None = None,
             hand: HandState | None = None) -> Outcome:
    # Outcome.terminated records the step guard (robot.done: env ended / truncated / step cap); no decision reads it
    return Outcome(ok, v, fail, hand_state(ctx) if hand is None else hand, bool(ctx.robot.done), dict(detail or {}))


def _stop_of(res: ExecResult) -> str | None:
    return res.vla.stop if res.vla is not None else (res.prim.stopped_by if res.prim is not None else None)


def _prim_fail(stop: str | None) -> Fail | None:
    """Primitive stops that end an attempt before any effect: an unreached approach and the structural refusals
    ("no_room", "needs_side_grasp"), which take the START_UNREACHABLE row (next variant, then next method)."""
    return Fail.START_UNREACHABLE if stop in ("start_unreachable", "no_room", "needs_side_grasp", "no_fixture_model") else None


def _not_found(v: Verdict) -> bool:
    return v.value is Tri.UNKNOWN and v.reason in _NOT_FOUND


def _verify(step, ctx: MethodContext, stop: str | None, **kw) -> Verdict:
    return goals.verify(_atom(step, ctx), ctx.reg, ctx.perc, None, hand=hand_state(ctx), last_stop=stop, **kw)


def _place_fail(v: Verdict, *, motion_free: bool = False) -> Fail | None:
    """PLACE rows from the verdict; an object unmeasured from the motion-free release-pose looks is
    NOT_SEATED, not LOST (REOBSERVE would move the arm before the close's full start)."""
    if v.closes_atom:
        return None
    if _not_found(v) and not motion_free:
        return Fail.LOST
    if v.value is Tri.FALSE:
        return Fail.ON_TOP if v.reason in _ON_TOP else Fail.OFF_REGION
    return Fail.NOT_SEATED


def _wrist_down(ctx: MethodContext, open_hand: bool) -> None:
    """drop look "wrist 512 straight down": tilt 0 at the current yaw and position, the gripper as commanded (never an
    opening); a hand that may still hold a tilted (> 15 deg) grasp is not re-oriented."""
    robot = ctx.robot
    tilt = _tilt_deg(robot.eef_rot)
    if tilt <= 3.0 or (not open_hand and tilt > _I30_TILT):
        return
    R = robot.eef_rot.as_matrix()
    down = Rotation.from_euler("z", math.atan2(R[1, 0], R[0, 0])) * _DOWN
    motion.orient(robot, down, gripper=1.0 if float(robot.gripper_cmd) > 0 else -1.0)


def _drop_verdict(step, ctx: MethodContext, m, looks: list, stop: str | None, ev: dict) -> Verdict:
    """The atom's verdict with the dropped object resting at m (DROPPED: "already verifies TRUE ... (fell into the
    basket) -> atom done"): goals.verify, from the drop looks without arm motion, on a throwaway copy of the registry in which
    the object is RESTING at m (the real HELD -> RESTING write stays the executor's); m joins Verdict.meas."""
    obj, atom = step.obj, _atom(step, ctx)
    if atom is None or atom.kind not in TRANSPORT_KINDS or atom.obj != obj:      # a put-back: no atom to verify
        return Verdict(Tri.UNKNOWN, reason="dropped", evidence=ev, meas={obj: m})
    es = int(ctx.robot.env_steps)
    view = copy.deepcopy(ctx.reg)
    view.set_status(obj, InstStatus.RESTING, why="drop_view", env_step=es)
    view.update(obj, m, why="drop_view", env_step=es)
    hand = dataclasses.replace(hand_state(ctx), held_id=None, identity=Tri.UNKNOWN)
    v = goals.verify(atom, view, ctx.perc, None, hand=hand, looks=looks, allow_motion=False, last_stop=stop)
    return dataclasses.replace(v, evidence={**v.evidence, **ev}, meas={obj: m, **v.meas})


def _fits_class(m, info) -> bool:
    """Can the measured box (both extents and the height) be the class's in some resting pose? Sorted, each measured
    dimension at most _DROP_FIT[0] x the class's sorted visual dimension + _DROP_FIT[1] (a partial view only shrinks a box;
    a lying object swaps its axes), and the height at least _DROP_FIT[2] x the class's smallest dimension (the lowest any
    pose rests). An unknown class fits."""
    if info is None or info.size is None:
        return True
    h = float(m.top_z) - float(m.bottom_z)
    got = sorted((abs(float(m.extents[0])), abs(float(m.extents[1])), h), reverse=True)
    ref = sorted((float(x) for x in (info.size_p90 or info.size)), reverse=True)    # measured class p90 when known
    k, add, low = _DROP_FIT
    return all(g <= k * r + add for g, r in zip(got, ref)) and h >= low * ref[-1]


def _confirm_drop(step, ctx: MethodContext, region, stop: str | None) -> Outcome:
    """DROPPED: a width-only suspicion is confirmed by a wrist look straight down + a cheap agent look, measured
    below the fingers at the target's support level and at the table, then at the in-hand prediction. Resting away from
    the fingers (bottom below the in-hand bottom; anywhere, with the hand open) -> DROPPED with the atom's verdict at that
    pose (_drop_verdict) and the measurement in Verdict.meas (the executor's HELD -> RESTING); found only between
    the closed fingers -> NOT_RELEASED; not found -> LOST. The eef may be above the place spot when the slip is
    noticed (at the descent), so the target's stored footprint is excluded like every other instance's (a movable target
    is never kept) and a measurement whose box cannot be the object's class (_fits_class) is no finding: a flat plate
    under the hand is not taken for a dropped box; an object resting on the target may then read LOST (relocation)."""
    reg, perc, robot = ctx.reg, ctx.perc, ctx.robot
    obj = step.obj
    inst, info = reg.get(obj), _info(ctx, obj)
    open_hand = float(robot.gripper_width) >= config.OPEN_W         # an open hand holds nothing
    _wrist_down(ctx, open_hand)
    eef = np.array(robot.eef_pos, float)
    off = np.zeros(2) if inst.held_offset_xy is None else np.asarray(inst.held_offset_xy, float)
    oab = 0.0                                                        # origin = measured bottom centre
    hang = inst.hang if inst.hang is not None else 0.05
    levels: list[float] = []
    for z in (region.support_top_z if region is not None else None, perc.table_z):   # the target's support, the table
        if z is not None and all(abs(float(z) - y) > 0.01 for y in levels):
            levels.append(float(z))
    seeds = [np.array([*(eef[:2] - off), z + oab]) for z in levels]
    seeds.append(np.asarray(reg.predict(obj, robot)[0], float))     # between the fingers
    excl = reg.exclude_points(keep=(obj,))                           # the target's footprint too
    looks = [perc.look(Camera.WRIST, 512, purpose="drop_check"), perc.cheap_look(Camera.AGENT, purpose="drop_check")]
    ev = {"drop_stop": stop, "hand_width": round(float(robot.gripper_width), 4), "drop_look_ids": [lk.look_id for lk in looks]}
    in_hand = False
    for seed in seeds:
        for lk in looks:
            m = perc.measure(lk, seed, info, exclude=excl)
            if m is None:
                continue
            if not _fits_class(m, info):                             # not the object's box (the plate under it)
                ev["drop_misfit"] = ev.get("drop_misfit", 0) + 1
                continue
            if open_hand or m.bottom_z < eef[2] - hang - _HELD_DZ:
                return _outcome(ctx, False, _drop_verdict(step, ctx, m, looks, stop, ev), Fail.DROPPED, {"stop": stop})
            in_hand = True
    if in_hand:
        return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="not_released", evidence=ev), Fail.NOT_RELEASED,
                        {"stop": stop})
    return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="not_found", evidence=ev), Fail.LOST, {"stop": stop})


def _place_outcome(step, ctx: MethodContext, sr: StartResult, stop: str | None) -> Outcome:
    """PLACE postcheck of the harness places: a suspected drop is confirmed first, a hand still holding is NOT_RELEASED, else
    goals.verify after the primitive's own retreat. A grasp identity still deferred (_identity_deferred: the VLA grasp, or
    an earlier place attempt of this step that released nothing) is decided here as in VlaPlace, whatever the method
   : the target present at its pre-grasp pose -> WRONG_INSTANCE; nothing released -> it stays pending. held() names
    the live ID; step.obj may be an ID a same_as merge made its alias, so it is compared through get(step.obj).id."""
    held = step.obj is not None and ctx.reg.held() == ctx.reg.get(step.obj).id
    deferred = _identity_deferred(step, ctx)
    if stop == "dropped" or (held and ctx.robot.gripper_width >= config.OPEN_W):
        o = _confirm_drop(step, ctx, sr.region, stop)
    elif held:
        o = _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="not_released"), Fail.NOT_RELEASED, {"stop": stop})
    else:
        v = _verify(step, ctx, stop)
        w = _wrong_instance(step, ctx, v, stop) if deferred else None
        if w is not None:
            return w
        f = _place_fail(v)
        return _outcome(ctx, f is None, v, f, {"stop": stop})
    return _unreleased(step, ctx, o, deferred)


def _wrong_instance(step, ctx: MethodContext, v: Verdict, stop: str | None, look=None) -> Outcome | None:
    """A deferred grasp identity decided by presence(target) at its pre-grasp pose (look: an agent look of this
    postcheck, else a fresh agent 1024 look, verify's own when cached); present -> WRONG_INSTANCE (detail k = the one
    neighbour found absent, else None) whether or not verify measured the placed object; else None."""
    if look is None:
        look = ctx.perc.look(Camera.AGENT, 1024, purpose="deferred_identity")
    present, k = _deferred_presence(step, ctx, look)
    if not present:
        return None
    return _outcome(ctx, False, v, Fail.WRONG_INSTANCE, {"stop": stop, "deferred_identity": True, "k": k})


def _unreleased(step, ctx: MethodContext, o: Outcome, deferred: bool) -> Outcome:
    """A PLACE run that released nothing (NOT_RELEASED / DROPPED / LOST): a deferred identity stays pending for the next
    attempt of the step (NOT_RELEASED), and a hand left inside a microwave cavity is pulled out now."""
    if deferred and o.fail is Fail.NOT_RELEASED:
        o.detail["deferred_identity_pending"] = True
    return _pulled_out(ctx, o)


def _pulled_out(ctx: MethodContext, o: Outcome) -> Outcome:
    """o after _leave_cavity (detail["pull_out"], the hand's eef where the pull ended); o itself when the hand is in no cavity."""
    po = _leave_cavity(ctx)
    if po is None:
        return o
    o.detail["pull_out"] = po
    return dataclasses.replace(o, hand=dataclasses.replace(o.hand, eef=np.array(ctx.robot.eef_pos, float)))


def _fixture_outcome(step, ctx: MethodContext, v: Verdict, stop: str | None) -> Outcome:
    """FIXTURE rows: J before = the stored part (start's fresh part was applied before execute), J after = the
    verdict's fresh part; UNMEASURABLE carries detail["structural"] (TURN_OFF, a measured CLOSE short of its stop)."""
    if v.closes_atom:
        return _outcome(ctx, True, v, None, {"stop": stop})
    if stop == "wrong_direction":
        return _outcome(ctx, False, v, Fail.WRONG_DIRECTION, {"stop": stop})
    atom = _atom(step, ctx)
    fid, part = step.target.id, step.target.part
    model = _model(ctx, fid)
    before = model.parts.get(part) if model is not None else None
    after = v.parts.get(fid, {}).get(part)
    measured = after is not None and after.joint is not None
    kind = atom.kind if atom is not None else None
    if v.value is Tri.FALSE:
        moved = (measured and part != "knob" and before is not None and before.joint is not None
                 and abs(after.joint - before.joint) >= _J_MOVED["door" if part == "door" else "drawer"])
        return _outcome(ctx, False, v, Fail.PARTIAL if moved else Fail.NO_EFFECT, {"stop": stop})
    if kind in _OPEN_KINDS and measured:                        # measured, inside the tolerance band of the threshold
        return _outcome(ctx, False, v, Fail.PARTIAL, {"stop": stop})
    structural = kind is PredKind.TURN_OFF or (kind in _CLOSE_KINDS and measured)
    return _outcome(ctx, False, v, Fail.UNMEASURABLE, {"stop": stop, "structural": structural})


def _push_outcome(step, ctx: MethodContext, v: Verdict, stop: str | None, zone) -> Outcome:
    """PUSH: the verdict closes -> ok; plate moved < 1 cm -> NO_EFFECT; moved closer to the zone -> PARTIAL (RETRY_SAME from
    the new pose); else the PLACE rows. `before` = the stored plate pose (start()'s update, not yet replaced)."""
    if v.closes_atom:
        return _outcome(ctx, True, v, None, {"stop": stop})
    if _not_found(v):
        return _outcome(ctx, False, v, Fail.LOST, {"stop": stop})
    inst = ctx.reg.get(step.obj)
    m = v.meas.get(step.obj)
    fail = Fail.OFF_REGION if v.value is Tri.FALSE else Fail.NOT_SEATED
    if m is not None and inst.meas is not None and zone is not None:
        b, a, c = (np.asarray(x, float)[:2] for x in (inst.meas.origin, m.origin, zone.centre))
        if np.linalg.norm(a - b) < _PUSH_MOVED:
            fail = Fail.NO_EFFECT
        elif v.value is Tri.FALSE and np.linalg.norm(c - a) < np.linalg.norm(c - b) - _PUSH_MOVED:
            fail = Fail.PARTIAL
    return _outcome(ctx, False, v, fail, {"stop": stop})


# ================================================================================================================ methods
class Method:
    """One method of a step: spec (mid, rung, label, contract key, mode, params) is built by ladder() and passed
    keyword-only and last, after the flags; everything an attempt needs travels in StartResult.
    The base class is the harness-primitive template: start() stops after its re-observation, execute() runs
    `_prim`, postcheck() maps the verdict of the step kind."""
    spec: MethodSpec

    def __init__(self, *, spec: MethodSpec):
        self.spec = spec

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.spec.mid!r}, rung={self.spec.rung}, label={self.spec.label!r})"

    def applicable(self, step: Step, ctx: MethodContext) -> tuple[bool, str]:
        """PURE (no motion, no RPC, no look; may use the last stored measurement): (True, "") or (False, an NA_REASONS code)
        from the registry, the fixture models, the contracts and ctx.disabled."""
        if self.spec.mid in ctx.disabled:
            return False, "disabled"
        return self._applicable(step, ctx)

    def _applicable(self, step, ctx: MethodContext) -> tuple[bool, str]:
        return True, ""

    def variants(self, step: Step, ctx: MethodContext) -> tuple[list[str], dict[str, str]]:
        """PURE: (starts, dropped) = the variants sequence for this step (a conditional "home" / "full" entry first when
        it holds) and the dropped conditional entries with their code ({"full": "no_chain"}, {"home": "layout_differs"})."""
        return list(config.METHOD_VARIANTS[self.spec.mid]), {}

    def start(self, step: Step, ctx: MethodContext, seq: list[str], variant: int) -> StartResult:
        """Run entry seq[variant] (seq = the cached StepCounters.variants[mid]): re-observe, then (VLA only) build the
        StartPose and move to it; a conditional entry whose condition no longer holds is skipped to variant + 1
        (StartResult.skipped / .variant); may raise NotApplicable(code) after the re-observation, before any move."""
        return StartResult(True, None, None, None, "", variant)   # harness primitive: no StartPose, no motion

    def execute(self, step: Step, ctx: MethodContext, sr: StartResult) -> ExecResult:
        """Run the VLA skill or the harness primitive from what start() computed."""
        pr = self._prim(step, ctx, sr)
        return ExecResult("ran", {}, bool(ctx.robot.done), prim=pr)

    def _prim(self, step, ctx: MethodContext, sr: StartResult):
        raise TypeError(f"{type(self).__name__} runs no harness primitive")

    def postcheck(self, step: Step, ctx: MethodContext, sr: StartResult, res: ExecResult) -> Outcome:
        """GRASP -> check_grasp; PLACE / PUSH / FIXTURE -> goals.verify(atom, last_stop=<this run's stop>) after the retreat;
        PUT_BACK -> released and resting. Fresh measurements / parts in outcome.verdict.meas / .parts; logs nothing."""
        stop = _stop_of(res)
        pf = _prim_fail(stop)
        if pf is not None:
            detail = {"stop": stop}
            if step.kind is StepKind.PLACE and _identity_deferred(step, ctx):
                detail["deferred_identity_pending"] = True        # nothing was released: still undecided
            return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason=stop), pf, detail)
        if step.kind is StepKind.GRASP:
            return check_grasp(step, ctx, sr, res)
        if step.kind is StepKind.FIXTURE:
            return _fixture_outcome(step, ctx, _verify(step, ctx, stop), stop)
        if step.kind is StepKind.PUSH:
            return _push_outcome(step, ctx, _verify(step, ctx, stop), stop, sr.region)
        return _place_outcome(step, ctx, sr, stop)


def _place_accepts(step, ctx: MethodContext, *, side: bool, vla: bool = False) -> tuple[bool, str]:
    """A grasp method is applicable only if some (enabled, otherwise applicable) place method of next_atom accepts
    the grasp it produces; a VLA place or a set-down accepts any grasp, insert_enclosed into the microwave a side grasp."""
    atom = _atom(step, ctx, step.next_atom)
    if atom is None or atom.kind not in TRANSPORT_KINDS:
        return True, ""
    view = _place_view(step.obj, atom)
    for m in _place_ladder(view, ctx):
        if m.spec.mid not in ctx.disabled and m._core(view, ctx)[0] and m.accepts(atom, side):
            return True, ""
    return False, "no_place_accepts"


class TopdownGrasp(Method):
    """grasp_topdown (rung 3): harness top-down grasp from its own pre-pose (rim or centre); variants best / rim_rot90 /
    pads_up_5mm; start() only re-observes."""

    def _applicable(self, step, ctx):
        return _place_accepts(step, ctx, side=False)

    def start(self, step, ctx, seq, variant):
        _leave_cavity(ctx)               # as VlaGrasp.start: never a look that rises inside a microwave cavity
        parts = {} if step.attempts else _observe_target(step, ctx, "start:grasp_topdown:target")
        _measure_obj(ctx, step.obj, "start:grasp_topdown", write=True)
        return StartResult(True, None, None, None, "", variant, parts=parts)

    def _prim(self, step, ctx, sr):
        # seq == METHOD_VARIANTS for every harness primitive (no conditional entry), so sr.variant is the integer
        return primitives.grasp_topdown(ctx, step.obj, sr.variant)

    def postcheck(self, step, ctx, sr, res):
        return check_grasp(step, ctx, sr, res)


class _PlaceMethod(Method):
    """Shared by the PLACE methods: `_core` = applicability without the grasp test (also asked from the GRASP side)."""

    def _core(self, step, ctx: MethodContext) -> tuple[bool, str]:
        t = step.target
        if t is not None and t.id is not None and _is_fixture_cls(ctx, _cls_name(ctx, t.id)) and _model(ctx, t.id) is None:
            return False, "no_fixture_model"
        return True, ""

    def accepts(self, atom, side: bool) -> bool:
        return True

    def _applicable(self, step, ctx):
        return self._core(step, ctx)


class SetDown(_PlaceMethod):
    """set_down (rung 3): holding, carry to spot + held offset (pair_spots(...).get(step.atom), else the region centre of
    region_for on the stored model) and set down onto the measured support; variant spot."""

    def start(self, step, ctx, seq, variant):
        # the target region was re-measured before the grasp and stored by the executor: no look while holding
        region = goals.region_for(_atom(step, ctx), ctx.reg, None, table_z=ctx.perc.table_z)
        if region is None:
            raise NotApplicable("no_fixture_model", "no target region")
        spot = goals.pair_spots(ctx.atoms, ctx.reg, None, robot_base=ctx.robot.robot_base).get(step.atom)
        xy = np.asarray(region.centre if spot is None else spot, float)[:2]
        return StartResult(True, None, None, None, "", variant, region=region, spot_xy=xy)

    def _prim(self, step, ctx, sr):
        atom = _atom(step, ctx)
        cont = (step.target.id, step.target.part) if atom is not None and atom.kind in _ENCLOSED else None
        return primitives.set_down(ctx, step.obj, sr.spot_xy, sr.region, reason="place", container=cont)


def place_ref(step, ctx: MethodContext, parts: dict | None = None, h=None) -> tuple[np.ndarray | None, float | None]:
    """(reference point, live facing deg) of a VLA place's ref "target", all MEASURED, as the data builder measures
    it on the demos ("measured target top centre; opening centre at the floor level for drawers / microwave"):
    a drawer / microwave target -> the part's opening (drawer: PartState.extra["site_centre"], microwave: the interior
    ref_point) at its measured floor z when known; any other fixture target (stove, cabinet top, rack, basket, caddy) ->
    the fixture's measured top centre (FixtureModel.origin xy = footprint centre, the instance's measured top z); a
    movable target -> its stored top centre; a table zone -> the relation's reference object's top centre. Facing = the
    fixture's measured front (None for movables / zones). `parts` = fresh PartStates of this start."""
    t = step.target
    if t is None:
        return None, None
    if t.id is None:
        if t.ref is None:
            return None, None
        m = ctx.reg.get(t.ref).meas
        return (None if m is None else np.array([m.centre_xy[0], m.centre_xy[1], m.top_z], float)), None
    model = _model(ctx, t.id)
    inst = ctx.reg.get(t.id)
    if model is not None:
        facing = _facing_deg(model.front)
        opening = bool(t.part) and (t.part.endswith("_drawer") or (t.part == "interior" and model.kind == "microwave"))
        if opening:
            ps = ((parts or {}).get(t.id) or {}).get(t.part) or model.parts.get(t.part)
            if ps is None:
                return None, facing
            p = ps.extra.get("site_centre") if t.part.endswith("_drawer") else None
            ref = np.asarray(ps.ref_point if p is None else p, float).reshape(3).copy()
            fz = ps.extra.get("cavity_floor_z", ps.extra.get("floor_z"))
            if fz is not None:
                ref[2] = float(fz)
            return ref, facing
        rp = getattr(h, "ref_part", None)                   # the contract was measured against one part (D)
        if rp:
            ps = ((parts or {}).get(t.id) or {}).get(rp) or model.parts.get(rp)
            return (None if ps is None else np.asarray(ps.ref_point, float).reshape(3).copy()), facing
        top = inst.meas.top_z if inst.meas is not None else None
        if top is None:
            return None, facing
        return np.array([float(model.origin[0]), float(model.origin[1]), float(top)]), facing
    m = inst.meas
    return (None if m is None else np.array([m.centre_xy[0], m.centre_xy[1], m.top_z], float)), None


def _deferred_presence(step, ctx: MethodContext, look) -> tuple[bool, int | None]:
    """presence(target) at its pre-grasp pose (the stored measurement shifted back from the set_released estimate) and the
    one neighbour found absent there (the instance actually placed), else None."""
    reg, perc = ctx.reg, ctx.perc
    t = reg.get(step.obj)
    pre = reg.pre_grasp_origin(step.obj)
    if t.meas is None or pre is None:
        return False, None
    pre = np.asarray(pre, float)
    d = pre - np.asarray(t.meas.origin, float)
    m = dataclasses.replace(t.meas, origin=pre, centre_xy=np.asarray(t.meas.centre_xy, float) + d[:2],
                            top_z=t.meas.top_z + d[2], bottom_z=t.meas.bottom_z + d[2])
    if perc.presence(look, dataclasses.replace(t, meas=m)) is not Tri.TRUE:
        return False, None
    near = [i for i in reg.near(pre[:2], config.NEIGHBOUR_R, exclude=(step.obj,)) if _movable(ctx, i)]
    absent = [i.id for i in near if perc.presence(look, i) is Tri.FALSE]
    return True, (absent[0] if len(absent) == 1 else None)


class InsertEnclosed(_PlaceMethod):
    """insert_enclosed (rung 3): harness insert into a drawer / microwave (side grasp only) / caddy from its pre-pose;
    variant centre."""

    def _core(self, step, ctx):
        model = _model(ctx, step.target.id if step.target else None)
        if model is None:
            return False, "no_fixture_model"
        if model.kind in ("cabinet", "microwave") and model.front is None:
            return False, "facing_unknown"
        return True, ""

    def accepts(self, atom, side: bool) -> bool:
        return side or atom.kind is not PredKind.IN_MICROWAVE

    def _applicable(self, step, ctx):
        ok, why = self._core(step, ctx)
        atom = _atom(step, ctx)
        if ok and atom is not None and not self.accepts(atom, _held_side_grasp(step, ctx)):
            return False, "needs_side_grasp"
        return ok, why

    def start(self, step, ctx, seq, variant):
        fid, part = step.target.id, step.target.part
        model = _model(ctx, fid)
        if model is None:
            raise NotApplicable("no_fixture_model")
        parts = {}
        if model.kind in ("cabinet", "microwave"):                # (1) the drawer / microwave part
            ps = _refresh_part(ctx, fid, part, "start:insert_enclosed", holding=step.obj)
            if ps is not None:
                parts = {fid: {part: ps}}
            cur = ps if ps is not None else model.parts.get(part)
            if part.endswith("_drawer") and (cur is None or cur.joint is None):
                raise NotApplicable("no_fixture_model", f"{part} joint unmeasured")
        region = goals.region_for(_atom(step, ctx), ctx.reg, None, table_z=ctx.perc.table_z, parts=parts or None)
        if region is None:
            raise NotApplicable("no_fixture_model", "no target region")
        # s*, lo, hi are the primitive's own (from the stored extension the executor sets from `parts`)
        return StartResult(True, None, None, None, "", variant, region=region, parts=parts,
                           insert={"part": part, "support_z": region.support_top_z})

    def _prim(self, step, ctx, sr):
        fid = step.target.id
        return primitives.insert_enclosed(ctx, step.obj, sr.region, _model(ctx, fid), step.target.part, fixture_id=fid)


class _FixtureMethod(Method):
    """Shared by the FIXTURE methods: a stored model that faces somewhere; start() step (1) = refresh_part of the op's part."""

    def _applicable(self, step, ctx):
        model = _model(ctx, step.target.id if step.target else None)
        if model is None:
            return False, "no_fixture_model"
        if model.front is None and step.target.part != "knob":
            # a drawer / door is pulled / pushed along its measured front; a knob is approached from above (the stove
            # has no measured front, and none of its demos records one)
            return False, "facing_unknown"
        return True, ""

    def _needs_joint(self, step) -> bool:
        """"Keys per part": does this start need the part's joint? push_close_drawer, push_close_door and every
        VLA fixture start on a door part; an open of a drawer uses the closed-state handle, a VLA drawer close its stop rule."""
        return False

    def _refresh(self, step, ctx: MethodContext) -> dict:
        """(1) fixtures.refresh_part of the op's part -> StartResult.parts; a start that needs the joint and finds it
        still None after the refresh -> NotApplicable("no_fixture_model")."""
        fid, part = step.target.id, step.target.part
        model = _model(ctx, fid)
        if model is None:
            raise NotApplicable("no_fixture_model")
        ps = _refresh_part(ctx, fid, part, f"start:{self.spec.mid}")
        cur = ps if ps is not None else model.parts.get(part)
        if self._needs_joint(step) and (cur is None or cur.joint is None):
            raise NotApplicable("no_fixture_model", f"{part} joint unmeasured")
        return {fid: {part: ps}} if ps is not None else {}

    def start(self, step, ctx, seq, variant):
        return StartResult(True, None, None, None, "", variant, parts=self._refresh(step, ctx))


def _open_need(step, ctx: MethodContext, model) -> float | None:
    """The extension the open-drawer stop waits for = the one the verification calls OPEN (goals.open_need: the demos'
    end-state p5, else the pull-travel prior; G), so the VLA is never stopped short of its own success check; None when G
    offers no number (skill falls back to the prior / [dd])."""
    fn = getattr(goals, "open_need", None)
    atom = _atom(step, ctx)
    if fn is None or atom is None:
        return skill.pull_travel(model.cls if model is not None else None)
    try:
        need, _src = fn(atom, model)
    except (TypeError, ValueError, KeyError, AttributeError):
        return skill.pull_travel(model.cls if model is not None else None)
    return None if need is None else float(need)


def _burner(model) -> tuple[np.ndarray | None, float | None, float | None]:
    """(burner centre xy, burner support z, burner radius) of a stove model from its MEASURED parts (P): the "burner" part's
    ref_point / extra "support_z" (else the ref z) / extra "radius"; Nones when unmeasured."""
    ps = model.parts.get("burner") if model is not None else None
    if ps is None:
        return None, None, None
    ref = np.asarray(ps.ref_point, float)
    z = ps.extra.get("support_z", float(ref[2]))
    return ref[:2], (None if z is None else float(z)), ps.extra.get("radius")


class PullOpenDrawer(_FixtureMethod):
    """pull_open_drawer (rung 3): harness primitive from its own pre-pose; variants pinch_topdown / horizontal."""

    def _prim(self, step, ctx, sr):
        return primitives.pull_open_drawer(ctx, _model(ctx, step.target.id), step.target.part, sr.variant)


class PushCloseDrawer(_FixtureMethod):
    """push_close_drawer (rung 3): harness primitive from the fx8 push pose; variants fx8 / z_up_2cm / lateral_m27mm."""

    def _needs_joint(self, step) -> bool:
        return True

    def _prim(self, step, ctx, sr):
        return primitives.push_close_drawer(ctx, _model(ctx, step.target.id), step.target.part, sr.variant)


class PushCloseDoor(_FixtureMethod):
    """push_close_door (rung 3): harness primitive from its own pre-pose; variant arc."""

    def _needs_joint(self, step) -> bool:
        return True

    def _prim(self, step, ctx, sr):
        return primitives.push_close_door(ctx, _model(ctx, step.target.id), sr.variant)


class KnobTurn(_FixtureMethod):
    """knob_turn (rung 3): direction = spec.params["direction"] (+1 on / -1 off); execute passes angle=1.45 iff
    direction == -1 and an earlier attempt of the same step stopped "wrong_direction", else None; variants fin /
    lower_1cm / yaw_plus_90."""

    def _prim(self, step, ctx, sr):
        d = int(self.spec.params["direction"])
        angle = 1.45 if d == -1 and any(a.stop == "wrong_direction" for a in step.attempts) else None
        return primitives.knob_turn(ctx, _model(ctx, step.target.id), d, sr.variant, angle=angle)

    def postcheck(self, step, ctx, sr, res):
        if _stop_of(res) == "no_grip":            # nothing between the fingers: the knob did not turn
            v = _verify(step, ctx, "no_grip")
            return _outcome(ctx, v.closes_atom, v, None if v.closes_atom else Fail.NO_EFFECT, {"stop": "no_grip"})
        return super().postcheck(step, ctx, sr, res)


class PushSlide(Method):
    """push_slide (rung 3): harness push from the push contact pose; variant trailing_rim."""

    def start(self, step, ctx, seq, variant):
        _measure_obj(ctx, step.obj, "start:push_slide", write=True)
        zone = goals.region_for(_atom(step, ctx), ctx.reg, None, table_z=ctx.perc.table_z)
        if zone is None:      # a primitive's start() never yields START_UNREACHABLE; as SetDown without a Region
            raise NotApplicable("no_fixture_model", "no zone")
        return StartResult(True, None, None, None, "", variant, region=zone)

    def _prim(self, step, ctx, sr):
        return primitives.push_slide(ctx, step.obj, sr.region, sr.variant)


class PickPlace(Method):
    """pick_place (rung 3): start() neither observes nor moves (StartResult(ok=True, pose=None, ...)); execute returns
    ExecResult(mech="expand", detail={}, terminated=ctx.robot.done) with NO steps, the executor builds
    goals.transport_steps; never retried."""

    def execute(self, step, ctx, sr):
        return ExecResult("expand", {}, bool(ctx.robot.done))

    def postcheck(self, step, ctx, sr, res):       # not reached: the executor expands the step
        return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="expand"), None)


class PutBack(Method):
    """put_back (rung 3): harness put_back of the held object, execute passes avoid=step.target; postcheck = released
    by THIS run and resting, never on avoid (the target it had to leave); within 0.05 m of the destination d
    (PrimResult.evidence["dest"]) reads "resting", elsewhere "resting_off_spot" (anywhere stable); variant old_spot,
    never retried."""

    def _prim(self, step, ctx, sr):
        return primitives.put_back(ctx, step.obj, avoid=step.target)

    def postcheck(self, step, ctx, sr, res):
        stop = _stop_of(res)
        pf = _prim_fail(stop)
        if pf is not None:
            return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason=stop), pf, {"stop": stop})
        inst = ctx.reg.get(step.obj)
        if inst.status is InstStatus.HELD:
            if stop == "dropped" or float(ctx.robot.gripper_width) >= config.OPEN_W:   # set_down's drop: confirmation
                return _confirm_drop(step, ctx, None, stop)
            return _outcome(ctx, False, Verdict(Tri.FALSE, reason="not_released"), Fail.NOT_RELEASED, {"stop": stop})
        ev0 = res.prim.evidence if res.prim is not None else {}
        if stop != "released":      # set_down's "not_held": the GRASP before it failed, nothing moved (k never left avoid)
            return _outcome(ctx, False, Verdict(Tri.FALSE, reason=stop or "not_released", evidence={"held": ev0.get("held")}),
                            Fail.NOT_RELEASED, {"stop": stop, "not_held": stop == "not_held"})
        before = inst.meas
        look, m = _measure_obj(ctx, step.obj, "postcheck:put_back", write=False)
        if m is None:
            return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="not_found", evidence={"look_id": look.look_id}),
                            Fail.LOST, {"stop": stop})
        ev = {"look_id": look.look_id, "lying": bool(m.lying)}
        dest = ev0.get("dest")
        d = None if dest is None else float(np.linalg.norm(np.asarray(m.origin, float)[:2] - np.asarray(dest, float)[:2]))
        if d is not None:
            ev["d_dest"] = round(d, 4)
        if _rests_on(ctx, step.obj, m, step.target):           # back on the target it had to leave
            return _outcome(ctx, False, Verdict(Tri.FALSE, reason="on_avoid", evidence=ev | {"on": step.target.id},
                                                meas={step.obj: m}), Fail.OFF_REGION, {"stop": stop})
        if m.lying and not (before is not None and before.lying):
            return _outcome(ctx, False, Verdict(Tri.FALSE, reason="toppled", evidence=ev, meas={step.obj: m}),
                            Fail.DISTURBED, {"stop": stop})
        why = "resting" if d is None or d <= _PUT_BACK_NEAR else "resting_off_spot"
        return _outcome(ctx, True, Verdict(Tri.TRUE, reason=why, evidence=ev, meas={step.obj: m}), None, {"stop": stop})


def _rests_on(ctx: MethodContext, iid: int, m, target) -> bool:
    """Does iid, measured at m, stand on target.id? registry.support_of (the rule `clear` selects by) on a
    throwaway copy of the registry with iid updated to m (the real update stays the executor's); a zone: False."""
    if target is None or target.id is None:
        return False
    view = copy.deepcopy(ctx.reg)
    view.update(iid, m, why="put_back_view", env_step=int(ctx.robot.env_steps))
    sup = view.support_of(iid)
    return sup is not None and sup == view.get(target.id).id


# ================================================================================================================ chunked
def _fixture_ref(step, model) -> np.ndarray | None:
    """The fixture part reference of contracts.json: the target part's ref_point; a door: its HINGE FOOT (the
    hinge xy at the fixture's support z), not the handle / free edge that PartState.ref_point holds. None when unmeasured."""
    ps = model.parts.get(step.target.part) if model is not None else None
    if ps is None:
        return None
    if step.target.part == "door":
        hxy = ps.extra.get("hinge_xy", ps.extra.get("hinge"))
        if hxy is None:
            return None
        return np.array([float(hxy[0]), float(hxy[1]), float(model.origin[2])])
    return np.asarray(ps.ref_point, float)


def _push_vec(step, ctx: MethodContext, meas) -> tuple:
    """(zone, zone centre - object centre in xy) of a PUSH: None direction when the zone or the object is unknown."""
    zone = goals.region_for(_atom(step, ctx), ctx.reg, None, table_z=ctx.perc.table_z)
    if zone is None or meas is None:
        return zone, None
    d = np.asarray(zone.centre, float)[:2] - np.asarray(meas.centre_xy, float)[:2]
    return zone, (d if _unit(d) is not None else None)


def _top_centre(meas) -> np.ndarray:
    return np.array([meas.centre_xy[0], meas.centre_xy[1], meas.top_z], float)


def _chunk_exec(ctx: MethodContext, mid: str, run: chunks.ChunkRunner, anchor: chunks.Anchor, detail: dict) -> ExecResult:
    """The ExecResult of a chunked run: prim = the run's summary (stopped_by = the last pull / push / turn stop when one ran,
    else "chunks_done" / "done" (the episode ended) / "chunk_failed:<kind>" / "no_executor:<kind>"; evidence z_close /
    xy_close for check_grasp); detail["chunks"]
    = the chunk attempt records (the executor writes one `chunk` receipt each) and detail["chunk_summary"] (result.json)."""
    if run.operate_stop is not None and (run.failed is None or run.failed in chunks.OPERATE_KINDS):
        stop = run.operate_stop
    elif run.failed is None:
        stop = "chunks_done"
    elif run.why == "done":                     # the step guard ended the run (episode over), as a run's "done"
        stop = "done"
    else:
        stop = f"{'no_executor' if run.why == 'no_executor' else 'chunk_failed'}:{run.failed}"
    ev = {"plan": [c.kind for c in run.plan], "failed": run.failed, "why": run.why, "z_close": run.z_close,
          "xy_close": None if run.xy_close is None else [round(v, 4) for v in run.xy_close],
          "anchor": chunks._r(anchor.xyz), "anchor_src": anchor.src, "sigma": round(float(anchor.sigma), 4)}
    detail = {"chunks": run.records, "chunk_summary": run.summary(), "failed": run.failed, "why": run.why, **detail}
    pr = PrimResult(mid, run.failed is None, stop, run.steps, ev)
    return ExecResult("ran", detail, bool(ctx.robot.done), prim=pr)


def _chunk_unreached(ctx: MethodContext, res: ExecResult, stop: str | None) -> Outcome:
    """A chunked attempt that ended before any effect: an approach chunk (move / lower / carry with the object still held)
    failed, or a chunk had no executor (no VLA for it, no micro): the START_UNREACHABLE row (the structural refusals of
    `_prim_fail`: next variant, then the next method = the harness primitive)."""
    failed = res.detail.get("failed")
    why = "no_executor" if res.detail.get("why") == "no_executor" else f"chunk:{failed}"
    return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason=why), Fail.START_UNREACHABLE,
                    {"stop": stop, "chunk_failed": failed, "chunk_why": res.detail.get("why")})


def _ended(ctx: MethodContext, stop: str | None) -> Outcome:
    return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="episode_ended"), None, {"stop": stop})


class ChunkedGrasp(Method):
    """chunk_grasp (rung 1): start = the VLA grasp start's re-observation (out of a microwave cavity, a look
    at the next place's target, a fresh measurement of the object) and the pick anchor (measured top centre + the
    contact offset of spec.label's contract, else the pooled pick offset); no StartPose move. execute = move_above ->
    lower_to -> grasp -> lift. postcheck = check_grasp (the identity check, the only HELD writer) after a plan that
    ran through; a failed chunk ends the attempt with its Fail code (approach: START_UNREACHABLE; grasp: MISSED, a
    displaced / lost target DISTURBED / LOST; lift: NOT_LIFTED, a hand found empty DROPPED)."""

    def _applicable(self, step, ctx):
        if chunks.class_noun(ctx, _cls_name(ctx, step.obj)) is None or not chunks.has_pick_offset(ctx, self.spec.label):
            return False, "no_contract"
        h = ctx.contracts.get((self.spec.label, "full")) if self.spec.label else None
        q = None
        if h is not None:
            try:
                q = contracts._mode(h, self.spec.mode).get("wrist_quat_xyzw")
            except ValueError:
                q = h.wrist_quat_xyzw
        side = q is not None and _tilt_deg(Rotation.from_quat(q)) >= _SIDE_TILT_DEG
        return _place_accepts(step, ctx, side=side)

    def variants(self, step, ctx):
        """"chunks" grasps at the mode's own contact; when the mode has one, "label_contact" follows with the
        label's pooled contact: the mode's side may be blocked in this scene (a wine bottle beside the bowl)."""
        h = ctx.contracts.get((self.spec.label, "full")) if self.spec.label else None
        if chunks._mode_contact(h, self.spec.mode) is None:
            return ["chunks"], {"label_contact": "no_mode_contact"}
        return ["chunks", "label_contact"], {}

    def start(self, step, ctx, seq, variant):
        mid, obj = self.spec.mid, step.obj
        _leave_cavity(ctx)               # a RESEAT / REGRASP after a place that left the hand in the microwave: out first
        parts = {} if step.attempts else _observe_target(step, ctx, f"start:{mid}:target")
        _, meas = _measure_start(ctx, obj, f"start:{mid}")
        if meas is None:      # a failed fresh measurement is no start; the stored pose never builds an anchor
            return StartResult(False, None, None, None, "object_not_measured", variant, parts=parts)
        noun = chunks.class_noun(ctx, _cls_name(ctx, obj))
        if noun is None:
            raise NotApplicable("no_contract", "no label noun for the object's class")
        anchor = chunks.pick_anchor(ctx, _top_centre(meas), float(meas.sigma_xy), self.spec.label, self.spec.mode,
                                    mode_contact=seq[variant] != "label_contact")
        plan = chunks.grasp_plan(noun, obj)
        return StartResult(True, None, None, None, "", variant,
                           contract=(self.spec.label, "full", self.spec.mode) if self.spec.label else None, parts=parts,
                           chunked={"plan": plan, "anchor": anchor, "routes": chunks.describe(plan, ctx)})

    def execute(self, step, ctx, sr):
        a = sr.chunked["anchor"]
        run = chunks.ChunkRunner(ctx, sr.chunked["plan"], a, info=_info(ctx, step.obj), release_reason="put_back")
        run.run()
        return _chunk_exec(ctx, self.spec.mid, run, a, {})

    def postcheck(self, step, ctx, sr, res):
        robot = ctx.robot
        stop = _stop_of(res)
        if robot.done:                                          # step guard: the episode ended, nothing more is done
            return _ended(ctx, stop)
        failed = res.detail.get("failed")
        if failed is None:
            return check_grasp(step, ctx, sr, res)
        if failed in chunks.APPROACH_KINDS or res.detail.get("why") == "no_executor":
            if float(robot.gripper_cmd) > 0:                    # a shut empty hand (nothing HELD yet) opens in place
                motion.release(robot, reason="put_back")
            return _chunk_unreached(ctx, res, stop)
        info = _info(ctx, step.obj)
        ev = {"stop": stop, "chunk_failed": failed, "width": round(float(robot.gripper_width), 4)}
        if failed == "lift" and chunks.holding(robot.gripper_width, info):
            # closed on something that did not come up (lift: NOT_LIFTED): HELD was never written, the hand opens in place
            motion.release(robot, reason="put_back")
            v = Verdict(Tri.UNKNOWN, reason=Fail.NOT_LIFTED.value, evidence=ev)
            return _outcome(ctx, False, v, Fail.NOT_LIFTED, {"stop": stop, "released_in_place": True, "chunk_failed": failed})
        if float(robot.gripper_cmd) > 0 and not hand_state(ctx).open:
            motion.release(robot, reason="put_back")            # shut on nothing / a hand emptied by the lift
        o = _empty_hand(step, ctx, res, ev)                     # MISSED, or DISTURBED / LOST by the target's fresh measurement
        if failed == "lift" and o.fail is Fail.MISSED:
            o = dataclasses.replace(o, fail=Fail.DROPPED)       # the lift's hand went empty (nothing was HELD: no drop row)
        o.detail["chunk_failed"] = failed
        return o


def _place_contract(step, ctx: MethodContext, label: str | None, target_noun: str | None):
    """The place contract whose ref_part decides place_ref's reference: spec.label's insert / full contract, else the first
    place label (chunk_labels.json) with the same target noun that has one; None otherwise."""
    for lab in ([label] if label else []) + sorted({r["skill"] for r in config.chunk_labels()["labels"]
                                                     if r.get("skill_kind") == "place" and r.get("target") == target_noun}):
        h = ctx.contracts.get((lab, "insert")) or ctx.contracts.get((lab, "full"))
        if h is not None:
            return h
    return None


class ChunkedPlace(_PlaceMethod):
    """chunk_place (rung 1): start = the VLA place start's re-observation (holding: the drawer / microwave
    part refreshed, the target region) and the release anchor (place_ref + the release offset of spec.label's contract,
    else pooled by target noun, else over all place labels); no StartPose move; start() refuses ("not_held") unless the
    registry holds step.obj. execute = carry_above -> lower_onto -> release; a passed release writes HELD -> RESTING /
    IN_FIXTURE (set_released, the step's container iff IN_DRAWER / IN_MICROWAVE / IN_CADDY), then place_retreat.
    postcheck = the VlaPlace rows: verify after the retreat; nothing released -> the drop confirmation (open / emptied hand),
    START_UNREACHABLE (the object still held short of the release pose: the next method sets it down) or NOT_RELEASED."""

    def _core(self, step, ctx):
        ok, why = super()._core(step, ctx)
        if not ok:
            return ok, why
        atom = _atom(step, ctx)
        if atom is None or atom.kind not in TRANSPORT_KINDS:
            return False, "no_contract"
        noun, _, _ = chunks.place_target_noun(ctx, atom)
        if noun is None or chunks.class_noun(ctx, _cls_name(ctx, step.obj)) is None or not chunks.has_release_offset(ctx):
            return False, "no_contract"
        ref, facing = place_ref(step, ctx, h=_place_contract(step, ctx, self.spec.label, noun))
        if ref is None:
            return True, ""                                    # decided by start() after its re-observation
        try:
            chunks.place_anchor(ctx, ref, 0.0, facing, self.spec.label, noun, chunks.place_preps(atom, noun)[1])
        except NotApplicable as e:
            return False, e.args[0]
        return True, ""

    def start(self, step, ctx, seq, variant):
        mid, label, obj = self.spec.mid, self.spec.label, step.obj
        held = ctx.reg.held()
        if obj is None or held is None or held != ctx.reg.get(obj).id:
            return StartResult(False, None, None, None, "not_held", variant)   # no look, no motion
        atom, fid, part = _atom(step, ctx), step.target.id, step.target.part
        parts = {}
        model = _model(ctx, fid) if fid is not None else None
        if model is not None and part and model.kind in ("cabinet", "microwave"):   # the part of an enclosed place
            ps = _refresh_part(ctx, fid, part, f"start:{mid}", holding=obj)
            if ps is not None:
                parts = {fid: {part: ps}}
        region = goals.region_for(atom, ctx.reg, None, table_z=ctx.perc.table_z, parts=parts or None)
        noun, subject, subject_noun = chunks.place_target_noun(ctx, atom)
        xn = chunks.class_noun(ctx, _cls_name(ctx, obj))
        if noun is None or xn is None:
            raise NotApplicable("no_contract", "no label noun for the object / target")
        h = _place_contract(step, ctx, label, noun)
        ref, facing = place_ref(step, ctx, parts, h=h)
        if ref is None:
            raise NotApplicable("no_fixture_model", "target reference unmeasured")
        sigma = float(region.sigma) if region is not None else contracts.ACCEPT_MAX_M
        carry, lower = chunks.place_preps(atom, noun)
        inst = ctx.reg.get(obj)
        spot = None
        if region is not None:            # the harness spot (set_down's): the pair spot of a shared target, else the centre
            spot = goals.pair_spots(ctx.atoms, ctx.reg, None, robot_base=ctx.robot.robot_base).get(step.atom)
            spot = np.asarray(region.centre if spot is None else spot, float)[:2]
        anchor = chunks.place_anchor(ctx, ref, sigma, facing, label, noun, lower, held_offset_xy=inst.held_offset_xy,
                                     hang=inst.hang, support_z=None if region is None else region.support_top_z,
                                     spot_xy=spot)
        plan = chunks.place_plan(xn, noun, carry_prep=carry, lower_prep=lower, subject=subject, subject_noun=subject_noun)
        return StartResult(True, None, None, None, "", variant, contract=(h.label, h.sub, "") if h is not None else None,
                           region=region, parts=parts,
                           chunked={"plan": plan, "anchor": anchor, "routes": chunks.describe(plan, ctx)})

    def execute(self, step, ctx, sr):
        robot, reg, obj = ctx.robot, ctx.reg, step.obj
        inst, info = reg.get(obj), _info(ctx, obj)
        hold_w = inst.hold_w if inst.hold_w is not None else float(robot.gripper_width)
        a = sr.chunked["anchor"]
        run = chunks.ChunkRunner(ctx, sr.chunked["plan"], a, info=info, holding_id=obj, hold_w=hold_w,
                                 release_reason="place")
        run.run()
        released = "release" in run.passed
        detail: dict = {"released": released}
        if released:                                             # HELD -> RESTING / IN_FIXTURE by the chunked place
            atom = _atom(step, ctx)
            eef = run.last_start_eef                             # the release pose, not the chunk's end
            drift = float(np.linalg.norm(eef[:2] - np.array(robot.eef_pos, float)[:2]))
            if drift > 0.03:
                config.rule("release_drift", drift=round(drift, 3))
            off = np.zeros(2) if inst.held_offset_xy is None else np.asarray(inst.held_offset_xy, float)
            sup = sr.region.support_top_z if sr.region is not None else None
            z = sup if sup is not None else eef[2] - (inst.hang if inst.hang is not None else 0.05)   # origin = bottom
            enclosed = atom is not None and atom.kind in _ENCLOSED
            reg.set_released(obj, est_origin=np.array([*(eef[:2] - off), z]), sigma=0.02,
                             container_id=step.target.id if enclosed else None, env_step=robot.env_steps,
                             container_part=step.target.part if enclosed else None)
            if not robot.done:
                model = _model(ctx, step.target.id) if step.target.id is not None else None
                detail["retreat"] = skill.place_retreat(robot, atom.kind, None if model is None else model.front,
                                                        safe_z=ctx.perc.safe_z)
        return _chunk_exec(ctx, self.spec.mid, run, a, detail)

    def postcheck(self, step, ctx, sr, res):
        stop = _stop_of(res)
        if ctx.robot.done:                                      # step guard: the episode ended, nothing more is done
            return _ended(ctx, stop)
        deferred = _identity_deferred(step, ctx)
        if not res.detail.get("released"):
            failed = res.detail.get("failed")
            if res.detail.get("why") == "dropped" or hand_state(ctx).open \
                    or not chunks.holding(ctx.robot.gripper_width, _info(ctx, step.obj)):   # an emptied hand: confirm by a look
                o = _confirm_drop(step, ctx, sr.region, "dropped")
            elif failed in ("carry_above", "lower_onto", "descend_onto", "align_onto") or res.detail.get("why") == "no_executor":
                o = _chunk_unreached(ctx, res, stop)            # still holding, never at the release pose: next method
            else:                                               # the release chunk never opened the hand
                o = _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="not_released"), Fail.NOT_RELEASED,
                             {"stop": stop, "chunk_failed": failed})
            return _unreleased(step, ctx, o, deferred)          # out of a microwave cavity now
        v = _verify(step, ctx, stop)
        o = _wrong_instance(step, ctx, v, stop) if deferred else None
        if o is not None:
            return o
        f = _place_fail(v)
        return _outcome(ctx, f is None, v, f, {"stop": stop})


def _fixture_label(step, ctx: MethodContext) -> str | None:
    """The labels.json fixture label whose contracts.json contact anchors the chunks: the exact (verb, part) label, else the
    generic stand-in (same verb, another part of the same type, nearest level)."""
    verb, part = config.OP_VERB.get(step.op), step.target.part if step.target is not None else None
    return (_rung1(ctx, "fixture", verb=verb, part=part)
            or _standin(ctx, "fixture", cls=None, obj=None, verb=verb, part=part))


class ChunkedFixture(_FixtureMethod):
    """chunk_fixture (rung 1): start = refresh_part of the op's part (a door needs its joint) and
    the contact anchor (the part ref, a door its hinge foot, + the contact offset of spec.label's operate contract,
    rotated by the facing delta); no StartPose move. execute = the plan of (op, part) (the microwave close starts with
    move_out only while the grip site is in its measured cavity), then fixture_end (a closed hand released in place, a
    retreat along -approach, rise) as the VLA fixture. postcheck = verify -> the FIXTURE rows (_fixture_outcome); an
    approach chunk that failed, or a chunk without executor: START_UNREACHABLE."""

    def _applicable(self, step, ctx):
        ok, why = super()._applicable(step, ctx)
        if not ok:
            return ok, why
        label = self.spec.label
        if not label or all(ctx.contracts.get((label, sub)) is None for sub in ("operate", "full")):
            return False, "no_contract"
        model = _model(ctx, step.target.id)
        ref = _fixture_ref(step, model)
        if ref is None:
            return True, ""                                    # decided by start() after its part refresh
        try:
            chunks.operate_anchor(ctx, ref, 0.0, _facing_deg(model.front), label, "fixture")
        except NotApplicable as e:
            return False, e.args[0]
        return True, ""

    def _needs_joint(self, step) -> bool:
        return step.target.part == "door"                      # a door's chunks need its measured joint

    def start(self, step, ctx, seq, variant):
        label, fid, part = self.spec.label, step.target.id, step.target.part
        parts = self._refresh(step, ctx)
        model = _model(ctx, fid)
        fresh = fixtures.with_parts(model, parts[fid]) if parts else model   # an unrefreshed part: the STORED model
        ref = _fixture_ref(step, fresh)
        if ref is None:
            raise NotApplicable("no_fixture_model", f"part {part!r} unmeasured")
        ps = fresh.parts.get(part)
        sigma = float((ps.extra.get("sigma_xy") if ps is not None else None) or fresh.sigma_xy)
        anchor = chunks.operate_anchor(ctx, ref, sigma, _facing_deg(fresh.front), label, "fixture")
        ex = _cavity_exit(ctx)
        plan = chunks.fixture_plan(step.op, part, chunks.class_noun(ctx, model.cls), fid,
                                   in_cavity=ex is not None and ex[0] == ctx.reg.get(fid).id)
        if not plan:
            raise NotApplicable("no_contract", f"no chunk plan for {step.op} {part}")
        return StartResult(True, None, None, None, "", variant, contract=(label, "operate", ""), parts=parts,
                           chunked={"plan": plan, "anchor": anchor, "routes": chunks.describe(plan, ctx)})

    def _operate_stop(self, step, ctx: MethodContext, model, front):
        """The stop rule of the operate chunk: open drawer -> open_drawer_stop (extension by cheap looks, the verify's own
        need); close drawer -> close_drawer_stop; door -> close_door_stop; knob -> turn_on_stop (red on the measured burner);
        None when the part is unmeasured."""
        perc, reg, part = ctx.perc, ctx.reg, step.target.part
        if part == "knob":
            bxy, level, radius = _burner(model)
            if bxy is None or level is None:
                return None
            excl = reg.exclude_points(near_xy=bxy, r=0.15, flat_unnamed_h=config.FLAT_PIECE_H)
            return skill.turn_on_stop(perc, bxy, level, exclude=excl, radius=radius,
                                      turn_rad=skill.turn_on_wrist_rad(model.cls))
        if part.endswith("_drawer") and front is not None:
            if step.op == "open":
                return skill.open_drawer_stop(front, perc, model, part, full=False, pull_m=_open_need(step, ctx, model))
            return skill.close_drawer_stop(front)
        if part == "door":
            return skill.close_door_stop()
        return None

    def execute(self, step, ctx, sr):
        robot, perc = ctx.robot, ctx.perc
        op, part = step.op, step.target.part
        model = _model(ctx, step.target.id)                     # STORED, with start()'s parts applied
        front = None if model.front is None else np.asarray(model.front, float)
        hooks = chunks.Hooks(operate_stop=lambda ch: self._operate_stop(step, ctx, model, front),
                             operate_check=lambda ch, stop: _closes(step, ctx, stop),
                             move_out=lambda: (_leave_cavity(ctx) or {}).get("stopped_by"),
                             in_cavity=lambda: _cavity_exit(ctx) is not None)
        a = sr.chunked["anchor"]
        run = chunks.ChunkRunner(ctx, sr.chunked["plan"], a, hooks=hooks, release_reason="fixture")
        run.run()
        detail: dict = {}
        if not robot.done:         # retreat along -approach: knob straight up, a handle back out along +front
            axis = np.array([0.0, 0.0, -1.0]) if part == "knob" or front is None else np.array([-front[0], -front[1], 0.0])
            detail["fixture_end"] = skill.fixture_end(robot, op, axis, safe_z=perc.safe_z)
            h = hand_state(ctx)
            if h.cmd > 0 and h.held_id is None and not h.blocked and not robot.done:
                detail["fist_released"] = motion.release(robot, reason="fixture").stopped_by   # as the VLA fixture
        return _chunk_exec(ctx, self.spec.mid, run, a, detail)

    def postcheck(self, step, ctx, sr, res):
        stop = _stop_of(res)
        if ctx.robot.done:                                      # step guard: the episode ended, nothing more is done
            return _ended(ctx, stop)
        failed = res.detail.get("failed")
        if failed in chunks.APPROACH_KINDS or res.detail.get("why") == "no_executor":
            return _chunk_unreached(ctx, res, stop)
        # a closed hand: no arm-moving look (its travel would open the fingers on what they pinch)
        v = _verify(step, ctx, stop, allow_motion=float(ctx.robot.gripper_cmd) <= 0)
        o = _fixture_outcome(step, ctx, v, stop)
        if failed is not None:
            o.detail["chunk_failed"] = failed
        return o


def _closes(step, ctx: MethodContext, stop: str | None) -> tuple[bool, dict]:
    """The check of a pull / push / turn chunk: goals.verify of the step's atom from the current pose (no arm-moving
    look) closes it."""
    v = _verify(step, ctx, stop, allow_motion=False)
    return v.closes_atom, {"verdict": v.value.value, "reason": v.reason,
                           "margin": None if v.margin is None else round(float(v.margin), 4)}


def _push_label(step, ctx: MethodContext) -> str | None:
    """The labels.json push label whose contracts.json contact anchors the push chunks: the exact one (object class + relation +
    reference class), else the first push label of the object's class."""
    cls = _cls_name(ctx, step.obj)
    atom = _atom(step, ctx)
    t = atom.target if atom is not None else step.target
    key = {"rel": t.rel if t is not None else None,
           "ref_cls": _cls_name(ctx, t.ref) if t is not None and t.ref is not None else None}
    lab = _rung1(ctx, "push", cls=cls, key=key)
    return lab or next((r["label"] for r in sorted(label_index(ctx), key=lambda r: r["label"])
                        if r["kind"] == "push" and r["obj_cls"] == cls), None)


class ChunkedPush(Method):
    """chunk_push (rung 1): start = a fresh measurement of the object, the push heading (zone centre -
    object) and the contact anchor (the object's measured top centre + the operate contact offset of spec.label's
    contract, rotated by the live heading against the demo heading; out of the demo window: "push_heading"). execute =
    move_behind -> lower_to -> push (push_stop on the measured zone), then off the rim (lift 0.08 unless blocked) as the
    VLA push. postcheck = verify -> the PUSH rows (_push_outcome); an approach failure / no executor: START_UNREACHABLE."""

    def _applicable(self, step, ctx):
        label = self.spec.label
        h = ctx.contracts.get((label, "operate")) if label else None
        if h is None or not h.contact_minus_ref:
            return False, "no_contract"
        if chunks.class_noun(ctx, _cls_name(ctx, step.obj)) is None:
            return False, "no_contract"
        meas = ctx.reg.get(step.obj).meas
        _, d = _push_vec(step, ctx, meas)
        if d is None:
            return True, ""                                    # decided by start() after its re-observation
        try:
            chunks.operate_anchor(ctx, _top_centre(meas), 0.0, _facing_deg(d), label, "push")
        except NotApplicable as e:
            return False, "push_heading" if e.args[0] == "yaw_out_of_range" else e.args[0]
        return True, ""

    def start(self, step, ctx, seq, variant):
        mid, label = self.spec.mid, self.spec.label
        _, meas = _measure_start(ctx, step.obj, f"start:{mid}")
        if meas is None:      # a failed fresh measurement is no start
            return StartResult(False, None, None, None, "object_not_measured", variant)
        zone, d = _push_vec(step, ctx, meas)
        if d is None:
            return StartResult(False, None, None, None, "no_push_direction", variant, region=zone)
        try:
            anchor = chunks.operate_anchor(ctx, _top_centre(meas), float(meas.sigma_xy), _facing_deg(d), label, "push")
        except NotApplicable as e:
            raise NotApplicable("push_heading" if e.args[0] == "yaw_out_of_range" else e.args[0], *e.args[1:])
        atom = _atom(step, ctx)
        t = atom.target if atom is not None else step.target
        ref_noun = chunks.class_noun(ctx, _cls_name(ctx, t.ref)) if t is not None and t.ref is not None else None
        plan = chunks.push_plan(chunks.class_noun(ctx, _cls_name(ctx, step.obj)), t.rel if t is not None else None,
                                ref_noun, step.obj)
        if not plan:
            raise NotApplicable("no_contract", "no push relation / reference noun")
        return StartResult(True, None, None, None, "", variant, contract=(label, "operate", ""), region=zone,
                           chunked={"plan": plan, "anchor": anchor, "routes": chunks.describe(plan, ctx)})

    def execute(self, step, ctx, sr):
        robot, perc, reg, obj = ctx.robot, ctx.perc, ctx.reg, step.obj
        info = _info(ctx, obj)
        hooks = chunks.Hooks(
            operate_stop=lambda ch: None if sr.region is None else skill.push_stop(perc, reg, obj, info, sr.region),
            operate_check=lambda ch, stop: _closes(step, ctx, stop))
        a = sr.chunked["anchor"]
        run = chunks.ChunkRunner(ctx, sr.chunked["plan"], a, hooks=hooks)
        run.run()
        detail: dict = {}
        if not robot.done:
            # off the rim before the verification look [dd], the gripper as commanded; fingers blocked on something
            # (the plate rim) stay put for the executor's blocked-hand rule
            detail["blocked"] = hand_state(ctx).blocked
            if not detail["blocked"]:
                motion.lift(robot, 0.08, holding=float(robot.gripper_cmd) > 0)
        return _chunk_exec(ctx, self.spec.mid, run, a, detail)

    def postcheck(self, step, ctx, sr, res):
        stop = _stop_of(res)
        if ctx.robot.done:                                      # step guard: the episode ended, nothing more is done
            return _ended(ctx, stop)
        failed = res.detail.get("failed")
        if failed in chunks.APPROACH_KINDS or res.detail.get("why") == "no_executor":
            return _chunk_unreached(ctx, res, stop)
        v = _verify(step, ctx, stop, allow_motion=not hand_state(ctx).blocked)   # a blocked hand: no arm-moving look
        o = _push_outcome(step, ctx, v, stop, sr.region)
        if failed is not None:
            o.detail["chunk_failed"] = failed
        return o


# ================================================================================================================ ladder
def ladder(step: Step, ctx: MethodContext) -> list[Method]:
    """The method ladder of step in order: [the chunked method] + the harness primitives of the step kind;
    ONE ladder (no run mode), no coarse VLA method (the model has no coarse labels). The executor walks it forward once
    per step. run.py --no-vla-chunks keeps the ladders and runs every chunk by its micro fallback."""
    if step.kind is StepKind.GRASP:
        return _grasp_ladder(step, ctx)
    if step.kind is StepKind.PLACE:
        return _place_ladder(step, ctx)
    if step.kind is StepKind.PUSH:
        return _push_ladder(step, ctx)
    if step.kind is StepKind.FIXTURE:
        return _fixture_ladder(step, ctx)
    return [PutBack(spec=MethodSpec("put_back", 3))]


def _grasp_mode(ctx: MethodContext, lab: str | None, nk: PredKind | None) -> str:
    """The grasp mode of label lab's contract for the next place kind (contracts.choose_mode; "" for one mode / no label)."""
    h = ctx.contracts.get((lab, "full")) if lab else None
    return "" if h is None else contracts.choose_mode(h, None if nk is None else nk.value)


def _grasp_ladder(step, ctx: MethodContext) -> list[Method]:
    """chunk_grasp (spec.label = the class's exact labels.json grasp label, whose contract anchors the chunks; None: the
    pooled pick offset) > grasp_topdown. [sit] a lying object (no demo of lying objects) puts grasp_topdown first."""
    cls = _cls_name(ctx, step.obj) or "unknown"
    na = _atom(step, ctx, step.next_atom)
    nk = na.kind if na is not None else None
    lab = _rung1(ctx, "grasp", cls=cls)
    chunk = ChunkedGrasp(spec=MethodSpec("chunk_grasp", 1, lab, (lab, "full") if lab else None, _grasp_mode(ctx, lab, nk)))
    topdown = TopdownGrasp(spec=MethodSpec("grasp_topdown", 3))
    inst = ctx.reg.get(step.obj) if step.obj is not None else None
    if inst is not None and inst.meas is not None and inst.meas.lying:
        return [topdown, chunk]
    return [chunk, topdown]


def _place_ladder(step, ctx: MethodContext) -> list[Method]:
    """chunk_place (spec.label = the exact labels.json place label, whose contract anchors the release; None: pooled) >
    insert_enclosed (drawer / microwave / caddy) or set_down."""
    atom = _atom(step, ctx)
    if atom is None:
        return []
    lab = _rung1(ctx, "place", cls=_cls_name(ctx, step.obj), key=_place_key(ctx, atom))
    chunk = ChunkedPlace(spec=MethodSpec("chunk_place", 1, lab, (lab, "insert") if lab else None))
    prim: Method = (InsertEnclosed(spec=MethodSpec("insert_enclosed", 3)) if atom.kind in _ENCLOSED
                    else SetDown(spec=MethodSpec("set_down", 3)))
    tgt = ctx.reg.get(atom.target.id) if atom.kind is PredKind.IN_DRAWER and atom.target.id is not None else None
    if tgt is not None and tgt.fixture is not None and primitives.too_tall(ctx, step.obj, tgt.fixture, atom.target.part) is not None:
        return [prim]                              # no demo stands a tall object in a drawer: the harness picks the spot
    return [chunk, prim]


def _push_ladder(step, ctx: MethodContext) -> list[Method]:
    """Push iff a push label exists for the object's class (no class literal): [chunk_push] > push_slide >
    pick_place; no push label for the class -> pick_place (transport)."""
    pick = PickPlace(spec=MethodSpec("pick_place", 3))
    cls = _cls_name(ctx, step.obj)
    if not any(r["kind"] == "push" and r["obj_cls"] == cls for r in label_index(ctx)):
        return [pick]
    lab = _push_label(step, ctx)
    return [ChunkedPush(spec=MethodSpec("chunk_push", 1, lab, (lab, "operate") if lab else None)),
            PushSlide(spec=MethodSpec("push_slide", 3)), pick]


def _fixture_ladder(step, ctx: MethodContext) -> list[Method]:
    """[chunk_fixture when (op, part) has a chunk plan] > the harness primitive of the op. No plan (turn off,
    open the microwave, ...) -> the primitive only."""
    op = step.op
    part = step.target.part if step.target is not None else None
    if op is None or part is None:
        return []
    if part == "knob" and op in ("turn_on", "turn_off"):
        prim = [KnobTurn(spec=MethodSpec("knob_turn", 3, params={"direction": 1 if op == "turn_on" else -1}))]
    elif part.endswith("_drawer") and op == "open":
        prim = [PullOpenDrawer(spec=MethodSpec("pull_open_drawer", 3))]
    elif part.endswith("_drawer") and op == "close":
        prim = [PushCloseDrawer(spec=MethodSpec("push_close_drawer", 3))]
    elif part == "door" and op == "close":
        prim = [PushCloseDoor(spec=MethodSpec("push_close_door", 3))]
    else:
        prim = []                                              # open the microwave: no method -> NO_METHOD
    if not chunks.has_fixture_plan(op, part):
        return prim
    lab = _fixture_label(step, ctx)
    return [ChunkedFixture(spec=MethodSpec("chunk_fixture", 1, lab, (lab, "operate") if lab else None))] + prim


# ================================================================================================================ identity
def check_grasp(step: Step, ctx: MethodContext, sr: StartResult, res: ExecResult) -> Outcome:
    """identity check by evidence (lift 0.06 if not lifted, presence of the target and its neighbours, measure_held ->
    refresh_held; deferred when full_place_next holds): the ONLY HELD writer after a grasp; logs nothing. A thin hold
    (_thin_hold) with the target present and nothing else absent is MISSED on the first and on the retry look."""
    robot, perc, reg = ctx.robot, ctx.perc, ctx.reg
    t = step.obj
    stop = _stop_of(res)
    if robot.done:                                              # step guard: the episode ended, nothing more is done
        return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="episode_ended"), None, {"stop": stop})
    pf = _prim_fail(stop)
    if pf is not None:
        return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason=stop), pf, {"stop": stop})
    h0 = hand_state(ctx)
    info = _info(ctx, t)
    ev = {"stop": stop, "width": round(h0.width, 4),                  # step 4: the width is evidence only, never a gate
          "grip_width": None if info is None or info.grip_width is None else list(info.grip_width)}
    if h0.cmd <= 0 or h0.open:
        return _empty_hand(step, ctx, res, ev)
    grasp_eef = np.array(robot.eef_pos, float)
    z_close = _z_close(res, grasp_eef[2])
    grasp_xy = _xy_close(res, grasp_eef[:2])                   # where the fingers closed, not where a lift ended
    lifted = grasp_eef[2] - z_close >= _LIFTED
    deferred = full_place_next(step, ctx, vla_grasped=res.vla is not None and res.vla.stop == "grasped")
    if deferred:                                        # step 2: no lift, no park, a cheap look with the arm where it is
        look = perc.cheap_look(Camera.AGENT, purpose="identity")
    else:
        dz = z_close + _IDENTITY_LIFT - float(robot.eef_pos[2])
        if dz > 0.005:
            motion.lift(robot, dz, holding=True)
        look = _identity_look(ctx, t)
    ident, k, case, pres = _identity(ctx, look, t, grasp_xy)
    thin = _thin_hold(ctx, h0, info)
    if ident is None and case == "target_present" and thin:
        return _release_in_place(ctx, Fail.MISSED, ev | pres, look)     # step 3: a thin "hold" of nothing
    if ident is None and case == "target_present" and not lifted:
        return _release_in_place(ctx, Fail.NOT_LIFTED, ev | pres, look)  # step 1: the object did not come along
    if ident is None and not deferred:                  # step 3: retry once, 0.10 m toward home (holding, carry_z)
        _toward_home(ctx, t)
        look = perc.look(Camera.AGENT, 1024, purpose="identity_retry")
        ident, k, case, pres = _identity(ctx, look, t, grasp_xy)
        # the MISSED rule holds on the retry look too (the first look did not see the target: unseen there)
        if ident is None and case == "target_present" and (thin or _thin_hold(ctx, hand_state(ctx), info)):
            return _release_in_place(ctx, Fail.MISSED, ev | pres | {"retry": True}, look)
    # held(o) relation (G): recorded as evidence only. A width-only reading never decides (empty_w raises a suspicion
    # that a look confirms); the class-width rule below already needs the identity unresolved as well
    hr = _held_relation(ctx, h0, info, pres)
    pres = pres | {"held_relation": {"value": hr.value.value, "reason": hr.reason, "range": hr.evidence.get("range")}}
    # a TRUE identity is only the target's absence from its spot (target_absent); with the fingers shut on nothing
    # (held_relation closed_on_nothing) and below the class's width the object was knocked away, not taken
    if (ident is None or ident is Tri.UNKNOWN or hr.reason == "closed_on_nothing") and _below_class_width(ctx, h0, info):
        # nothing of the class is between the fingers, whatever the looks say -> open in place, then the empty-hand
        # rows (MISSED / NO_CLOSE / DISTURBED / LOST by the target's fresh measurement); thin-hold classes never (their
        # class minimum is below the margin)
        motion.release(robot, reason="put_back")
        o = _empty_hand(step, ctx, res, ev | pres | {"below_class_width": True})
        o.detail["released_in_place"] = True
        return o
    ident = Tri.UNKNOWN if ident is None else ident
    held = k if ident is Tri.FALSE else t                               # TRUE / UNKNOWN -> the target, FALSE -> k
    # offset and hang from the PRE-grasp measurement at the grasp pose (xy where the fingers closed, z_close), never
    # the lifted / parked / toward-home pose the identity look was taken from
    eef_close = np.array([grasp_xy[0], grasp_xy[1], z_close])
    reg.set_held(held, eef=eef_close, width=float(robot.gripper_width), env_step=robot.env_steps)
    detail = {"stop": stop, "case": case, "k": k if ident is Tri.FALSE else None, "lifted": bool(lifted)}
    if deferred:
        if ident is Tri.UNKNOWN:
            detail["deferred_identity"] = True        # decided by the VLA place postcheck
    else:
        hinf = _info(ctx, held)
        if hinf is not None:
            mh = perc.measure_held(look, reg.get(held), hinf, pred_origin=np.asarray(reg.predict(held, robot)[0], float),
                                   exclude=reg.exclude_points(keep=(held,), near_xy=np.asarray(robot.eef_pos, float)[:2],
                                                              r=0.20))
            if mh is not None:
                detail["held_residual"] = reg.refresh_held(held, mh, eef=np.array(robot.eef_pos, float),
                                                           env_step=robot.env_steps)
    v = Verdict(ident, reason=case, evidence=ev | pres | {"look_id": look.look_id, "held": held})
    hand = dataclasses.replace(hand_state(ctx), identity=ident)
    if ident is Tri.FALSE:
        return _outcome(ctx, False, v, Fail.WRONG_INSTANCE, detail, hand)
    return _outcome(ctx, True, v, None, detail, hand)


def _held_relation(ctx: MethodContext, h: HandState, info, pres: dict) -> Verdict:
    """goals.held_relation (G, held(o)) on this check's evidence: the width against the class's demo grip-width
    range, the pre-grasp spot seen empty (target presence FALSE) / occupied (TRUE), in-fingers not looked (None)."""
    tp = (pres or {}).get("target_presence")
    spot_empty = None if tp in (None, Tri.UNKNOWN.value) else tp == Tri.FALSE.value
    fn = getattr(goals, "held_relation", None)
    if fn is None:
        return Verdict(Tri.UNKNOWN, reason="no_relation")
    return fn(float(h.width), None if info is None else info.grip_width, spot_empty=spot_empty, in_fingers=None,
              empty_w=config.empty_w(info))


def _below_class_width(ctx: MethodContext, h: HandState, info) -> bool:
    """The closed width (at the stop and now, the smaller) is more than _GRIP_MISS below the class's minimum hold width
    (classes.json grip_width[0], demo proprio): no object of the class is between the fingers. A class without widths: False."""
    if info is None or info.grip_width is None:
        return False
    w = min(float(h.width), float(ctx.robot.gripper_width))
    return w < float(info.grip_width[0]) - _GRIP_MISS


def _thin_hold(ctx: MethodContext, h: HandState, info) -> bool:
    """step 3's `maybe_empty` for a grasp's own hand: hand_state's (nothing HELD yet: the class-free empty_w),
    or the closed width <= empty_w of the grasped class on the last 2 steps, the width grasp_stop's thin-hold "grasped" read
    (bowl: 0.003 > 0.0025). A suspicion only: MISSED needs the target present and nothing else absent in a look."""
    if h.maybe_empty:
        return True
    hist = [float(x) for x in ctx.robot.width_hist] or [float(h.width)]
    return h.cmd > 0 and len(hist) >= 2 and max(hist[-2:]) <= config.empty_w(info)


def _z_close(res: ExecResult, z_now: float) -> float:
    """eef z when the fingers closed: min z over the all-close chunks of the VLA run (grasp_stop's z_min); a primitive that
    ran as designed lifted 0.03 (grasp_topdown) unless its evidence says where it closed."""
    v, p = res.vla, res.prim
    if v is not None and v.zs:
        zc = [z for z, c in zip(v.zs, v.close_frac) if c >= 0.999] or list(v.zs)
        return float(min(zc))
    if p is not None:
        if p.evidence.get("z_close") is not None:
            return float(p.evidence["z_close"])
        return z_now - (_LIFTED if p.ok_mech else 0.0)
    return z_now


def _xy_close(res: ExecResult, xy_now) -> np.ndarray:
    """eef xy when the fingers closed: a chunked run's xy after its grasp chunk (evidence xy_close), else xy_now
    (a primitive lifts straight up; a whole-skill VLA run keeps no per-chunk xy)."""
    p = res.prim
    xy = None if p is None else p.evidence.get("xy_close")
    return np.asarray(xy_now if xy is None else xy, float)[:2]


def _identity_look(ctx: MethodContext, t: int):
    """Agent 1024 look with the hand holding; park only if the hand hides the pre-grasp spot (travel at carry_z)."""
    inst = ctx.reg.get(t)
    if inst.meas is not None:
        p = np.asarray(inst.meas.origin, float).copy()
        p[2] = inst.meas.top_z
        ctx.perc.park_arm_if_occluding(p[None, :], holding_iid=t, carry_z=primitives.carry_z(ctx, t))
    return ctx.perc.look(Camera.AGENT, 1024, purpose="identity")


def _identity(ctx: MethodContext, look, t: int, grasp_xy) -> tuple[Tri | None, int | None, str, dict]:
    """on one look: presence(target) at its pre-grasp pose and presence(k) of every other movable instance
    within NEIGHBOUR_R of the grasp point. Returns (TRUE / FALSE / UNKNOWN, or None = unresolved; k; case; evidence)."""
    reg, perc = ctx.reg, ctx.perc
    tp = perc.presence(look, reg.get(t))
    near = [i for i in reg.near(np.asarray(grasp_xy, float), config.NEIGHBOUR_R, exclude=(t,)) if _movable(ctx, i)]
    pres = {i.id: perc.presence(look, i) for i in near}
    absent = [i for i, p in pres.items() if p is Tri.FALSE]
    ev = {"target_presence": tp.value, "neighbours": {i: p.value for i, p in pres.items()}}
    if len(absent) + (tp is Tri.FALSE) >= 2:
        return Tri.UNKNOWN, None, "two_absent", ev
    if tp is Tri.FALSE:
        return Tri.TRUE, None, "target_absent", ev
    if tp is Tri.TRUE and len(absent) == 1:
        return Tri.FALSE, absent[0], "other_absent", ev
    return None, None, "target_present" if tp is Tri.TRUE else "target_unseen", ev


def _toward_home(ctx: MethodContext, t: int) -> None:
    robot = ctx.robot
    eef = np.array(robot.eef_pos, float)
    u = _unit(np.asarray(robot.home_pos, float)[:2] - eef[:2])
    cz = primitives.carry_z(ctx, t)
    xy = eef[:2] if u is None else eef[:2] + _TOWARD_HOME * u
    motion.travel(robot, np.array([xy[0], xy[1], max(cz, eef[2])]), holding=True, safe_z=cz)


def _release_in_place(ctx: MethodContext, fail: Fail, ev: dict, look) -> Outcome:
    """NOT_LIFTED / MISSED with closed fingers: nothing was lifted and HELD was never written, so the hand opens in place
    (release reason "put_back", GRASP rows); the target stays RESTING."""
    motion.release(ctx.robot, reason="put_back")
    v = Verdict(Tri.UNKNOWN, reason=fail.value, evidence=ev | {"look_id": look.look_id})
    return _outcome(ctx, False, v, fail, {"stop": ev.get("stop"), "released_in_place": True})


def _empty_hand(step, ctx: MethodContext, res: ExecResult, ev: dict) -> Outcome:
    """Open hand: MISSED / NO_CLOSE by the VLA stop, unless the fresh measurement of the target says DISTURBED (moved > 2 cm
    or toppled) or LOST (not found); that measurement goes to Verdict.meas."""
    t = step.obj
    before = ctx.reg.get(t).meas
    look, m = _measure_obj(ctx, t, "identity_empty", write=False)
    vr = res.vla
    # by the VLA stop: a run that did not end closed on something (the chunk budget out with the hand open)
    # is NO_CLOSE; a primitive, or a policy stop "grasped" / "closed_on_nothing" with the hand open now, is MISSED
    fail = Fail.NO_CLOSE if vr is not None and vr.stop not in ("grasped", "closed_on_nothing") else Fail.MISSED
    ev = ev | {"look_id": look.look_id}
    if m is None:
        return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="not_found", evidence=ev), Fail.LOST, {"stop": ev["stop"]})
    moved = 0.0 if before is None else float(np.linalg.norm(np.asarray(m.origin, float)[:2]
                                                            - np.asarray(before.origin, float)[:2]))
    # a displacement within the two measurements' noise is no disturbance (wrist 1.2 cm / agent 3 cm)
    noise = 0.0 if before is None else 2.0 * math.hypot(float(before.sigma_xy), float(m.sigma_xy))
    if moved > max(_MOVED, noise) or (m.lying and not (before is not None and before.lying)):
        fail = Fail.DISTURBED
    ev = ev | {"moved_m": round(moved, 4), "lying": bool(m.lying)}
    return _outcome(ctx, False, Verdict(Tri.UNKNOWN, reason="hand_empty", evidence=ev, meas={t: m}), fail,
                    {"stop": ev["stop"]})


def resolve_blocked_hand(ctx: MethodContext) -> int | None:
    """Executor rule "blocked, nothing registered": cheap agent look, presence of the instances within 0.15 m of the
    eef; exactly one missing -> registry.set_held(k), returns k; none missing -> release("fixture") in place, rise 0.05, None."""
    robot, perc, reg = ctx.robot, ctx.perc, ctx.reg
    look = perc.cheap_look(Camera.AGENT, purpose="blocked_hand")
    eef = np.array(robot.eef_pos, float)
    near = [i for i in reg.near(eef[:2], config.NEIGHBOUR_R) if _movable(ctx, i)]
    missing = [i for i in near if perc.presence(look, i) is Tri.FALSE]
    if missing:      # several missing (not): the one nearest the fingers; never an open hand on a held object
        k = min(missing, key=lambda i: float(np.linalg.norm(np.asarray(i.meas.origin, float)[:2] - eef[:2]))).id
        reg.set_held(k, eef=eef, width=float(robot.gripper_width), env_step=robot.env_steps)
        return k
    motion.release(robot, reason="fixture")
    motion.lift(robot, 0.05, holding=False)
    return None


def full_place_next(grasp_step: Step, ctx: MethodContext, *, vla_grasped: bool) -> bool:
    """THE owner of "the next step is a VLA place from the full start", pure: vla_grasped and ctx.next_step is the PLACE
    of grasp_step.obj for grasp_step.next_atom whose first applicable ladder method is in VLA_PLACE_METHODS."""
    n = ctx.next_step
    if not vla_grasped or n is None or n.kind is not StepKind.PLACE:
        return False
    if n.obj != grasp_step.obj or n.atom != grasp_step.next_atom:
        return False
    m = _first_applicable(n, ctx)
    return m is not None and m.spec.mid in VLA_PLACE_METHODS


def full_close_next(place_step: Step, ctx: MethodContext, *, vla_released: bool) -> bool:
    """THE owner of "the next step is the close that uses the full start", pure: vla_released and ctx.next_step is the
    FIXTURE close of CLOSE_AFTER_PLACE[place_step.target.part] on the same fixture, first applicable method vla_fixture."""
    n = ctx.next_step
    if not vla_released or n is None or n.kind is not StepKind.FIXTURE or n.op != "close":
        return False
    t, nt = place_step.target, n.target
    if t is None or nt is None or nt.id != t.id or nt.part != config.CLOSE_AFTER_PLACE.get(t.part):
        return False
    m = _first_applicable(n, ctx)
    return m is not None and m.spec.mid == "vla_fixture"
