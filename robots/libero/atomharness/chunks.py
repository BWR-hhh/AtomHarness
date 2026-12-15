"""Chunk layer: every skill split into the finest chunks one prompt describes, each run by the
VLA (or its harness micro fallback) and checked as soon as it ends.

- Plans: one chunk list per step kind. The
  nouns come from the registry class -> the noun the labels use (chunk_labels.json obj / target nouns matched through the classes.json
  synonyms; a fixture class: its fixture-kind word; else the classes.json description), never from a task.
- Prompt resolution (pure): a kind in config.CHUNK_HARNESS_FIRST
  -> micro first, one VLA attempt as its fallback; exact (in chunk_labels.json) -> VLA; template (same
  template, unseen noun) -> VLA iff
  config.CHUNK_TEMPLATE_VLA; a chunk that has to FIND a specific instance goes to its micro fallback when another live
  registry instance answers the same noun (same class or same noun): the prompt cannot say which one; --no-vla-chunks
  (ctx.vla_chunks False): every chunk runs its micro fallback.
- Anchors: a MEASURED reference (perception) + the demos' contact / release offset of contracts.json (pooled medians when
  the label has none), rotated about z by the facing delta when the contract records a facing.
- Expected ends: anchor + chunks.json end_minus_anchor (per prompt when n >= CHUNK_MIN_N, else per kind), rotated by the
  same delta; checks compare in the demos' frame.
- Execution: VLA attempt -> check -> one VLA retry from the current pose (none after an overshoot) -> the micro fallback
  -> check; a grasp chunk that ends empty re-runs lower_to + grasp once (in-step backtrack). A chunk with no executor (no VLA
  for it and no micro: a pull / push / turn whose prompt has no statistics of its own) ends the plan at once ("no_executor").
- Micro fallbacks: harness motions of the same granularity at the anchor (travel / servo / close / lift / guarded
  descent / release); pull / push: a slow servo to anchor + the prompt's own end_minus_anchor median (rotated by the
  anchor's yaw), stopped by the mechanism's end stop ("stall"); turn: the wrist turned about world z by the prompt's own
  signed yaw median; the gripper as the prompt's demos command it (close_cmd); no asset number.

Nothing here writes a receipt or the registry: the runner returns its records, the chunked methods (methods.py) map them
to the outcomes and the executor logs them (receipt `chunk`, result.json `chunks`). No simulator state, no BDDL, no task /
suite / instruction text; every number is [demo] (data/*.json), [robot] or a tagged [dd] of config.
"""
from __future__ import annotations

import collections
import dataclasses
import math
import re
import time
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from robots.libero.atomharness import config, contracts, motion, primitives, skill
from robots.libero.atomharness.schema import InstStatus, MethodContext, NotApplicable, PredKind

# ---------------------------------------------------------------------------------------------------------------- kinds
MOVE_KINDS = frozenset({"move_above", "move_front", "move_behind", "move_beside", "move_out", "carry_above"})
FIND_KINDS = frozenset({"move_above", "carry_above", "move_front", "move_behind", "move_beside"})   # rule 3
LOWER_KINDS = frozenset({"lower_to", "lower_onto", "align_to", "align_onto"})   # align_*: the last centimetres
DESCEND_KINDS = frozenset({"descend_to", "descend_onto"})       # the descent coordinates describe (harness)
CLOSE_KINDS = frozenset({"grasp", "grasp_part"})
OPEN_KINDS = frozenset({"release", "release_part"})
OPERATE_KINDS = frozenset({"pull", "push", "turn"})             # micro only from the prompt's own statistics
HOLDING_KINDS = frozenset({"carry_above", "lower_onto", "descend_onto", "align_onto"})   # the object is in the hand
APPROACH_KINDS = MOVE_KINDS | {"lower_to", "descend_to", "align_to"}   # before any contact: an unreached approach
_SPLIT_OF = {"lower_to": ("descend_to", "align_to"), "lower_onto": ("descend_onto", "align_onto")}
_STAT_KIND = {"descend_to": "lower_to", "align_to": "lower_to", "descend_onto": "lower_onto", "align_onto": "lower_onto"}
_INTO = frozenset({PredKind.IN_BASKET, PredKind.IN_DRAWER, PredKind.IN_MICROWAVE, PredKind.IN_CADDY})   # "into" targets
REL_WORD = {"front": "front", "behind": "back", "left": "left", "right": "right"}   # zone relation -> "to the <w> of the"
_DROP_W = 0.005                 # = methods._GRIP_MISS: a closed width this far below the class's minimum hold holds none of it
PLACE_CONTACT_DZ = 0.002        # = primitives set_down's z_contact clearance: a held bottom this far above its support
ALIGN_XY_M = 0.005              # [dd] lower_onto micro: a held object further than this off its anchor in xy is aligned first


@dataclasses.dataclass(frozen=True)
class Chunk:
    """One chunk of a plan: its kind, the ONE prompt, the chunks.json group ("grasp" | "place" | "fixture", the labels'
    skill_kind), the registry instance whose noun the prompt names (FIND_KINDS: the ambiguity rule) and that noun."""
    kind: str
    prompt: str
    group: str
    subject: int | None = None
    noun: str | None = None


@dataclasses.dataclass(frozen=True)
class Route:
    """Who runs a chunk first: source "vla" | "micro", reason "exact" | "template" | "ambiguous" | "no_vla"."""
    source: str
    reason: str


@dataclasses.dataclass
class Anchor:
    """The run-time anchor of a plan: xyz = measured ref + the demos' contact / release offset (rotated by yaw); sigma =
    the reference's perception sigma (m, xy); yaw = facing delta (rad) demo frame -> live frame; rot = the contract's start
    wrist (rotated by yaw) for the micro moves, None = keep the wrist; src = evidence for the receipts."""
    xyz: np.ndarray
    ref: np.ndarray
    sigma: float
    yaw: float = 0.0
    rot: Rotation | None = None
    src: dict = dataclasses.field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------- data
def _rows() -> list[dict]:
    return list(config.chunk_labels()["labels"])


@lru_cache(maxsize=None)
def _label_set() -> frozenset[str]:
    return frozenset(r["label"] for r in _rows())


def descent_prompt(prompt: str) -> str:
    """The descent prompt an align prompt was cut from ("align the gripper to the X" -> "lower the gripper to the X");
    any other prompt unchanged. The statistics and the trained-label set are kept under the prompt. Pure."""
    return "lower " + prompt[len("align "):] if prompt.startswith("align ") else prompt


def is_label(prompt: str) -> bool:
    """The prompt is a trained one: one of the 149 prompts (chunk_labels.json), or the align prompt of a trained
    descent prompt (every descent is cut, so the two sets correspond one to one)."""
    return descent_prompt(prompt) in _label_set()


def chunk_stats(ch: Chunk) -> dict | None:
    """chunks.json statistics of a chunk: its prompt's own when >= CHUNK_MIN_N demos, else its kind's ("<group>:<kind>")."""
    d = config.chunk_data()
    s = d["labels"].get(descent_prompt(ch.prompt))
    if s is not None and int(s.get("n", 0) or 0) >= config.CHUNK_MIN_N:
        return s
    return d["kinds"].get(f"{ch.group}:{_STAT_KIND.get(ch.kind, ch.kind)}")


def kind_stats(ch: Chunk) -> dict | None:
    """chunks.json statistics of the chunk's kind ("<group>:<kind>"), pooled over every prompt of the kind."""
    return config.chunk_data()["kinds"].get(f"{ch.group}:{_STAT_KIND.get(ch.kind, ch.kind)}")


def _vec3(d) -> np.ndarray | None:
    med = (d or {}).get("median") if isinstance(d, dict) else None
    return None if med is None or len(med) != 3 else np.asarray(med, dtype=float)


def _num(d, key: str, default: float | None = None) -> float | None:
    v = (d or {}).get(key) if isinstance(d, dict) else None
    return default if v is None else float(v)


def pooled(offsets) -> np.ndarray | None:
    """Element-wise median of the given (3,) offsets (None entries skipped); None when there is none."""
    arr = [np.asarray(o, dtype=float) for o in offsets if o is not None]
    return None if not arr else np.median(np.stack(arr), axis=0)


def rot_z(v, yaw: float) -> np.ndarray:
    """v (3,) with its xy rotated by yaw about z (demo frame -> live frame)."""
    v = np.asarray(v, dtype=float).reshape(3).copy()
    c, s = math.cos(yaw), math.sin(yaw)
    v[:2] = np.array([[c, -s], [s, c]]) @ v[:2]
    return v


# ---------------------------------------------------------------------------------------------------------------- nouns
def _desc_noun(desc: str | None) -> str | None:
    """config.template_label's noun rule: the description before any "(" note, lowercased, a leading article dropped."""
    noun = re.sub(r"\s*\(.*$", "", desc or "").strip().lower()
    noun = re.sub(r"^(a|an|the)\s+", "", noun)
    return noun or None


@lru_cache(maxsize=None)
def _label_nouns() -> tuple[str, ...]:
    out = {n for r in _rows() for n in (r.get("obj"), r.get("target")) if n}
    return tuple(sorted(out))


def class_noun(ctx: MethodContext, cls: str | None) -> str | None:
    """The noun the labels use for class cls: a fixture class -> its fixture-kind word (classes.json); a movable -> the
    chunk_labels.json obj / target noun that IS a classes.json synonym of cls (the longest when several); else the classes.json
    description noun (an unseen class: the template rung). None for an unknown class."""
    info = ctx.classes.get(cls) if cls else None
    if info is None:
        return None
    if info.fixture_kind:
        return str(info.fixture_kind)
    syn = config.synonyms()
    hits = [n for n in _label_nouns() if syn.get(n) == cls]
    if hits:
        return max(hits, key=lambda n: (len(n), n))
    return _desc_noun(info.description)


def part_noun(ctx: MethodContext, fid: int, part: str | None) -> str | None:
    """The noun of a fixture part target as the labels say it: a drawer "<level> drawer"; a compartment "<part words> of the
    <fixture noun>"; any other part (interior, top, burner) the fixture noun itself."""
    fx = class_noun(ctx, ctx.reg.get(fid).cls)
    if part and part.endswith("_drawer"):
        return part.replace("_", " ")
    if part and part.endswith("_compartment"):
        return f"{part.replace('_', ' ')} of the {fx}" if fx else None
    return fx


def _level(part: str) -> str:
    return part.split("_")[0]


def _label_prep(kind: str, target: str | None) -> str | None:
    """The preposition the labels use with this target noun for a chunk kind (carry_above: above / into / to the right of;
    lower_onto: onto / into / ...), the most frequent by demo count; None when no label names the target."""
    c: collections.Counter = collections.Counter()
    for r in _rows():
        if r.get("kind") == kind and r.get("target") == target and r.get("prep"):
            c[r["prep"]] += int(r.get("n") or 0) + 1
    return c.most_common(1)[0][0] if c else None


def rel_phrase(rel: str | None) -> str | None:
    """A table-zone relation as the labels say it: "to the <right / left / front / back> of"."""
    w = REL_WORD.get(rel or "")
    return None if w is None else f"to the {w} of"


# ---------------------------------------------------------------------------------------------------------------- plans
def piece_prompt(prompt: str, kind: str) -> str:
    """The prompt of a piece cut from a descent. Pure."""
    if kind == "descend_to":
        return re.sub(r"^lower ", "bring ", prompt, count=1).replace(" to the ", " near the ", 1)
    if kind == "descend_onto":
        return re.sub(r"^lower ", "bring ", prompt, count=1)
    return re.sub(r"^lower ", "align ", prompt, count=1)


def split_descents(plan: list[Chunk] | None) -> list[Chunk] | None:
    """Every descent of a plan becomes two actions, descend_* (the harness, down to config.ALIGN_H above the
    anchor) then align_* (the VLA, the last centimetres onto the contact), each with its own prompt (piece_prompt): no
    descent prompt is left in a plan. Off (config.SPLIT_DESCENT False): the plan unchanged. Pure."""
    if plan is None or not config.SPLIT_DESCENT:
        return plan
    out = []
    for ch in plan:
        if ch.kind not in _SPLIT_OF:
            out.append(ch)
            continue
        d, a = _SPLIT_OF[ch.kind]
        out.append(Chunk(d, piece_prompt(ch.prompt, d), ch.group, ch.subject, ch.noun))
        out.append(Chunk(a, piece_prompt(ch.prompt, a), ch.group, ch.subject, ch.noun))
    return out


def align_h(ch: Chunk) -> float:
    """The height above the anchor where the harness's descent hands over to the VLA's alignment ([demo] config.ALIGN_H)."""
    return float(config.ALIGN_H.get(ch.group, max(config.ALIGN_H.values())))


def grasp_plan(noun: str, obj: int | None) -> list[Chunk]:
    """GRASP obj X: move_above -> lower_to -> grasp -> lift."""
    return split_descents([Chunk("move_above", f"move the gripper above the {noun}", "grasp", obj, noun),
                     Chunk("lower_to", f"lower the gripper to the {noun}", "grasp"),
                     Chunk("grasp", f"grasp the {noun}", "grasp"),
                     Chunk("lift", f"lift the {noun}", "grasp")])


def place_plan(noun: str, target: str, *, carry_prep: str, lower_prep: str, subject: int | None,
               subject_noun: str | None) -> list[Chunk]:
    """PLACE X on / in target T: carry_above ("move the X above / into / to the right of the T") -> lower_onto ("lower the X
    onto / into / to the right of the T") -> release."""
    return split_descents([Chunk("carry_above", f"move the {noun} {carry_prep} the {target}", "place", subject, subject_noun),
                     Chunk("lower_onto", f"lower the {noun} {lower_prep} the {target}", "place"),
                     Chunk("release", f"release the {noun}", "place")])


def fixture_plan(op: str | None, part: str | None, fx: str | None, fid: int | None, *, in_cavity: bool = False
                 ) -> list[Chunk] | None:
    """The plan of _fixture_plan with every descent split in two (split_descents)."""
    return split_descents(_fixture_plan(op, part, fx, fid, in_cavity=in_cavity))


def _fixture_plan(op: str | None, part: str | None, fx: str | None, fid: int | None, *, in_cavity: bool = False
                  ) -> list[Chunk] | None:
    """FIXTURE plans by (op, part type); None for an op / part without a plan (turn off, open the
    microwave, ...: the harness primitives only). in_cavity: the eef is inside the fixture's measured cavity now (the
    conditional move_out chunk)."""
    if not op or not part or not fx:
        return None
    if part.endswith("_drawer") and op == "open":
        lv = _level(part)
        return [Chunk("move_front", f"move the gripper in front of the {lv} drawer handle", "fixture", fid, fx),
                Chunk("lower_to", f"lower the gripper to the {lv} drawer handle", "fixture"),
                Chunk("pull", f"pull the {lv} drawer open", "fixture")]
    if part.endswith("_drawer") and op == "close":
        lv = _level(part)
        return [Chunk("move_front", f"move the gripper in front of the {lv} drawer", "fixture", fid, fx),
                Chunk("lower_to", f"lower the gripper to the {lv} drawer", "fixture"),
                Chunk("push", f"push the {lv} drawer closed", "fixture")]
    if part == "door" and op == "close":
        out = [Chunk("move_out", f"move the gripper out of the {fx}", "fixture")] if in_cavity else []
        return out + [Chunk("move_beside", f"move the gripper beside the {fx} door", "fixture", fid, fx),
                      Chunk("lower_to", f"lower the gripper beside the {fx} door", "fixture"),
                      Chunk("push", f"push the {fx} door closed", "fixture")]
    if part == "knob" and op == "turn_on":
        return [Chunk("move_above", f"move the gripper above the {fx} knob", "fixture", fid, fx),
                Chunk("lower_to", f"lower the gripper to the {fx} knob", "fixture"),
                Chunk("grasp_part", f"grasp the {fx} knob", "fixture"),
                Chunk("turn", f"turn the {fx} knob", "fixture"),
                Chunk("release_part", f"release the {fx} knob", "fixture")]
    return None


def has_fixture_plan(op: str | None, part: str | None) -> bool:
    """(op, part) has a chunk plan: open / close a drawer, close a door, turn on a knob. Pure."""
    return fixture_plan(op, part, "fixture", None) is not None


def push_plan(noun: str, rel: str | None, ref_noun: str | None, obj: int | None) -> list[Chunk] | None:
    """PUSH X to the <rel> of R: move_behind -> lower_to -> push; None without a relation phrase / reference noun."""
    w = REL_WORD.get(rel or "")
    if w is None or not ref_noun:
        return None
    return split_descents([Chunk("move_behind", f"move the gripper behind the {noun}", "fixture", obj, noun),
                     Chunk("lower_to", f"lower the gripper behind the {noun}", "fixture"),
                     Chunk("push", f"push the {noun} to the {w} of the {ref_noun}", "fixture")])


def place_target_noun(ctx: MethodContext, atom) -> tuple[str | None, int | None, str | None]:
    """(target noun, subject instance, subject noun) of a transport atom: a table zone -> its reference object; a fixture
    target -> part_noun (subject = the fixture); a movable target -> its class noun."""
    t = atom.target
    if atom.kind is PredKind.ON_ZONE:
        if t.ref is None:
            return None, None, None
        n = class_noun(ctx, ctx.reg.get(t.ref).cls)
        return n, t.ref, n
    if t.id is None:
        return None, None, None
    inst = ctx.reg.get(t.id)
    info = ctx.classes.get(inst.cls)
    if inst.fixture is not None or (info is not None and info.fixture_kind):
        return part_noun(ctx, t.id, t.part), t.id, class_noun(ctx, inst.cls)
    n = class_noun(ctx, inst.cls)
    return n, t.id, n


def place_preps(atom, target_noun: str | None) -> tuple[str, str]:
    """(carry prep, lower prep): a zone -> its relation phrase for both; else the labels' preposition for this target noun
    (carry: "above" / "into", lower: "onto" / "into"), else "above" and "into" for an IN_* target / "onto" otherwise."""
    if atom.kind is PredKind.ON_ZONE:
        p = rel_phrase(atom.target.rel) or "to the right of"
        return p, p
    carry = _label_prep("carry_above", target_noun) or "above"
    lower = _label_prep("lower_onto", target_noun) or ("into" if atom.kind in _INTO else "onto")
    return carry, lower


# ---------------------------------------------------------------------------------------------------------------- routes
def ambiguous(ch: Chunk, ctx: MethodContext) -> bool:
    """A FIND chunk whose noun another live registry instance answers too (the same class, or the same noun)."""
    if ch.kind not in FIND_KINDS or ch.subject is None:
        return False
    me = ctx.reg.get(ch.subject)
    for inst in ctx.reg:
        if inst.id == me.id or inst.status is InstStatus.LOST:
            continue
        same_cls = inst.cls == me.cls and me.cls not in ("unknown", "other")
        if same_cls or (ch.noun is not None and class_noun(ctx, inst.cls) == ch.noun):
            return True
    return False


def resolve(ch: Chunk, ctx: MethodContext) -> Route:
    """No-VLA -> micro "no_vla"; an ambiguous FIND chunk -> micro "ambiguous"; a trained prompt -> VLA "exact"; else the
    template -> VLA "template" iff config.CHUNK_TEMPLATE_VLA (micro "template" otherwise). Pure."""
    if not getattr(ctx, "vla_chunks", True):
        return Route("micro", "no_vla")
    if ambiguous(ch, ctx):
        return Route("micro", "ambiguous")
    if config.SPLIT_DESCENT:                                           # ownership: a harness piece is the harness's alone
        if ch.kind in config.HARNESS_KINDS and has_micro(ch):
            return Route("micro", "harness_only")
    elif ch.kind in config.CHUNK_HARNESS_FIRST and has_micro(ch):
        return Route("micro", "harness_first")
    if is_label(ch.prompt):
        return Route("vla", "exact")
    return Route("vla", "template") if config.CHUNK_TEMPLATE_VLA else Route("micro", "template")


def operate_stats(ch: Chunk) -> dict | None:
    """The statistics a pull / push / turn micro needs: the prompt's OWN chunks.json entry (>= CHUNK_MIN_N demos;
    a kind's pool mixes mechanisms and facings, so its displacement / yaw has no direction) with the gripper command
    (close_cmd) and, for turn, the signed wrist yaw (yaw_deg), else the end displacement (end_minus_anchor). Pure."""
    if ch.kind not in OPERATE_KINDS:
        return None
    s = config.chunk_data()["labels"].get(ch.prompt)
    if s is None or int(s.get("n", 0) or 0) < config.CHUNK_MIN_N or _num(s.get("close_cmd"), "median") is None:
        return None
    need = _num(s.get("yaw_deg"), "median") if ch.kind == "turn" else _vec3(s.get("end_minus_anchor"))
    return None if need is None else s


def has_micro(ch: Chunk) -> bool:
    """A harness micro fallback exists: every kind but pull / push / turn; those only with their prompt's own statistics
    (operate_stats). Pure."""
    return ch.kind not in OPERATE_KINDS or operate_stats(ch) is not None


# ---------------------------------------------------------------------------------------------------------------- anchors
def _wrist(h, mode: str = "", yaw: float = 0.0) -> Rotation | None:
    if h is None:
        return None
    try:
        q = contracts._mode(h, mode).get("wrist_quat_xyzw")
    except ValueError:
        q = h.wrist_quat_xyzw
    if q is None:
        return None
    return Rotation.from_euler("z", yaw) * Rotation.from_quat(q)


def has_pick_offset(ctx: MethodContext, label: str | None) -> bool:
    """A pick anchor exists (pure): label's contract has a contact offset, or any pick contract has one (pooled)."""
    h = ctx.contracts.get((label, "full")) if label else None
    if h is not None and _vec3(h.contact_minus_ref) is not None:
        return True
    return any(s.kind == "grasp" and sub == "full" and _vec3(s.contact_minus_ref) is not None
               for (_, sub), s in ctx.contracts.items())


def has_release_offset(ctx: MethodContext) -> bool:
    """A place anchor exists (pure): some place contract has a release offset (the all-label pool)."""
    return any(s.kind == "place" and _vec3((s.end_state or {}).get("release_minus_ref")) is not None
               for s in ctx.contracts.values())


def _mode_contact(h, mode: str) -> np.ndarray | None:
    """The contact offset of grasp mode `mode` (its own demos), None without modes / a per-mode offset."""
    if h is None or not mode or not h.modes:
        return None
    try:
        return _vec3(contracts._mode(h, mode).get("contact_minus_ref"))
    except ValueError:
        return None


def pick_anchor(ctx: MethodContext, ref, sigma: float, label: str | None, mode: str = "", *,
                mode_contact: bool = True) -> Anchor:
    """pick: ref (the measured top centre) + contracts.json[(label, "full")].contact_minus_ref.median (of the grasp
    `mode`'s own demos when the contract has one and mode_contact: the modes may hold the object on opposite sides); no
    contract for the class -> the median over every pick label's contact offset. Wrist = the contract's start wrist of `mode`."""
    ref = np.asarray(ref, dtype=float).reshape(3)
    h = ctx.contracts.get((label, "full")) if label else None
    off = _mode_contact(h, mode) if mode_contact else None
    if off is None:
        off = _vec3(h.contact_minus_ref) if h is not None else None
    src = "label"
    if off is None:
        off = pooled(_vec3(s.contact_minus_ref) for (lab, sub), s in sorted(ctx.contracts.items())
                     if s.kind == "grasp" and sub == "full")
        src = "pooled"
    if off is None:
        raise NotApplicable("no_contract", "no pick contact offset in the contracts")
    return Anchor(xyz=ref + off, ref=ref, sigma=float(sigma), yaw=0.0, rot=_wrist(h, mode) if src == "label" else None,
                  src={"kind": "pick", "label": label if src == "label" else None, "offset": _r(off), "from": src})


def _release_stat(ctx: MethodContext, label: str):
    """The (label, "insert" | "full") contract with a release offset, the one with more demos."""
    best = None
    for sub in ("insert", "full"):
        h = ctx.contracts.get((label, sub))
        rel = (h.end_state or {}).get("release_minus_ref") if h is not None else None
        if _vec3(rel) is None:
            continue
        n = int((rel or {}).get("n") or h.n or 0)
        if best is None or n > best[0]:
            best = (n, h)
    return None if best is None else best[1]


def _place_labels(prep: str | None, target_noun: str | None = None) -> list[str]:
    """The place skills (chunk_labels.json) whose lower_onto chunk uses `prep` (the relation) and, when given, names target_noun."""
    return sorted({r["skill"] for r in _rows() if r.get("kind") == "lower_onto" and (prep is None or r.get("prep") == prep)
                   and (target_noun is None or r.get("target") == target_noun)})


def place_anchor(ctx: MethodContext, ref, sigma: float, facing_deg: float | None, label: str | None,
                 target_noun: str | None, prep: str | None = None, *, held_offset_xy=None, hang: float | None = None,
                 support_z: float | None = None, spot_xy=None) -> Anchor:
    """place: the eef pose of the release.
    - spec.label's contract (exact): ref (methods.place_ref: the target's measured top / opening centre) +
      contracts.json[(label, "insert" | "full")].end_state.release_minus_ref.median;
    - else the place labels with the same target noun AND the same relation (chunk_labels.json lower prep: "on the plate" never
      pools with "to the right of the plate") ("target_noun");
    - else, with a measured target region and a measured hold, the harness spot ("spot": spot_xy = set_down's pair spot /
      the region centre: a target no label names, e.g. a zone beside another object);
    - else the labels of the same relation, any noun ("prep"), else every place label ("pooled").
    A pooled source comes from other objects' grasps: its xy is the demos' object landing (end_state.obj_minus_ref, the
    spot) + this object's MEASURED in-hand offset (registry held_offset_xy = eef - origin) when known, and its z the
    physical contact pose support_z + hang (+ PLACE_CONTACT_DZ, set_down's z_contact) when both are measured, else the
    pooled release z. A label / noun pool that records a facing rotates the offset and the wrist by contracts.facing_delta
    (NotApplicable facing_unknown / yaw_out_of_range)."""
    ref = np.asarray(ref, dtype=float).reshape(3)
    h = _release_stat(ctx, label) if label else None
    hs, src = ([h] if h is not None else []), "label"
    if not hs and target_noun:
        hs, src = [x for x in (_release_stat(ctx, lab) for lab in _place_labels(prep, target_noun)) if x is not None], \
            "target_noun"
    if not hs and spot_xy is not None and hang is not None and support_z is not None:
        src = "spot"
    if not hs and src != "spot":
        hs, src = [x for x in (_release_stat(ctx, lab) for lab in _place_labels(prep)) if x is not None], "prep"
        if not hs:
            labs = sorted({lab for (lab, _), s in ctx.contracts.items() if s.kind == "place"})
            hs, src = [x for x in (_release_stat(ctx, lab) for lab in labs) if x is not None], "pooled"
    yaw, hf = 0.0, None
    if src == "label":
        off = _vec3(h.end_state.get("release_minus_ref"))
        hf = h if h.ref_facing_deg is not None else None
        yaw = contracts.facing_delta(hf, facing_deg) if hf is not None else 0.0
        xyz, how = ref + rot_z(off, yaw), "release"
    else:
        ho = np.zeros(2) if held_offset_xy is None else np.asarray(held_offset_xy, dtype=float).reshape(-1)[:2]
        if src == "spot":
            xy, how, off = np.asarray(spot_xy, dtype=float).reshape(-1)[:2] + ho, "spot+held_offset", np.zeros(3)
        else:
            off = pooled(_vec3(x.end_state.get("release_minus_ref")) for x in hs)
            if off is None:
                raise NotApplicable("no_contract", "no release offset in the contracts")
            hf = next((x for x in hs if x.ref_facing_deg is not None), None) if src == "target_noun" else None
            yaw = contracts.facing_delta(hf, facing_deg) if hf is not None else 0.0
            land = pooled(_vec3(x.end_state.get("obj_minus_ref")) for x in hs)
            if land is not None and held_offset_xy is not None:
                xy, how = ref[:2] + rot_z(np.r_[land[:2], 0.0], yaw)[:2] + ho, "landing+held_offset"
            else:
                xy, how = (ref + rot_z(off, yaw))[:2], "release"
        if hang is not None and support_z is not None:
            z, how = float(support_z) + float(hang) + PLACE_CONTACT_DZ, how + "|support+hang"
        else:
            z = float(ref[2] + off[2])
        xyz = np.array([xy[0], xy[1], z])
    return Anchor(xyz=xyz, ref=ref, sigma=float(sigma), yaw=float(yaw), rot=_wrist(h, "", yaw) if src == "label" else None,
                  src={"kind": "place", "labels": [x.label for x in hs], "from": src, "how": how,
                       "offset": _r(xyz - ref), "yaw_deg": round(math.degrees(yaw), 2)})


def operate_anchor(ctx: MethodContext, ref, sigma: float, facing_deg: float | None, label: str | None, kind: str) -> Anchor:
    """fixture / push plate: ref (the part ref, a door its hinge foot / the plate's measured top centre) +
    contracts.json[(label, "operate")].contact_minus_ref.median rotated about z by contracts.facing_delta(h, live facing)
    (NotApplicable no_contract / facing_unknown / yaw_out_of_range). Wrist = the operate start wrist, rotated alike."""
    ref = np.asarray(ref, dtype=float).reshape(3)
    hs = [ctx.contracts.get((label, sub)) for sub in ("operate", "full")] if label else []
    h = next((x for x in hs if x is not None and _vec3(x.contact_minus_ref) is not None), None)
    if h is None:
        raise NotApplicable("no_contract", f"{label!r}: no contact offset in the contracts")
    off = _vec3(h.contact_minus_ref)
    yaw = contracts.facing_delta(h, facing_deg)
    w = ctx.contracts.get((label, "operate")) or h
    return Anchor(xyz=ref + rot_z(off, yaw), ref=ref, sigma=float(sigma), yaw=float(yaw), rot=_wrist(w, "", yaw),
                  src={"kind": kind, "label": label, "offset": _r(off), "from": "label",
                       "yaw_deg": round(math.degrees(yaw), 2)})


def _r(v) -> list[float]:
    return [round(float(x), 4) for x in np.asarray(v, dtype=float).reshape(-1)]


# ---------------------------------------------------------------------------------------------------------------- boxes / checks
def end_box(ch: Chunk, anchor: Anchor) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(lo, hi, median) of the chunk's expected end - anchor in the demos' frame: chunks.json end_minus_anchor p10 - TOL,
    p90 + TOL, median; TOL = CHUNK_TOL_M + the anchor's sigma. None without statistics."""
    e = (chunk_stats(ch) or {}).get("end_minus_anchor") or {}
    if any(e.get(k) is None for k in ("median", "p10", "p90")):
        return None
    tol = config.CHUNK_TOL_M + float(anchor.sigma)
    lo, hi, med = (np.asarray(e[k], dtype=float) for k in ("p10", "p90", "median"))
    return lo - tol, hi + tol, med


def v_arrive(stats: dict | None) -> float:
    """The arrive speed of a move / lift chunk: the demos' eef speed at the chunk's end, p90 (chunks.json v_end, m per
    frame = env step; the prompt's own when >= CHUNK_MIN_N, else its kind's): a move chunk ends at full speed in the demos (a
    via point into the next behaviour), so a slow-down rule never fires on a policy that imitates them; config.V_ARRIVE
    without statistics."""
    return float(config.V_ARRIVE)


def lower_xy_tol(ch: Chunk, anchor: Anchor) -> float:
    """lower check xy radius: max(the kind's end xy_r_p90, LOWER_XY_MIN) + the anchor's sigma."""
    r = _num((kind_stats(ch) or {}).get("end_minus_anchor"), "xy_r_p90", 0.0)
    return max(float(r), config.LOWER_XY_MIN) + float(anchor.sigma)


def check_move(ch: Chunk, anchor: Anchor, eef) -> tuple[bool, dict]:
    """move_* / carry_above: eef - anchor (demos' frame) inside the end box on every axis."""
    d = skill.demo_frame(np.asarray(eef, dtype=float) - anchor.xyz, anchor.yaw)
    box = end_box(ch, anchor)
    vals = {"eef_minus_anchor": _r(d)}
    if box is None:
        return False, vals | {"why": "no_stats"}
    lo, hi, _ = box
    vals.update(lo=_r(lo), hi=_r(hi))
    return bool(np.all(d >= lo) and np.all(d <= hi)), vals


def check_lower(ch: Chunk, anchor: Anchor, eef) -> tuple[bool, dict]:
    """lower_to / lower_onto: xy within lower_xy_tol of the anchor, z within anchor z + LOWER_Z_BAND."""
    p = np.asarray(eef, dtype=float)
    dxy = float(np.linalg.norm(p[:2] - anchor.xyz[:2]))
    dz = float(p[2] - anchor.xyz[2])
    tol = lower_xy_tol(ch, anchor)
    lo, hi = config.LOWER_Z_BAND
    return dxy <= tol and lo <= dz <= hi, {"dxy": round(dxy, 4), "dz": round(dz, 4), "xy_tol": round(tol, 4)}


def check_descend(ch: Chunk, anchor: Anchor, eef, h: float) -> tuple[bool, dict]:
    """descend_to / descend_onto: the hand-over point = the anchor + h in z; xy within lower_xy_tol of the anchor,
    z within the lower band of that point (lower is the align piece's ground already: allowed down to the anchor's band)."""
    p = np.asarray(eef, dtype=float)
    dxy = float(np.linalg.norm(p[:2] - anchor.xyz[:2]))
    dz = float(p[2] - anchor.xyz[2])
    tol = lower_xy_tol(ch, anchor)
    lo, hi = config.LOWER_Z_BAND
    return dxy <= tol and lo <= dz <= float(h) + hi, {"dxy": round(dxy, 4), "dz": round(dz, 4), "xy_tol": round(tol, 4),
                                                      "h": round(float(h), 4)}


def check_close(ch: Chunk, width: float, info) -> tuple[bool, dict]:
    """grasp: the width says something of the class is between the fingers: empty_w(class) < width < OPEN_W and not
    more than _DROP_W below the class's minimum demo hold width; grasp_part: closed on something (width > CLOSED_W +
    PART_GRIP_W) and not open."""
    w = float(width)
    if ch.kind == "grasp_part":
        return config.CLOSED_W + config.PART_GRIP_W < w < config.OPEN_W, {"width": round(w, 4)}
    ew = config.empty_w(info)
    gw = None if info is None else info.grip_width
    ok = ew < w < config.OPEN_W and (gw is None or w >= float(gw[0]) - _DROP_W)
    return ok, {"width": round(w, 4), "empty_w": round(ew, 4), "grip_width": None if gw is None else list(gw)}


def check_lift(width: float, info, dz: float) -> tuple[bool, dict]:
    """lift: still holding (width > empty_w(class), < OPEN_W) and risen >= LIFT_MIN_DZ above the close."""
    w = float(width)
    ok = config.empty_w(info) < w < config.OPEN_W and float(dz) >= config.LIFT_MIN_DZ
    return ok, {"width": round(w, 4), "dz": round(float(dz), 4)}


def check_open(width: float, hold_w: float, *, ended: bool = False) -> tuple[bool, dict]:
    """release / release_part: opened to >= min(OPEN_W, hold width + RELEASE_OPEN_M). ended: the episode ended while
    the release ran (the step guard stops the opening): the fingers already opening past the hold width (> hold width +
    DROP_BELOW_HOLD_M) let go of the object."""
    need = min(config.OPEN_W, float(hold_w) + skill.RELEASE_OPEN_M)
    ok = float(width) >= need or (ended and float(width) > float(hold_w) + skill.DROP_BELOW_HOLD_M)
    return ok, {"width": round(float(width), 4), "need": round(need, 4), **({"ended": True} if ended else {})}


def holding(width: float, info) -> bool:
    return config.empty_w(info) < float(width) < config.OPEN_W


def _mv_evidence(robot, mv, ch: Chunk, anchor: Anchor, start: dict | None = None) -> dict:
    """What a failed micro move ended at: position / wrist errors, the eef, the wrist error of the target, the joints."""
    out = {"err_m": round(float(mv.err_m), 4), "ori_err_deg": round(float(mv.ori_err_deg), 1), "steps": int(mv.steps),
           "eef": _r(np.asarray(robot.eef_pos, dtype=float)), "start": start}
    if anchor.rot is not None:
        out["rot_target_err_deg"] = round(math.degrees((anchor.rot * robot.eef_rot.inv()).magnitude()), 1)
    try:
        out["q"] = [round(float(x), 3) for x in np.asarray(robot.safe_raw_obs()["robot0_joint_pos"], dtype=float)]
    except Exception:                                      # a diagnostic never fails a chunk
        pass
    return out


# ---------------------------------------------------------------------------------------------------------------- runner
@dataclasses.dataclass
class Hooks:
    """What the chunked method supplies (methods.py owns the verification and the fixture / push stop rules):
    operate_stop(chunk) -> a fresh StopRule for a pull / push / turn VLA run; operate_check(chunk, stop) -> (ok, values) by
    the verify of the step's atom; move_out() -> stop of the cavity-exit micro (None: not in a cavity); in_cavity() ->
    bool (move_out's check)."""
    operate_stop: Callable | None = None
    operate_check: Callable | None = None
    move_out: Callable | None = None
    in_cavity: Callable | None = None


class ChunkRunner:
    """Runs one plan: per chunk the VLA attempt(s), the check, the micro fallback; the in-step backtrack of a grasp.
    Writes no receipt and no registry entry (the method maps, the executor logs). After run(): records (one dict per chunk
    attempt), passed (kinds that passed), failed (kind | None), why ("check" | "no_executor" | "dropped" | "done" | None),
    z_close / xy_close (eef z where the fingers closed / xy after the grasp chunk), operate_stop (the last pull / push / turn stop), steps (env steps)."""

    def __init__(self, ctx: MethodContext, plan: list[Chunk], anchor: Anchor, *, info=None, holding_id: int | None = None,
                 hold_w: float | None = None, hooks: Hooks | None = None, release_reason: str = "place"):
        self.ctx, self.robot, self.plan, self.anchor = ctx, ctx.robot, list(plan), anchor
        self.info, self.holding_id, self.hold_w = info, holding_id, hold_w
        self.hooks = hooks or Hooks()
        self.release_reason = release_reason
        self.records: list[dict] = []
        self.passed: set[str] = set()
        self.failed: str | None = None
        self.why: str | None = None
        self.z_close: float | None = None
        self.xy_close: list[float] | None = None
        self.operate_stop: str | None = None
        self.steps = 0
        self._ref: dict = {}
        self._reset: dict | None = None

    # ---- the plan
    @property
    def last_start_eef(self) -> np.ndarray:
        """The eef where the last chunk run began. After a release: where the hand began to open, so where the object left
        it (the VLA keeps moving the arm while the fingers open, up to 10 cm by the release chunk's end)."""
        return np.array(self._ref["eef"], dtype=float)

    def run(self) -> bool:
        s0 = int(self.robot.env_steps)
        backtracked = False
        for i, ch in enumerate(self.plan):
            ok = self._chunk(i, ch)
            if not ok and ch.kind in CLOSE_KINDS and not backtracked and self.why == "check" and not self.robot.done:
                backtracked = True                         # in-step backtrack: re-run lower_to + grasp once
                self._reopen(ch)
                j = next((k for k in range(i - 1, -1, -1) if self.plan[k].kind in ("lower_to", "align_to")), None)
                ok = (j is None or self._chunk(j, self.plan[j], backtrack=True)) and self._chunk(i, ch, backtrack=True)
            if not ok:
                self.failed = ch.kind
                break
            self.passed.add(ch.kind)
        self.steps = int(self.robot.env_steps) - s0
        return self.failed is None

    def _chunk(self, i: int, ch: Chunk, *, backtrack: bool = False) -> bool:
        robot = self.robot
        self.why = None
        self._ref = {"eef": np.array(robot.eef_pos, dtype=float), "rot": getattr(robot, "eef_rot", None),
                     "width": float(robot.gripper_width)}
        route = resolve(ch, self.ctx)
        if route.reason == "harness_first":
            return self._harness_first(i, ch, backtrack=backtrack)
        if route.reason == "harness_only":                  # the micro and nothing else (no VLA rescue)
            rec = self._micro(i, ch, "harness_only", backtrack=backtrack)
            if not rec["ok"]:
                emptied = ch.kind in HOLDING_KINDS | {"lift"} and not holding(robot.gripper_width, self.info)
                self.why = "done" if robot.done else ("dropped" if rec["stop"] == "dropped" or emptied else "check")
            return bool(rec["ok"])
        tries = [("vla", route.reason), ("vla", "retry")] if route.source == "vla" else []
        for n, (_, reason) in enumerate(tries):
            if robot.done:
                self.why = "done"
                return False
            if n > 0:
                self._reopen(ch)
                self._back_to_start(ch)
            rec = self._vla(i, ch, reason, backtrack=backtrack)
            if rec["ok"]:
                return True
            if rec["stop"] == "dropped" or (ch.kind in HOLDING_KINDS | {"lift"} and rec["stop"] != "gripper_flip"
                                            and not holding(robot.gripper_width, self.info)):
                self.why = "dropped"
                return False
            if rec["stop"] == "overshoot":                # no VLA retry after an overshoot below the box
                break
        if robot.done:
            self.why = "done"
            return False
        if not has_micro(ch):
            self.why = "no_executor" if not tries else "check"
            self.records.append(self._rec(i, ch, "none", self.why, None, False, {}, int(robot.env_steps), time.time(),
                                          backtrack=backtrack))
            return False
        if tries:
            self._reopen(ch)
            self._back_to_start(ch)
        rec = self._micro(i, ch, "fallback" if tries else route.reason, backtrack=backtrack)
        if not rec["ok"]:
            emptied = ch.kind in HOLDING_KINDS | {"lift"} and not holding(robot.gripper_width, self.info)
            self.why = "done" if robot.done else ("dropped" if rec["stop"] == "dropped" or emptied else "check")
        return bool(rec["ok"])

    def _harness_first(self, i: int, ch: Chunk, *, backtrack: bool = False) -> bool:
        """The micro first; when its check fails (the hand not emptied, the episode not over), back to the chunk's
        start and ONE VLA attempt (reason "fallback") with the same stop rule and check."""
        robot = self.robot
        rec = self._micro(i, ch, "harness_first", backtrack=backtrack)
        if rec["ok"]:
            return True
        emptied = ch.kind in HOLDING_KINDS and not holding(robot.gripper_width, self.info)
        if robot.done or rec["stop"] == "dropped" or emptied:
            self.why = "done" if robot.done else "dropped"
            return False
        self._back_to_start(ch)
        rec = self._vla(i, ch, "fallback", backtrack=backtrack)
        if not rec["ok"]:
            emptied = ch.kind in HOLDING_KINDS and not holding(robot.gripper_width, self.info)
            self.why = "done" if robot.done else ("dropped" if rec["stop"] == "dropped" or emptied else "check")
        return bool(rec["ok"])

    def _back_to_start(self, ch: Chunk) -> None:
        """Before the VLA retry / the micro of an approach chunk (move_* / carry_above / lower_to: no
        contact yet) whose failed attempt left the hand more than CHUNK_TOL_M from where the chunk started, go back to that
        start pose (reached a moment ago, so reachable; holding for carry_above), else home: the next attempt starts from a
        known pose, not from wherever the failed one ended (a stray VLA attempt can leave the arm where a micro travel
        stalls). Recorded on the next record as `reset`."""
        robot, ctx = self.robot, self.ctx
        self._reset = None
        if ch.kind not in APPROACH_KINDS or robot.done:
            return
        p0 = self._ref["eef"]
        d = float(np.linalg.norm(np.asarray(robot.eef_pos, dtype=float) - p0))
        if d <= config.CHUNK_TOL_M:
            return
        holding = ch.kind in HOLDING_KINDS
        sz = primitives.carry_z(ctx, self.holding_id) if holding and self.holding_id is not None else float(ctx.perc.safe_z)
        mv = motion.travel(robot, p0, rot=self._ref.get("rot"), holding=holding, safe_z=max(sz, float(p0[2])))
        self._reset = {"from_m": round(d, 4), "to": "start", "stop": mv.stopped_by}
        if mv.stopped_by != "reached" and not robot.done:
            self._reset.update(to="home", home=motion.go_home(robot, holding=holding, safe_z=max(sz, float(p0[2]))).stopped_by)

    def _reopen(self, ch: Chunk) -> None:
        """Before a retry / micro / backtrack of a close chunk: a hand shut on nothing (or on too little) opens in place
        (motion.release, reason put_back / fixture: nothing is HELD yet) so the next close starts open."""
        robot = self.robot
        if ch.kind not in CLOSE_KINDS or robot.done:
            return
        if float(robot.gripper_cmd) > 0 or float(robot.gripper_width) < config.OPEN_W:
            motion.release(robot, reason="fixture" if ch.kind == "grasp_part" else "put_back")

    # ---- one attempt
    def _rec(self, i, ch, source, reason, stop, ok, vals, s0, t0, **extra) -> dict:
        r = {"i": i, "kind": ch.kind, "prompt": ch.prompt, "source": source, "reason": reason, "stop": stop, "ok": bool(ok),
             "check": vals, "env_steps": int(self.robot.env_steps) - int(s0), "wall_s": round(time.time() - t0, 3), **extra}
        if self._reset:                                    # the return to the chunk's start before this attempt
            r["reset"], self._reset = self._reset, None
        if source != "none":
            self.records.append(r)
        return r

    def _vla(self, i: int, ch: Chunk, reason: str, *, backtrack: bool = False) -> dict:
        robot = self.robot
        s0, t0 = int(robot.env_steps), time.time()
        stats = chunk_stats(ch)
        rule = self._stop_rule(ch, stats)
        vr = skill.run_vla(robot, ch.prompt, ch.kind, max_chunks=config.chunk_vla_cap(_num(stats, "len_p95")), stop=rule)
        if ch.kind in OPERATE_KINDS:
            self.operate_stop = vr.stop
        ok, vals = self._check(ch, vr.stop)
        if ok and ch.kind == "grasp" and vr.zs:
            # where the fingers closed is the lowest eef z over the run's all-close chunks (methods._z_close's rule
            # for a whole-skill VLA grasp), not the z after the chunk: the VLA lifts within its grasp chunk
            zc = [z for z, c in zip(vr.zs, vr.close_frac) if c >= 0.999] or list(vr.zs)
            self.z_close = float(min(zc)) if self.z_close is None else min(float(self.z_close), float(min(zc)))
            vals["z_close"] = round(self.z_close, 4)
        return self._rec(i, ch, "vla", reason, vr.stop, ok, vals, s0, t0, vla_chunks=vr.chunks, backtrack=backtrack)

    def _micro(self, i: int, ch: Chunk, reason: str, *, backtrack: bool = False) -> dict:
        robot = self.robot
        s0, t0 = int(robot.env_steps), time.time()
        self._mv = None
        try:                                               # diagnostic: where the micro began (receipts only)
            start = {"eef": _r(np.asarray(robot.eef_pos, dtype=float)),
                     "q": [round(float(x), 3) for x in np.asarray(robot.safe_raw_obs()["robot0_joint_pos"], dtype=float)]}
        except Exception:
            start = None
        stop = self._run_micro(ch)
        if ch.kind in OPERATE_KINDS:                       # the at_limit evidence the verify reads, as for a VLA run
            self.operate_stop = stop
        ok, vals = self._check(ch, stop)
        if not ok and self._mv is not None:                # diagnostic of a failed approach / carry (receipts only)
            vals["mv"] = _mv_evidence(robot, self._mv, ch, self.anchor, start)
        return self._rec(i, ch, "micro", reason, stop, ok, vals, s0, t0, backtrack=backtrack)

    # ---- stop rules
    def _stop_rule(self, ch: Chunk, stats: dict | None):
        a, k = self.anchor, ch.kind
        ew = config.empty_w(self.info)
        if k in MOVE_KINDS:
            box = end_box(ch, a)
            if box is None:
                return _never
            lo, hi, _ = box
            floor = float(a.xyz[2] + lo[2]) - config.CHUNK_OVERSHOOT_M
            rule = skill.arrive_stop(a.xyz, lo, hi, yaw=a.yaw, v_arrive=v_arrive(stats), overshoot_z=floor)
            return skill.holding_stop(rule, ew) if k in HOLDING_KINDS else rule
        if k in LOWER_KINDS:
            rule = skill.lower_stop(a.xyz, lower_xy_tol(ch, a), z_arrive=config.Z_ARRIVE, stall_dz=config.LOWER_STALL_DZ,
                                    moved_m=config.LOWER_MOVED_M, stall_chunks=config.LOWER_STALL_CHUNKS)
            return skill.holding_stop(rule, ew) if k in HOLDING_KINDS else rule
        if k in CLOSE_KINDS:
            return skill.close_stop(config.CHUNK_SETTLE_W)
        if k == "lift":
            dz = (stats or {}).get("dz") or {}
            z_ref = self.z_close if self.z_close is not None else float(self._ref["eef"][2])
            return skill.lift_stop(z_ref, _num(dz, "p10", config.LIFT_MIN_DZ), _num(dz, "median", 0.1), ew,
                                   v_arrive=v_arrive(stats))
        if k in OPEN_KINDS:
            return skill.open_stop(self._hold_w(), config.CHUNK_SETTLE_W)
        rules = [self.hooks.operate_stop(ch)] if self.hooks.operate_stop is not None else []
        if k == "pull":
            t = _num((stats or {}).get("travel_xy"), "p10")
            if t:
                rules.append(skill.travel_stall_stop(self._ref["eef"], t))
        elif k == "turn":
            t = _num((stats or {}).get("twist_deg"), "p10")
            if t and self._ref.get("rot") is not None:
                rules.append(skill.twist_stall_stop(self._ref["rot"], t))
        rules = [r for r in rules if r is not None]
        return skill.any_stop(*rules) if rules else _never

    def _hold_w(self) -> float:
        if self.hold_w is not None:
            return float(self.hold_w)
        return float(self._ref.get("width", self.robot.gripper_width))

    # ---- checks
    def _check(self, ch: Chunk, stop: str | None) -> tuple[bool, dict]:
        robot, a, k = self.robot, self.anchor, ch.kind
        eef, w = np.array(robot.eef_pos, dtype=float), float(robot.gripper_width)
        if k == "move_out":
            ok, vals = check_move(ch, a, eef)
            if self.hooks.in_cavity is not None:          # the purpose of move_out: the grip site left the cavity
                ok = not bool(self.hooks.in_cavity())
                vals["in_cavity"] = not ok
            return ok, vals
        if k in MOVE_KINDS:
            ok, vals = check_move(ch, a, eef)
            if k in HOLDING_KINDS:
                ok = ok and holding(w, self.info)
                vals["width"] = round(w, 4)
            return ok, vals
        if k in DESCEND_KINDS:
            ok, vals = check_descend(ch, a, eef, align_h(ch))
            if k in HOLDING_KINDS:
                # an early contact ("stall" / "width_change" above the hand-over height) leaves the rest to the align piece
                ok = (ok or stop in ("stall", "width_change")) and holding(w, self.info)
                vals["width"] = round(w, 4)
            return ok, vals
        if k in LOWER_KINDS:
            ok, vals = check_lower(ch, a, eef)
            if k in HOLDING_KINDS and stop != "gripper_flip":   # a flipped lower_onto began its release: the width says so
                ok = ok and holding(w, self.info)
                vals["width"] = round(w, 4)
            return ok, vals
        if k in CLOSE_KINDS:
            ok, vals = check_close(ch, w, self.info)
            if ok and k == "grasp":
                # the xy too (a VLA lift travels like its demos: "lift the alphabet soup" travel_xy median 5.4 cm)
                self.z_close, self.xy_close = float(eef[2]), [float(eef[0]), float(eef[1])]
            return ok, vals
        if k == "lift":
            z_ref = self.z_close if self.z_close is not None else float(self._ref["eef"][2])
            return check_lift(w, self.info, float(eef[2]) - z_ref)
        if k in OPEN_KINDS:
            return check_open(w, self._hold_w(), ended=bool(robot.done))
        if self.hooks.operate_check is None or robot.done:   # a verify needs looks: none once the episode ended
            return False, {"why": "done" if robot.done else "no_check"}
        ok, vals = self.hooks.operate_check(ch, stop)
        return bool(ok), dict(vals or {})

    def _front_entry(self, ch: Chunk, tgt) -> np.ndarray | None:
        """A holding move whose target lies inside the measured body of `ch.subject`'s fixture and
        below its measured ceiling (an interior part with ceiling_z: a box entered from its front) is not reached from
        above (the travel's last leg is vertical: the object landed on the roof in every in-microwave place). Entry point
        = the target moved out along the measured front normal until it is the held object's footprint radius +
        ENTRY_CLEAR_M in front of the face, at the target's height (+ 0.01 instead of ENTRY_CLEAR_M when that point is
        beyond REACH_MAX); None for every other move. [phys: a point under a roof is reached only through the opening]"""
        inst = self.ctx.reg.get(ch.subject) if ch.subject is not None else None
        fx = getattr(inst, "fixture", None)
        front = getattr(fx, "front", None)
        ip = (getattr(fx, "parts", None) or {}).get("interior") if fx is not None else None
        if front is None or ip is None or ip.extra.get("ceiling_z") is None or not ip.extra.get("body"):
            return None
        b = ip.extra["body"]
        t = np.asarray(tgt, dtype=float)
        if float(t[2]) >= float(ip.extra["ceiling_z"]):
            return None
        c = np.asarray(b["centre"], dtype=float)[:2]
        yaw = float(b["yaw"])
        u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        L, W = (float(x) for x in b["extents"])
        d = t[:2] - c
        if abs(float(d @ u)) > L / 2 or abs(float(d @ v)) > W / 2:
            return None
        n = np.asarray(front, dtype=float)[:2]
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        half = max(abs(float(n @ u)) * L / 2 + abs(float(n @ v)) * W / 2, 0.0)      # centre -> face along n
        inside = half - float(d @ n)                                                 # target -> face
        held = self.ctx.reg.get(self.holding_id) if self.holding_id is not None else None
        ext = getattr(getattr(held, "meas", None), "extents", None)
        r = 0.5 * float(max(ext)) if ext is not None else 0.05
        base = getattr(self.robot, "robot_base", None)
        for clear in (config.ENTRY_CLEAR_M, 0.01):
            e = np.r_[t[:2] + n * (inside + r + clear), t[2]]
            if base is None or primitives.geometry.arm_stretch(e, base) <= config.REACH_MAX:
                break
        config.rule("front_entry", inside=round(inside, 3), r=round(r, 3), clear=clear)
        return e

    def _front_detour(self, ch: Chunk, tgt, stop: str) -> str:
        """A straight approach of a fixture part that FAILED (the hand runs down the face onto the handle above):
        out along the measured front normal, across to the target's height there, then straight in. A straight approach that
        worked, or a part without a measured front: never here / `stop` unchanged."""
        robot, a = self.robot, self.anchor
        inst = self.ctx.reg.get(ch.subject) if ch.subject is not None else None
        n = getattr(getattr(inst, "fixture", None), "front", None)
        if n is None or robot.done:
            return stop
        off = np.r_[np.asarray(n, dtype=float)[:2] * config.FRONT_DETOUR_M, 0.0]
        t = np.asarray(tgt, dtype=float)
        config.rule("front_detour", kind=ch.kind, stop=stop)
        for wp in (np.array(robot.eef_pos, dtype=float) + off, t + off):
            mv = motion.servo(robot, wp, rot=a.rot, gripper=-1.0, vmax=config.HOLD_STEP, tol=0.008, max_steps=150)
            if not mv.ok:
                return stop
        return motion.servo(robot, t, rot=a.rot, gripper=-1.0, vmax=config.HOLD_STEP, tol=0.004, max_steps=150).stopped_by

    def _reach_capped(self, tgt, z_lo: float) -> np.ndarray:
        """A move target above the hand-down reach over its xy (geometry.arm_stretch > REACH_STRETCH,
        the cap already put on looks and travel crossings) is lowered to that reach, never below the chunk's end box
        (its demos' p10 - tolerance): a target out of reach drives the elbow onto joint 4's upper stop, from which the nearer
        targets that follow are unreachable."""
        return motion.reach_capped(self.robot, tgt, z_lo)

    # ---- micro fallbacks
    def _run_micro(self, ch: Chunk) -> str:
        robot, ctx, a, k = self.robot, self.ctx, self.anchor, ch.kind
        if k == "move_out":
            if self.hooks.move_out is None:
                return "no_exit"
            r = self.hooks.move_out()
            return "not_in_cavity" if r is None else str(r)
        if k in MOVE_KINDS:
            box = end_box(ch, a)
            if box is None:
                return "no_stats"
            tgt = self._reach_capped(a.xyz + rot_z(box[2], a.yaw), float(a.xyz[2]) + float(box[0][2]))
            if k in HOLDING_KINDS:                         # the object in the hand: holding travel at its carry height
                cz = primitives.carry_z(ctx, self.holding_id) if self.holding_id is not None else float(ctx.perc.safe_z)
                entry = self._front_entry(ch, tgt)
                if entry is not None:                      # under a measured roof -> in through the front, level
                    mv = motion.travel(robot, entry, rot=a.rot, holding=True, safe_z=max(cz, float(entry[2])))
                    if mv.ok and not robot.done:
                        mv = motion.servo(robot, tgt, rot=a.rot, gripper=1.0, vmax=config.HOLD_STEP, tol=0.006, max_steps=200)
                else:
                    mv = motion.travel(robot, tgt, rot=a.rot, holding=True, safe_z=max(cz, float(tgt[2])))
            else:
                mv = motion.travel(robot, tgt, rot=a.rot, holding=False, safe_z=float(ctx.perc.safe_z))
            self._mv = mv
            if k == "move_front" and not mv.ok:
                return self._front_detour(ch, tgt, mv.stopped_by)
            return mv.stopped_by
        if k == "descend_to":                              # down to the hand-over height above the anchor
            tgt = a.xyz + np.array([0.0, 0.0, align_h(ch)])
            mv = motion.servo(robot, tgt, rot=a.rot, gripper=-1.0, vmax=config.HOLD_STEP, tol=0.004, max_steps=200)
            self._mv = mv
            if ch.group == "fixture" and not mv.ok:
                return self._front_detour(ch, tgt, mv.stopped_by)
            return mv.stopped_by
        if k == "descend_onto":                            # set_down's law down to the hand-over height: align, then descend
            p = np.array(robot.eef_pos, dtype=float)
            if float(np.linalg.norm(p[:2] - a.xyz[:2])) > ALIGN_XY_M:
                motion.servo(robot, np.array([a.xyz[0], a.xyz[1], p[2]]), gripper=1.0, vmax=config.HOLD_STEP,
                             max_steps=int(motion.TRAVEL_STEPS * 2.5))
            if robot.done:
                return "done"
            z = float(a.xyz[2]) + align_h(ch)
            c = motion.descend_until_contact(robot, a.xyz[:2], z_contact=z, z_floor=z, gripper=1.0, rot=None,
                                             hold_w=self.hold_w, empty_w=config.empty_w(self.info))
            return "dropped" if c.stopped_by == "hand_empty" else c.stopped_by
        if k in ("lower_to", "align_to"):
            mv = motion.servo(robot, a.xyz, rot=a.rot, gripper=-1.0, vmax=config.HOLD_STEP, tol=0.004, max_steps=200)
            if ch.group == "fixture" and not mv.ok:
                return self._front_detour(ch, a.xyz, mv.stopped_by)
            return mv.stopped_by
        if k in ("lower_onto", "align_onto"):
            # set_down's law: align the held object over the anchor at the current height first (no lateral drag while it
            # descends into an opening), then the guarded descent: it stops on contact / stall, at the latest at the anchor
            p = np.array(robot.eef_pos, dtype=float)
            if float(np.linalg.norm(p[:2] - a.xyz[:2])) > ALIGN_XY_M:
                motion.servo(robot, np.array([a.xyz[0], a.xyz[1], p[2]]), gripper=1.0, vmax=config.HOLD_STEP,
                             max_steps=int(motion.TRAVEL_STEPS * 2.5))
            if robot.done:
                return "done"
            c = motion.descend_until_contact(robot, a.xyz[:2], z_contact=float(a.xyz[2]), z_floor=float(a.xyz[2]),
                                             gripper=1.0, rot=None, hold_w=self.hold_w, empty_w=config.empty_w(self.info))
            return "dropped" if c.stopped_by == "hand_empty" else c.stopped_by
        if k in CLOSE_KINDS:
            motion.close_gripper(robot)
            return "closed"
        if k == "lift":
            dz = _num((chunk_stats(ch) or {}).get("dz"), "median", config.LIFT_MIN_DZ)
            z_ref = self.z_close if self.z_close is not None else float(robot.eef_pos[2])
            p = np.array(robot.eef_pos, dtype=float)
            tgt = np.array([p[0], p[1], max(float(p[2]), z_ref + max(float(dz), config.LIFT_MIN_DZ))])
            mv = motion.servo(robot, tgt, gripper=1.0, vmax=config.HOLD_STEP, max_steps=int(motion.TRAVEL_STEPS * 2.5))
            return "dropped" if not holding(robot.gripper_width, self.info) else mv.stopped_by
        if k in OPEN_KINDS:
            return motion.release(robot, reason="fixture" if k == "release_part" else self.release_reason).stopped_by
        s = operate_stats(ch)
        if s is not None:                                  # the prompt's demonstrated operation, from here
            g = 1.0 if _num(s.get("close_cmd"), "median") >= 0.5 else -1.0
            if k == "turn":                                # the wrist about world z by the demos' signed yaw, fingers as theirs
                yaw = math.radians(_num(s.get("yaw_deg"), "median"))
                return motion.orient(robot, Rotation.from_euler("z", yaw) * robot.eef_rot, gripper=g).stopped_by
            tgt = a.xyz + rot_z(_vec3(s.get("end_minus_anchor")), a.yaw)   # the mechanism's end stop ends it ("stall")
            steps = max(60, 5 * config.chunk_vla_cap(_num(s, "len_p95")))
            return motion.servo(robot, tgt, gripper=g, vmax=config.HOLD_STEP, tol=0.004, max_steps=steps).stopped_by
        return "no_micro"

    # ---- summaries
    def summary(self) -> list[dict]:
        """result.json `chunks` of the attempt: one {kind, source, ok} per chunk attempt."""
        return [{"kind": r["kind"], "source": r["source"], "ok": r["ok"]} for r in self.records]


def _never(c, robot, actions, trace):
    return None


def describe(plan: list[Chunk], ctx: MethodContext) -> list[dict]:
    """The plan as receipt data: kind, prompt, route source / reason (pure)."""
    out = []
    for ch in plan:
        r = resolve(ch, ctx)
        out.append({"kind": ch.kind, "prompt": ch.prompt, "source": r.source, "reason": r.reason})
    return out
