"""Semantic planner: plan / query requests over llm.LLM (single-turn ask with its own JSON
retry, built by executor.Episode) and the strict parsing + validation of the replies into NamedObjects and canonical
ParsedAtoms. The planner only sees and returns IDs and goal predicates; its only receipt is `plan_invalid`.

Problem strings start with their code: "E_<CODE> ..." are errors (repair, partial keep), "W_<CODE> ..." are warnings (a
missing / unclassifiable non-goal ID, an unknown ID, a revised atom restating a closed one). PlanResult has no warnings
field, so PlanResult.problems lists both and the consumer splits by prefix: "E_*" -> receipt `plan` problems, anything
else -> its `warnings` (the same rule as goals.normalize's part_fixed / top_assumed). Planner.last_warnings
holds the W_* notes of the last plan() / query() result (QueryAnswer has no field for them).
"""
from __future__ import annotations

import dataclasses
import enum
import re
from typing import TYPE_CHECKING

from robots.libero.atomharness import llm as llm_mod
from robots.libero.atomharness import config, prompts, registry as registry_mod  # noqa: F401  (run-time edges of the deps column)
from robots.libero.atomharness.schema import (TRANSPORT_KINDS, Budgets, GoalAtom, NamedObject, ParsedAtom, PlanResult, PredKind,
                                     QueryAnswer, QueryExtra, ScanResult, Step)

if TYPE_CHECKING:
    from robots.libero.atomharness.llm import LLM
    from robots.libero.atomharness.log import Receipts
    from robots.libero.atomharness.registry import Registry

TRANSPORT_PREDS = ("On", "In", "OnRegion")
FIXTURE_PREDS = ("Open", "Close", "TurnOn", "TurnOff")
_PRED = {"on": "On", "onto": "On", "in": "In", "inside": "In", "into": "In", "onregion": "OnRegion", "open": "Open",
         "close": "Close", "turnon": "TurnOn", "turnoff": "TurnOff"}          # key: lowercase, no space / "_" / "-"
RELS = ("front", "behind", "left", "right")                                 # viewer-frame zone words
_REL_ALIAS = {"back": "behind", "rear": "behind", "infront": "front"}
# part names a fixture kind accepts (PartState.name); for the kinds with one canonical part any of them is accepted
# and goals.normalize replaces it (part_fixed). The microwave's "top" region is left out on purpose: On(x, microwave
# top) is not In(microwave)
_KIND_PARTS = {"cabinet": ("top_drawer", "middle_drawer", "bottom_drawer", "top"), "stove": ("burner", "knob"),
               "microwave": ("interior", "door"), "rack": ("top",), "caddy": ("back_compartment",), "basket": ("interior",)}
_DRAWERS = ("top_drawer", "middle_drawer", "bottom_drawer")
# the only parts tolerated on a movable / "other" target (dropped -> ON_OBJECT, part None): "on top of" / "inside" a
# dish (SYSTEM: for plates and bowls "in" and "on" mean the same); any fixture part there is E_INCOMPATIBLE
_MOVABLE_PARTS = ("top", "interior")
_PART_ALIAS = {"cook_region": "burner", "cooking_region": "burner", "stove_top": "burner", "stovetop": "burner",
               "burner_region": "burner", "burners": "burner", "inside": "interior", "heating_region": "interior",
               "contain_region": "interior", "back": "back_compartment", "back_contain_region": "back_compartment",
               "back_compartment_region": "back_compartment", "top_side": "top", "top_surface": "top", "surface": "top",
               "cabinet_top": "top"}
_CLOSED = ("done", "done_at_limit")
_KIND_PRED = {PredKind.ON_OBJECT: "On", PredKind.IN_BASKET: "In", PredKind.ON_BURNER: "On", PredKind.ON_CAB_TOP: "On",
              PredKind.ON_RACK: "On", PredKind.ON_ZONE: "OnRegion", PredKind.IN_DRAWER: "In", PredKind.IN_MICROWAVE: "In",
              PredKind.IN_CADDY: "In", PredKind.OPEN_DRAWER: "Open", PredKind.CLOSE_DRAWER: "Close",
              PredKind.OPEN_MICROWAVE: "Open", PredKind.CLOSE_MICROWAVE: "Close", PredKind.TURN_ON: "TurnOn",
              PredKind.TURN_OFF: "TurnOff"}
_NAME_MAX = 60


class Planner:
    """One plan call (+1 repair) and the queries; enforces budgets.max_llm_calls and max_queries before every ask (an
    ask with rec["error"] counts as used)."""

    def __init__(self, llm: LLM, prefix: str, budgets: Budgets, receipts: Receipts, task_language: str):
        self.llm = llm
        self.prefix = prefix
        self.budgets = budgets
        self.receipts = receipts
        self.task_language = task_language
        self.queries_asked = 0
        self._raised = 0            # asks that raised before the LLM counted them (still used calls)
        self.last_warnings: list[str] = []   # W_* notes of the last plan() / query() result (for the executor's receipt)

    @property
    def calls(self) -> int:
        """LLM calls used = llm.calls (every ask, incl. its internal JSON retry, counts once)."""
        return int(self.llm.calls) + self._raised

    @property
    def queries_left(self) -> int:
        """min(max_queries - queries asked, max_llm_calls - calls)."""
        return max(0, min(self.budgets.max_queries - self.queries_asked, self.budgets.max_llm_calls - self.calls))

    def _can_call(self) -> bool:
        return self.calls < self.budgets.max_llm_calls

    def _ask(self, text: str, images: list[bytes], tag: str) -> dict:
        n0 = self.llm.calls
        try:
            return self.llm.ask(self.prefix, text, list(images), tag)
        except Exception as e:  # noqa: BLE001  (LLM.ask catches the API errors itself; this is the rest, e.g. its log write)
            if self.llm.calls == n0:
                self._raised += 1
            return {"tag": tag, "text": "", "parsed": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}

    def plan(self, registry: Registry, scan: ScanResult, agent_png: bytes, crops: list[bytes]) -> PlanResult:
        """Plan request (agent image + one crop per ID) -> parse_plan; on problems one repair_request call (agent image only),
        then the valid atoms of the better reply (plan_invalid, partial=true); ok=False if no valid atom remains."""
        r = self._plan(registry, scan, agent_png, crops)
        self.last_warnings = [p for p in r.problems if not p.startswith("E_")]
        return r

    def _plan(self, registry: Registry, scan: ScanResult, agent_png: bytes, crops: list[bytes]) -> PlanResult:
        classes = config.classes()
        text = prompts.plan_request(registry.table_rows(), registry.ids(), scan.table_z, self.task_language)
        if not self._can_call():
            return PlanResult(ok=False, objects=[], goal=[], order=[], ambiguity="",
                              problems=["E_BUDGET: no LLM call left for the plan"], raw=None)
        rec = self._ask(text, [agent_png, *crops], "plan")
        r1 = _plan_from_rec(rec, registry, classes)
        e1 = _errors(r1.problems)
        if not e1:
            return r1
        tried = [r1]
        e2 = None
        if self._can_call():
            rec2 = self._ask(prompts.repair_request(text, _prev_reply(rec), e1), [agent_png], "plan_repair")
            r2 = _plan_from_rec(rec2, registry, classes)
            e2 = _errors(r2.problems)
            if not e2:
                self.receipts.add("plan_invalid", problems=e1, repaired=True, partial=False)
                return r2
            tried.append(r2)
        # second failure: the valid atoms of the better reply (more valid atoms, then fewer errors, then the repair)
        best = max(enumerate(tried), key=lambda t: (len(t[1].goal), -len(_errors(t[1].problems)), t[0]))[1]
        partial = bool(best.goal)
        self.receipts.add("plan_invalid", problems=e1, repaired=False, partial=partial, repair_problems=e2)
        return dataclasses.replace(best, ok=partial)

    def query(self, qtype: str, registry: Registry, atoms: list[GoalAtom], steps: list[Step], history: list[dict],
              images: list[bytes], extra: QueryExtra) -> QueryAnswer | None:
        """query: GOAL STATUS rows from atoms and the Attempts of the steps with step.atom == i, history =
        receipts.tail(10) -> parse_query; one repair call on problems (plan_invalid with qtype), then None."""
        if qtype not in prompts.ALLOWED_ANSWERS:
            raise ValueError(f"unknown query type {qtype!r}")
        self.last_warnings = []
        if self.queries_left <= 0:
            return None
        self.queries_asked += 1
        classes = config.classes()
        text = prompts.query_request(qtype, registry.table_rows(), atoms_status(atoms, steps), history, extra)
        rec = self._ask(text, images, f"query:{qtype}")
        notes: list[str] = []
        ans, probs = _check_query(rec.get("parsed"), qtype, registry, classes, atoms, rec, notes)
        if not probs:
            self.last_warnings = notes
            return ans
        ans2, probs2 = None, None
        if self._can_call():
            rec2 = self._ask(prompts.repair_request(text, _prev_reply(rec), probs), list(images[:1]),
                             f"query:{qtype}:repair")
            notes = []
            ans2, probs2 = _check_query(rec2.get("parsed"), qtype, registry, classes, atoms, rec2, notes)
            if ans2 is not None:
                self.last_warnings = notes
        self.receipts.add("plan_invalid", qtype=qtype, problems=probs, repaired=ans2 is not None, partial=False,
                          repair_problems=probs2)
        return ans2


# ------------------------------------------------------------------------------------------------ GOAL STATUS rows

def atom_text(a: GoalAtom) -> str:
    """Planner-vocabulary rendering of a GoalAtom, e.g. "In(#3, #9 top_drawer)", "OnRegion(#4, front of #8)"."""
    t = a.target
    tgt = f"{t.rel} of #{t.ref}" if t.rel is not None else f"#{t.id}" + (f" {t.part}" if t.part else "")
    args = ([f"#{a.obj}"] if a.obj is not None else []) + [tgt]
    s = f"{_KIND_PRED.get(a.kind, _ev(a.kind))}({', '.join(args)})" + (f" manner={a.manner}" if a.manner else "")
    return s if a.source == "planner" else f"{s} [{a.source}]"


def _ev(x) -> str:
    return str(x.value) if isinstance(x, enum.Enum) else str(x)


def _verdict_text(v) -> str | None:
    if v is None:
        return None
    s = _ev(v.value)
    if v.margin is not None:
        s += f" ({v.margin:+.3f}" + (f" / {v.tol:.3f})" if v.tol is not None else ")")
    return s + (" at_limit" if v.at_limit else "")


def atoms_status(atoms: list[GoalAtom], steps: list[Step]) -> list[dict]:
    """GOAL STATUS rows (internal to J): one per atom i with the atom text, status, verdict and the attempts
    "<method>: <fail or 'ok'>" of every Attempt of the steps with step.atom == i, in sid then attempt order."""
    att: dict[int, list[str]] = {}
    for st in sorted(steps, key=lambda s: s.sid):
        if st.atom is None:
            continue
        for a in st.attempts:
            fail = a.outcome.fail if a.outcome is not None else None
            att.setdefault(st.atom, []).append(f"{a.method}: {_ev(fail) if fail is not None else 'ok'}")
    return [{"i": a.idx, "atom": atom_text(a), "status": a.status, "verdict": _verdict_text(a.verdict),
             "attempts": att.get(a.idx, [])} for a in atoms]


# ------------------------------------------------------------------------------------------------ parsing helpers

def _errors(problems: list[str]) -> list[str]:
    return [p for p in problems if p.startswith("E_")]


def _prev_reply(rec: dict) -> str:
    return rec["text"] if rec.get("text") else f"(no reply: {rec.get('error') or 'empty'})"


def _no_json(rec: dict | None) -> str:
    if rec is not None and rec.get("error") and rec.get("parsed") is None:
        return f"E_JSON: no JSON reply ({str(rec['error'])[:120]})"
    return "E_JSON: the reply is not one JSON object"


def _plan_from_rec(rec: dict, registry: Registry, classes: dict) -> PlanResult:
    # a rec with "error" but "parsed" set is a retry that succeeded: the parsed reply counts
    r = parse_plan(rec.get("parsed"), registry, classes)
    return dataclasses.replace(r, problems=[_no_json(rec)]) if r.raw is None else r


def _as_dict(obj) -> dict | None:
    if isinstance(obj, str):
        obj = llm_mod.LLM._parse(obj)        # step 1: the first {...} of a reply text
    return obj if isinstance(obj, dict) else None


def _key(v) -> str:
    return re.sub(r"[\s_\-]+", "", v.lower()) if isinstance(v, str) else ""


def _coerce_id(v) -> int | None:
    """3 | "3" | "#3" (also 3.0, " #3 ", "id 3", {"id": 3}) -> 3; anything else -> None."""
    if isinstance(v, dict) and set(v) <= {"id", "part"} and v.get("part") is None:
        v = v.get("id")
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v >= 0 else None
    if isinstance(v, float):
        return int(v) if v.is_integer() and v >= 0 else None
    if isinstance(v, str):
        m = re.fullmatch(r"\s*(?:id\s*)?#?\s*(\d+)\s*", v, re.IGNORECASE)
        return int(m.group(1)) if m else None
    return None


def _norm_class(v, classes: dict) -> str | None:
    """A CLASSES key, case / space / underscore-insensitive, plus config.synonyms(); None if not one."""
    if not isinstance(v, str):
        return None
    t = " ".join(re.sub(r"[_\-]+", " ", v.lower()).split())
    keys = {k.replace("_", " "): k for k in classes}
    keys[prompts.OTHER_CLASS] = prompts.OTHER_CLASS
    syn = config.synonyms()
    for cand in (t, re.sub(r"\s+\d+$", "", t), re.sub(r"^(the|a|an)\s+", "", t)):
        if cand in keys:
            return keys[cand]
        if cand in syn and syn[cand] in classes:
            return syn[cand]
    return None


def _fixture_kind(cls: str, classes: dict) -> str | None:
    c = classes.get(cls)
    return None if c is None else c.fixture_kind


def _norm_part(p, fk: str | None) -> str | None:
    """Canonical part spelling: "top drawer" -> "top_drawer", "cook region" / "stove top" -> "burner",
    "inside" -> "interior", "back" -> "back_compartment"; LIBERO region names of the demonstration block map the same way."""
    if p is None:
        return None
    s = re.sub(r"[^a-z0-9]+", "_", str(p).lower()).strip("_")
    if s in ("", "none", "null"):
        return None
    m = re.fullmatch(r"[a-z_]+?_\d+_(.+)", s)            # "white_cabinet_1_bottom_region" -> "bottom_region"
    s = re.sub(r"^the_", "", m.group(1) if m else s)
    s = _PART_ALIAS.get(s, s)
    m = re.fullmatch(r"(top|middle|bottom)_(drawer|layer)(_.*)?", s)
    if m:
        return f"{m.group(1)}_drawer"
    if re.fullmatch(r"top_of(_.*)?", s):
        return "top"
    if s in ("top_region", "middle_region", "bottom_region"):
        if fk == "cabinet":                               # LIBERO: <cab>_top_region is the top DRAWER
            return s.replace("_region", "_drawer")
        if fk == "rack" and s == "top_region":
            return "top"
    return s


def _norm_rel(v) -> str | None:
    if not isinstance(v, str):
        return None
    k = _key(v)
    if k in RELS or k in _REL_ALIAS:
        return _REL_ALIAS.get(k, k)
    hits = {_REL_ALIAS.get(w, w) for w in re.split(r"[^a-z]+", v.lower()) if w in RELS or w in _REL_ALIAS}
    return hits.pop() if len(hits) == 1 else None


def _id_map(registry: Registry) -> dict[int, int]:
    """Scene ID -> live ID: the registered IDs, plus the merged-away aliases the scene table still shows."""
    out = {i: i for i in registry.ids()}
    for i in list(out):
        out.update({a: i for a in getattr(registry.get(i), "aliases", ()) if a not in out})
    return out


def _rid(v, idmap: dict[int, int]) -> int | None:
    i = _coerce_id(v)
    return None if i is None else idmap.get(i)


def _goal_ids(goal: list, idmap: dict[int, int]) -> set[int]:
    """The live scene IDs the atoms of a reply name (obj, target id, ref)."""
    out: set[int] = set()
    for a in goal:
        if not isinstance(a, dict):
            continue
        t = a.get("target")
        vals = [a.get("obj", a.get("object")), a.get("ref")]
        vals += [t.get("id"), t.get("ref")] if isinstance(t, dict) else [t]
        out |= {i for i in (_rid(v, idmap) for v in vals) if i is not None}
    return out


def _compat(pred: str, fk: str | None, part: str | None) -> tuple[bool, str | None, str]:
    """(ok, part to output, why not) of (pred, target fixture kind, part)."""
    if pred in ("On", "In"):
        if fk is None:                                    # ON_OBJECT: a movable target has no part (goals: E_PART)
            if part is None or part in _MOVABLE_PARTS:
                return True, None, ""
            return False, None, (f"part {part!r} belongs to a fixture, but the target is classed as a movable object (no "
                                 f"parts): give the fixture's ID and class, or no part")
        if fk == "cabinet":
            if part is None:                              # On a cabinet without a part -> its top surface
                return (True, "top", "") if pred == "On" else (False, None, "In a cabinet needs a <level>_drawer part")
            if part == "top" and pred == "In":
                return False, None, "In(cabinet, top): use On for the top surface or name the drawer"
            if part in _KIND_PARTS["cabinet"]:
                return True, part, ""
            return False, None, f"{part!r} is not a cabinet part"
        if fk == "caddy" and part is None:
            return False, None, "In a desk caddy needs the compartment part"
        if part is None or part in _KIND_PARTS.get(fk, ()):
            return True, part, ""
        return False, None, f"{part!r} is not a part of the {fk}"
    if pred in ("Open", "Close"):
        if fk == "cabinet":
            ok = part in _DRAWERS
            return ok, part, "" if ok else "Open/Close a cabinet needs a <level>_drawer part"
        if fk == "microwave":
            ok = part is None or part in _KIND_PARTS["microwave"]
            return ok, part, "" if ok else f"{part!r} is not a microwave part"
        return False, None, f"Open/Close needs a cabinet drawer or the microwave, not a {fk or 'movable object'}"
    if pred in ("TurnOn", "TurnOff"):
        if fk == "stove":
            ok = part is None or part in _KIND_PARTS["stove"]
            return ok, part, "" if ok else f"{part!r} is not a stove part"
        return False, None, f"{pred} needs the stove, not a {fk or 'movable object'}"
    return False, None, f"unexpected predicate {pred}"


def _manner(a: dict) -> str | None:
    return "push" if _key(a.get("manner")) in ("push", "pushing", "slide", "sliding") else None


def _parse_goal(goal: list, idmap: dict[int, int], cls_of: dict[int, str], classes: dict
                ) -> tuple[list[ParsedAtom], list[str]]:
    """Canonical ParsedAtoms of the atoms WITHOUT problems (reply positions kept) and the problems. An atom
    naming an ID that is missing from cls_of is dropped without a problem of its own: the caller reported that ID
    (E_OBJ_MISSING / E_CLASS)."""
    problems: list[str] = []
    parsed: list[ParsedAtom] = []
    for i, a in enumerate(goal):
        atom, why = _parse_atom(i, a, idmap, cls_of, classes)
        if why:
            problems.append(why)
        elif atom is not None:
            parsed.append(atom)
    seen: dict[int, int] = {}
    keep: list[ParsedAtom] = []
    for a in parsed:                                       # the same object in two transport atoms: the later ones dropped
        if a["obj"] is not None:
            if a["obj"] in seen:
                problems.append(f"E_DUP_OBJ {a['pos']}: object #{a['obj']} is already moved by atom {seen[a['obj']]}")
                continue
            seen[a["obj"]] = a["pos"]
        keep.append(a)
    return keep, problems


def _parse_atom(i: int, a, idmap: dict[int, int], cls_of: dict[int, str], classes: dict) -> tuple[ParsedAtom | None, str]:
    """(atom or None, "" | the problem) of goal entry i; (None, "") = dropped for an ID problem reported elsewhere."""
    if not isinstance(a, dict):
        return None, f"E_PRED {i}: the atom is not a JSON object"
    pred = _PRED.get(_key(a.get("pred")))
    if pred is None:
        return None, f"E_PRED {i}: unknown predicate {str(a.get('pred'))[:40]!r}"
    named = True
    obj = None
    if pred in TRANSPORT_PREDS:
        obj = _rid(a.get("obj", a.get("object")), idmap)
        if obj is None:
            return None, f"E_OBJ {i}: {pred} needs the ID of a movable object as obj"
        if obj not in cls_of:
            named = False
        elif _fixture_kind(cls_of[obj], classes) is not None:
            return None, f"E_OBJ {i}: #{obj} ({cls_of[obj]}) is a fixture, not a movable object"
    t = a.get("target")
    if t is None and pred == "OnRegion" and ("rel" in a or "ref" in a):
        t = {"rel": a.get("rel"), "ref": a.get("ref")}
    if t is None and pred in FIXTURE_PREDS:
        t = a.get("obj", a.get("object"))                 # Open(target) written with the fixture as obj
    if isinstance(t, dict) and ("rel" in t or "ref" in t):
        if pred != "OnRegion":
            return None, f"E_INCOMPATIBLE {i}: {pred} takes an ID target, not a table zone"
        rel, ref = _norm_rel(t.get("rel")), _rid(t.get("ref"), idmap)
        if rel is None or ref is None or ref == obj:
            return None, f"E_REL {i}: OnRegion needs rel in {list(RELS)} and the ID of another scene object as ref"
        if not named or ref not in cls_of:
            return None, ""
        return ParsedAtom(pos=i, pred=pred, obj=obj, target={"rel": rel, "ref": ref}, manner=_manner(a)), ""
    raw_tid = _coerce_id(t.get("id") if isinstance(t, dict) else t)
    if raw_tid is None:
        return None, f'E_TARGET {i}: target must be an ID, {{"id": ID, "part": ...}} or {{"rel": ..., "ref": ID}}'
    tid = idmap.get(raw_tid)
    if tid is None:
        return None, f"E_TARGET {i}: target #{raw_tid} is not a scene ID"
    if pred == "OnRegion":
        return None, f'E_INCOMPATIBLE {i}: OnRegion needs a {{"rel": ..., "ref": ID}} target'
    if tid == obj:
        return None, f"E_TARGET {i}: the target is the object itself"
    if not named or tid not in cls_of:
        return None, ""
    fk = _fixture_kind(cls_of[tid], classes)
    ok, part, why = _compat(pred, fk, _norm_part(t.get("part") if isinstance(t, dict) else None, fk))
    if not ok:
        return None, f"E_INCOMPATIBLE {i}: {pred} with #{tid} ({cls_of[tid]}): {why}"
    return ParsedAtom(pos=i, pred=pred, obj=obj, target={"id": tid, "part": part}, manner=_manner(a)), ""


def _parse_order(order, n: int) -> tuple[list[int], str | None]:
    """Planner positions: a permutation of range(n) [E_ORDER]; missing -> identity."""
    if order is None:
        return list(range(n)), None
    out = [_coerce_id(p) for p in order] if isinstance(order, list) else None
    if out is None or sorted(-1 if x is None else x for x in out) != list(range(n)):
        return list(range(n)), f"E_ORDER: order must list every goal index 0..{n - 1} exactly once"
    return out, None


def _parse_objects(objs, idmap: dict[int, int], classes: dict) -> tuple[dict[int, tuple[str | None, str, object]], list[str]]:
    """id -> (class key or None, name, raw class) for the reply's objects of scene IDs; warnings for unknown IDs."""
    if isinstance(objs, dict):                            # {"3": {"class": ..., "name": ...}} or {"3": "plate"}
        objs = [{"id": k, **v} if isinstance(v, dict) else {"id": k, "class": v} for k, v in objs.items()]
    named: dict[int, tuple[str | None, str, object]] = {}
    warnings: list[str] = []
    for o in objs if isinstance(objs, list) else []:
        if not isinstance(o, dict):
            continue
        i = _rid(o.get("id"), idmap)
        if i is None:
            warnings.append(f"W_UNKNOWN_ID {str(o.get('id'))[:20]!r}: not a scene ID, dropped")
            continue
        raw = o.get("class", o.get("cls"))
        cls = _norm_class(raw, classes)
        if i not in named or (named[i][0] is None and cls is not None):
            named[i] = (cls, " ".join(str(o.get("name") or "").split())[:_NAME_MAX], raw)
    return named, warnings


def parse_plan(obj, registry: Registry, classes: dict) -> PlanResult:
    """Validate a plan reply (problem codes E_*): objects as NamedObjects (synonyms via config.synonyms()),
    goal as canonical ParsedAtoms with their reply positions, order as a permutation of positions (identity if absent)."""
    d = _as_dict(obj)
    if d is None:
        return PlanResult(ok=False, objects=[], goal=[], order=[], ambiguity="", problems=[_no_json(None)], raw=None)
    ids = list(registry.ids())
    idmap = _id_map(registry)
    named, warnings = _parse_objects(d.get("objects"), idmap, classes)
    goal = d.get("goal")
    problems: list[str] = []
    if not isinstance(goal, list) or not goal:
        problems.append("E_GOAL_EMPTY: the goal must list at least one atom")
        goal = []
    referenced = _goal_ids(goal, idmap)
    missing = sorted(i for i in referenced if i not in named)
    if missing:
        problems.append(f"E_OBJ_MISSING {missing}: goal IDs without an entry in objects")
    problems += [f"E_CLASS {i}: {str(named[i][2])[:40]!r} is not one of CLASSES" for i in sorted(referenced)
                 if i in named and named[i][0] is None]
    cls_of = {i: c for i, (c, _n, _r) in named.items() if c is not None}
    atoms, aprobs = _parse_goal(goal, idmap, cls_of, classes)
    problems += aprobs
    order, oprob = _parse_order(d.get("order"), len(goal))
    if oprob:
        problems.append(oprob)
    kept = {a["pos"] for a in atoms}
    objects: list[NamedObject] = []
    for i in ids:
        cls, name, raw = named.get(i, (None, "", None))
        if cls is None and i not in referenced:          # a non-goal ID: a warning, class "other"
            warnings.append(f"W_OBJ_MISSING {i}: not in objects, class other" if i not in named
                            else f"W_CLASS {i}: {str(raw)[:40]!r} is not one of CLASSES, class other")
        objects.append(NamedObject(id=i, cls=cls or prompts.OTHER_CLASS, name=name))
    return PlanResult(ok=not problems, objects=objects, goal=atoms, order=[p for p in order if p in kept],
                      ambiguity=" ".join(str(d.get("ambiguity") or "").split()), problems=problems + warnings, raw=d)


# ------------------------------------------------------------------------------------------------ queries

def _parse_relabel(v, idmap: dict[int, int], classes: dict) -> tuple[list[NamedObject], list[str]]:
    items = [v] if isinstance(v, dict) else v if isinstance(v, list) else []
    out: list[NamedObject] = []
    problems: list[str] = []
    for o in items:
        i = _rid(o.get("id"), idmap) if isinstance(o, dict) else None
        if i is None:
            problems.append(f"E_RELABEL: {str(o)[:60]!r} needs an existing ID")
            continue
        cls = _norm_class(o.get("class", o.get("cls")), classes)
        if cls is None:
            problems.append(f"E_CLASS {i}: {str(o.get('class'))[:40]!r} is not one of CLASSES")
            continue
        out.append(NamedObject(id=i, cls=cls, name=" ".join(str(o.get("name") or "").split())[:_NAME_MAX]))
    if not items:
        problems.append('E_RELABEL: relabel needs at least one {"id", "class", "name"} entry')
    return out, problems


def _parse_same_as(v, idmap: dict[int, int]) -> tuple[dict[int, int], list[str]]:
    if isinstance(v, dict):
        pairs = list(v.items())
    elif isinstance(v, list):
        pairs = [tuple(p) for p in v if isinstance(p, (list, tuple)) and len(p) == 2]
    else:
        pairs = []
    out: dict[int, int] = {}
    problems: list[str] = []
    for a, b in pairs:
        new, old = _rid(a, idmap), _rid(b, idmap)
        if new is None or old is None or new == old:
            problems.append(f"E_SAME_AS: {str(a)[:20]!r} -> {str(b)[:20]!r} needs two different existing IDs")
            continue
        out[new] = old
    if not pairs:
        problems.append('E_SAME_AS: same_as needs at least one {"<new ID>": <old ID>} pair')
    return out, problems


def _parse_skip(v, atoms: list[GoalAtom]) -> tuple[int | None, list[str]]:
    a = _coerce_id(v)
    if a is None or a >= len(atoms):
        return None, [f"E_ATOM: skip_atom needs \"atom\" = a GOAL STATUS index 0..{len(atoms) - 1}, got {str(v)[:20]!r}"]
    if atoms[a].source == "precondition":
        return None, [f"E_ATOM: atom {a} is a harness precondition, not a goal atom"]
    if atoms[a].status in _CLOSED:
        return None, [f"E_ATOM: atom {a} is already {atoms[a].status}"]
    return a, []


_PART_KINDS = (PredKind.IN_DRAWER, PredKind.ON_CAB_TOP, PredKind.OPEN_DRAWER, PredKind.CLOSE_DRAWER)   # part tells places apart
_REVISE_PENDING = ("revise_goal needs the atoms that replace the pending ones (atoms already done stay done: do not repeat "
                   "them, and do not move their objects again)")
_REVISE_ALL = "revise_goal needs the complete new goal (it replaces every atom, done ones included)"


def _same_place(pa: ParsedAtom, a: GoalAtom) -> bool:
    """The parsed atom names the GoalAtom's target: same zone, or same target ID and, for the cabinet kinds, the same part
    (the other kinds have one canonical part per target)."""
    t, g = pa["target"], a.target
    if "rel" in t:
        return g.rel == t["rel"] and g.ref == t["ref"]
    return g.id == t.get("id") and (a.kind not in _PART_KINDS or g.part == t.get("part"))


def _closed_filter(goal: list[ParsedAtom], atoms: list[GoalAtom], qtype: str
                   ) -> tuple[list[ParsedAtom], list[str], list[str]]:
    """no_method / identity: a revise_goal replaces only the pending atoms, closed atoms stay closed. An atom that
    restates a closed atom is dropped (W_CLOSED note); a transport atom that moves the object of a closed transport atom
    elsewhere is E_DUP_OBJ (the plan's same-obj rule over closed + revised atoms). -> (kept atoms, errors, notes)"""
    closed = [a for a in atoms if a.status in _CLOSED]
    keep: list[ParsedAtom] = []
    errors: list[str] = []
    notes: list[str] = []
    for pa in goal:
        if pa["obj"] is not None:
            hit = next((a for a in closed if a.kind in TRANSPORT_KINDS and a.obj == pa["obj"]), None)
        else:
            hit = next((a for a in closed if a.obj is None and _KIND_PRED.get(a.kind) == pa["pred"]
                        and _same_place(pa, a)), None)
        if hit is None:
            keep.append(pa)
        elif pa["obj"] is None or _same_place(pa, hit):
            notes.append(f"W_CLOSED {pa['pos']}: restates atom {hit.idx} {atom_text(hit)} ({hit.status}); dropped, closed "
                         f"atoms stay closed")
        else:
            errors.append(f"E_DUP_OBJ {pa['pos']}: object #{pa['obj']} was already placed by atom {hit.idx} "
                          f"{atom_text(hit)} ({hit.status}); a {qtype} revise_goal keeps the done atoms, so list only "
                          f"the atoms that replace the pending ones")
    return keep, errors, notes


def _check_query(obj, qtype: str, registry: Registry, classes: dict, atoms: list[GoalAtom], rec: dict | None = None,
                 notes: list[str] | None = None) -> tuple[QueryAnswer | None, list[str]]:
    """parse_query with its problem list (the Planner repairs and logs it); the W_* notes of an accepted reply are
    appended to `notes`."""
    allowed = prompts.ALLOWED_ANSWERS.get(qtype)
    if allowed is None:
        raise ValueError(f"unknown query type {qtype!r}")
    d = _as_dict(obj)
    if d is None:
        return None, [_no_json(rec)]
    ans = re.sub(r"[\s\-]+", "_", str(d.get("answer") or "").strip().lower())
    if ans not in allowed:
        return None, [f"E_ANSWER: {str(d.get('answer'))[:40]!r} is not one of {list(allowed)}"]
    idmap = _id_map(registry)
    problems: list[str] = []
    goal = order = None
    relabel: list[NamedObject] = []
    same_as: dict[int, int] = {}
    atom = None
    warnings: list[str] = []
    if ans == "revise_goal":
        keep_closed = qtype != "contradiction"            # only contradiction replaces the closed atoms
        g = d.get("goal")
        if not isinstance(g, list) or not g:
            problems.append("E_GOAL_EMPTY: " + (_REVISE_PENDING if keep_closed else _REVISE_ALL))
            g = []
        valid = set(classes) | {prompts.OTHER_CLASS}
        cls_of: dict[int, str] = {}
        for i in sorted(_goal_ids(g, idmap)):
            c = registry.get(i).cls
            if c in valid:
                cls_of[i] = c
            else:                                         # a provisional ID: named only by a relabel / same_as answer
                problems.append(f"E_CLASS {i}: #{i} has no class ({c}); it cannot be a goal object")
        goal, gp = _parse_goal(g, idmap, cls_of, classes)
        order, op = _parse_order(d.get("order"), len(g))
        problems += gp + ([op] if op else [])
        if keep_closed and goal:
            goal, cp, warnings = _closed_filter(goal, atoms, qtype)
            problems += cp
            if not goal and not problems:
                problems.append("E_GOAL_EMPTY: every atom restates a done atom; " + _REVISE_PENDING)
        kept = {a["pos"] for a in goal}
        order = [p for p in order if p in kept]           # positions of the kept atoms, as PlanResult.order
    elif ans == "relabel":
        relabel, problems = _parse_relabel(d.get("relabel"), idmap, classes)
    elif ans == "same_as":
        same_as, problems = _parse_same_as(d.get("same_as"), idmap)
    elif ans == "skip_atom":
        atom, problems = _parse_skip(d.get("atom"), atoms)
    if problems:
        return None, problems
    if notes is not None:
        notes.extend(warnings)
    return QueryAnswer(answer=ans, goal=goal, order=order, relabel=relabel, same_as=same_as,
                       reason=" ".join(str(d.get("reason") or "").split()), raw=d, atom=atom), []


def parse_query(obj, qtype: str, registry: Registry, classes: dict, atoms: list[GoalAtom]) -> QueryAnswer | None:
    """Validate a query reply: answer in the qtype's allowed set [E_ANSWER], revise_goal like a plan goal (for
    no_method / identity without the closed atoms: a restated one is dropped, moving its object again is E_DUP_OBJ), relabel
    classes, same_as IDs, skip_atom "atom" range / source / status [E_ATOM] into QueryAnswer.atom. None when the
    reply has a problem (the Planner gets the problem list from _check_query for its repair call)."""
    return _check_query(obj, qtype, registry, classes, atoms)[0]
