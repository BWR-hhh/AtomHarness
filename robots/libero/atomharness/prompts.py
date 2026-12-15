"""Planner prompt texts: the SYSTEM prefix, the plan / query / repair templates and their renderers.

Harness-authored text never contains a VLA prompt (coarse labels and the generic label template); the
INSTRUCTION line is passed through verbatim. Templates are str.format strings: the spec's <...> placeholders are fields,
literal braces doubled. No DEMONSTRATION block, no memory notes, no suite / task wording, no LIBERO phrase list;
no "contradiction" query (it was driven by the env success flag).
"""
from __future__ import annotations

import enum
import json
import re
from functools import lru_cache
from typing import TYPE_CHECKING

from robots.libero.atomharness import config

if TYPE_CHECKING:
    from robots.libero.atomharness.schema import QueryExtra, TableRow

SYSTEM = """You are the semantic planner of a robot manipulation harness (LIBERO tabletop, one Franka arm). You never move the robot
and you never name skills or motions. The harness has scanned the scene and numbered every object it found (IDs). You
(1) say what each numbered object is, (2) write the task GOAL as predicates over these IDs, (3) give the order in which the
harness should achieve the goal atoms. The harness decides how to execute each atom and checks it itself. Reply with one
strict JSON object, nothing else.

PREDICATES (the goal is the conjunction of its atoms):
  On(obj, target)        obj ends resting on target. target: an object ID (plate, bowl, box, ...), or
                         {"id": <stove>, "part": "burner"}, {"id": <cabinet>, "part": "top"}, {"id": <wine rack>, "part": "top"}
  In(obj, target)        obj ends inside target. target: a basket ID, {"id": <cabinet>, "part": "top_drawer"|"middle_drawer"|
                         "bottom_drawer"}, {"id": <microwave>, "part": "interior"}, {"id": <desk caddy>, "part": "back_compartment"}
  OnRegion(obj, {"rel": "front"|"behind"|"left"|"right", "ref": <ID>})   obj ends on the table beside ref; for "rel" copy
                         the instruction's own word ("front of the stove" -> "front"); the harness resolves the frame
  Open(target), Close(target)      target: {"id": <cabinet>, "part": "<level>_drawer"} or {"id": <microwave>}
  TurnOn(target), TurnOff(target)  target: {"id": <stove>}
  Optional on any atom: "manner": "push" when the instruction says push or slide.
For plates and bowls, "in" and "on" mean the same (use either). A cabinet has a top surface (part "top") and drawers ordered
by height (parts "top_drawer", "middle_drawer", "bottom_drawer"); map the instruction's wording onto these parts.
List only what the instruction asks for. The harness adds prerequisites (e.g. opening a drawer before putting something in
it) and keeps fixture states the instruction does not mention.

IDENTITY: when several objects share a class, pick the ID the instruction's description singles out (spatial relations,
colour, label, "left"/"right"). The agent image is taken from the far side of the table facing the robot: the robot is at the
TOP of the image, image right = the robot's left (world +y), image bottom = toward the camera (world +x). Instructions are not
consistent about whose left/right they mean; decide from the wording and the scene, and state your reading in
"ambiguity"."""

# plan request (user message; images: annotated agent image 768 px + one 224 px crop per ID in ID order)
PLAN_REQUEST = """INSTRUCTION: {task_language}
SCENE (IDs from the scan; metres, world frame: +x toward the camera, +y = robot's left = image right, z up; table top z = {table_z})
id | size w x d x h (cm) | position x, y, top z | stands on | notes
{rows}
Image 1: agent camera with ID labels. Images 2..: close-ups, one per ID in this order: [{ids}].
Reply with JSON:
{{"objects": [{{"id": <ID>, "class": "<one of CLASSES>", "name": "<short phrase>"}}, ... exactly one per ID ...],
 "goal": [{{"pred": "On|In|OnRegion|Open|Close|TurnOn|TurnOff", "obj": <ID or null>, "target": <ID | {{"id": <ID>, "part": "..."}} | {{"rel": "...", "ref": <ID>}}>, "manner": "push" (optional)}}, ...],
 "order": [<goal index>, ... each index exactly once],
 "ambiguity": "<one sentence, or 'none'>"}}"""

# query request (images: fresh annotated agent image + the crops of extra["ids"])
QUERY_REQUEST = """QUESTION ({qtype}): {question}
CURRENT SCENE: id | class | name | position x, y, top z | stands on | status (resting/held/in_fixture/lost)
{scene_rows}
GOAL STATUS: i | atom | status | verdict (margin / tol) | attempts (method: fail ...)
{goal_rows}
RECENT EVENTS: {events}
Images: 1 = agent camera now with ID labels; 2.. = close-ups of [{ids}].
Allowed answers: {allowed}. Reply with JSON:
{{"answer": "<one allowed answer>", "goal": [... same schema as the plan ...], "order": [...],
 "relabel": [{{"id": <ID>, "class": "<class>", "name": "<phrase>"}}], "same_as": {{"<new ID>": <old ID>}},
 "atom": <the GOAL STATUS index i, skip_atom only>, "reason": "<one sentence>"}}"""

# repair (single-turn ask: the original request text, the previous reply, then the problem block; images: agent image only)
REPAIR_REQUEST = """{original_request}
PREVIOUS REPLY: {previous_reply}
Your reply had these problems: {problems}. Reply again with the complete corrected JSON object (same schema), nothing else."""

ALLOWED_ANSWERS = {"lost": ("same_as", "skip_atom", "give_up"), "no_method": ("revise_goal", "skip_atom", "give_up"),
                   "identity": ("relabel", "revise_goal", "continue")}   # qtype -> allowed answers (no contradiction)

# headers of the blocks appended to SYSTEM by prefix(), in this order
_CLASSES_HEAD = "CLASSES (choose one per ID):"
_INSTRUCTION_HEAD = "YOUR INSTRUCTION: "


# CLASSES block order (similar objects together); classes not listed follow in dict order, then "other"
_CLASS_ORDER = ("akita_black_bowl", "plate", "glazed_rim_porcelain_ramekin", "porcelain_mug", "white_yellow_mug",
                "red_coffee_mug", "wine_bottle", "black_book", "chefmate_8_frypan", "moka_pot", "alphabet_soup", "tomato_sauce",
                "bbq_sauce", "ketchup", "salad_dressing", "milk", "orange_juice", "butter", "cream_cheese", "chocolate_pudding",
                "cookies", "basket", "desk_caddy", "wine_rack", "wooden_cabinet", "white_cabinet", "flat_stove", "microwave")
OTHER_CLASS = "other"
_OTHER_DESC = "anything else (name it)"

# receipt fields shown in the RECENT EVENTS one-liners, in this order (labels / contracts / traces are never shown)
_EVENT_KEYS = ("sid", "atom", "kind", "obj", "target", "op", "origin", "method", "rung", "variant_name", "applicable", "name",
               "chunks", "stop", "stopped_by", "fail", "decision", "value", "margin", "tol", "at_limit", "verdict", "held",
               "inserted", "key", "new_ids", "ambiguous", "qtype", "answer", "action", "what", "used", "limit",
               "ok", "err_m", "reason", "problems")   # never "terminated" (the planner never sees the success flag)
_SKILL_MARK = "[skill]"


def _desc(c) -> str:
    return c["description"] if isinstance(c, dict) else c.description


def prefix(task_language: str, classes: dict) -> str:
    """SYSTEM, then CLASSES (one "<key>: <description>" line per class) and YOUR INSTRUCTION (verbatim), in this order (all
    cacheable). The same text for every cell of every suite (no demonstration block, no suite switch)."""
    keys = [k for k in _CLASS_ORDER if k in classes] + [k for k in classes if k not in _CLASS_ORDER and k != OTHER_CLASS]
    lines = [f"{k}: {_desc(classes[k])}" for k in keys]
    lines.append(f"{OTHER_CLASS}: {_desc(classes[OTHER_CLASS]) if OTHER_CLASS in classes else _OTHER_DESC}")
    blocks = [SYSTEM, _CLASSES_HEAD + "\n" + "\n".join(lines), _INSTRUCTION_HEAD + task_language]
    return "\n\n".join(blocks)


def _num(v, nd: int = 2) -> str:
    if v is None:
        return "?"
    s = f"{float(v):.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0.0 else s


def _stands(r: dict) -> str:
    return "-" if r.get("stands_on") is None else f"#{r['stands_on']}"


def _pos(r: dict) -> str:
    xyz = list(r.get("xyz") or [None, None, None])
    return f"{_num(xyz[0])}, {_num(xyz[1])}, {_num(r.get('top_z'))}"


def _plan_row(r: dict) -> str:
    # "3 | 11 x 11 x 5 | 0.07, 0.03, 1.13 | #5 | "
    size = " x ".join(_num(v, 0) for v in (r.get("size_cm") or [None, None, None]))
    return f"{r['id']} | {size} | {_pos(r)} | {_stands(r)} | {r.get('notes', '')}"


def plan_request(rows: list[TableRow], ids: list[int], table_z: float, task_language: str) -> str:
    """PLAN_REQUEST rendered with the instruction, table_z, one scene-table line per TableRow and the crop ID order."""
    return PLAN_REQUEST.format(task_language=task_language, table_z=_num(table_z, 3),
                               rows="\n".join(_plan_row(r) for r in rows), ids=", ".join(str(i) for i in ids))


def _scene_row(r: dict) -> str:
    notes = f" ({r['notes']})" if r.get("notes") else ""
    return (f"{r['id']} | {r.get('cls') or 'unknown'} | {r.get('name') or '-'} | {_pos(r)} | {_stands(r)} | "
            f"{r.get('status', '?')}{notes}")


def _goal_row(a: dict) -> str:
    att = "; ".join(a.get("attempts") or []) or "-"
    return f"{a['i']} | {a.get('atom', '?')} | {a.get('status', '?')} | {a.get('verdict') or '-'} | {att}"


def _val(v) -> str:
    if isinstance(v, enum.Enum):
        v = v.value
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return _num(v, 3)
    if isinstance(v, dict):
        v = {k: x for k, x in v.items() if x is not None}
    if isinstance(v, (dict, list, tuple)):
        s = json.dumps(v, default=str, separators=(",", ":"))
    else:
        s = str(v)
    return s if len(s) <= 60 else s[:57] + "..."


def _event_line(r: dict) -> str:
    """One compact line of a receipt dict (layout): [env_step] event key=value ... (whitelisted keys only)."""
    parts = [f"[{r.get('env_step', '-')}]", str(r.get("event", "?"))]
    parts += [f"{k}={_val(r[k])}" for k in _EVENT_KEYS if k in r]
    line = " ".join(parts)
    return line if len(line) <= 200 else line[:197] + "..."


@lru_cache(maxsize=1)
def _skill_re() -> re.Pattern:
    # every VLA prompt the execution layer can send: the coarse labels (labels.json; stand-ins are labels too) and the
    # generic label template of every class without a grasp label (rung 4). Longest first, so a label is replaced whole.
    phrases = set(config.labels()["labels"])
    phrases |= {t for c in config.classes().values() if c.grasp_label is None for t in [config.template_label(c)] if t}
    return re.compile("|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True)), re.IGNORECASE)


def _scrub(text: str) -> str:
    """Harness-authored text with every skill label replaced by "[skill]" (the vocabulary never reaches the planner)."""
    return _skill_re().sub(_SKILL_MARK, text)


def query_request(qtype: str, rows: list[TableRow], atoms_status: list[dict], history: list[dict], extra: QueryExtra) -> str:
    """QUERY_REQUEST rendered with extra["event"], the CURRENT SCENE rows, the GOAL STATUS rows (atoms_status, built by
    planner.py), one-line renderings of history (Receipts.tail(10)), the crop IDs extra["ids"] and ALLOWED_ANSWERS[qtype]."""
    if qtype not in ALLOWED_ANSWERS:
        raise ValueError(f"unknown query type {qtype!r} ({sorted(ALLOWED_ANSWERS)})")
    events = "\n" + "\n".join(_event_line(r) for r in history) if history else "none"
    text = QUERY_REQUEST.format(qtype=qtype, question=extra.get("event", ""),
                                scene_rows="\n".join(_scene_row(r) for r in rows),
                                goal_rows="\n".join(_goal_row(a) for a in atoms_status) or "(no goal atoms)",
                                events=events, ids=", ".join(str(i) for i in extra.get("ids", [])),
                                allowed=", ".join(ALLOWED_ANSWERS[qtype]))
    # the whole query text is harness-authored (no instruction, no demonstration): scrub it
    return _scrub(text.replace("RECENT EVENTS: \n", "RECENT EVENTS:\n", 1))


def repair_request(original_request: str, previous_reply: str, problems: list[str]) -> str:
    """REPAIR_REQUEST: the original request text, PREVIOUS REPLY + the previous reply text (or "(no reply: <error>)"), then
    the problem block with the codes and their details."""
    # the original request and the planner's own reply go back verbatim; only the problem block is harness-authored
    return REPAIR_REQUEST.format(original_request=original_request, previous_reply=previous_reply or "(no reply)",
                                 problems=_scrub("; ".join(problems)) or "(none)")
