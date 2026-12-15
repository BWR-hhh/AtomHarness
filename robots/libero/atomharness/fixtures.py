"""Fixture models: MEASURED part models.

No templates and no asset numbers: every part is fitted to the fixture's own RGB-D points (its scan points, plus one
dedicated look) and, where a part is small or flat, fused with a SAM3 text-prompt mask (prompts from
data/fixture_priors.json when present, else generic part nouns). Part models:
  support / top plane (highest horizontal level with area; polygon = convex hull), footprint box (min-area rectangle of the
  top), handle line (elongated cluster standing 0.6-6 cm in front of its local face plane), face plane (drawer front: the
  dominant offset along the front normal), drawer extension (face offset minus the closed reference along the normal), door
  plane + hinge (vertical plane outside the body front; hinge = the front-edge end nearest to it; closed: opposite the
  handle), burner disc (SAM3 "burner" | the darkest compact region of the top | the red glow, circle fit), knob (protrusion
  above the top | SAM3 "knob"), openings / compartments (height-map basins below a rim), rack top band (axis, cradle line).
The fixture KIND is a structural category (drawer unit, hob, hinged box, rack, tray, open container) from the planner's
class word / the requested parts (fixture_kind), never an asset. Every number below is [dd] (a design default at sensor
scale), [phys] or [robot]; a measured fixture prior (fixture_priors.json) only bounds a search, it never places a part.
The model is fitted once; afterwards refresh_part is the only producer of its PartStates. No Receipts; a failed fit
logs its gate (INFO) and, when asked (extra key "fit_fail" present), records {gate, numbers, look_id} in inst.extra.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from robots.libero.atomharness import config, geometry, perception
from robots.libero.atomharness.schema import Camera, FixtureModel, Instance, Look, PartState

if TYPE_CHECKING:
    from robots.libero.atomharness.perception import Perception

logger = logging.getLogger(__name__)   # python log only: fixtures holds no Receipts

KINDS = ("cabinet", "stove", "microwave", "rack", "caddy", "basket")
MW_REFIT_LOOKS, MW_REFIT_STABLE = 2, 0.02   # [dd] extra looks at the fitted centre; a centre that moved less is settled
# Parts a re-measure may find when the fit missed them (refresh_part on its own look): a goal that needs one gets one more
# dedicated look before its methods give up (stove knobs just outside the measured top were missed at the fit)
REMEASURABLE = {"stove": ("knob", "burner"), "microwave": ("door",)}


def remeasurable(kind: str | None, part: str | None) -> bool:
    """True when `part` of a `kind` fixture may be measured by refresh_part although the fit found none."""
    return part in REMEASURABLE.get(kind or "", ())
LEVELS = ("top", "middle", "bottom")
MIN_PTS = 30                # [dd] fewer part points -> None
CHILD_R = 0.015             # [dd] points within this of a child instance (standing on the fixture) are removed
EEF_R = 0.08                # [dd] look points within this of the eef belong to the hand
TABLE_CUT = 0.004           # [dd] points at most this above table_z are the table
LEVEL_BIN = 0.005           # [dd] z bin of the horizontal-level histogram
LEVEL_BAND = 0.006          # [dd] points within +- this of a level belong to it
CELL = 0.01                 # [dd] xy / (lateral, z) grid cell of occupancy and connectivity
TOP_MIN_AREA = 0.0025       # [dd] a support plane covers at least 25 cm^2 of 1 cm cells
GROW = 0.05                 # [dd] look points within this xy of the scan footprint join the fixture (connectivity first)
SEARCH_OUT = 0.30           # [dd] a drawer / door is searched up to this far beyond the body's front edge
HANDLE_OUT = (0.012, 0.06)  # [robot/dd] a handle stands this far in front of its face (a finger fits behind it)
HANDLE_MIN_N = 8            # [dd] points of a handle cluster
HANDLE_REL_N = 0.2          # [dd] ... and at least this fraction of the side's largest handle cluster
HANDLE_DEPTH = (0.025, 0.04)   # [dd] p10-p90 depth (along the normal) of a handle cluster: a bar, never a wall running
#                                out; the larger bound when the measured prior's orientation confirms the cluster
HANDLE_MIN_LEN = 0.025      # [dd] long side of a handle cluster (an elongated bar / loop)
HANDLE_ELONG = 1.8          # [dd] long / short side of a handle cluster in the (lateral, z) plane
HANDLE_MAX_WIDTH = 0.7      # [dd] a cluster spanning more than this x the body width is a plate edge / frame, no handle
FACE_WIN = (0.07, 0.04)     # [dd] face window around a handle: lateral half width, z half height
FACE_SPAN_WIN = 0.7         # [dd] the face behind a handle spans this x its window laterally
HANDLE_MIN_Z = 0.03         # [robot] a handle centre stands at least this above the fixture bottom (a fingertip passes
#                             under the bar)
FACE_BIN_FRAC = 0.15        # [dd] a face s-bin holds at least this fraction of the fullest bin's points ...
FACE_SPAN = 0.6             # [dd] ... and spans at least this x the side width laterally (a handle bar spans less);
#                             rows where the handle shadows its face take the face of the nearest row (FACE_FILL)
FACE_FILL = 3               # [dd] a row without a face takes the face of the nearest row within this many 1 cm rows
EXT_SIGMA = {"wrist": 0.006, "agent": 0.010, "cheap": 0.02}   # [sensor] 1-sigma of a face offset by view
VIEW_SIGMA = {"wrist": 0.006, "agent": 0.015, "cheap": 0.025}  # [sensor] 1-sigma xy of a part point by view
DOOR_MIN = 40               # [dd] door-plane points outside the body front
DOOR_MIN_ANGLE = math.radians(10.0)   # [dd] an open door's plane turns at least this from the body front
DOOR_LINE_TOL = 0.012       # [dd] RANSAC inlier distance of the door line (xy)
DOOR_HINGE_TOL = 0.06       # [dd] an open door's line reaches within this of a body corner (its hinge; the door's
#                             points within 1 cm of the body are not searched, the hinge end is a few cm in)
DOOR_GAP = 0.03             # [dd] a door is one panel: its points along the line have no gap wider than this
DOOR_MIN_ZFRAC = 0.5        # [phys/dd] a door covers its face's height: its points span at least half the body
#                             height (a mug in front of the box, joined to a corner by a line, spans less)
DOOR_FACE_SPAN = 0.6        # [dd] a door seen nearly flush covers at least this x its face's width (FACE_SPAN)
DOOR_COL_W = 0.04           # [dd] lateral bins of a flush panel (a fixed grid over the face) ...
DOOR_HINGE_COV = 0.5        # [data] ... at least this fraction of the bins on the HINGE half of the face hold panel
#                             points in at least half of its 1 cm z cells (measured on training-scene point clouds:
#                             the door's window is see-through, so its middle is sparse; the hinge stile is solid);
#                             below the bar the re-measure is unknown (None), never "open"
DOOR_MIN_WIDTH = 0.4        # [data] a re-measure takes an open-door line only when it reaches this x the face's
#                             width (from recorded re-measure point clouds); never a gate at the fit, where less of an
#                             open door may be visible
MW_TOP_OPEN = 5             # [dd] the microwave roof's occupancy is opened with a 5 x 5 cell square, so a strip
#                             narrower than 5 cm at the roof's height (the open door's top edge: its top lies within
#                             LEVEL_BAND of the roof) is not roof; the roof's short side measured on the training layouts is
#                             >= 0.25 m (classes.json microwave size_p10), far from what the opening removes
KNOB_UP = 0.010             # [dd] a knob stands at least this above the hob top
KNOB_MAX = 0.10             # [dd] a knob cluster's footprint long side is at most this (or 1.5 x the measured prior)
BURNER_R = (0.02, 0.14)     # [dd] accepted burner radius when no prior bounds it
BURNER_PRIOR_TOL = 0.30     # [dd] +- this fraction around a measured burner-radius prior
DARK_MAX_FRAC = 0.6         # [dd] burner = the dark class of the hob top's pixels (Otsu), at most this fraction of them, ...
DARK_CONTRAST = 25.0        # [dd] ... the two classes at least this many grey levels apart, ...
DARK_MIN_PX = 60            # [dd] ... in a connected component of at least this many pixels (at 512 px, scaled)
FUSE_R = 0.02               # [dd] two channels of one part agree within this (3-D)
BASIN_DEPTH = 0.015         # [dd] a basin cell lies at least this below the rim
BASIN_MIN_CELLS = 12        # [dd] a compartment / opening covers at least 12 cm^2
BACK_RIM_DZ = 0.02          # [dd] compartment walls this much lower on one side mark the tray's front
BASIN_FLOOR = 0.025         # [dd] a basin cell lies within this of the lowest cell around it (5 x 5 cells)
RACK_BAND = 0.03            # [dd] rack top band: points within this of the p98 height
INTERIOR_INSET = 0.02       # [dd] a cavity seen only from outside: the body rectangle inset by this (wall thickness)
INTERIOR_FLOOR = 0.043      # [data] ... and its floor this above the body bottom: the training-scene cavity
#                             floors measured as the LARGEST level (floor - body bottom = 0.0434)
GENERIC_PROMPTS = {"handle": "handle", "drawer": "drawer handle", "knob": "knob", "burner": "burner", "door": "door",
                   "door_handle": "door handle"}   # [dd] generic part nouns (never task words)


# ---------------------------------------------------------------------------------------------------------- priors / kind

def _fixture_priors(cls: str | None) -> dict:
    """fixture_priors.json[cls] ({} while the file / class is absent: generic prompts, live measurement only)."""
    if not cls:
        return {}
    try:
        d = config.fixture_priors()
    except Exception:  # noqa: BLE001  (config loader owned by M; a missing loader = no priors)
        return {}
    e = d.get(str(cls)) if isinstance(d, dict) else None
    return e if isinstance(e, dict) else {}


_PART_KIND = (("drawer", "cabinet"), ("burner", "stove"), ("knob", "stove"), ("door", "microwave"),
              ("compartment", "caddy"))


def fixture_kind(cls: str | None, parts=None) -> str | None:
    """Structural category of a fixture class: fixture_priors.json[cls]["kind"], else the class record's fixture_kind (config:
    the category word of the planner's class vocabulary), else from part names (requested or in the priors), else a
    category word in the class key / description; None = not a fixture."""
    fp = _fixture_priors(cls)
    if fp.get("kind") in KINDS:
        return fp["kind"]
    try:
        ci = config.classes().get(str(cls)) if cls else None
    except Exception:  # noqa: BLE001
        ci = None
    fk = getattr(ci, "fixture_kind", None)
    if fk in KINDS:
        return fk
    names = list(parts or ()) + list((fp.get("parts") or {}).keys())
    for word, kind in _PART_KIND:
        if any(word in str(p) for p in names):
            return kind
    text = f"{cls or ''} {getattr(ci, 'description', '') or ''}".lower()
    for kind in KINDS:
        if kind in text:
            return kind
    if any(str(p) == "interior" for p in names):
        return "basket"
    return None


def part_prompt(cls: str | None, part: str) -> str:
    """SAM3 text prompt of a part: fixture_priors.json[cls]["parts"][part]["prompt"], else the generic noun."""
    parts = _fixture_priors(cls).get("parts") or {}
    keys = [part] + (["door_handle"] + sorted(k for k in parts if str(k).endswith("_drawer")) if part == "handle" else [])
    for k in keys:
        fp = parts.get(k) if isinstance(parts.get(k), dict) else {}
        p = fp.get("prompt")
        if isinstance(p, str) and p.strip():
            return p.strip()
    key = "drawer" if part.endswith("_drawer") else part
    return GENERIC_PROMPTS.get(key, part.replace("_", " "))


def _prior_num(cls: str | None, *path, default=None):
    d = _fixture_priors(cls)
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    try:
        return float(d) if d is not None else default
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------------------------------------- public API

def fit(inst: Instance, perc: Perception, *, table_z: float, prior=None, take_look: bool,
        children: list[np.ndarray] = (), parts=None) -> FixtureModel | None:
    """Measured part model of fixture `inst` from inst.extra["scan_points"] (+ "part_points" / "knob_points" pooled by the
    executor) and, when `take_look`, one dedicated look from above (wrist 512; agent 1024 if unreachable), plus the scan's
    own looks while still cached (inst.meas.look_id and extra["scan_look_ids"]). Children points (instances standing on it) are removed within CHILD_R; a look's
    points join only where they connect to the scan's footprint (no neighbour objects). `prior` is ignored (has no BDDL
    / demo facing prior). `parts`: the canonical part names the goal needs (they also decide the kind when the class gives
    none). None when the kind is unknown or its body is not measurable (logged; recorded in inst.extra["fit_fail"] when
    that key exists)."""
    kind = fixture_kind(inst.cls, parts)
    ctx: dict = {"look_id": None}
    if kind not in KINDS:
        return _failed(inst, "fit", "not_fixture", {"kind": kind, "cls": inst.cls}, ctx)
    kids = [k for k in (_finite(c) for c in children if c is not None) if len(k)]
    P0 = _scan_points(inst)
    if len(P0):
        P0 = _drop_near(P0[P0[:, 2] > table_z + TABLE_CUT], kids, CHILD_R)
    looks: list[Look] = []
    if take_look and len(P0) >= MIN_PTS:
        lk = _fit_look(P0, perc, kind)
        if lk is not None:
            looks.append(lk)
            ctx["look_id"] = lk.look_id
    if inst.meas is not None and hasattr(perc, "get_look"):   # the scan's own look too, while still cached
        g = perc.get_look(int(inst.meas.look_id))
        if g is not None and all(g.look_id != lk.look_id for lk in looks):
            looks.append(g)
    for lid in inst.extra.get("scan_look_ids", ()) if hasattr(perc, "get_look") else ():
        g = perc.get_look(int(lid))
        if g is not None and all(g.look_id != lk.look_id for lk in looks):
            looks.append(g)
    P = P0
    for lk in looks:
        Q = _drop_near(_look_points(perc, lk), kids, CHILD_R)
        P = _join_connected(P, Q, table_z)
    if len(P) < MIN_PTS:
        return _failed(inst, "fit", "few_points", {"n": len(P)}, ctx)
    sig = min((_view_sigma(lk) for lk in looks), default=VIEW_SIGMA["agent"])
    step = int(looks[-1].env_step) if looks else int(getattr(getattr(perc, "robot", None), "env_steps", 0) or 0)
    # a part on the top can be clear only in a look that is not the fixture's own.
    # The fitters search their parts in their looks newest first, then in these: the other full
    # looks still cached (their points are not pooled; a fitter that uses only the newest look is unchanged)
    extra = [g for g in perc.cached_looks() if all(g.look_id != lk.look_id for lk in looks)] \
        if hasattr(perc, "cached_looks") else []
    why: dict = {}
    model = _FITTERS[kind](inst.cls, P, float(table_z), sig, step, why, perc=perc, looks=extra + looks)
    if model is not None and take_look and _wants_front_look(model):
        lk = _front_look(model, P, perc)            # the faces / handles / door seen obliquely, then one refit
        if lk is not None:
            looks.append(lk)
            P = _join_connected(P, _drop_near(_look_points(perc, lk), kids, CHILD_R), table_z)
            why2: dict = {}
            m2 = _FITTERS[kind](inst.cls, P, float(table_z), sig, int(lk.env_step), why2, perc=perc, looks=extra + looks)
            if m2 is not None and _front_score(m2) >= _front_score(model):
                model, why = m2, why2
    if model is not None and take_look and kind == "microwave":
        # the first look's centre comes from the scan's footprint, door included, so the wrist sees only a part of the
        # roof (centre 13 cm off, the rectangle's long side wrong by 90 deg with the door open). Looks at the fitted centre, the
        # points pooled, until it stops moving
        for _ in range(MW_REFIT_LOOKS):
            c0, top = np.asarray(_body(model)["centre"], dtype=np.float64), float(_body(model)["top_z"])
            lk = perc.look_from_above(c0, top, purpose=f"fit:{kind}") if not _hand_closed(perc) else None
            if lk is None:
                break
            looks.append(lk)
            P = _join_connected(P, _drop_near(_look_points(perc, lk), kids, CHILD_R), table_z)
            why2 = {}
            m2 = _FITTERS[kind](inst.cls, P, float(table_z), sig, int(lk.env_step), why2, perc=perc, looks=extra + looks)
            if m2 is None:
                break
            moved = float(np.linalg.norm(np.asarray(_body(m2)["centre"], dtype=np.float64) - c0))
            config.rule("microwave_refit", moved=round(moved, 3), yaw=round(math.degrees(float(_body(m2)["yaw"])), 1))
            model, why = m2, why2
            if moved < MW_REFIT_STABLE:
                break
    if (model is not None and take_look and kind == "microwave" and model.front is not None
            and (model.parts.get("interior") is None or model.parts["interior"].extra.get("source") == "default")
            and hasattr(perc, "look_toward") and not _hand_closed(perc)):
        # the cavity was not seen (every look from above or from the agent camera hits the roof / an
        # edge-on opening: the swap layouts never measured it, and the interior fell back to the inset body box with a floor
        # 3 cm low): one oblique wrist look INTO the opening along the measured front, then the interior measured again
        body = _body(model)
        n, _l, hd, _hw = _side_frame(body, _side_of(body, model.front))
        lk = perc.look_toward(np.r_[body["centre"] + hd * n, 0.5 * (body["top_z"] + body["bottom_z"])], n,
                              purpose=f"fit:{kind}:interior")
        if lk is not None:
            looks.append(lk)
            P = _join_connected(P, _drop_near(_look_points(perc, lk), kids, CHILD_R), table_z)
            ip = _interior_part(P, body, model, int(lk.env_step), sig)
            config.rule("interior_look", source=ip.extra.get("source"), floor=ip.extra.get("floor_z"))
            if ip.extra.get("source") == "depth":
                model = dataclasses.replace(model, parts={**model.parts, "interior": ip})
        else:                        # diagnostics only (pose not reached?)
            config.rule("interior_look", source="no_look")
    if model is None:
        return _failed(inst, "fit", why.get("gate", kind), why.get("numbers", {}), ctx)
    if why.get("gate"):
        logger.info("fixtures.fit #%s %s: model with gate %s %s", inst.id, inst.cls, why["gate"], why.get("numbers"))
    ids = [int(inst.meas.look_id)] if inst.meas is not None else []
    ids += [lk.look_id for lk in looks if lk.look_id not in ids]
    return dataclasses.replace(model, look_ids=ids)


def refresh_part(model: FixtureModel, part: str, perc: Perception, *, purpose: str, look: Look | None = None) -> PartState | None:
    """The ONLY producer of a PartState after the fit: the part re-measured on `look` (None -> own look: wrist 512
    from above the part, else agent 1024; a closed hand never moves). None when the part is not measurable there
    (< MIN_PTS points, handle / door / burner not found); measured_step = the look's env_step."""
    if part not in model.parts and not (model.kind == "cabinet" and part.endswith("_drawer")) \
            and not remeasurable(model.kind, part):
        raise ValueError(f"{model.cls} model has no part {part!r}")
    if look is None:
        look = _own_look(model, part, perc, purpose)
        ps = _refresh_on(model, part, perc, look)
        if ps is None and look.camera is Camera.WRIST and (part.endswith("_drawer") or part == "door"):
            # a face is seen edge-on from above: one agent look (arm parked) before giving up
            ref = model.parts[part].ref_point if part in model.parts else np.r_[model.origin[:2], _body(model)["top_z"]]
            perc.park_arm_if_occluding(np.asarray(ref, dtype=np.float64)[None])
            ps = _refresh_on(model, part, perc, perc.look(Camera.AGENT, 1024, purpose=purpose))
        return ps
    return _refresh_on(model, part, perc, look)


def _refresh_on(model: FixtureModel, part: str, perc, look: Look) -> PartState | None:
    P = _model_points(model, _look_points(perc, look))
    step = int(look.env_step)
    sig = _view_sigma(look)
    old = model.parts.get(part)
    body = _body(model)
    if part.endswith("_drawer"):
        return _refresh_drawer(model, part, P, look, step)
    if part == "door":
        d = _door_state(P, body, model, sig)
        return None if d is None else _door_part(d, body, step, sig)
    if part == "knob":
        k = _knob(P, body, model.cls, perc, look)
        return None if k is None else _knob_part(k, step, sig)
    if part == "burner":
        r_old = float(old.extra["radius"]) if old is not None and old.extra.get("radius") else None
        b = _burner(look, P, body, model.cls, perc, r_hint=r_old, knob=_stored_knob(model))
        if b is None:
            return None
        red_c = _red_centroid(look, b["centre"], body["top_z"], b["radius"])
        c, src, s = (red_c, "red", 0.004) if red_c is not None else (b["centre"], b["source"], b["sigma"])
        if old is not None and r_old and float(np.linalg.norm(np.asarray(c, dtype=np.float64)[:2] - old.ref_point[:2])) > r_old:
            # a burner does not move; a disc outside the stored one is something else. The callers keep the stored part on None
            return None
        return _burner_part(np.r_[c[:2], body["top_z"]], b["radius"], src, step, max(s, sig),
                            red=_red_frac(look, c, body["top_z"], b["radius"]))
    if part == "top":
        top = _top_plane(P, body["bottom_z"], near_z=body["top_z"])
        if top is None:
            return None
        return _plane_part("top", top, step, sig, body, src="refresh")
    if model.kind == "rack":
        rt = _rack_top(P)
        return None if rt is None else _rack_part(rt, step, sig, body)
    if model.kind == "microwave" and part == "interior":
        ip = _interior_part(P, body, model, step, sig)
        if ip.extra.get("source") == "default" and old is not None and old.extra.get("source") == "depth":
            # a look that does not see the cavity measured nothing; it does not replace a measured interior
            # with the default (the callers keep the stored part on None)
            return None
        return ip
    basins = _basins(P, body["bottom_z"])
    if not basins:
        return None
    if model.kind == "basket" or part == "interior":
        return _opening_part("interior", max(basins, key=lambda q: q["area"]), step, sig, body)
    named = _name_compartments(basins, _robot_base(perc), body, _prior_rel_xy(model.cls, part), _low_side(P, body))
    b = named.get(part)
    if old is not None and part.startswith("compartment_"):   # match by the stored centre
        b = min(basins, key=lambda q: float(np.linalg.norm(q["centre"] - old.ref_point[:2])))
    return None if b is None else _opening_part(part, b, step, sig, body)


def with_parts(model: FixtureModel, parts: dict[str, PartState]) -> FixtureModel:
    """Pure copy of `model` with those parts replaced."""
    return dataclasses.replace(model, parts={**model.parts, **parts})


def drawer_extension(model: FixtureModel, part: str, look: Look) -> tuple[float, float] | None:
    """(e >= 0 m, sigma) of "<level>_drawer" on `look`: the drawer's face offset along the measured front normal minus the
    closed reference, the drawer found by its handle nearest the stored one. None if not measurable."""
    if model.kind != "cabinet" or model.front is None:
        return None
    ps = _refresh_drawer(model, part, _model_points(model, _look_points(None, look)), look, int(look.env_step))
    if ps is None:
        return None
    return float(ps.extra["extension"]), float(ps.joint_sigma or _ext_sigma(look))


def door_angle(model: FixtureModel, look: Look) -> tuple[float, float] | None:
    """(theta >= 0 rad, sigma): the door plane (outside the body front) against the front; 0 when the door is flush
    (handle seen, nothing outside). None without door evidence."""
    if model.kind != "microwave":
        return None
    d = _door_state(_model_points(model, _look_points(None, look)), _body(model), model, _view_sigma(look))
    return None if d is None else (float(d["theta"]), float(d["sigma"]))


def burner(model: FixtureModel, look: Look, *, perc=None) -> tuple[np.ndarray, float, str] | None:
    """(centre xy, sigma, source) of the hob's burner on `look`: the red glow when lit ("red"), else the fused SAM3 burner
    mask / darkest compact region of the top ("sam3" | "dark" | "fused"). None when no channel finds it."""
    if model.kind != "stove":
        return None
    body = _body(model)
    old = model.parts.get("burner")
    r_old = float(old.extra["radius"]) if old is not None and old.extra.get("radius") else None
    b = _burner(look, _model_points(model, _look_points(None, look)), body, model.cls, perc, r_hint=r_old,
                knob=_stored_knob(model))
    if b is None:
        return None
    red = _red_centroid(look, b["centre"], body["top_z"], b["radius"])
    if red is not None:
        return red, 0.004, "red"
    return b["centre"], b["sigma"], b["source"]


def knob_point(model: FixtureModel, look: Look, *, perc=None) -> np.ndarray | None:
    """Knob top point (p98 of the knob cluster) on `look`, None when no knob protrusion / SAM3 knob is found."""
    if model.kind != "stove":
        return None
    k = _knob(_model_points(model, _look_points(None, look)), _body(model), model.cls, perc, look)
    return None if k is None else np.asarray(k["top"], dtype=np.float64)


def box_diag(kind_or_model) -> float:
    """Largest xy distance between two points of one fixture: a FixtureModel -> its measured footprint diagonal plus the
    drawer / door search reach on the front; a kind string -> a generic default (no asset box)."""
    if isinstance(kind_or_model, FixtureModel):
        b = _body(kind_or_model)
        L, W = b["extents"]
        reach = SEARCH_OUT if kind_or_model.kind in ("cabinet", "microwave") else 0.0
        return float(math.hypot(L + reach, W + reach))
    return {"cabinet": 0.55, "microwave": 0.70, "stove": 0.40, "rack": 0.45, "caddy": 0.50, "basket": 0.35}.get(
        str(kind_or_model), 0.60)


# ---------------------------------------------------------------------------------------------------------- per-kind fits

def _body_from_top(top: dict, bottom_z: float) -> dict:
    return {"centre": np.asarray(top["centre"], dtype=np.float64)[:2].copy(), "yaw": float(top["yaw"]),
            "extents": [float(top["extents"][0]), float(top["extents"][1])], "top_z": float(top["z"]),
            "bottom_z": float(bottom_z)}


def _body_from_points(P: np.ndarray, bottom_z: float) -> dict | None:
    if len(P) < MIN_PTS:
        return None
    c, yaw, (L, W) = geometry.min_area_rect(P[:, :2])
    return {"centre": np.asarray(c, dtype=np.float64), "yaw": float(yaw), "extents": [float(L), float(W)],
            "top_z": float(np.percentile(P[:, 2], 98)), "bottom_z": float(bottom_z)}


def _model(kind, cls, body, front, parts, sig, step) -> FixtureModel:
    """FixtureModel: origin = footprint centre at the body bottom (the bottom-centre convention), yaw = the front
    normal's heading when the front is measured (else the footprint's long axis), every part carries extra["body"]."""
    yaw = float(math.atan2(front[1], front[0])) if front is not None else float(body["yaw"])
    for ps in parts.values():
        ps.extra.setdefault("body", _body_json(body))
    return FixtureModel(kind=kind, cls=str(cls), origin=np.r_[body["centre"], body["bottom_z"]].astype(np.float64),
                        yaw=yaw, front=None if front is None else np.asarray(front, dtype=np.float64)[:2].copy(),
                        facing_source="measured" if front is not None else "unknown", sigma_xy=float(sig),
                        sigma_yaw=float(math.radians(5.0) if front is not None else math.pi), parts=parts, look_ids=[],
                        fitted_step=int(step))


def _fit_cabinet(cls, P, table_z, sig, step, why, *, perc=None, looks=()) -> FixtureModel | None:
    """Top plane -> body rectangle; front = the side whose handles stand out (most handle points); drawers named by handle
    height rank; extension of each drawer from its face offset."""
    top = _top_plane(P, table_z)
    if top is None:
        return _no(why, "no_top_plane", n=len(P))
    body = _body_from_top(top, table_z)
    front, k, hs = _front_side(P, body, cls, perc, looks)
    parts = {"top": _plane_part("top", top, step, sig, body)}
    if front is None:
        why["gate"], why["numbers"] = "front_unseen", {"n": len(P)}
        return _model("cabinet", cls, body, None, parts, sig, step)
    parts.update(_drawers_from_handles(P, body, k, hs, step, sig, cls))
    return _model("cabinet", cls, body, front, parts, sig, step)


def _fit_microwave(cls, P, table_z, sig, step, why, *, perc=None, looks=()) -> FixtureModel | None:
    """Top plane -> body rectangle; front = the side the open door stands out of, else the side of the door handle; door
    angle, hinge and free edge measured; interior = cavity floor seen through the opening, else the inset body rectangle."""
    top = _top_plane(P, table_z, open_cells=MW_TOP_OPEN)             # the door's top edge is not roof
    if top is None:
        return _no(why, "no_top_plane", n=len(P))
    body = _body_from_top(top, table_z)
    od = _hinged_door(P, body, sig, hinge_tol=2.0 * DOOR_HINGE_TOL)   # a door found loosely first ...
    if od is not None:                       # ... its points leave the roof (a door close to the face joins it as a wedge)
        top2 = _top_plane(P[_off_door(P, od)], table_z, open_cells=MW_TOP_OPEN)
        if top2 is not None:
            top, body = top2, _body_from_top(top2, table_z)
    parts = {"top": _plane_part("top", top, step, sig, body)}
    od = _hinged_door(P, body, sig)                                 # an open door around any side
    k = None if od is None else int(od["side"])
    hs: list = []
    if k is None:
        _f, k, hs = _front_side(P, body, cls, perc, looks)
    if k is None:
        why["gate"], why["numbers"] = "front_unseen", {"n": len(P)}
        parts["interior"] = _interior_part(P, body, None, step, sig)
        return _model("microwave", cls, body, None, parts, sig, step)
    n, _l, _hd, _hw = _side_frame(body, k)
    tmp = _model("microwave", cls, body, n, dict(parts), sig, step)
    d = od if od is not None else _door_state(P, body, tmp, sig, handles=hs)
    if d is not None:
        parts["door"] = _door_part(d, body, step, sig)
    parts["interior"] = _interior_part(P, body, tmp, step, sig)
    return _model("microwave", cls, body, n, parts, sig, step)


def _fit_stove(cls, P, table_z, sig, step, why, *, perc=None, looks=()) -> FixtureModel | None:
    """Top plane (largest-area level) -> body; knob = protrusion above the top (fused with SAM3 "knob"); burner = SAM3
    "burner" / darkest compact region of the top (circle), the red glow refines it; front = from the burner toward the
    knob (observable), else unknown."""
    top = _top_plane(P, table_z, largest=True)
    if top is None:
        return _no(why, "no_top_plane", n=len(P))
    body = _body_from_top(top, table_z)
    parts = {"top": _plane_part("top", top, step, sig, body)}
    lk = looks[-1] if looks else None
    kn = _knob(P, body, cls, perc, lk)
    if kn is not None:
        parts["knob"] = _knob_part(kn, step, sig)
    b = None
    for look in reversed(list(looks)):
        b = _burner(look, P, body, cls, perc, knob=kn)
        if b is not None:
            lk = look
            break
    if b is not None:
        red_c = _red_centroid(lk, b["centre"], body["top_z"], b["radius"])
        c, src = (red_c, "red") if red_c is not None else (b["centre"], b["source"])
        parts["burner"] = _burner_part(np.r_[c, body["top_z"]], b["radius"], src, step, max(b["sigma"], sig),
                                       red=_red_frac(lk, c, body["top_z"], b["radius"]))
    front = None
    if kn is not None and b is not None:
        v = np.asarray(kn["centre"][:2]) - np.asarray(b["centre"][:2])
        if float(np.linalg.norm(v)) > 0.02:
            front = v / float(np.linalg.norm(v))
    if "knob" not in parts or "burner" not in parts:
        why["gate"], why["numbers"] = "parts_missing", {"knob": "knob" in parts, "burner": "burner" in parts}
    return _model("stove", cls, body, front, parts, sig, step)


def _fit_rack(cls, P, table_z, sig, step, why, *, perc=None, looks=()) -> FixtureModel | None:
    """Top band (points within RACK_BAND of the p98 height): axis = its principal axis, cradle = its low line.
    Footprint centre (= model origin, methods.place_ref): ACROSS the band's axis the min-area rectangle of all points, ALONG
    it the band's own centre. The band spans the rack's length; a neighbour touching the rack below its top (a cabinet /
    stove side joined by a look's GROW fringe -- chained over the looks --, a pooled fragment of it, stray mask points)
    stretches the rectangle along the axis but never enters the band (105 rack fits: band centre
    within 0.5 mm of the body origin along the axis in all, rectangle centre up to 13.7 cm off in 39)."""
    body = _body_from_points(P, table_z)
    if body is None:
        return _no(why, "few_points", n=len(P))
    rt = _rack_top(P)
    if rt is None:
        return _no(why, "no_top_band", n=len(P))
    u = np.array([math.cos(rt["yaw"]), math.sin(rt["yaw"])])
    c = np.asarray(body["centre"], dtype=np.float64)
    body["centre"] = c + float(np.dot(np.asarray(rt["centre"], dtype=np.float64) - c, u)) * u
    return _model("rack", cls, body, None, {"top": _rack_part(rt, step, sig, body)}, sig, step)


def _fit_caddy(cls, P, table_z, sig, step, why, *, perc=None, looks=()) -> FixtureModel | None:
    """Compartments = recessed basins of the height map inside the footprint; back_compartment = the one farthest from the
    robot base (observable side rule); every basin also as compartment_<k> (k by distance from the base)."""
    body = _body_from_points(P, table_z)
    if body is None:
        return _no(why, "few_points", n=len(P))
    basins = _basins(P, table_z)
    if not basins:
        return _no(why, "no_compartment", n=len(P))
    named = _name_compartments(basins, _robot_base(perc), body, _prior_rel_xy(cls, "back_compartment"),
                               _low_side(P, body))
    parts = {name: _opening_part(name, b, step, sig, body) for name, b in named.items()}
    return _model("caddy", cls, body, None, parts, sig, step)


def _fit_basket(cls, P, table_z, sig, step, why, *, perc=None, looks=()) -> FixtureModel | None:
    """Opening = the largest basin below the rim (rim z = its surrounding wall tops, floor = its low level)."""
    body = _body_from_points(P, table_z)
    if body is None:
        return _no(why, "few_points", n=len(P))
    basins = _basins(P, table_z)
    if not basins:
        return _no(why, "no_opening", n=len(P))
    b = max(basins, key=lambda q: q["area"])
    return _model("basket", cls, body, None, {"interior": _opening_part("interior", b, step, sig, body)}, sig, step)


_FITTERS = {"cabinet": _fit_cabinet, "microwave": _fit_microwave, "stove": _fit_stove, "rack": _fit_rack,
            "caddy": _fit_caddy, "basket": _fit_basket}


# ---------------------------------------------------------------------------------------------------------- planes, bodies

def _levels(z: np.ndarray, xy: np.ndarray) -> list[dict]:
    """Horizontal levels: peaks of the LEVEL_BIN z histogram, each refined to the median z of its band, with the area of the
    occupied CELL cells and the band's points mask. Highest first."""
    if len(z) < MIN_PTS:
        return []
    b = np.floor(z / LEVEL_BIN).astype(np.int64)
    vals, counts = np.unique(b, return_counts=True)
    out = []
    taken: list[int] = []
    for i in np.argsort(-counts):
        v, n = int(vals[i]), int(counts[i])
        if n < max(15, 0.02 * len(z)) or any(abs(v - t) <= 2 for t in taken):
            continue
        taken.append(v)
        zl = float(np.median(z[np.abs(b - v) <= 1]))
        band = np.abs(z - zl) <= LEVEL_BAND
        cells = np.unique(np.floor(xy[band] / CELL).astype(np.int64), axis=0)
        out.append({"z": zl, "n": int(band.sum()), "area": float(len(cells)) * CELL * CELL, "mask": band})
    return sorted(out, key=lambda d: -d["z"])


def _top_plane(P: np.ndarray, bottom_z: float, *, largest: bool = False, near_z: float | None = None, open_cells: int = 3) -> dict | None:
    """Support / top plane: the highest horizontal level whose 1 cm cells cover >= TOP_MIN_AREA (largest: the level with the
    most area; near_z: the level nearest that z within 2 cm). Centre / yaw / extents = min-area rectangle of its largest
    connected component; polygon = their convex hull."""
    if not len(P):
        return None
    P = P[P[:, 2] > bottom_z + 0.01]
    lv = [d for d in _levels(P[:, 2], P[:, :2]) if d["area"] >= TOP_MIN_AREA] if len(P) else []
    if not lv:
        return None
    if near_z is not None:
        lv = [d for d in lv if abs(d["z"] - near_z) <= 0.02]
        if not lv:
            return None
        d = min(lv, key=lambda q: abs(q["z"] - near_z))
    elif largest:
        d = max(lv, key=lambda q: q["area"])
    else:
        d = lv[0]
    T = _largest_component(P[d["mask"]], opened=True, open_cells=open_cells)
    if len(T) < MIN_PTS:
        return None
    c, yaw, (L, W) = geometry.min_area_rect(T[:, :2])
    hull = geometry._hull(T[:, :2])
    return {"z": float(d["z"]), "centre": np.asarray(c, dtype=np.float64), "yaw": float(yaw), "extents": [float(L), float(W)],
            "polygon": [_l2(q) for q in hull], "n": int(len(T)), "area": float(d["area"])}


def _largest_component(T: np.ndarray, *, opened: bool = False, open_cells: int = 3) -> np.ndarray:
    """The points of the largest 8-connected CELL component in xy (a neighbour's top at the same height is dropped).
    `opened`: the occupancy is first closed (1 cell) and opened with a 3x3 cell square, so a thin structure at the same
    height (an open door's top edge, a handle bar, < 3 cm wide) does not join the plane [dd]."""
    if len(T) < 2:
        return T
    ij = np.floor(T[:, :2] / CELL).astype(np.int64)
    i0 = ij.min(0) - 2
    g = np.zeros(tuple(ij.max(0) - i0 + 3), dtype=bool)
    g[tuple((ij - i0).T)] = True
    if opened:
        go = ndimage.binary_opening(ndimage.binary_closing(g, np.ones((3, 3), bool)), np.ones((open_cells, open_cells), bool))
        if go.sum() >= 0.3 * g.sum():
            g = go & g
            T = T[g[tuple((ij - i0).T)]]
            if len(T) < 2:
                return T
            ij = np.floor(T[:, :2] / CELL).astype(np.int64)
    lab, n = ndimage.label(g, structure=np.ones((3, 3), dtype=int))
    if n <= 1:
        return T
    li = lab[tuple((ij - i0).T)]
    best = int(np.argmax(np.bincount(li)[1:])) + 1
    return T[li == best]


def _side_frame(body: dict, k: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Side k (0..3) of the body rectangle: outward normal n, lateral unit l (n x l = +z), half depth along n, half width."""
    yaw = float(body["yaw"])
    L, W = body["extents"]
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    sides = ((u, v, L / 2, W / 2), (-u, -v, L / 2, W / 2), (v, -u, W / 2, L / 2), (-v, u, W / 2, L / 2))
    n, l, hd, hw = sides[k]
    return n, l, float(hd), float(hw)


def _side_coords(P: np.ndarray, body: dict, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(s, t, z, hw): offset beyond side k along its normal, lateral coordinate, z and the side's half width."""
    n, l, hd, hw = _side_frame(body, k)
    d = P[:, :2] - body["centre"]
    return d @ n - hd, d @ l, P[:, 2], hw


# ---------------------------------------------------------------------------------------------------------- handles, faces

def _mode(x: np.ndarray, bin_m: float = 0.005) -> float | None:
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    b = np.floor(x / bin_m).astype(np.int64)
    vals, counts = np.unique(b, return_counts=True)
    m = vals[int(np.argmax(counts))]
    return float(np.median(x[np.abs(b - m) <= 1]))


def _planes(s: np.ndarray, t: np.ndarray, width: float, span: float | None = None) -> list[float]:
    """Vertical faces among the 5 mm s bins (ascending, merged within 1 cm): a bin with >= FACE_BIN_FRAC of the fullest
    bin's points whose points span >= FACE_SPAN x `width` laterally (a drawer face, the body front, an open drawer's back
    panel; never a handle bar, nor a floor / wall seen from above, which spread over many s bins), refined to the 1 mm
    mode inside its bin window (a face is one sharp peak; its own top edge seen from above lies just behind it)."""
    if len(s) < 6:
        return []
    b = np.floor(s / 0.005).astype(np.int64)
    vals, counts = np.unique(b, return_counts=True)
    cmax = int(counts.max())
    out: list[float] = []
    for v, n in zip(vals, counts):
        if n < max(6, FACE_BIN_FRAC * cmax):
            continue
        m = np.abs(b - v) <= 1
        tt = t[m]
        if float(np.percentile(tt, 95) - np.percentile(tt, 5)) < (FACE_SPAN if span is None else span) * width:
            continue
        w = s[m]
        md = _mode(w, 0.001)
        f = float(np.median(w[np.abs(w - md) <= 0.002])) if md is not None else float(np.median(w))
        if out and f - out[-1] < 0.01:
            out[-1] = max(out[-1], f)
        else:
            out.append(f)
    return out


def _front_plane(s: np.ndarray, t: np.ndarray, width: float, span: float | None = None) -> float | None:
    """The FRONTMOST face (_planes), None without one."""
    p = _planes(s, t, width, span)
    return p[-1] if p else None


def _face_profile(s: np.ndarray, t: np.ndarray, z: np.ndarray, sel: np.ndarray, z0: float, z1: float,
                  width: float) -> list[list[float]]:
    """Faces per 1 cm z row from z0 (_planes over a +- 2 cm window of rows, ascending); a row without a face (a handle
    shadows it) takes the faces of the nearest row within FACE_FILL; [] where none."""
    nb = max(1, int(math.ceil((z1 - z0) / CELL)))
    prof: list[list[float]] = [[] for _ in range(nb)]
    zi = np.floor((z - z0) / CELL).astype(np.int64)
    for i in range(nb):
        m = sel & (np.abs(zi - i) <= 2)
        if int(m.sum()) >= 6:
            prof[i] = _planes(s[m], t[m], width)
    ok = np.array([i for i in range(nb) if prof[i]])
    if len(ok) and len(ok) < nb:
        for i in [i for i in range(nb) if not prof[i]]:
            j = int(ok[int(np.argmin(np.abs(ok - i)))])
            if abs(j - i) <= FACE_FILL:
                prof[i] = list(prof[j])
    return prof


TRACE: list | None = None     # tests / offline checks set a list here to see rejected handle clusters (None: off)


def _trace(why: str, **kw) -> None:
    if TRACE is not None:
        TRACE.append((why, {k: round(v, 4) if isinstance(v, float) else v for k, v in kw.items()}))


def _handles_on_side(P: np.ndarray, body: dict, k: int, prior=None) -> list[dict]:
    """Handle candidates on side k: points 0.6-6 cm in front of the local face (per z row), clustered on a 1 cm (lateral, z)
    grid; a cluster with >= HANDLE_MIN_N points, long side >= HANDLE_MIN_LEN, elongated (>= HANDLE_ELONG), thin along the
    normal and narrower than HANDLE_MAX_WIDTH x the body width. Each: centre (world), axis (world unit), s (offset), t, z,
    face offset f (mode of s behind it in the face window), n, length, front (frontmost handle point), side."""
    if len(P) < MIN_PTS:
        return []
    prior_len, horizontal = prior if isinstance(prior, tuple) else (prior, None)
    s, t, z, hw = _side_coords(P, body, k)
    z0, z1 = float(body["bottom_z"]) + 0.006, float(body["top_z"]) - 0.003
    sel = (s > -0.03) & (s < SEARCH_OUT) & (np.abs(t) <= hw + 0.04) & (z > z0) & (z < z1)
    if int(sel.sum()) < MIN_PTS:
        return []
    prof = _face_profile(s, t, z, sel & (np.abs(t) <= hw), z0, z1, 2.0 * hw)
    prof = [p if p else [0.0] for p in prof]    # [phys] a face seen edge-on: the closed face lies at the body (top) edge
    zi = np.clip(np.floor((z - z0) / CELL).astype(np.int64), 0, len(prof) - 1)
    # each point against the nearest face BEHIND it (an open drawer's back panel in front of a closed handle is no face of
    # that handle); a point ON a face is never a candidate
    d = np.full(len(s), np.nan)
    for i in np.unique(zi[sel]):
        pl = np.asarray(prof[i])
        r = sel & (zi == i)
        ss = s[r]
        diff = ss[:, None] - pl[None, :]
        on = (np.abs(diff) < HANDLE_OUT[0]).any(1)
        behind = np.where(diff >= HANDLE_OUT[0], diff, np.inf).min(1)
        d[r] = np.where(on, np.nan, behind)
    f = np.full(len(s), np.nan)
    with np.errstate(invalid="ignore"):
        f[np.isfinite(d)] = s[np.isfinite(d)] - d[np.isfinite(d)]
        cand = sel & np.isfinite(d) & (d >= HANDLE_OUT[0]) & (d <= HANDLE_OUT[1])
    idx = np.nonzero(cand)[0]
    if len(idx) < HANDLE_MIN_N:
        return []
    # clusters in (lateral, z, offset): a handle is separated along the normal from the walls / floor of an open drawer
    ij = np.stack([np.floor(t[idx] / CELL), np.floor((z[idx] - z0) / CELL), np.floor(s[idx] / CELL)], 1).astype(np.int64)
    i0 = ij.min(0)
    g = np.zeros(tuple(ij.max(0) - i0 + 1), dtype=bool)
    g[tuple((ij - i0).T)] = True
    lab, n = ndimage.label(g, structure=np.ones((3, 3, 3), dtype=int))
    li = lab[tuple((ij - i0).T)]
    n_side, l_side, hd, _hw = _side_frame(body, k)
    out = []
    for c in range(1, n + 1):
        m = idx[li == c]
        if len(m) < HANDLE_MIN_N:
            continue
        tz = np.stack([t[m], z[m]], 1)
        mu = tz.mean(0)
        _ev, evec = np.linalg.eigh(np.cov((tz - mu).T) + 1e-12 * np.eye(2))
        a = evec[:, 1]
        pl, ps_ = (tz - mu) @ a, (tz - mu) @ evec[:, 0]
        length = float(np.percentile(pl, 98) - np.percentile(pl, 2))
        width = float(np.percentile(ps_, 98) - np.percentile(ps_, 2))
        t_span = float(np.percentile(t[m], 98) - np.percentile(t[m], 2))
        s_span = float(np.percentile(s[m], 90) - np.percentile(s[m], 10))
        if (length < max(HANDLE_MIN_LEN, 0.5 * (prior_len or 0.0)) or length < HANDLE_ELONG * max(width, 0.005)
                or s_span > HANDLE_DEPTH[1 if horizontal is not None else 0] or t_span > HANDLE_MAX_WIDTH * 2.0 * hw
                or (prior_len and length > 2.5 * prior_len)
                or (horizontal is not None and (abs(float(a[1])) < 0.7) == horizontal)):   # prior orientation
            _trace("shape", length=length, width=width, s_span=s_span, t_span=t_span, n=len(m), az=float(a[1]))
            continue
        tc, zc, sc = float(np.median(t[m])), float(np.median(z[m])), float(np.median(s[m]))
        if zc < float(body["bottom_z"]) + HANDLE_MIN_Z:
            continue                            # [robot] fingers need clearance under a handle
        half = max(FACE_WIN[0], 1.0 * length)
        win = sel & (np.abs(t - tc) <= half) & (np.abs(z - zc) <= FACE_WIN[1])
        # [phys] a handle is mounted IN FRONT of a face that spans its window (the handle itself spans <= half of it)
        wspan = min(tc + half, hw) - max(tc - half, -hw)      # the window inside the side (a handle near an edge)
        behind = win & (s < sc - HANDLE_OUT[0] + 0.002)
        fh = (_front_plane(s[behind], t[behind], max(wspan, length), span=FACE_SPAN_WIN) if int(behind.sum()) >= 6
              else None)
        edge_on = fh is None
        if edge_on:                             # its face is not seen in its window (edge-on view): the face behind it in
            fm = f[m][np.isfinite(f[m])]        # its rows' profile (the body edge where no face is seen at all)
            fh = float(np.median(fm)) if len(fm) else 0.0
        if fh is None or sc - fh < HANDLE_OUT[0] or sc - fh > HANDLE_OUT[1] + 0.01:
            _trace("face", sc=sc, fh=fh, edge_on=edge_on)
            continue
        on_face = sel & (np.abs(t - tc) <= half) & (np.abs(s - fh) <= 0.006)
        if not edge_on and int((on_face & (z > zc + 0.008)).sum()) + int((on_face & (z < zc - 0.008)).sum()) < 6:
            continue
        xy = body["centre"] + (sc + hd) * n_side + tc * l_side
        axis = np.r_[a[0] * l_side, a[1]]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        if axis[2] < -1e-6 or (abs(axis[2]) <= 1e-6 and float(axis[:2] @ l_side) < 0):
            axis = -axis
        front_s = float(np.percentile(s[m], 95))
        out.append({"centre": np.r_[xy, zc], "axis": axis, "s": sc, "t": tc, "z": zc, "f": float(fh), "n": int(len(m)),
                    "length": length, "front": np.r_[body["centre"] + (front_s + hd) * n_side + tc * l_side, zc],
                    "side": k})
    if out:                                     # the handles of one unit are seen alike: a sliver far smaller is no handle
        nmax = max(h["n"] for h in out)
        for h in [h for h in out if h["n"] < HANDLE_REL_N * nmax]:
            _trace("small", n=h["n"], nmax=nmax, z=float(h["z"]))
        out = [h for h in out if h["n"] >= HANDLE_REL_N * nmax]
    return out


def _front_side(P: np.ndarray, body: dict, cls, perc, looks) -> tuple[np.ndarray | None, int | None, list[dict]]:
    """(front normal, side index, handles): the side with the most handle points (geometric channel); one SAM3 handle mask
    on the dedicated look adds a handle the geometry missed on that side, and decides the side when no side has one.
    (None, None, []) when no handle is seen (front unknown)."""
    best, bk, bh = 0, None, []
    for k in range(4):
        hs = _handles_on_side(P, body, k, _handle_prior_len(cls))
        npts = sum(h["n"] for h in hs)
        if npts > best:
            best, bk, bh = npts, k, hs
    sam = _sam3_points(perc, looks[-1] if looks else None, part_prompt(cls, "handle"), body)
    if sam is not None and len(sam) >= HANDLE_MIN_N:
        c = np.median(sam, axis=0)
        if bk is None:                           # the side the SAM3 handle stands out of
            s_max, k_max = max((float(_side_coords(c[None], body, k)[0][0]), k) for k in range(4))
            if s_max > -0.01:
                bk, bh = k_max, _handles_on_side(np.vstack([P, sam]), body, k_max, _handle_prior_len(cls))
                if not bh:
                    bk = None
        elif not any(float(np.linalg.norm(h["centre"] - c)) <= 2 * FUSE_R for h in bh):
            bh = bh + [h for h in _handles_on_side(np.vstack([P, sam]), body, bk, _handle_prior_len(cls))
                       if float(np.linalg.norm(h["centre"] - c)) <= 2 * FUSE_R]
    if bk is None:
        return None, None, []
    n, _l, _hd, _hw = _side_frame(body, bk)
    return n, bk, bh


def _level_names(hs: list[dict], body: dict, n_prior: int | None = None) -> list[tuple[str, dict]]:
    """Drawer names by handle height: 3 handles -> top / middle / bottom by rank (2 handles of a unit whose measured prior
    has 2 levels -> top / bottom); otherwise by the handle's height fraction in the body (upper / middle / lower third:
    a missed or occluded handle does not shift the others' names); a duplicate name keeps the handle with more points."""
    hs = sorted(hs, key=lambda h: -h["z"])
    if len(hs) == 3 or (n_prior is not None and len(hs) == n_prior == 2):
        names = ["top", "middle", "bottom"] if len(hs) == 3 else ["top", "bottom"]
    else:
        H = max(1e-6, body["top_z"] - body["bottom_z"])
        names = []
        for h in hs:
            fr = (h["z"] - body["bottom_z"]) / H
            names.append("top" if fr > 2 / 3 else "bottom" if fr < 1 / 3 else "middle")
    out: dict[str, dict] = {}
    for nm, h in zip(names, hs):
        if nm not in out or h["n"] > out[nm]["n"]:
            out[nm] = h
    return [(nm, out[nm]) for nm in LEVELS if nm in out]


def _n_levels_prior(cls) -> int | None:
    v = _prior_num(cls, "n_levels", default=None)
    return int(v) if v is not None else None


def _closed_ref(fs: list[float], cls) -> float:
    """Closed-face reference offset along the normal: the innermost face when it lies within 2 cm of the body edge (+ the
    measured face-to-top-edge prior, 0 without one): a closed drawer; else that edge + prior."""
    delta = _prior_num(cls, "face_to_top_edge", default=0.0) or 0.0
    if fs and min(fs) <= delta + 0.02:
        return float(min(fs))
    return float(delta)


def _handle_prior(cls) -> tuple[float | None, None]:
    """(median measured handle length, None) of the class's drawer handles (fixture_priors.json parts *_drawer "size"[0], the
    long side of the handle masks), else (None, None). (Orientation is not taken from the prior.)"""
    parts = _fixture_priors(cls).get("parts") or {}
    v = [p["size"][0] for k, p in parts.items() if isinstance(p, dict) and k.endswith("_drawer")
         and isinstance(p.get("size"), (list, tuple)) and len(p["size"]) >= 1 and p["size"][0]]
    if not v:
        return None, None
    return float(np.median(v)), None


def _handle_prior_len(cls):
    return _handle_prior(cls)


def _closed_handle_s(named: list[tuple[str, dict]], ref: float) -> float | None:
    """Handle offset of a CLOSED drawer of this unit (median over the handles whose face lies at the closed reference):
    the drawers of one unit carry their handles at one standoff, so a handle's offset minus it is the drawer's travel
    even when its face is seen edge-on."""
    v = [h["s"] for _nm, h in named if h["f"] - ref < 0.02]
    return float(np.median(v)) if v else None


def _drawers_from_handles(P, body, k, hs, step, sig, cls=None) -> dict[str, PartState]:
    if not hs:
        return {}
    named = _level_names(hs, body, _n_levels_prior(cls))
    ref = _closed_ref([h["f"] for _nm, h in named], cls)
    s_ref = _closed_handle_s(named, ref)
    return {f"{nm}_drawer": _drawer_part(nm, h, ref, body, P, step, sig, len(named), s_ref,
                                         [float(g["z"]) for g_nm, g in named if g_nm != nm]) for nm, h in named}


def _drawer_part(level: str, h: dict, ref: float, body: dict, P: np.ndarray | None, step: int, sig: float,
                 n_levels: int, s_ref: float | None = None, other_handle_z=()) -> PartState:
    """PartState of a drawer: ref_point = handle centre, joint = -extension; site_centre = the measured cavity floor centre
    when open and seen, else between the closed reference and the face (open) / inside the body (closed) at the handle's
    lateral position, 2 cm below the handle."""
    e_face = max(0.0, float(h["f"]) - float(ref))
    # the handle's own travel against a closed handle of the unit: recorded as a cross-check only (a handle cluster seen
    # at a grazing angle merges with the panel edge; on a real edge-on drawer it read 7 cm off while the face read 1.6 cm)
    e_handle = max(0.0, float(h["s"]) - float(s_ref)) if s_ref is not None else None
    e = round(e_face, 4)
    k = int(h["side"])
    n, l, hd, _hw = _side_frame(body, k)
    zc = float(h["z"])
    s_mid = (ref + h["f"]) / 2.0 if e > 0.04 else ref - 0.5 * hd
    site = np.r_[body["centre"] + (s_mid + hd) * n + float(h["t"]) * l, zc - 0.02]
    extra = {"type": "drawer", "source": "depth", "sigma_xy": float(sig), "handle": _l3(h["centre"]),
             "handle_axis": _l3(h["axis"]), "handle_front": _l3(h["front"]), "handle_len": round(float(h["length"]), 4),
             "face_normal": _l2(n), "normal": _l2(n), "extension": round(e, 4), "face_offset": round(float(h["f"]), 4),
             "closed_ref": round(float(ref), 4), "rank": LEVELS.index(level) + 1, "n_levels": int(n_levels),
             "ext_face": round(e_face, 4), "ext_handle": None if e_handle is None else round(e_handle, 4),
             "closed_handle_s": None if s_ref is None else round(float(s_ref), 4),
             "site_centre": _l3(site), "body": _body_json(body)}
    if P is not None and e > 0.04:
        cav = _cavity(P, body, k, h, ref, _face_bottom(float(h["z"]), other_handle_z, body))
        if cav is not None:
            extra.update(cav)
            extra["site_centre"] = _l3(np.r_[np.mean(np.asarray(cav["cavity_polygon"]), axis=0), cav["cavity_floor_z"]])
    return PartState(f"{level}_drawer", np.asarray(h["centre"], dtype=np.float64), -e, float(sig), int(step), extra)


def _face_bottom(hz: float, other_handle_z, body: dict) -> float:
    """[phys] Lower edge of a drawer's face, MEASURED: halfway between its handle and the next LOWER handle of the unit (equal
    faces, handles centred: goals.drawer_ceiling's rule for the edge above); the body bottom + TABLE_CUT when no handle is
    lower (the bottom drawer: the table). The drawer's box hangs behind its face, so its floor lies above this edge."""
    below = [float(z) for z in other_handle_z if float(z) < hz - 0.01]
    return hz - 0.5 * (hz - max(below)) if below else float(body["bottom_z"]) + TABLE_CUT


def _cavity(P, body, k, h, ref, z_lo: float) -> dict | None:
    """Open drawer interior: points between the closed reference and the face (inset 1 cm), within the face window
    laterally, below the handle and above the face's lower edge z_lo (_face_bottom): floor = their p10 z, polygon = the
    rectangle they span. The lower bound is the face's lower edge, not the body bottom: the agent camera or the
    oblique wrist look sees UNDER a pulled-out drawer (the plate standing below the top drawer, a lower drawer's handle),
    and those points must stay out of the mask."""
    s, t, z, hw = _side_coords(P, body, k)
    m = ((s > ref + 0.01) & (s < h["f"] - 0.01) & (np.abs(t - h["t"]) <= hw) & (z < h["z"] + 0.01) & (z > z_lo))
    if int(m.sum()) < MIN_PTS:
        return None
    floor = float(np.percentile(z[m], 10))
    rim = float(np.percentile(z[m], 95))
    n, l, hd, _hw = _side_frame(body, k)
    t0, t1 = np.percentile(t[m], [3, 97])
    s0, s1 = ref + 0.01, h["f"] - 0.01
    corners = [body["centre"] + (ss + hd) * n + tt * l for ss, tt in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))]
    poly = [_l2(c) for c in corners]
    return {"cavity_polygon": poly, "cavity_floor_z": round(floor, 4), "floor_z": round(floor, 4),
            "support_z": round(floor, 4), "rim_z": round(max(rim, floor), 4), "polygon": poly}


def _refresh_drawer(model: FixtureModel, part: str, P: np.ndarray, look: Look, step: int) -> PartState | None:
    """Re-measure one drawer on fresh points: handles on the stored front side, the one nearest the stored handle in
    (lateral, z) (a drawer moves along the normal only), or of the named level when none is stored; extension against the
    stored closed reference (a face found behind it becomes the reference)."""
    if model.front is None:
        return None
    body = _body(model)
    k = _side_of(body, model.front)
    hs = _handles_on_side(P, body, k, _handle_prior_len(model.cls))
    if not hs:
        return None
    old = model.parts.get(part)
    level = part[: -len("_drawer")]
    if level not in LEVELS:
        return None
    n, l, _hd, _hw = _side_frame(body, k)
    if old is not None and old.extra.get("handle") is not None:
        ho = np.asarray(old.extra["handle"], dtype=np.float64)

        def key(h):
            return math.hypot(float((h["centre"][:2] - ho[:2]) @ l), float(h["centre"][2] - ho[2]))

        h = min(hs, key=key)
        if key(h) > 0.05:
            return None
        n_levels = int(old.extra.get("n_levels", 1))
    else:
        named = dict(_level_names(hs, body, _n_levels_prior(model.cls)))
        h = named.get(level)
        if h is None:
            return None
        n_levels = len(named)
    refs = [float(ps.extra["closed_ref"]) for ps in model.parts.values() if ps.extra.get("closed_ref") is not None]
    ref = min(refs) if refs else _closed_ref([h["f"]], model.cls)
    ref = min(ref, float(h["f"]))
    srefs = [float(ps.extra["closed_handle_s"]) for ps in model.parts.values()
             if ps.extra.get("closed_handle_s") is not None]
    s_ref = float(np.median(srefs)) if srefs else None
    others = [float(ps.extra["handle"][2]) for nm, ps in model.parts.items()      # the other levels' stored handles (a
              if nm.endswith("_drawer") and nm != part and ps.extra.get("handle") is not None]   # drawer moves along n only)
    return _drawer_part(level, h, ref, body, P, step, _ext_sigma(look), n_levels, s_ref, others)


def _side_of(body: dict, front) -> int:
    f = np.asarray(front, dtype=np.float64)[:2]
    return int(np.argmax([float(_side_frame(body, k)[0] @ f) for k in range(4)]))


# ---------------------------------------------------------------------------------------------------------- doors, cavity

def _open_door(P: np.ndarray, body: dict, k: int) -> dict | None:
    """Open-door evidence on side k: the RANSAC line (s, t) of the points standing 1 cm..SEARCH_OUT out of the body side
    between bottom + 2 cm and top - 1 cm, >= DOOR_MIN inliers spanning >= 5 cm, turned >= DOOR_MIN_ANGLE from the side
    (a closed door / its handle lies parallel to it). {"st", "inl"} or None."""
    s, t, z, hw = _side_coords(P, body, k)
    z0, z1 = body["bottom_z"] + 0.02, body["top_z"] - 0.01
    m = (s > 0.01) & (s < SEARCH_OUT) & (np.abs(t) <= hw + 0.02) & (z > z0) & (z < z1)
    if int(m.sum()) < DOOR_MIN:
        return None
    st = np.stack([s[m], t[m]], 1)
    free = np.ones(len(st), dtype=bool)
    for _try in range(2):                       # a line parallel to the side (frame, closed door) is removed once
        if int(free.sum()) < DOOR_MIN:
            return None
        line = _ransac_line(st[free])
        if line is None or int(line[2].sum()) < DOOR_MIN:
            return None
        _mu, a, inl_f = line
        inl = np.zeros(len(st), dtype=bool)
        inl[np.flatnonzero(free)[inl_f]] = True
        S = st[inl]
        if float(np.linalg.norm(S.max(0) - S.min(0))) >= 0.05 and abs(float(a[0])) >= math.sin(DOOR_MIN_ANGLE):
            return {"st": st, "inl": inl}
        free &= ~inl
    return None


def _hinged_door(P: np.ndarray, body: dict, sig: float, sides=(0, 1, 2, 3), hinge_tol: float = DOOR_HINGE_TOL) -> dict | None:
    """An OPEN hinged door around the body, wherever its free part lies. Points outside the body
    rectangle by > 1 cm and within SEARCH_OUT of it, between bottom + 2 cm and top - 1 cm; the RANSAC line (>= DOOR_MIN
    inliers spanning >= 5 cm) must reach within DOOR_HINGE_TOL of a body corner (the hinge). For each side in `sides`
    meeting at that corner: closed direction = along that side from the hinge toward its other corner, theta = the angle
    from it to (hinge -> farthest inlier), turned OUTWARD (theta in [DOOR_MIN_ANGLE, pi - DOOR_MIN_ANGLE]); the side with
    the smallest theta is the door's side [phys: a door turns out of the face it closes onto; a door opened past 90 deg also
    stands out of the neighbouring face, at 270 deg - theta from it]. Up to three lines are tried (a line parallel to a
    side -- a frame, a closed door, a neighbour -- is removed and the next one taken). Returns the door state dict of
    _door_state (+ "side") or None (a per-side strip search, `|t| <= hw + 2 cm`, would cut off a door
    opened past 90 deg and cap theta at pi/2)."""
    if len(P) < DOOR_MIN:
        return None
    yaw = float(body["yaw"])
    L, W = body["extents"]
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    d = P[:, :2] - body["centre"]
    a, b = d @ u, d @ v
    z0, z1 = body["bottom_z"] + 0.02, body["top_z"] - 0.01
    m = (((np.abs(a) > L / 2 + 0.01) | (np.abs(b) > W / 2 + 0.01)) & (np.abs(a) <= L / 2 + SEARCH_OUT)
         & (np.abs(b) <= W / 2 + SEARCH_OUT) & (P[:, 2] > z0) & (P[:, 2] < z1))
    if int(m.sum()) < DOOR_MIN:
        return None
    X, Z = P[m, :2], P[m, 2]
    zneed = DOOR_MIN_ZFRAC * (float(body["top_z"]) - float(body["bottom_z"]))
    free = np.ones(len(X), dtype=bool)
    for _try in range(3):
        if int(free.sum()) < DOOR_MIN:
            return None
        line = _ransac_line(X[free])
        if line is None or int(line[2].sum()) < DOOR_MIN:
            return None
        inl = np.zeros(len(X), dtype=bool)
        inl[np.flatnonzero(free)[line[2]]] = True
        S, SZ = X[inl], Z[inl]
        best = None
        if float(np.linalg.norm(S.max(0) - S.min(0))) >= 0.05:
            for k in sides:
                n, l, hd, hw = _side_frame(body, k)
                for sg in (1.0, -1.0):
                    c = body["centre"] + hd * n + sg * hw * l          # this side's corner; closed direction -sg * l
                    dist = np.linalg.norm(S - c, axis=1)
                    if float(dist.min()) > hinge_tol:
                        continue
                    run = _panel_run(dist)                             # one panel, from the hinge out
                    if int(run.sum()) < DOOR_MIN or float(np.ptp(np.percentile(SZ[run], [5, 95]))) < zneed:
                        continue
                    far = S[run][int(np.argmax(dist[run]))]
                    width = float(np.linalg.norm(far - c))
                    if width < 0.05:
                        continue
                    e = (far - c) / width
                    th = float(math.atan2(float(e @ n), float(e @ (-sg * l))))
                    if not (DOOR_MIN_ANGLE <= th <= math.pi - DOOR_MIN_ANGLE):
                        continue
                    if best is None or th < best[0]:
                        best = (th, k, c, far, width, e, n)
        if best is not None:
            th, k, c, far, width, e, n = best
            nn = np.array([-e[1], e[0]])
            nn = nn if float(nn @ n) >= 0 else -nn
            mu, adir = S.mean(0), line[1] / max(float(np.linalg.norm(line[1])), 1e-9)
            pr = (S - mu) @ adir
            return {"theta": th, "sigma": max(math.radians(3.0), float(sig) / max(width, 0.05)), "hinge": np.asarray(c),
                    "free": np.r_[far, (z0 + z1) / 2.0], "width": width, "n_in": int(inl.sum()), "normal": nn,
                    "handle": None, "side": int(k), "line": (mu, adir, float(pr.min()), float(pr.max()))}
        free &= ~inl
    return None


def _panel_run(r: np.ndarray, gap: float = DOOR_GAP) -> np.ndarray:
    """Mask of the points of one panel: sorted by `r` (distance from the hinge / position along the face), the run
    from the first point on until the first gap wider than `gap`."""
    o = np.argsort(r)
    rs = r[o]
    cut = np.flatnonzero(np.diff(rs) > gap)
    end = int(cut[0]) + 1 if len(cut) else len(rs)
    keep = np.zeros(len(r), dtype=bool)
    keep[o[:end]] = True
    return keep


def _flush_door(P: np.ndarray, body: dict, model: FixtureModel, sig: float, handles=None) -> dict | None:
    """A door nearly closed on the measured front (below DOOR_MIN_ANGLE, where _hinged_door does not
    look): the RANSAC line, in (lateral t, offset s) of the front, of the points within -3..+12 cm of the face, over the
    face's width, between bottom + 2 cm and top - 1 cm; one panel (_panel_run along t) covering >= DOOR_FACE_SPAN of the
    face's width and >= DOOR_MIN_ZFRAC of the body height. theta = the line's angle to the face, positive when the end away
    from the hinge stands out farther (hinge: the stored door part's corner, else the front end opposite a seen handle [phys:
    a handle sits on the free edge], else the end whose points lie nearer the face).
    None without such a panel -- never a theta of 0 assumed from a handle (that read open doors as closed)."""
    k = _side_of(body, model.front)
    s, t, z, hw = _side_coords(P, body, k)
    z0, z1 = body["bottom_z"] + 0.02, body["top_z"] - 0.01
    m = (s > -0.03) & (s < 0.12) & (np.abs(t) <= hw + 0.01) & (z > z0) & (z < z1)
    if int(m.sum()) < DOOR_MIN:
        return None
    ts = np.stack([t[m], s[m]], 1)
    zz = z[m]
    line = _ransac_line(ts)
    if line is None or int(line[2].sum()) < DOOR_MIN:
        return None
    Q, QZ = ts[line[2]], zz[line[2]]
    old = model.parts.get("door")
    n, l, hd, _hw = _side_frame(body, k)
    if old is not None and old.extra.get("hinge") is not None:
        ht = float((np.asarray(old.extra["hinge"], dtype=np.float64)[:2] - body["centre"]) @ l)
        hinge_t = math.copysign(hw, ht if abs(ht) > 1e-6 else 1.0)
    elif handles:
        hinge_t = -hw if max(handles, key=lambda q: q["n"])["t"] > 0 else hw
    else:
        hinge_t = -hw if float(np.median(Q[:, 1][Q[:, 0] < 0])) <= float(np.median(Q[:, 1][Q[:, 0] >= 0])) else hw
    run = _panel_run(np.abs(Q[:, 0] - hinge_t))
    Q, QZ = Q[run], QZ[run]
    if (len(Q) < DOOR_MIN or float(np.ptp(Q[:, 0])) < DOOR_FACE_SPAN * 2.0 * hw
            or float(np.ptp(np.percentile(QZ, [5, 95]))) < DOOR_MIN_ZFRAC * (body["top_z"] - body["bottom_z"])):
        return None
    # the box's open front (lips, a side post, a control panel) also lies in the face plane; a
    # shut door covers the hinge half of the face with a panel (its stile holds the hinges); a window in it is see-through
    nz = max(1, int(round((z1 - z0) / 0.01)))
    hsg = math.copysign(1.0, hinge_t)
    full = []
    for a0 in np.arange(-hw, hw, DOOR_COL_W):
        if (a0 + DOOR_COL_W / 2.0) * hsg <= 0:
            continue                                         # only the hinge half
        mb = (Q[:, 0] >= a0) & (Q[:, 0] < a0 + DOOR_COL_W)
        cells = np.unique(np.clip(((QZ[mb] - z0) / 0.01).astype(int), 0, nz - 1)) if mb.any() else []
        full.append(len(cells) >= 0.5 * nz)
    if not full or float(np.mean(full)) < DOOR_HINGE_COV:
        return None
    A = np.c_[Q[:, 0], np.ones(len(Q))]
    slope, _b = np.linalg.lstsq(A, Q[:, 1], rcond=None)[0]
    away = -math.copysign(1.0, hinge_t)                       # lateral direction from the hinge toward the free edge
    theta = max(0.0, float(math.atan(float(slope) * away)))   # the free end farther out -> opening
    width = float(np.ptp(Q[:, 0]))
    t_free = float(Q[int(np.argmax(np.abs(Q[:, 0] - hinge_t))), 0])
    s_free = float(np.polyval([slope, _b], t_free))
    hxy = body["centre"] + hd * n + hinge_t * l
    fxy = body["centre"] + (hd + s_free) * n + t_free * l
    return {"theta": theta, "sigma": max(math.radians(3.0), float(sig) / max(width, 0.05)), "hinge": hxy,
            "free": np.r_[fxy, (z0 + z1) / 2.0], "width": width, "n_in": int(len(Q)), "normal": n.copy(), "handle": None,
            "source": "face"}


def _off_door(P: np.ndarray, od: dict) -> np.ndarray:
    """Mask of the points farther than 2 x DOOR_LINE_TOL (xy) from the door's line, along the line from its
    measured extent back to the hinge (a door close to the face joins the roof near the hinge, inside the first body
    rectangle, where the door search did not look)."""
    mu, a, t0, t1 = od["line"]
    h = np.asarray(od["hinge"], dtype=np.float64)[:2]
    th = float((h - mu) @ a)
    lo, hi = min(t0, t1, th) - 0.02, max(t0, t1, th) + 0.02
    d = P[:, :2] - mu
    t = d @ a
    off = np.abs(d @ np.array([-a[1], a[0]]))
    return ~((off <= 2.0 * DOOR_LINE_TOL) & (t >= lo) & (t <= hi))


def _door_side(P: np.ndarray, body: dict) -> int | None:
    """The side an OPEN door stands out of (_open_door with the most inliers), None when no side has one."""
    best, bk = 0, None
    for k in range(4):
        d = _open_door(P, body, k)
        if d is not None and int(d["inl"].sum()) > best:
            best, bk = int(d["inl"].sum()), k
    return bk


def _door_state(P: np.ndarray, body: dict, model: FixtureModel, sig: float, handles=None) -> dict | None:
    """Door of a hinged box on its measured front. Open: RANSAC line of the points standing out of the front (a vertical
    plane), hinge = the front-edge end on the side of the line's inner end, free edge = the inlier farthest from the hinge,
    theta = angle between (hinge -> free edge) and the closed direction along the front. Closed (nothing stands out, a
    handle is seen): theta 0, hinge = the front end opposite the handle [phys: a handle sits on the free edge]. None
    without either."""
    if model.front is None or len(P) < MIN_PTS:
        return None
    k = _side_of(body, model.front)
    n, l, hd, hw = _side_frame(body, k)
    z0, z1 = body["bottom_z"] + 0.02, body["top_z"] - 0.01
    od = _hinged_door(P, body, sig, sides=(k,))                      # theta up to pi, any hinge corner
    if handles is None:              # a re-measure never assumes theta 0 from a handle (open doors read closed)
        if od is not None and od["width"] >= DOOR_MIN_WIDTH * 2.0 * hw:
            return od                # an open door seen over a good part of its width
        return _flush_door(P, body, model, sig)   # nearly closed / closed, measured; a short line alone is no door
    if od is not None:
        return od
    hs = handles if handles else _handles_on_side(P, body, k, _handle_prior_len(model.cls))
    fd = _flush_door(P, body, model, sig, handles=hs)                 # at the fit: the handle names the hinge side
    if fd is not None:
        return fd
    if hs:
        h = max(hs, key=lambda q: q["n"])
        hinge_t = -hw if h["t"] > 0 else hw
        fe_t = -hinge_t
        return {"theta": 0.0, "sigma": max(math.radians(3.0), float(sig) / max(hw, 0.05)),
                "hinge": body["centre"] + hd * n + hinge_t * l, "free": np.r_[body["centre"] + hd * n + fe_t * l, h["z"]],
                "width": float(2.0 * hw), "n_in": 0, "normal": n.copy(), "handle": h}
    return None


def _door_normal(v_st: np.ndarray, n: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Unit xy normal of an open door plane whose direction in (s, t) is v_st, on the body front's outward side."""
    d = v_st[0] * n + v_st[1] * l
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    nn = np.array([-d[1], d[0]])
    return nn if float(nn @ n) >= 0 else -nn


def _ransac_line(X: np.ndarray, iters: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(mean, direction, inlier mask) of the best 2-D line through X (inliers within DOOR_LINE_TOL), refined by PCA."""
    if len(X) < 10:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(X), 2, replace=False)
        a = X[j] - X[i]
        na = float(np.linalg.norm(a))
        if na < 0.02:
            continue
        a = a / na
        inl = np.abs((X - X[i]) @ np.array([-a[1], a[0]])) <= DOOR_LINE_TOL
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 10:
        return None
    Y = X[best]
    mu = Y.mean(0)
    _w, V = np.linalg.eigh(np.cov((Y - mu).T))
    return mu, V[:, 1], best


def _door_part(d: dict, body: dict, step: int, sig: float) -> PartState:
    h = d.get("handle")
    ref = np.asarray(h["centre"], dtype=np.float64) if h is not None else np.asarray(d["free"], dtype=np.float64)
    extra = {"type": "door", "source": "depth", "sigma_xy": float(sig), "theta": round(float(d["theta"]), 4),
             "hinge": _l2(d["hinge"]), "hinge_xy": _l2(d["hinge"]), "door_free_edge": _l3(d["free"]),
             "width": round(float(d["width"]), 4), "door_width": round(float(d["width"]), 4),
             "normal": _l2(d["normal"]), "body": _body_json(body)}
    if h is not None:
        extra.update({"handle": _l3(h["centre"]), "handle_axis": _l3(h["axis"]), "handle_front": _l3(h["front"]),
                      "handle_len": round(float(h["length"]), 4)})
    return PartState("door", ref, -float(d["theta"]), float(d["sigma"]), int(step), extra)


def _interior_part(P: np.ndarray, body: dict, model: FixtureModel | None, step: int, sig: float) -> PartState:
    """Cavity of a hinged box: floor = the LARGEST level of the points inside the body (> 1 cm in from every side, below
    top - 3 cm: seen through the open door), polygon = the rectangle its points span; unseen -> the body rectangle inset
    INTERIOR_INSET, floor INTERIOR_FLOOR above the body bottom (source "default"). ref_point = polygon centre at the floor
    (the opening's lower edge), ceiling_z = top - INTERIOR_INSET."""
    yaw = body["yaw"]
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    L, W = body["extents"]
    src, floor = "default", body["bottom_z"] + INTERIOR_FLOOR
    corners = [body["centre"] + sa * (L / 2 - INTERIOR_INSET) * u + sb * (W / 2 - INTERIOR_INSET) * v
               for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    if len(P):
        d = P[:, :2] - body["centre"]
        a, b = d @ u, d @ v
        m = ((np.abs(a) <= L / 2 - 0.01) & (np.abs(b) <= W / 2 - 0.01) & (P[:, 2] < body["top_z"] - 0.03)
             & (P[:, 2] > body["bottom_z"] + 0.003))
        if int(m.sum()) >= MIN_PTS:
            lv = [q for q in _levels(P[m, 2], P[m, :2]) if q["area"] >= 0.3 * TOP_MIN_AREA]
            if lv:
                # the largest level, not the lowest -- the front sill seen in the opening is a 1 cm
                # strip (15-28 cm^2) 1.4 cm under the floor (124-144 cm^2), and the lowest pick took it in all 14 stored
                # fit clouds where the cavity was seen (floor 0.929 vs 0.9434; the largest level was 0.9434 in all 14)
                low = max(lv, key=lambda q: q["area"])
                Q = P[m][low["mask"]]
                floor = float(low["z"])
                a0, a1 = np.percentile((Q[:, :2] - body["centre"]) @ u, [2, 98])
                b0, b1 = np.percentile((Q[:, :2] - body["centre"]) @ v, [2, 98])
                corners = [body["centre"] + aa * u + bb * v for aa, bb in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
                src = "depth"
    c = np.mean(np.asarray(corners), axis=0)
    extra = {"type": "opening", "source": src, "sigma_xy": float(sig), "polygon": [_l2(q) for q in corners],
             "floor_z": round(float(floor), 4), "support_z": round(float(floor), 4), "z": round(float(floor), 4),
             "rim_z": round(float(floor), 4), "ceiling_z": round(float(body["top_z"] - INTERIOR_INSET), 4),
             "body": _body_json(body)}
    if model is not None and model.front is not None:
        extra["normal"] = _l2(model.front)
    return PartState("interior", np.r_[c, floor].astype(np.float64), None, None, int(step), extra)


# ---------------------------------------------------------------------------------------------------------- hob

def _knob(P: np.ndarray, body: dict, cls, perc, look: Look | None) -> dict | None:
    """Knob: the points standing KNOB_UP above the top level within 3 cm of the body rectangle, clustered (1 cm xy); the
    compact cluster (footprint <= KNOB_MAX) with the most points; fused with a SAM3 knob mask within FUSE_R (SAM3 alone
    when the geometry finds none). {"centre", "top", "n", "source"} or None."""
    out = None
    ks = ((_fixture_priors(cls).get("parts") or {}).get("knob") or {}).get("size")
    kmax = max(KNOB_MAX, 1.5 * max(float(v) for v in ks[:2])) if isinstance(ks, (list, tuple)) and len(ks) >= 2 else KNOB_MAX
    if len(P):
        Q = P[_in_rect(P, body, 0.03) & (P[:, 2] > body["top_z"] + KNOB_UP)]
        if len(Q) >= 8:
            best = None
            for C in _xy_components(Q):
                if len(C) < 8 or float(np.ptp(C[:, :2], axis=0).max()) > kmax:
                    _trace("knob", n=len(C), ext=float(np.ptp(C[:, :2], axis=0).max()) if len(C) else 0.0, kmax=kmax)
                    continue
                if best is None or len(C) > len(best):
                    best = C
            if best is not None:
                out = {"centre": np.median(best, axis=0),
                       "top": np.r_[np.median(best[:, :2], axis=0), float(np.percentile(best[:, 2], 98))],
                       "n": int(len(best)), "source": "depth", "pts": best}
    sam = _sam3_points(perc, look, part_prompt(cls, "knob"), body)
    if sam is not None:
        # SAM3 names the part, so its search may reach one demonstrated knob size beyond the measured top (a knob on a
        # lower step of the body is outside the top plane's rectangle); the depth-only search above stays at 3 cm
        grow = max(0.04, max(float(v) for v in ks[:2])) if isinstance(ks, (list, tuple)) and len(ks) >= 2 else 0.04
        sam = sam[_in_rect(sam, body, grow) & (sam[:, 2] > body["top_z"] + 0.003)]
        if len(sam) >= 8:
            sk = {"centre": np.median(sam, axis=0),
                  "top": np.r_[np.median(sam[:, :2], axis=0), float(np.percentile(sam[:, 2], 98))],
                  "n": int(len(sam)), "source": "sam3"}
            if out is None:
                out = sk
            elif float(np.linalg.norm(out["centre"][:2] - sk["centre"][:2])) <= FUSE_R:
                out = {"centre": (out["centre"] + sk["centre"]) / 2, "top": (out["top"] + sk["top"]) / 2,
                       "n": out["n"] + sk["n"], "source": "fused"}
    return out


def _knob_part(k: dict, step: int, sig: float) -> PartState:
    top = np.asarray(k["top"], dtype=np.float64)
    kc = np.asarray(k["centre"], dtype=np.float64)
    q = k.get("pts")
    r = float(np.max(np.hypot(q[:, 0] - kc[0], q[:, 1] - kc[1]))) if q is not None and len(q) else None
    ex = {"type": "knob", "source": k["source"], "sigma_xy": float(sig), "fin_top": _l3(top), "knob_top": _l3(top),
          "centre": _l3(kc)}
    if r is not None:
        ex["radius"] = round(r, 4)
    return PartState("knob", top.copy(), None, None, int(step), ex)


def _stored_knob(model: FixtureModel) -> dict | None:
    ps = model.parts.get("knob")
    if ps is None or ps.extra.get("centre") is None:
        return None
    return {"centre": np.asarray(ps.extra["centre"], dtype=np.float64), "radius": float(ps.extra.get("radius", 0.03))}


def _burner(look: Look | None, P: np.ndarray, body: dict, cls, perc, r_hint: float | None = None,
            knob: dict | None = None) -> dict | None:
    """Burner disc on the hob top: SAM3 burner mask (circle of its 3-D points) and the darkest compact region of the top's
    pixels (circle of its outer contour; the knob's own base excluded), fused within FUSE_R (else SAM3 first); the SAM3
    circle's radius gated by the measured prior (+- BURNER_PRIOR_TOL; the prior is a least-squares circle through a SAM3 mask's
    points and is compared with that same estimate) or BURNER_R, the dark disc by BURNER_R. {"centre", "radius", "sigma", "source"} or None."""
    if look is None:
        return None
    if _roi(look, body) is None:                  # the hob is not in this image
        return None
    r_prior = _prior_num(cls, "parts", "burner", "radius", default=None)
    r_ref = r_prior or r_hint
    lo, hi = ((1 - BURNER_PRIOR_TOL) * r_ref, (1 + BURNER_PRIOR_TOL) * r_ref) if r_ref else BURNER_R
    cands = []
    sam = _sam3_points(perc, look, part_prompt(cls, "burner"), body)
    if sam is not None:
        sam = sam[_in_rect(sam, body, 0.01) & (np.abs(sam[:, 2] - body["top_z"]) <= 0.03)]
        c = _disc_fit(sam[:, :2]) if len(sam) >= 20 else None
        # the prior is a least-squares circle through ALL the mask's points (as the data builder fits it), which reads
        # a filled disc as R / sqrt(2) (0.0447 for the 0.0625-0.065 burner); it is compared with that same estimate, the
        # part keeps the outline's radius (the outline radius was gated against it before: every whole-burner mask failed)
        r_cmp = None if c is None else geometry.circle_fit(sam[:, :2])[1] if r_prior else c[1]
        if c is not None and lo <= r_cmp <= hi:
            cands.append({"centre": c[0], "radius": c[1], "sigma": 0.006, "source": "sam3"})
    avoid = None
    if knob is not None:
        kc = np.asarray(knob["centre"], dtype=np.float64)
        kq = knob.get("pts")
        r_k = (float(np.max(np.hypot(kq[:, 0] - kc[0], kq[:, 1] - kc[1]))) if kq is not None and len(kq)
               else float(knob.get("radius", 0.03)))
        avoid = (kc[0], kc[1], r_k + 0.01)
    d = _dark_disc(look, body, BURNER_R, avoid)    # the prior (a SAM3-mask circle) bounds the SAM3 channel only
    if d is not None:
        cands.append({"centre": d[0], "radius": d[1], "sigma": 0.008, "source": "dark"})
    if not cands:
        return None
    if len(cands) == 2 and float(np.linalg.norm(cands[0]["centre"] - cands[1]["centre"])) <= FUSE_R:
        return {"centre": (cands[0]["centre"] + cands[1]["centre"]) / 2,
                "radius": (cands[0]["radius"] + cands[1]["radius"]) / 2, "sigma": 0.005, "source": "fused"}
    return cands[0]


def _disc_fit(xy: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Circle of a filled disc's points: the circle of their convex outline."""
    if len(xy) < 10:
        return None
    try:
        h = geometry._hull(xy)
        if len(h) < 5:
            return None
        c, r = geometry.circle_fit(h)
    except ValueError:
        return None
    return np.asarray(c, dtype=np.float64), float(r)


def _dark_disc(look: Look, body: dict, rng: tuple[float, float] = BURNER_R, avoid=None) -> tuple[np.ndarray, float] | None:
    """The darkest compact disc on the hob top in `look`: pixels whose world point lies on the top level (-1 / +1.2 cm: a
    knob above is not the burner) inside the body rectangle, the dark Otsu class of their luminance (<= DARK_MAX_FRAC of
    them, >= DARK_CONTRAST apart); among its 8-connected components (>= DARK_MIN_PX at 512 px, scaled; holes filled) the
    largest whose outline circle has a radius in `rng` and whose area fills >= 60 % of that circle."""
    Wm = look.world
    tz = float(body["top_z"])
    with np.errstate(invalid="ignore"):
        on = np.isfinite(Wm).all(-1) & (Wm[..., 2] >= tz - 0.01) & (Wm[..., 2] <= tz + 0.012)
    if not on.any():
        return None
    rr, cc = np.nonzero(on)
    pw = Wm[rr, cc].astype(np.float64)
    ins = _in_rect(pw, body, -0.005)
    if avoid is not None:                       # the knob's own base (a dark disc too) is no burner
        ins &= np.hypot(pw[:, 0] - avoid[0], pw[:, 1] - avoid[1]) > float(avoid[2])
    rr, cc = rr[ins], cc[ins]
    min_px = max(20, int(DARK_MIN_PX * (look.res / 512.0) ** 2))
    if len(rr) < min_px:
        return None
    rgb = look.rgb[rr, cc].astype(np.float64)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    thr = _otsu(lum)
    if thr is None or float(np.mean(lum <= thr)) > DARK_MAX_FRAC:
        return None
    dark = np.zeros(on.shape, dtype=bool)
    dark[rr[lum <= thr], cc[lum <= thr]] = True
    lab, n = ndimage.label(dark, structure=np.ones((3, 3), dtype=int))
    best = None
    for j in range(1, n + 1):
        comp = lab == j
        npx = int(comp.sum())
        if npx < min_px or (best is not None and npx <= best[0]):
            continue
        comp = ndimage.binary_fill_holes(comp)
        edge = comp & ~ndimage.binary_erosion(comp)
        e = Wm[edge].astype(np.float64)
        e = e[np.isfinite(e).all(1)]
        if len(e) < 10:
            continue
        try:
            c, r = geometry.circle_fit(e[:, :2])
        except ValueError:
            continue
        if not rng[0] <= r <= rng[1]:
            continue
        P = Wm[comp].astype(np.float64)
        P = P[np.isfinite(P).all(1)]
        area = len(np.unique(np.floor(P[:, :2] / 0.003).astype(np.int64), axis=0)) * 9e-6
        if area < 0.6 * math.pi * r * r:
            continue
        best = (npx, np.asarray(c, dtype=np.float64), float(r))
    return None if best is None else (best[1], best[2])


def _otsu(v: np.ndarray) -> float | None:
    """Otsu threshold of grey values (64 bins); None when the two classes differ by < DARK_CONTRAST grey levels."""
    if len(v) < 10:
        return None
    hist, edges = np.histogram(v, bins=64)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    k = int(np.argmax(between[:-1]))
    if m1[k] - m0[k] < DARK_CONTRAST:
        return None
    return float(edges[k + 1])


def _disc_region(look: Look, centre, top_z: float, r: float) -> np.ndarray:
    W = look.world
    with np.errstate(invalid="ignore"):
        return (np.isfinite(W).all(-1) & (np.hypot(W[..., 0] - centre[0], W[..., 1] - centre[1]) <= r)
                & (np.abs(W[..., 2] - top_z) <= 0.03))


def _red_frac(look: Look | None, centre, top_z: float, radius: float | None) -> float | None:
    """Fraction of red-glow pixels (perception.red_pixels) on the burner disc, None when the disc is not in view."""
    if look is None:
        return None
    reg = _disc_region(look, centre, top_z, float(radius or 0.06))
    n = int(reg.sum())
    if n == 0:
        return None
    return round(float((perception.red_pixels(look.rgb) & reg).sum()) / n, 4)


def _red_centroid(look: Look, centre, top_z: float, radius: float) -> np.ndarray | None:
    """Centroid of the red-glow pixels on the burner disc (+ 30 %), >= 30 px and >= 5 % of the disc; None otherwise."""
    reg = _disc_region(look, centre, top_z, 1.3 * float(radius))
    red = perception.red_pixels(look.rgb) & reg
    if int(red.sum()) < 30 or float(red.sum()) < 0.05 * max(1, int(reg.sum())):
        return None
    return np.asarray(np.median(look.world[red][:, :2].astype(np.float64), axis=0))


def _burner_part(c3, radius, src, step, sig, *, red=None) -> PartState:
    c3 = np.asarray(c3, dtype=np.float64)
    extra = {"type": "burner", "source": src, "sigma_xy": float(sig), "z": round(float(c3[2]), 4),
             "support_z": round(float(c3[2]), 4)}
    if radius is not None:
        extra["radius"] = round(float(radius), 4)
    if red is not None:
        extra["red_frac"] = red
    return PartState("burner", c3, None, None, int(step), extra)


# ---------------------------------------------------------------------------------------------------------- basins, rack

def _basins(P: np.ndarray, bottom_z: float) -> list[dict]:
    """Recessed regions of the fixture's height map (CELL grid of max z): observed cells of the filled footprint (not on its
    border) lower than the rim (p98 height) by >= BASIN_DEPTH (+ unseen one-cell holes inside them), 8-connected
    components of >= BASIN_MIN_CELLS.
    Each: centre, polygon (hull of the cells), floor_z (median of the cells' max z; the body bottom when none was seen),
    rim_z (p75 of the surrounding wall cells), area, extents, yaw."""
    if len(P) < MIN_PTS:
        return []
    P = P[P[:, 2] > bottom_z + 0.002]
    if len(P) < MIN_PTS:
        return []
    rim = float(np.percentile(P[:, 2], 98))
    ij = np.floor(P[:, :2] / CELL).astype(np.int64)
    i0 = ij.min(0) - 1
    shape = tuple(ij.max(0) - i0 + 2)
    zmax = np.full(shape, -np.inf)
    np.maximum.at(zmax, tuple((ij - i0).T), P[:, 2])
    occ = np.isfinite(zmax)
    foot = ndimage.binary_fill_holes(ndimage.binary_closing(occ, np.ones((3, 3), bool)))
    # only OBSERVED low cells: an unseen cell (a wall's shadow) never bridges two compartments; a hole inside one basin
    # (<= 1 cell) is closed
    zf = np.where(occ, zmax, np.inf)
    local_floor = ndimage.minimum_filter(zf, size=5, mode="constant", cval=np.inf)
    # a divider lower than the outer walls is no floor: a floor cell lies within BASIN_FLOOR of its neighbourhood's lowest
    low = (occ & (zmax < rim - BASIN_DEPTH) & (zmax < local_floor + BASIN_FLOOR)
           & ndimage.binary_erosion(foot, np.ones((3, 3), bool)))
    low |= ndimage.binary_closing(low, np.ones((3, 3), bool)) & ~occ
    lab, n = ndimage.label(low, structure=np.ones((3, 3), dtype=int))
    out = []
    for j in range(1, n + 1):
        reg = lab == j
        cells = np.argwhere(reg)
        if len(cells) < BASIN_MIN_CELLS:
            continue
        zs = zmax[reg]
        zs = zs[np.isfinite(zs)]
        floor = float(np.median(zs)) if len(zs) else float(bottom_z)
        ring = ndimage.binary_dilation(reg, np.ones((3, 3), bool), iterations=2) & ~reg & occ
        rz = zmax[ring]
        rim_j = float(np.percentile(rz, 75)) if len(rz) else rim
        if rim_j - floor < BASIN_DEPTH:
            continue
        xy = (cells + i0 + 0.5) * CELL
        c, yaw, (L, W) = geometry.min_area_rect(xy)
        grown = np.vstack([xy + np.array([dx, dy]) * CELL / 2 for dx in (-1, 1) for dy in (-1, 1)])
        out.append({"centre": np.asarray(c, dtype=np.float64), "polygon": [_l2(q) for q in geometry._hull(grown)],
                    "floor_z": floor, "rim_z": rim_j, "area": float(len(cells)) * CELL * CELL,
                    "extents": [round(float(L) + CELL, 4), round(float(W) + CELL, 4)], "yaw": float(yaw)})
    return out


def _prior_rel_xy(cls, part: str) -> np.ndarray | None:
    """fixture_priors.json[cls]["parts"][part]["rel_xy"]: the demo-grounded offset of that compartment from the fixture's
    footprint centre (world xy, measured on the demos' placements), None when absent."""
    p = ((_fixture_priors(cls).get("parts") or {}).get(part) or {})
    v = p.get("rel_xy") if isinstance(p, dict) else None
    try:
        return None if v is None else np.asarray(v, dtype=np.float64)[:2]
    except (TypeError, ValueError):
        return None


def _low_side(P: np.ndarray, body: dict) -> int | None:
    """The side of a tray whose wall is LOW: per side, the median over 1 cm lateral cells of the highest point within 3 cm
    inside the edge; the lowest side when it is > BACK_RIM_DZ below every other side, else None."""
    if len(P) < MIN_PTS:
        return None
    hs = []
    for k in range(4):
        s, t, z, hw = _side_coords(P, body, k)
        m = (s > -0.03) & (s < 0.005) & (np.abs(t) <= hw - 0.02)
        if int(m.sum()) < 10:
            return None
        cell = np.floor(t[m] / CELL).astype(np.int64)
        tops = [float(np.max(z[m][cell == c])) for c in np.unique(cell)]
        hs.append(float(np.median(tops)))
    k = int(np.argmin(hs))
    others = [h for j, h in enumerate(hs) if j != k]
    return k if min(others) - hs[k] > BACK_RIM_DZ else None


def _name_compartments(basins: list[dict], base_xy, body: dict | None = None, rel_xy=None,
                       low_side: int | None = None) -> dict[str, dict]:
    """compartment_<k> by depth along the robot's forward axis from its base (k = 0 nearest). back_compartment: the one
    nearest the demo-grounded offset (fixture_priors.json rel_xy from the footprint centre) when the prior has one; else,
    when one side's wall is > BACK_RIM_DZ lower (_low_side), the one farthest from that LOW side (its front) [phys];
    else the deepest as seen by the robot [robot]; ties within 2 cm -> the larger. extra "back_rule" names the rule."""
    if not basins:
        return {}
    b = np.asarray(base_xy if base_xy is not None else (-0.66, 0.0), dtype=np.float64)[:2]
    fwd = np.array([1.0, 0.0])                  # [robot] the base's forward axis (home pose straight ahead of the base)

    def depth(q):
        return float((np.asarray(q["centre"])[:2] - b) @ fwd)

    order = sorted(basins, key=depth)
    out = {f"compartment_{k}": q for k, q in enumerate(order)}
    if rel_xy is not None and body is not None:
        want = np.asarray(body["centre"], dtype=np.float64)[:2] + rel_xy
        out["back_compartment"] = dict(min(order, key=lambda q: float(np.linalg.norm(np.asarray(q["centre"])[:2] - want))),
                                       back_rule="demo_rel_xy")
        return out
    if body is not None and len(order) >= 2 and low_side is not None:
        # [phys] a tray's front is its LOW side: back = the compartment farthest from that side
        nf = _side_frame(body, low_side)[0]

        def along(q):
            return float((np.asarray(q["centre"])[:2] - np.asarray(body["centre"])[:2]) @ nf)

        back = min(along(q) for q in order)
        out["back_compartment"] = dict(max((q for q in order if along(q) <= back + 0.02), key=lambda q: q["area"]),
                                       back_rule="low_front")
        return out
    far = depth(order[-1])
    out["back_compartment"] = dict(max((q for q in order if depth(q) >= far - 0.02), key=lambda q: q["area"]),
                                   back_rule="robot_depth")
    return out


def _opening_part(name: str, b: dict, step: int, sig: float, body: dict) -> PartState:
    c = np.asarray(b["centre"], dtype=np.float64)
    extra = {"type": "opening" if name == "interior" else "compartment", "source": "depth", "sigma_xy": float(sig),
             "polygon": b["polygon"], "floor_z": round(float(b["floor_z"]), 4), "support_z": round(float(b["floor_z"]), 4),
             "z": round(float(b["floor_z"]), 4), "rim_z": round(float(b["rim_z"]), 4), "extents": b["extents"],
             "yaw": round(float(b["yaw"]), 4), "body": _body_json(body)}
    if b.get("back_rule"):
        extra["back_rule"] = b["back_rule"]
    return PartState(name, np.r_[c, b["rim_z"]].astype(np.float64), None, None, int(step), extra)


def _rack_top(P: np.ndarray) -> dict | None:
    """Rack top band: points within RACK_BAND of the p98 height; axis = principal axis of their xy (min-area rectangle),
    cradle = their p10 z (the lowest line a lying object rests in), polygon = hull."""
    if len(P) < MIN_PTS:
        return None
    top = float(np.percentile(P[:, 2], 98))
    T = P[P[:, 2] >= top - RACK_BAND]
    if len(T) < 15:
        return None
    c, yaw, (L, W) = geometry.min_area_rect(T[:, :2])
    return {"centre": np.asarray(c, dtype=np.float64), "top_z": top, "cradle_z": float(np.percentile(T[:, 2], 10)),
            "axis": [round(math.cos(yaw), 4), round(math.sin(yaw), 4)], "yaw": float(yaw),
            "extents": [round(float(L), 4), round(float(W), 4)], "polygon": [_l2(q) for q in geometry._hull(T[:, :2])]}


def _rack_part(rt: dict, step: int, sig: float, body: dict) -> PartState:
    return PartState("top", np.r_[rt["centre"], rt["cradle_z"]].astype(np.float64), None, None, int(step),
                     {"type": "rack_top", "source": "depth", "sigma_xy": float(sig), "z": round(rt["cradle_z"], 4),
                      "support_z": round(rt["cradle_z"], 4), "rim_z": round(rt["top_z"], 4), "polygon": rt["polygon"],
                      "extents": rt["extents"], "yaw": round(rt["yaw"], 4), "axis": rt["axis"],
                      "cradle_z": round(rt["cradle_z"], 4), "body": _body_json(body)})


def _plane_part(name: str, top: dict, step: int, sig: float, body: dict, src: str = "depth") -> PartState:
    c = np.asarray(top["centre"], dtype=np.float64)
    return PartState(name, np.r_[c[:2], top["z"]].astype(np.float64), None, None, int(step),
                     {"type": "plane", "source": src, "sigma_xy": float(sig), "z": round(float(top["z"]), 4),
                      "support_z": round(float(top["z"]), 4), "rim_z": None, "polygon": top["polygon"],
                      "extents": [round(float(x), 4) for x in top["extents"]], "yaw": round(float(top["yaw"]), 4),
                      "body": _body_json(body)})


# ---------------------------------------------------------------------------------------------------------- looks, points

def _scan_points(inst: Instance) -> np.ndarray:
    pts = [_finite(inst.extra.get("scan_points", ()))]
    pp = inst.extra.get("part_points")
    if pp is not None:
        pts += [_finite(q) for q in (pp if isinstance(pp, (list, tuple)) else [pp])]
    if inst.extra.get("knob_points") is not None:
        pts.append(_finite(inst.extra["knob_points"]))
    pts = [p for p in pts if len(p)]
    return np.vstack(pts) if pts else np.zeros((0, 3))


def _front_score(model: FixtureModel) -> int:
    """How much of a front the model measured: drawers found (cabinet), a door (microwave), +1 for a measured front."""
    n = sum(1 for p in model.parts if p.endswith("_drawer")) + (2 if "door" in model.parts else 0)
    return n + (1 if model.front is not None else 0)


def _wants_front_look(model: FixtureModel) -> bool:
    """A drawer unit with no front, fewer drawers than its measured prior (else than 3), or an open drawer (it hides the
    ones below it from above); a hinged box without a door."""
    if model.kind == "cabinet":
        want = _n_levels_prior(model.cls) or 3
        drawers = [p for n, p in model.parts.items() if n.endswith("_drawer")]
        return (model.front is None or len(drawers) < want
                or any(float(p.extra.get("extension", 0.0)) > 0.04 for p in drawers))
    return model.kind == "microwave" and (model.front is None or "door" not in model.parts)


def _front_look(model: FixtureModel, P: np.ndarray, perc) -> Look | None:
    """One OBLIQUE wrist look at the measured front face (perception.look_toward, 40 deg above the horizontal); with the
    front unknown, at the side the most points stand out of (handles / a door). None without such a look."""
    if perc is None or not hasattr(perc, "look_toward") or _hand_closed(perc):
        return None
    body = _body(model)
    if model.front is not None:
        k = _side_of(body, model.front)
    else:
        outs = []
        for k in range(4):
            s, t, z, hw = _side_coords(P, body, k)
            outs.append(int(((s > 0.01) & (s < SEARCH_OUT) & (np.abs(t) <= hw)
                             & (z > body["bottom_z"] + 0.02) & (z < body["top_z"] - 0.005)).sum()))
        if max(outs) < HANDLE_MIN_N:
            return None
        k = int(np.argmax(outs))
    n, _l, hd, _hw = _side_frame(body, k)
    target = np.r_[body["centre"] + hd * n, 0.5 * (body["top_z"] + body["bottom_z"])]
    try:
        return perc.look_toward(target, n, purpose=f"fit:{model.kind}:front")
    except Exception as e:  # noqa: BLE001  (no oblique look: the model stands as fitted)
        logger.info("fixtures: front look failed (%s)", e)
        return None


def _fit_look(P0: np.ndarray, perc, kind: str) -> Look | None:
    """The fit's dedicated look: wrist 512 from above the footprint centre (look_from_above), else agent 1024 after parking
    (a closed hand: agent 1024 in place)."""
    c, _yaw, _ext = geometry.min_area_rect(P0[:, :2])
    top = float(np.percentile(P0[:, 2], 98))
    try:
        if _hand_closed(perc):
            return perc.look(Camera.AGENT, 1024, purpose=f"fit:{kind}")
        lk = perc.look_from_above(np.asarray(c, dtype=np.float64), top, purpose=f"fit:{kind}")
        if lk is None:
            perc.park_arm_if_occluding(np.r_[c, top][None])
            lk = perc.look(Camera.AGENT, 1024, purpose=f"fit:{kind}")
        return lk
    except Exception as e:  # noqa: BLE001  (no dedicated look: the scan points decide)
        logger.info("fixtures: dedicated look failed (%s)", e)
        return None



def _own_look(model: FixtureModel, part: str, perc, purpose: str) -> Look:
    """refresh_part's own look: wrist 512 from above the part (6 cm in front of a drawer handle, so its face is seen), else
    agent 1024 after parking; a closed hand never moves (agent 1024 in place)."""
    if _hand_closed(perc):
        return perc.look(Camera.AGENT, 1024, purpose=purpose)
    body = _body(model)
    ps = model.parts.get(part)
    if (part.endswith("_drawer") or part == "door") and model.front is not None and hasattr(perc, "look_toward"):
        k = _side_of(body, model.front)
        n, _l, hd, _hw = _side_frame(body, k)
        tgt = (np.asarray(ps.ref_point, dtype=np.float64) if ps is not None
               else np.r_[body["centre"] + hd * n, 0.5 * (body["top_z"] + body["bottom_z"])])
        look = perc.look_toward(tgt, n, purpose=purpose)   # the face seen obliquely, not edge-on from above
        if look is not None:
            return look
    xy, z = np.asarray(body["centre"], dtype=np.float64), float(body["top_z"])
    if ps is not None:
        xy, z = np.asarray(ps.ref_point[:2], dtype=np.float64), max(float(ps.ref_point[2]), z - 0.10)
        if part.endswith("_drawer") and model.front is not None:
            xy = xy + 0.06 * np.asarray(model.front, dtype=np.float64)[:2]
    look = perc.look_from_above(xy, z, purpose=purpose)
    if look is None:
        perc.park_arm_if_occluding(np.r_[xy, z][None])
        look = perc.look(Camera.AGENT, 1024, purpose=purpose)
    return look


def _hand_closed(perc) -> bool:
    robot = getattr(perc, "robot", None)
    return robot is not None and float(getattr(robot, "gripper_cmd", -1.0)) > 0


def _robot_base(perc) -> np.ndarray | None:
    """Robot base xy from the home pose [robot] (never from the simulator), None without a robot."""
    robot = getattr(perc, "robot", None)
    hp = getattr(robot, "home_pos", None) if robot is not None else None
    if hp is None:
        return None
    return np.asarray(hp, dtype=np.float64)[:3] - np.asarray(config.ROBOT_HOME_IN_BASE, dtype=np.float64)


def _look_points(perc, look: Look, mask: np.ndarray | None = None) -> np.ndarray:
    """Finite world points of a look (its `mask` pixels only, when given), the hand (within EEF_R of the eef) and, with a
    Perception, every robot point (its arm mask) removed."""
    W = np.asarray(look.world if mask is None else np.asarray(look.world)[np.asarray(mask, dtype=bool)])
    W = W.reshape(-1, 3).astype(np.float64)
    W = W[np.isfinite(W).all(1)]
    W = W[np.linalg.norm(W - np.asarray(look.eef_pos, dtype=np.float64)[None, :3], axis=1) > EEF_R]
    if perc is not None and len(W) and hasattr(perc, "_robot_mask"):
        try:
            W = W[~perc._robot_mask(look, W)]
        except Exception:  # noqa: BLE001  (a look without a robot pose: the eef sphere above is the hand)
            pass
    return W


def _join_connected(P0: np.ndarray, Q: np.ndarray, table_z: float) -> np.ndarray:
    """P0 plus the points of Q above the table (and at most 10 cm above) within GROW of P0's cells that lie in CELL xy
    components touching P0's cells; a neighbour object standing apart (gap >= 1 cm) is not joined, a touching one only
    within the GROW fringe. Duplicates thinned on a 3 mm grid."""
    if not len(Q):
        return P0
    Q = Q[Q[:, 2] > table_z + TABLE_CUT]
    if not len(P0) or not len(Q):
        return P0
    lo = P0[:, :2].min(0) - GROW
    hi = P0[:, :2].max(0) + GROW
    Q = Q[(Q[:, 0] >= lo[0]) & (Q[:, 0] <= hi[0]) & (Q[:, 1] >= lo[1]) & (Q[:, 1] <= hi[1])
          & (Q[:, 2] <= P0[:, 2].max() + 0.10)]
    if not len(Q):
        return P0
    # only within GROW of the scan's own cells (a neighbour touching the fixture is not swallowed beyond that fringe)
    ij0 = np.floor(P0[:, :2] / CELL).astype(np.int64)
    ijq = np.floor(Q[:, :2] / CELL).astype(np.int64)
    o = np.minimum(ij0.min(0), ijq.min(0)) - 1
    occ = np.zeros(tuple(np.maximum(ij0.max(0), ijq.max(0)) - o + 2), dtype=bool)
    occ[tuple((ij0 - o).T)] = True
    near = ndimage.binary_dilation(occ, np.ones((3, 3), bool), iterations=max(1, int(round(GROW / CELL))))
    Q = Q[near[tuple((ijq - o).T)]]
    if not len(Q):
        return P0
    A = np.vstack([P0, Q])
    ij = np.floor(A[:, :2] / CELL).astype(np.int64)
    i0 = ij.min(0)
    g = np.zeros(tuple(ij.max(0) - i0 + 1), dtype=bool)
    g[tuple((ij - i0).T)] = True
    lab, _n = ndimage.label(g, structure=np.ones((3, 3), dtype=int))
    li = lab[tuple((ij - i0).T)]
    keep = np.isin(li[len(P0):], np.unique(li[: len(P0)]))
    out = np.vstack([P0, Q[keep]])
    k = np.unique(np.floor(out / 0.003).astype(np.int64), axis=0, return_index=True)[1]
    return out[np.sort(k)]


def _sam3_points(perc, look: Look | None, prompt: str, body: dict) -> np.ndarray | None:
    """World points of a SAM3 text-prompt mask (Perception.text_mask) on `look`, the prompt restricted to the fixture's image
    region; points within 4 cm of the body rectangle (SEARCH_OUT in front) above its bottom. None when there is no look /
    text mode or SAM3 finds nothing."""
    if perc is None or look is None or not hasattr(perc, "text_mask"):
        return None
    try:
        m = perc.text_mask(look, prompt, roi=_roi(look, body))
    except Exception as e:  # noqa: BLE001  (SAM3 errors -> the geometric channel alone)
        logger.info("fixtures: SAM3 %r failed (%s)", prompt, e)
        return None
    if m is None:
        return None
    W = np.asarray(look.world)[m.mask].astype(np.float64)
    W = W[np.isfinite(W).all(1)]
    if len(W):
        g = SEARCH_OUT / 2
        W = W[_in_rect(W, body, g) & (W[:, 2] > body["bottom_z"] + 0.003)]
    return W if len(W) else None


def _roi(look: Look, body: dict) -> tuple[int, int, int, int] | None:
    """Image box (r0, r1, c0, c1) of the body rectangle grown by SEARCH_OUT / 2, between its bottom and top + 5 cm."""
    yaw = body["yaw"]
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    L, W = body["extents"]
    g = SEARCH_OUT / 2
    pts = np.array([np.r_[body["centre"] + a * (L / 2 + g) * u + b * (W / 2 + g) * v, z]
                    for a in (-1, 1) for b in (-1, 1) for z in (body["bottom_z"], body["top_z"] + 0.05)])
    rows, cols, depth = geometry.project(pts, look.K, look.T_cam2world)
    ok = np.isfinite(rows) & np.isfinite(cols) & (depth > 0)
    if not ok.any():
        return None
    H, Wd = look.rgb.shape[:2]
    r0, r1 = int(np.clip(np.floor(rows[ok].min()), 0, H)), int(np.clip(np.ceil(rows[ok].max()) + 1, 0, H))
    c0, c1 = int(np.clip(np.floor(cols[ok].min()), 0, Wd)), int(np.clip(np.ceil(cols[ok].max()) + 1, 0, Wd))
    return (r0, r1, c0, c1) if r1 > r0 and c1 > c0 else None


def _model_points(model: FixtureModel, P: np.ndarray) -> np.ndarray:
    """Points of a look that can belong to the model: inside its body rectangle grown by 4 cm (and SEARCH_OUT in front of
    a measured front), between its bottom and top + 5 cm."""
    if not len(P):
        return P
    body = _body(model)
    m = _in_rect(P, body, 0.04)
    if model.front is not None:
        s, t, _z, hw = _side_coords(P, body, _side_of(body, model.front))
        m |= (s > -0.02) & (s < SEARCH_OUT) & (np.abs(t) <= hw + SEARCH_OUT)
    m &= (P[:, 2] > body["bottom_z"] + TABLE_CUT) & (P[:, 2] < body["top_z"] + 0.05)
    return P[m]


def _in_rect(P: np.ndarray, body: dict, grow: float) -> np.ndarray:
    if not len(P):
        return np.zeros(0, dtype=bool)
    yaw = body["yaw"]
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    d = P[:, :2] - body["centre"]
    L, W = body["extents"]
    return (np.abs(d @ u) <= L / 2 + grow) & (np.abs(d @ v) <= W / 2 + grow)


def _xy_components(Q: np.ndarray) -> list[np.ndarray]:
    ij = np.floor(Q[:, :2] / CELL).astype(np.int64)
    i0 = ij.min(0)
    g = np.zeros(tuple(ij.max(0) - i0 + 1), dtype=bool)
    g[tuple((ij - i0).T)] = True
    lab, n = ndimage.label(g, structure=np.ones((3, 3), dtype=int))
    li = lab[tuple((ij - i0).T)]
    return [Q[li == j] for j in range(1, n + 1)]


def _body(model: FixtureModel) -> dict:
    """The measured body rectangle stored with every part (extra["body"]); else the origin with a generic 0.2 m square."""
    for ps in model.parts.values():
        b = ps.extra.get("body") if isinstance(ps.extra, dict) else None
        if b:
            return {"centre": np.asarray(b["centre"], dtype=np.float64), "yaw": float(b["yaw"]),
                    "extents": [float(b["extents"][0]), float(b["extents"][1])], "top_z": float(b["top_z"]),
                    "bottom_z": float(b["bottom_z"])}
    return {"centre": np.asarray(model.origin[:2], dtype=np.float64), "yaw": float(model.yaw), "extents": [0.2, 0.2],
            "top_z": float(model.origin[2]) + 0.2, "bottom_z": float(model.origin[2])}


def _body_json(body: dict) -> dict:
    return {"centre": _l2(body["centre"]), "yaw": round(float(body["yaw"]), 5),
            "extents": [round(float(x), 4) for x in body["extents"]], "top_z": round(float(body["top_z"]), 4),
            "bottom_z": round(float(body["bottom_z"]), 4)}


def _view_sigma(look: Look | None) -> float:
    if look is None:
        return VIEW_SIGMA["agent"]
    if look.cheap or look.res <= 256:
        return VIEW_SIGMA["cheap"]
    return VIEW_SIGMA["wrist"] if look.camera is Camera.WRIST else VIEW_SIGMA["agent"]


def _ext_sigma(look: Look | None) -> float:
    if look is None:
        return EXT_SIGMA["agent"]
    if look.cheap or look.res <= 256:
        return EXT_SIGMA["cheap"]
    return EXT_SIGMA["wrist"] if look.camera is Camera.WRIST else EXT_SIGMA["agent"]


# ---------------------------------------------------------------------------------------------------------- small helpers

def _no(why: dict | None, gate: str, **numbers) -> None:
    if why is not None:
        why["gate"], why["numbers"] = gate, {k: _num(v) for k, v in numbers.items()}
    return None


def _num(v):
    if isinstance(v, (np.floating, float)):
        return round(float(v), 4)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


def _failed(inst: Instance, stage: str, gate: str, numbers: dict, ctx: dict) -> None:
    """Log a failed fit (INFO) and record {gate, numbers, look_id} in inst.extra["fit_fail"] when the caller asked for it."""
    logger.info("fixtures.%s #%s %s: None at gate %s %s", stage, inst.id, inst.cls, gate, numbers)
    if isinstance(inst.extra, dict) and "fit_fail" in inst.extra:
        inst.extra["fit_fail"] = {"gate": gate, "numbers": numbers, "look_id": ctx.get("look_id")}
    return None


def _finite(P) -> np.ndarray:
    A = np.asarray(P, dtype=np.float64)
    if A.size == 0:
        return np.zeros((0, 3))
    A = A.reshape(-1, 3)
    return A[np.isfinite(A).all(1)]


def _drop_near(P: np.ndarray, refs: list[np.ndarray], r: float) -> np.ndarray:
    if not len(P) or not refs:
        return P
    d, _ = cKDTree(np.vstack(refs)).query(P, k=1)
    return P[d > r]


def _l2(v) -> list[float]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return [round(float(a[0]), 4), round(float(a[1]), 4)]


def _l3(v) -> list[float]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return [round(float(a[0]), 4), round(float(a[1]), 4), round(float(a[2]), 4)]
