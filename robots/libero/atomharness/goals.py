"""Goal atoms: normalization of planner atoms, target regions and perception-only
verification as PERCEPTION RELATIONS (on / in / open / closed / lit / table zone / held; Tri, unknown is never success), and
the ONLY Step factories: expand, transport / put-back / fixture steps and preconditions, plus paired spots.

Every relation is computed from measured masks + depth: the object's Measurement
(origin = measured BOTTOM CENTRE) and the target's measured Measurement or measured part model (fixtures.py: support z,
polygon, rim / floor, handle, face normal, extension, door angle, burner disc). Thresholds come from the demos' end-state
statistics (contracts.json handovers[label][sub]["end_state"], pooled by the label's labels.json target_kind, `end_state`) plus
the measurement sigma; without them a documented physical / robot-geometry fallback. No LIBERO region site, predicate
replica, asset size or BDDL zone is read; "closed" / "off" = pushed / turned to the mechanical stop (at_limit); relation
words of table zones are grounded in the robot base frame by the demos (`zone_grounding`).

goals never writes the registry, logs no receipt: fresh measurements and part states travel to the
executor in Verdict.meas / Verdict.parts.
"""
from __future__ import annotations

import dataclasses
import math
import re
from typing import TYPE_CHECKING

import numpy as np

from robots.libero.atomharness import config, fixtures, geometry, perception, registry  # noqa: F401  (deps)
from robots.libero.atomharness.schema import (TRANSPORT_KINDS, Camera, GoalAtom, HandState, InstStatus, Look, Measurement, ParsedAtom,
                                     PartsMap, PartState, PredKind, Region, Step, StepKind, TargetRef, Tri, Verdict)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from robots.libero.atomharness.perception import Perception
    from robots.libero.atomharness.registry import Registry
    from robots.libero.atomharness.schema import FixtureModel, Instance

K = PredKind
_PREDS = ("On", "In", "OnRegion", "Open", "Close", "TurnOn", "TurnOff")
# Relation words -> unit direction in the ROBOT BASE frame (x away from the base, y to its left). [dd] FALLBACK only:
# `zone_grounding` replaces it by the demos' measured offsets (an unseen word = the negation of its seen opposite).
_RELS = {"front": (1.0, 0.0), "behind": (-1.0, 0.0), "right": (0.0, 1.0), "left": (0.0, -1.0)}
_OPP = {"front": "behind", "behind": "front", "right": "left", "left": "right"}
_REL_RE = re.compile(r"\b(left|right|front|behind|back)\s+of\b")
# canonical part words per fixture category (language, not geometry): the parts a planner atom may name
_PART_WORDS = {"cabinet": ("top", "top_drawer", "middle_drawer", "bottom_drawer"), "stove": ("burner", "knob", "top"),
               "microwave": ("interior", "door", "top"), "rack": ("top",), "caddy": ("back_compartment",),
               "basket": ("interior",)}
_ONE_PART = {"basket": (K.IN_BASKET, "interior"), "stove": (K.ON_BURNER, "burner"), "microwave": (K.IN_MICROWAVE, "interior"),
             "rack": (K.ON_RACK, "top"), "caddy": (K.IN_CADDY, "back_compartment")}   # On / In a one-part target
_OPENING = (K.IN_BASKET, K.IN_DRAWER, K.IN_MICROWAVE, K.IN_CADDY)   # in_open / in_enclosure relations
_CONTACT = (K.ON_OBJECT, K.ON_BURNER, K.ON_CAB_TOP, K.ON_RACK)      # contact relations: UNKNOWN while held
_PAIR_KINDS = (K.IN_BASKET, K.ON_BURNER, K.ON_CAB_TOP)             # open targets two objects can share (pair_spots)
_PLACED = ("done", "done_at_limit", "unresolved")                  # atom statuses after a release onto the target
_LIVE = (InstStatus.RESTING, InstStatus.IN_FIXTURE)
_TAU0 = 0.002                   # [sensor] tau = sqrt(s_o^2 + s_r^2) + 0.002
_REST = 0.015                   # [sensor] "rests on z_s": |o.bottom_z - z_s| <= 0.015 (depth noise of a bottom estimate)
_RELEASE_DZ = 0.05              # [robot] "released": eef >= 5 cm above o.top_z (the fingers clear of the object)
_DESCENT_FLOOR = 0.01           # [dd] set_down's descent floor below a measured support (the stall finds the surface)
_CLOSE_E = 0.01                 # [dd] fallback closed residual of a drawer face (m) without demo end states
_CLOSE_THETA = 0.05             # [dd] fallback closed residual of a door (rad) without demo end states
_OPEN_E = 0.10                  # [dd] fallback "open" extension without demo end states / pull-travel prior
_MW_OPEN_MIN = math.radians(60)  # [dd] a door opened less than this blocks an insert (the hand needs the opening clear)
_FUSE_DZ = 0.02                  # [dd] a target measured this much taller than its stored height took in what stands on it
_CENTRED = 0.35                  # [dd] fallback acceptance radius = 0.35 x a round support's radius
_RACK_BAND = 0.03                # [dd] a rack-placed object's lowest point lies within this of the rack's top band
_ZONE_GAP = 0.02                 # [dd] fallback footprint gap of a table-zone spot along the relation word
_PAIR_CLEAR = 0.01               # [dd] footprint clearance between two objects sharing one target
_STALL_STOPS = ("stall", "pushed_to_stop", "door_stalled", "knob_stall")   # the mechanism hit its stop (at_limit evidence)


# ---- small readers

def _get(reg: Registry, iid) -> Instance | None:
    """The instance of any ID ever assigned: a same_as merge's alias resolves to the surviving instance (Registry.get),
    so an atom / step built before the merge still finds its object; None for None, a non-integer or an unassigned ID."""
    if iid is None or isinstance(iid, bool) or not isinstance(iid, (int, np.integer)):
        return None
    try:
        return reg.get(int(iid))
    except KeyError:
        return None


def _cinfo(inst: Instance | None):
    """The class prior (config.classes(): vocabulary + sizes measured on training layouts) of an instance, or None."""
    if inst is None:
        return None
    try:
        return config.classes().get(inst.cls)
    except Exception:              # noqa: BLE001 - a missing / placeholder class file is "no prior", never a crash
        return None


def _fixture_kind(inst: Instance, classes: dict) -> str | None:
    ci = classes.get(inst.cls)
    fk = getattr(ci, "fixture_kind", None) if ci is not None else None
    if fk is None and inst.fixture is not None:
        fk = inst.fixture.kind
    return fk


def _size_model(reg: Registry, iid):
    """What perception.measure takes as `cls`: Registry.size_model(iid) (instance-measured sizes + class prior
    fields) when the registry has it, else the class prior."""
    f = getattr(reg, "size_model", None)
    if callable(f):
        try:
            return f(int(iid))
        except (KeyError, TypeError, ValueError):
            return None
    return _cinfo(_get(reg, iid))


def _height(reg: Registry, iid) -> float | None:
    """Measured standing height of an instance: Registry.height when present, else its stored measurement, else the
    class prior's measured median height; None when nothing measured it."""
    f = getattr(reg, "height", None)
    if callable(f):
        try:
            h = f(int(iid))
            if h is not None:
                return float(h)
        except (KeyError, TypeError, ValueError):
            pass
    inst = _get(reg, iid)
    if inst is not None and inst.meas is not None and not inst.meas.lying:
        return float(inst.meas.top_z - inst.meas.bottom_z)
    ci = _cinfo(inst)
    size = getattr(ci, "size", None)
    return float(size[2]) if size else None


def _model(reg: Registry, tid, parts: PartsMap | None) -> tuple[Instance | None, FixtureModel | None]:
    """The STORED fixture model of tid, overlaid with the fresh parts of `parts`."""
    inst = _get(reg, tid)
    if inst is None or inst.fixture is None:
        return inst, None
    m = inst.fixture
    if parts and tid in parts:
        m = fixtures.with_parts(m, parts[tid])
    return inst, m


def degraded(atom: GoalAtom | None, registry: Registry) -> str | None:
    """Always None."""
    return None


def _radius(reg: Registry, iid) -> float:
    """Horizontal object radius 0.5 * max(measured footprint); unmeasured: the class prior's measured size; else 0.05 [dd]."""
    inst = _get(reg, iid)
    if inst is not None and inst.meas is not None:
        return 0.5 * float(max(inst.meas.extents))
    size = getattr(_cinfo(inst), "size", None)
    if size:
        return 0.5 * float(max(size[0], size[1]))
    return 0.05


def _tau(s_o: float, s_r: float) -> float:
    return math.hypot(s_o, s_r) + _TAU0


def _unit2(v) -> np.ndarray | None:
    v = np.asarray(v, dtype=np.float64).reshape(-1)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _half_along(extents, yaw, u) -> float:
    """Half extent of a measured footprint (extents (along yaw, across), yaw None = axis-aligned) along the unit xy u."""
    L, W = float(extents[0]), float(extents[1])
    a = 0.0 if yaw is None else float(yaw)
    c = abs(math.cos(a) * u[0] + math.sin(a) * u[1])
    s = abs(-math.sin(a) * u[0] + math.cos(a) * u[1])
    return 0.5 * (L * c + W * s)


_ROUND = 1.15                    # [phys] a footprint with long / short side below this is treated as round (yaw-symmetric)


def edge_along(m: Measurement, u) -> float:
    """Distance from a measured object's centre to its footprint edge along the unit xy u: the measured outline radius
    (extra "radius") or, for a near-round footprint (extents ratio < 1.15), half its larger extent; else the half extent of
    its measured box (extents, yaw) along u."""
    r = m.extra.get("radius") if isinstance(m.extra, dict) else None
    if r is not None:
        return float(r)
    L, W = float(max(m.extents)), float(min(m.extents))
    if W > 0 and L / W < _ROUND:
        return 0.5 * L
    return _half_along(m.extents, m.yaw, u)


# ---- data: demo end states and fixture priors (data/contracts.json, data/fixture_priors.json)

def _raw(name: str) -> dict:
    """The raw contracts ("contracts") / fixture priors ("priors") dict through config's loaders; {} when the file
    cannot be read."""
    fn = config.contracts_raw if name == "contracts" else config.fixture_priors
    try:
        return fn() or {}
    except (OSError, ValueError, KeyError):
        return {}


def _labels() -> dict:
    """labels.json "labels" (training-data label list: kind, target_kind, verb) or {}."""
    try:
        return config.labels().get("labels", {})
    except (OSError, ValueError, KeyError):
        return {}


def _q(v, i: int) -> float | None:
    """Element i of a [p5, p50, p95]-style list (a bare number = every quantile); None if absent / not finite."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        try:
            x = float(list(v)[i])
        except (IndexError, TypeError, ValueError):
            return None
    return x if math.isfinite(x) else None


_MIN_N = 3                       # [dd] a demo statistic counts only with at least this many measured segments


def _n_of(es: dict) -> int:
    try:
        return int(es.get("n", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _end_rows(kind_value: str, target_cls: str | None, obj_cls: str | None = None) -> list[tuple[str, str, dict]]:
    """One end_state row per label of that target_kind (its sub with the most measured segments: full / insert / operate
    end on the same demo frames), narrowed to the labels of the object class (labels.json obj_cls) when those have >= _MIN_N
    segments, else to the target class, else every label; [] when the chosen rows hold fewer than _MIN_N segments."""
    hand = _raw("contracts").get("handovers", {}) or {}
    labs = _labels()
    rows = []
    for label, subs in hand.items():
        if (labs.get(label) or {}).get("target_kind") != kind_value or not isinstance(subs, dict):
            continue
        best = None
        for sub, h in subs.items():
            es = (h or {}).get("end_state") if isinstance(h, dict) else None
            if es and not _n_of(es) and _n_of(h):
                es = {**es, "n": h.get("n")}               # a fixture end state counts the handover's measured segments
            if es and (best is None or _n_of(es) > _n_of(best[2])):
                best = (label, sub, es)
        if best is not None:
            rows.append(best)
    if target_cls is not None:
        rows = [r for r in rows if r[2].get("target_cls") in (None, target_cls)]
    if obj_cls is not None:
        mine = [r for r in rows if (labs.get(r[0]) or {}).get("obj_cls") == obj_cls]
        if sum(_n_of(r[2]) or 1 for r in mine) >= _MIN_N:
            return mine
    return rows if sum(_n_of(r[2]) or 1 for r in rows) >= _MIN_N else []


def end_state(kind, target_cls: str | None = None, obj_cls: str | None = None) -> dict | None:
    """Pooled demo end-state statistics of the relation `kind` (a PredKind or its value) over the labelled place / push /
    fixture demos of that kind (labels.json target_kind; `_end_rows`: object class first, then target class, >= _MIN_N
    segments). None without such data (callers fall back to measurement sigma + robot-geometry margins). Keys (each only
    when some label has it; the pooling keeps the envelope): "d_xy95" max p95 of |object centre - target ref| (m), "dz"
    (min p5, max p95) object bottom - target ref z, "extension" / "theta" / "red_frac" (min p5, median p50, max p95),
    "red_frac_before" (.., max p95), "red_threshold" (median of the labels' before / after midpoints), "n", "labels"."""
    kv = kind.value if isinstance(kind, PredKind) else str(kind)
    rows = _end_rows(kv, target_cls, obj_cls)
    if not rows:
        return None
    out: dict = {"labels": sorted({r[0] for r in rows}), "n": int(sum(_n_of(r[2]) for r in rows))}

    def col(key: str, i: int) -> list[float]:
        return [x for r in rows if (x := _q(r[2].get(key), i)) is not None]

    if d := col("d_xy", -1):
        out["d_xy95"] = max(d)
    if (lo := col("dz", 0)) and (hi := col("dz", -1)):
        out["dz"] = (min(lo), max(hi))
    for key in ("extension", "theta", "red_frac", "red_frac_before"):
        lo, mid, hi = col(key, 0), col(key, 1), col(key, -1)
        if lo and hi:
            out[key] = (min(lo), float(np.median(mid)) if mid else 0.5 * (min(lo) + max(hi)), max(hi))
    if thr := col("red_threshold", 0):
        out["red_threshold"] = float(np.median(thr))
    return out


def zone_grounding(rel: str) -> dict | None:
    """Demo grounding of a table-zone relation word in the robot base frame: pooled over every zone-place /
    push label (labels.json target_kind on_table_zone) whose relation word (end_state "rel_word", else the "<word> of" of the
    label text) is `rel` (direction = +offset_base) or its opposite (direction = -offset_base, "negated"). Returns {"u":
    unit xy, "gap": (p5, p50, p95) | None, "lateral": half width across u | None, "labels", "negated"} or None."""
    word = "behind" if rel == "back" else rel
    if word not in _RELS:
        return None
    rows = _end_rows(K.ON_ZONE.value, None)
    us, gaps, lats, labs, neg = [], [], [], [], False
    for label, _sub, es in rows:
        w = es.get("rel_word")
        if w is None:
            mt = _REL_RE.search(label)
            w = mt.group(1) if mt else None
        w = "behind" if w == "back" else w
        u = _unit2(es.get("offset_base")) if es.get("offset_base") is not None else None
        if u is None or w not in (word, _OPP.get(word)):
            continue
        sgn = 1.0 if w == word else -1.0
        neg = neg or sgn < 0
        us.append(sgn * u)
        labs.append(label)
        if (g := es.get("gap")) is not None and _q(g, 0) is not None:
            gaps.append((_q(g, 0), _q(g, 1), _q(g, -1)))
        sp = es.get("spread_base")
        if sp is not None:
            sp = np.asarray(sp, dtype=np.float64).reshape(-1)[:2]
            lats.append(float(abs(-u[1] * sp[0] + u[0] * sp[1])))
    if not us:
        return None
    u = _unit2(np.mean(us, axis=0))
    if u is None:
        return None
    gap = None
    if gaps:
        g = np.asarray(gaps, dtype=np.float64)
        gap = (float(np.min(g[:, 0])), float(np.median(g[:, 1])), float(np.max(g[:, 2])))
    return {"u": u, "gap": gap, "lateral": max(lats) if lats else None, "labels": sorted(set(labs)), "negated": neg}


def fixture_prior(model_or_cls, key: str):
    """fixture_priors.json[cls][key] (measured on demos / training layouts) of a fixture model or class key, else the entry
    of the first class with the same category ("kind") that has it, else None."""
    pri = _raw("priors")
    cls = getattr(model_or_cls, "cls", model_or_cls)
    kind = getattr(model_or_cls, "kind", None)
    e = pri.get(cls) if isinstance(pri, dict) else None
    if isinstance(e, dict) and key in e:
        return e[key]
    if kind is not None and isinstance(pri, dict):
        for k2 in sorted(pri):
            e2 = pri[k2]
            if isinstance(e2, dict) and e2.get("kind") == kind and key in e2:
                return e2[key]
    return None


# ---- measured part geometry (every key optional)

def _px(ps: PartState | None, *keys):
    """First present (not None) PartState.extra value among `keys`."""
    if ps is None:
        return None
    for k in keys:
        v = ps.extra.get(k)
        if v is not None:
            return v
    return None


def _pf(ps, *keys) -> float | None:
    v = _px(ps, *keys)
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _poly(v) -> np.ndarray | None:
    """A measured xy outline as its convex hull (CCW), or None below 3 finite vertices."""
    if v is None:
        return None
    P = np.asarray(v, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] < 3 or P.shape[1] < 2:
        return None
    P = P[:, :2][np.isfinite(P[:, :2]).all(axis=1)]
    if len(P) < 3:
        return None
    H = geometry._hull(P)
    return H if len(H) >= 3 else None


def poly_margin(xy, poly: np.ndarray) -> float:
    """Signed inside margin of a point in a convex CCW polygon: min over edges of the distance to the edge line, > 0 inside
    (exact), < 0 outside (|value| <= the Euclidean distance: a conservative FALSE test)."""
    p = np.asarray(xy, dtype=np.float64).reshape(-1)[:2]
    A, B = poly, np.roll(poly, -1, axis=0)
    e = B - A
    n = np.linalg.norm(e, axis=1)
    ok = n > 1e-9
    cr = (e[ok, 0] * (p[1] - A[ok, 1]) - e[ok, 1] * (p[0] - A[ok, 0])) / n[ok]
    return float(cr.min()) if len(cr) else -math.inf


def _obb(poly: np.ndarray | None, ref_xy, extents, yaw) -> tuple[np.ndarray, float, np.ndarray] | None:
    """(centre xy, yaw, half (2,)) of a measured outline: the min-area rectangle of the polygon, else (ref, yaw, extents/2)."""
    if poly is not None:
        c, a, (L, W) = geometry.min_area_rect(poly)
        return np.asarray(c, dtype=np.float64), float(a), np.array([L / 2, W / 2])
    if extents is not None and ref_xy is not None:
        ex = np.asarray(extents, dtype=np.float64).reshape(-1)[:2]
        if np.all(np.isfinite(ex)) and np.all(ex > 0):
            return np.asarray(ref_xy, dtype=np.float64)[:2], float(yaw or 0.0), ex / 2
    return None


def _mk_region(kind: str, centre, yaw: float, half2, *, z_window, radius, support, floor, contact, sigma, source,
               polygon=None) -> Region:
    half = np.array([float(half2[0]), float(half2[1]), 0.0])
    return Region(kind, np.asarray(centre, dtype=np.float64).reshape(3).copy(), geometry.rotz(yaw), half, z_window, radius,
                  support, floor, contact, float(sigma), source, polygon)


def region_margin(xy, region: Region) -> float:
    """Signed inside margin (m) of a point in a region's ACCEPTANCE area: a disc -> radius - d; a polygon / opening / zone ->
    the measured polygon (else its oriented box) margin, also capped by `radius` when one is set (demo end-state radius
    around the centre). > 0 inside."""
    p = np.asarray(xy, dtype=np.float64).reshape(-1)[:2]
    c = np.asarray(region.centre, dtype=np.float64)[:2]
    if region.kind == "disc":
        return float(region.radius or 0.0) - float(np.linalg.norm(p - c))
    poly = getattr(region, "polygon", None)
    if poly is not None and len(poly) >= 3:
        mg = poly_margin(p, np.asarray(poly, dtype=np.float64))
    else:
        q = np.asarray(region.R, dtype=np.float64)[:2, :2].T @ (p - c)
        h = np.asarray(region.half, dtype=np.float64)[:2]
        mg = float(np.min(h - np.abs(q)))
    if region.radius is not None:
        mg = min(mg, float(region.radius) - float(np.linalg.norm(p - c)))
    return float(mg)


def zone_margin(xy, region: Region) -> float:
    """Inside margin of a point in a table zone / target region (the push stop test of skill / primitives.plate_in_zone)."""
    return region_margin(xy, region)


def _footprint_margin(xy, region: Region) -> float:
    """Signed margin of a point inside the TARGET's own measured footprint (FALSE test: a centre off the target is not on /
    in it): a disc -> half[0] (the target's radius) - d; else the polygon / box as region_margin without the radius cap."""
    p = np.asarray(xy, dtype=np.float64).reshape(-1)[:2]
    c = np.asarray(region.centre, dtype=np.float64)[:2]
    if region.kind == "disc":
        return float(region.half[0]) - float(np.linalg.norm(p - c))
    return region_margin(p, dataclasses.replace(region, radius=None))


# ---- normalization

def normalize(plan_goal: list[ParsedAtom], registry: Registry, classes: dict, *, first_idx: int = 0, source: str = "planner"
              ) -> tuple[list[GoalAtom], list[str]]:
    """ParsedAtoms -> GoalAtoms by (pred, target class, part), setting the canonical part; invalid atoms are
    dropped with a problem string (returned, not raised), the accepted ones numbered first_idx, ... with raw = the ParsedAtom."""
    atoms: list[GoalAtom] = []
    problems: list[str] = []
    ids = set(registry.ids())
    for pa in plan_goal:
        res, err, warn = _norm_one(pa, registry, classes, ids)
        if err:
            problems.append(err)
            continue
        if warn:
            problems.append(warn)          # a warning has no "E_" prefix (receipt `plan` warnings: part_fixed / top_assumed)
        kind, obj, tgt, manner = res
        atoms.append(GoalAtom(idx=first_idx + len(atoms), kind=kind, obj=obj, target=tgt, manner=manner, source=source,
                              raw=dict(pa)))
    return atoms, problems


def _norm_one(pa: dict, reg: Registry, classes: dict, ids: set) -> tuple[tuple | None, str | None, str | None]:
    pos, pred = pa.get("pos"), pa.get("pred")
    tgt = pa.get("target") or {}
    if pred not in _PREDS:
        return None, f"E_PRED {pos}: unknown pred {pred!r}", None
    transport = pred in ("On", "In", "OnRegion")
    obj = pa.get("obj") if transport else None
    if transport:
        if obj not in ids:
            return None, f"E_OBJ {pos}: obj {obj!r} is not a registered instance", None
        if _fixture_kind(reg.get(obj), classes) is not None:
            return None, f"E_OBJ {pos}: obj {obj} ({reg.get(obj).cls}) is not a movable instance", None
    manner = "push" if transport and pa.get("manner") == "push" else None
    if "rel" in tgt or "ref" in tgt:                                # table zone {rel, ref}
        rel, ref = tgt.get("rel"), tgt.get("ref")
        if rel not in _RELS or ref not in ids:
            return None, f"E_TARGET {pos}: zone target {tgt!r} needs rel in {sorted(_RELS)} and a registered ref", None
        if pred not in ("OnRegion", "On") or ref == obj:
            return None, f"E_INCOMPATIBLE {pos}: {pred} with the table-zone target {tgt!r}", None
        return (K.ON_ZONE, obj, TargetRef(rel=rel, ref=ref), manner), None, None
    tid, part = tgt.get("id"), tgt.get("part")
    if tid not in ids:
        return None, f"E_TARGET {pos}: target {tgt!r} is not a registered instance", None
    if pred == "OnRegion" or tid == obj:
        return None, f"E_INCOMPATIBLE {pos}: {pred}({obj}, {tid})", None
    ti = reg.get(tid)
    fk = _fixture_kind(ti, classes)
    if fk is None:                                                  # a movable target: On(a, b)
        if pred not in ("On", "In"):
            return None, f"E_INCOMPATIBLE {pos}: {pred} of the movable instance {tid} ({ti.cls})", None
        if part is not None:
            return None, f"E_PART {pos}: part {part!r} is not valid for {ti.cls}", None
        return (K.ON_OBJECT, obj, TargetRef(id=tid), manner), None, None
    if part is not None and part not in _PART_WORDS.get(fk, ()):
        return None, f"E_PART {pos}: part {part!r} is not valid for {ti.cls}", None
    if pred in ("On", "In") and fk == "cabinet":
        warn = None
        if part is None and pred == "On":
            part, warn = "top", f"top_assumed {pos}: On({obj}, {tid}) without a part -> 'top'"
        if part is None or (part == "top" and pred == "In"):
            return None, f"E_INCOMPATIBLE {pos}: In a cabinet needs a '<level>_drawer' part", None
        return (K.ON_CAB_TOP if part == "top" else K.IN_DRAWER, obj, TargetRef(id=tid, part=part), manner), None, warn
    if pred in ("Open", "Close") and fk == "cabinet":
        if part is None or not part.endswith("_drawer"):
            return None, f"E_INCOMPATIBLE {pos}: {pred} a cabinet needs a '<level>_drawer' part", None
        return (K.OPEN_DRAWER if pred == "Open" else K.CLOSE_DRAWER, None, TargetRef(id=tid, part=part), None), None, None
    if pred in ("On", "In") and fk in _ONE_PART:
        kind, canon = _ONE_PART[fk]
    elif pred in ("Open", "Close") and fk == "microwave":
        kind, canon = (K.OPEN_MICROWAVE if pred == "Open" else K.CLOSE_MICROWAVE), "door"
    elif pred in ("TurnOn", "TurnOff") and fk == "stove":
        kind, canon = (K.TURN_ON if pred == "TurnOn" else K.TURN_OFF), "knob"
    else:
        return None, f"E_INCOMPATIBLE {pos}: {pred} a {fk} ({ti.cls})", None
    warn = None if part in (None, canon) else f"part_fixed {pos}: {pred}({tid}) part {part!r} -> {canon!r}"
    return (kind, obj if kind in TRANSPORT_KINDS else None, TargetRef(id=tid, part=canon),
            manner if kind in TRANSPORT_KINDS else None), None, warn


def fix_order(atoms: list[GoalAtom], order: list[int]) -> tuple[list[int], list[str]]:
    """Map planner positions to GoalAtom.idx through raw["pos"] and stable-sort: Open(part) before In(*, part) before
    Close(part); returns (idx list in execution order, warnings)."""
    warns: list[str] = []
    by_pos = {a.raw.get("pos"): a for a in atoms if isinstance(a.raw, dict) and "pos" in a.raw}
    seq: list[GoalAtom] = []
    for p in order:                                    # positions of dropped atoms are ignored
        a = by_pos.get(p)
        if a is not None and all(a.idx != b.idx for b in seq):
            seq.append(a)
    rest = sorted((a for a in atoms if all(a.idx != b.idx for b in seq)), key=lambda a: (a.raw.get("pos", math.inf), a.idx))
    if rest:
        warns.append(f"order_appended: positions {[a.raw.get('pos') for a in rest]} missing from order")
    seq += rest
    out: list[GoalAtom] = []
    todo = list(seq)
    while todo:          # stable topological sort: the first atom whose predecessors are all placed
        left = {b.idx for b in todo}
        pick = next((a for a in todo if not any(p.idx in left for p in _before(a, seq))), todo[0])
        todo = [b for b in todo if b.idx != pick.idx]
        out.append(pick)
    if [a.idx for a in out] != [a.idx for a in seq]:
        warns.append(f"order_fixed: {[a.idx for a in seq]} -> {[a.idx for a in out]}")
    return [a.idx for a in out], warns


def _slot(a: GoalAtom) -> tuple | None:
    """(fixture id, door / drawer part) an Open / In / Close atom acts on; In(mw, interior) maps to the door."""
    if a.kind in (K.OPEN_DRAWER, K.CLOSE_DRAWER, K.OPEN_MICROWAVE, K.CLOSE_MICROWAVE, K.IN_DRAWER, K.IN_MICROWAVE):
        part = a.target.part
        return a.target.id, ("door" if part == "interior" else part)
    return None


def _before(a: GoalAtom, seq: list[GoalAtom]) -> list[GoalAtom]:
    if a.kind in (K.IN_DRAWER, K.IN_MICROWAVE):
        pre = (K.OPEN_DRAWER, K.OPEN_MICROWAVE)
    elif a.kind in (K.CLOSE_DRAWER, K.CLOSE_MICROWAVE):
        pre = (K.IN_DRAWER, K.IN_MICROWAVE)
    else:
        return []
    return [b for b in seq if b.idx != a.idx and b.kind in pre and _slot(b) == _slot(a)]


def keep_atoms(registry: Registry, atoms: list[GoalAtom], perc: Perception, *, look: Look) -> list[GoalAtom]:
    """A stove lit at scan time (`lit` relation on look = scan.agent_look) that no atom mentions -> TURN_ON(stove) with
    source "keep", numbered from len(atoms) (an atom already TRUE is kept and protected)."""
    new: list[GoalAtom] = []
    for iid in sorted(registry.ids()):
        inst = registry.get(iid)
        if inst.fixture is None or inst.fixture.kind != "stove" or "burner" not in inst.fixture.parts:
            continue
        if any(a.kind in (K.TURN_ON, K.TURN_OFF) and a.target.id == iid for a in atoms):
            continue
        g = _burner_geom(inst.fixture)
        if g is None:
            continue
        ex = registry.exclude_points(near_xy=g[0], r=0.15, flat_unnamed_h=config.FLAT_PIECE_H)
        v, _ = _lit(perc, look, inst.fixture, g, ex)
        if v is Tri.TRUE:
            new.append(GoalAtom(idx=len(atoms) + len(new), kind=K.TURN_ON, obj=None, target=TargetRef(id=iid, part="knob"),
                                manner=None, source="keep", raw={}))
    return new


# ---- regions (measured)

def _burner_geom(m: FixtureModel) -> tuple[np.ndarray, float, float | None, float] | None:
    """(burner centre xy, support level z, measured radius | None, sigma_xy) of a stove model; None without a burner part."""
    ps = m.parts.get("burner")
    if ps is None:
        return None
    c = np.asarray(ps.ref_point, dtype=np.float64)
    z = _pf(ps, "z")
    if z is None:
        z = _pf(m.parts.get("top"), "z")
    if z is None:
        z = float(c[2])
    s = _pf(ps, "sigma_xy")
    return c[:2].copy(), float(z), _pf(ps, "radius"), float(s if s is not None else m.sigma_xy)


def _accept_radius(kind: K, target_cls: str | None, r_target: float | None, r_obj: float, obj_cls: str | None = None
                   ) -> tuple[float | None, str]:
    """Acceptance radius of an on-relation around the target centre. ON_OBJECT: place_radius.json (the training demos' true p95
    end offset), else the demos' p95 end-state offset
    (object class first, then the target class; their ref = the target object's measured top centre, the same point as
    the live centre). Every other kind, and without demo data: [phys + dd] max(r_target - r_obj, 0.35 r_target) (the
    object's footprint inside the target's, floored by a centred placement) -- D's place ref of a fixture target (the
    target's top centre) is not the measured part centre G tests against (a burner sits off the stove centre), so its
    offsets would mis-centre the test. None without either."""
    if kind is K.ON_OBJECT:                       # the demos' true end offset, per pair, else per support
        d = config.place_radius()
        e = (d.get("pairs") or {}).get(f"{obj_cls}|{target_cls}") or (d.get("supports") or {}).get(str(target_cls))
        if e is not None:
            return float(e["p95"]), "demo"
    es = end_state(kind, target_cls, obj_cls) if kind is K.ON_OBJECT else None
    if es is not None and es.get("d_xy95") is not None:
        return float(es["d_xy95"]), "demo"
    if r_target is None:
        return None, "none"
    return max(float(r_target) - float(r_obj), _CENTRED * float(r_target)), "fallback"


def _disc_object(b: Instance, m: Measurement, r_obj: float, obj_cls: str | None = None) -> Region:
    """ON_OBJECT: the target's measured footprint (disc of radius 0.5 max extents around its measured centre); acceptance
    radius from the demos (`_accept_radius`); the object's bottom rests between the target's bottom and top (plate top, bowl
    floor .. rim): z_window = (bottom - REST, top + REST)."""
    c = np.r_[np.asarray(m.centre_xy, dtype=np.float64)[:2], float(m.top_z)]
    r_b = 0.5 * float(max(m.extents))
    ra, src = _accept_radius(K.ON_OBJECT, b.cls, r_b, r_obj, obj_cls)
    return _mk_region("disc", c, 0.0, (r_b, r_b), z_window=(float(m.bottom_z) - _REST, float(m.top_z) + _REST), radius=ra,
                      support=float(m.top_z), floor=float(m.bottom_z), contact=b.id, sigma=float(m.sigma_xy),
                      source=f"measured:instance:{src}")


def _zone_region(atom: GoalAtom, reg: Registry, table_z: float | None, ref_m: Measurement | None = None) -> Region | None:
    """ON_ZONE: the spot lies along the relation word's direction u (robot base frame; demos via
    `zone_grounding`, else the [dd] table) beyond the reference's MEASURED edge: centre = ref centre + u (h_ref(u) + gap +
    h_obj(u)), h = measured half extents along u. Along u the zone spans the gap range (demo p5..p95, else [0, object
    extent along u] = "a footprint gap of at most one object width"); across u it spans the demo lateral
    spread, else the reference's half width (the object beside the reference, not past its side)."""
    t = atom.target
    ref = _get(reg, t.ref)
    if ref is None or t.rel not in _RELS:
        return None
    rm = ref_m if ref_m is not None else ref.meas
    if rm is None:
        return None
    gr = zone_grounding(t.rel)
    u = gr["u"] if gr is not None else np.asarray(_RELS[t.rel], dtype=np.float64)
    lat = np.array([-u[1], u[0]])
    h_ref = edge_along(rm, u)
    w_ref = edge_along(rm, lat)
    oi = _get(reg, atom.obj)
    om = oi.meas if oi is not None else None
    if om is not None:
        h_obj = edge_along(om, u)
    else:
        size = getattr(_cinfo(oi), "size", None)
        h_obj = 0.5 * float(min(size[0], size[1])) if size else 0.03
    if gr is not None and gr["gap"] is not None:
        g_lo, _g_mid, g_hi = gr["gap"]
        src = "demo"
    else:
        g_lo, g_hi = 0.0, max(2.0 * h_obj, 2.0 * _ZONE_GAP)
        src = "fallback" if gr is None else "demo_dir"
    g_lo = max(0.0, float(g_lo))
    g_hi = max(float(g_hi), g_lo + 0.01)
    half_lat = float(gr["lateral"]) if gr is not None and gr["lateral"] is not None else w_ref
    c_ref = np.asarray(rm.centre_xy, dtype=np.float64)[:2]
    c = c_ref + u * (h_ref + h_obj + 0.5 * (g_lo + g_hi))
    tz = float(table_z) if table_z is not None else float(rm.bottom_z)
    return _mk_region("zone", np.r_[c, tz], math.atan2(u[1], u[0]), (0.5 * (g_hi - g_lo), half_lat),
                      z_window=(tz - _REST, tz + _REST), radius=None, support=tz, floor=tz - _DESCENT_FLOOR, contact=None,
                      sigma=float(rm.sigma_xy), source=f"measured:zone:{t.rel}_of_{ref.id}:{src}")


_FACE_BACK = 0.01                # [dd] the drawer face plane lies this far behind the measured handle centre
_WALL = 0.02                     # [dd] drawer wall allowance inside the cabinet's measured width


def _drawer_open_volume(inst: Instance, m: FixtureModel, ps: PartState, table_z: float | None, s: float) -> Region | None:
    """The interior of an OPENED drawer whose cavity was not seen, from measured geometry only [phys: the space pulled out
    in front of the cabinet body, behind the drawer face, is the drawer's]: along the measured face normal n from the face
    (handle centre - _FACE_BACK n) back by the measured extension e, across n the cabinet's measured width (its instance
    footprint along the face) - _WALL each side, z from the table + REST to the handle height (the drawer floor lies below
    its handle). None when e < 3 cm or the normal / handle / cabinet width is unmeasured."""
    e = _pf(ps, "extension")
    if e is None and ps.joint is not None:
        e = -float(ps.joint)
    nv = _px(ps, "face_normal")
    n = _unit2(nv) if nv is not None else (_unit2(m.front) if m.front is not None else None)
    h = _px(ps, "handle")
    h = np.asarray(h if h is not None else ps.ref_point, dtype=np.float64).reshape(-1)
    if e is None or e < 0.03 or n is None or len(h) < 3 or inst is None or inst.meas is None:
        return None
    lat = np.array([-n[1], n[0]])
    w = edge_along(inst.meas, lat) - _WALL
    if w <= 0.02:
        return None
    face = h[:2] - _FACE_BACK * n
    c = face - 0.5 * e * n
    lo = (float(table_z) if table_z is not None else float(inst.meas.bottom_z)) + _REST
    return _mk_region("opening", np.r_[c, h[2] - 0.03], math.atan2(n[1], n[0]), (0.5 * e, w), z_window=(lo, float(h[2])),
                      radius=None, support=None, floor=None, contact=None, sigma=s, source="estimate:drawer_open_volume")


def region_for(atom: GoalAtom, registry: Registry, scene=None, *, table_z: float, parts: PartsMap | None = None
               ) -> Region | None:
    """The ONE Region builder from the STORED measurements / part models, with `parts` as a fresh overlay. `scene`
    is ignored. Kinds: "disc" (plate, burner), "polygon" (cabinet top, rack), "opening" (basket,
    compartment, drawer interior, microwave cavity: support_top_z = floor, z_window = (floor - REST, rim)), "zone".
    None when the needed part / measurement is missing (an unmeasured target is never guessed)."""
    k = atom.kind
    if k is K.ON_OBJECT:
        b = _get(registry, atom.target.id)
        oi = _get(registry, atom.obj)
        return None if b is None or b.meas is None else _disc_object(b, b.meas, _radius(registry, atom.obj),
                                                                     oi.cls if oi is not None else None)
    if k is K.ON_ZONE:
        return _zone_region(atom, registry, table_z)
    if k not in TRANSPORT_KINDS:
        return None
    inst, m = _model(registry, atom.target.id, parts)
    if m is None:
        return None
    r_obj = _radius(registry, atom.obj)
    if k is K.ON_BURNER:
        g = _burner_geom(m)
        if g is None:
            return None
        c, z, r_b, s = g
        if r_b is None:
            return None
        ra, src = _accept_radius(k, None, r_b, r_obj)
        # FALSE boundary [phys]: the object's footprint no longer overlaps the burner disc (centre beyond r_b + r_obj): two
        # objects sharing one burner (pair_spots) sit off its centre and stay in the band, never FALSE
        return _mk_region("disc", np.r_[c, z], 0.0, (r_b + r_obj, r_b + r_obj), z_window=(z - _REST, z + _REST), radius=ra,
                          support=z, floor=z - _DESCENT_FLOOR, contact=inst.id, sigma=s, source=f"measured:burner:{src}")
    ps = m.parts.get(atom.target.part)
    if ps is None:
        return None
    s = _pf(ps, "sigma_xy")
    s = float(s if s is not None else m.sigma_xy)
    ref = np.asarray(ps.ref_point, dtype=np.float64)
    if k in (K.ON_CAB_TOP, K.ON_RACK):
        poly = _poly(_px(ps, "polygon"))
        box = _obb(poly, ref[:2], _px(ps, "extents"), _pf(ps, "yaw"))
        z = _pf(ps, "z")
        if box is None or z is None:
            return None
        ra = None                                   # physical: the centre over the measured support polygon
        if k is K.ON_RACK:
            lo = (_pf(ps, "cradle_z") if _pf(ps, "cradle_z") is not None else z) - _RACK_BAND
            zw = (lo, z + _RACK_BAND)
        else:
            zw = (z - _REST, z + _REST)
        return _mk_region("polygon", np.r_[box[0], z], box[1], box[2], z_window=zw, radius=ra, support=z,
                          floor=z - _DESCENT_FLOOR, contact=inst.id, sigma=s,
                          source=f"measured:{atom.target.part}:polygon", polygon=poly)
    if k is K.IN_DRAWER:
        if ps.joint is None and _pf(ps, "extension") is None:                  # an unmeasured drawer
            return None
        poly = _poly(_px(ps, "cavity_polygon"))
        floor = _pf(ps, "cavity_floor_z", "floor_z")
        if poly is not None and floor is not None:
            box = _obb(poly, None, None, None)
            # upper bound = what lies above the opening (drawer_ceiling: measured ceiling / next handle / cabinet top), not
            # the cavity points' p95 (an object inside raises it): an object above it cannot be in the drawer
            return _mk_region("opening", np.r_[box[0], floor], box[1], box[2],
                              z_window=(floor - _REST, drawer_ceiling(m, atom.target.part)), radius=None, support=floor,
                              floor=floor - _DESCENT_FLOOR, contact=None, sigma=s, source="measured:drawer_cavity",
                              polygon=poly)
        vol = _drawer_open_volume(inst, m, ps, table_z, s)                    # cavity unseen: the pulled-out volume
        if vol is not None:
            return vol
        sc = _px(ps, "site_centre")                                            # P's interior estimate (cavity unseen)
        if sc is None:
            return None
        sc = np.asarray(sc, dtype=np.float64).reshape(3)
        return _mk_region("opening", sc, m.yaw, (0.0, 0.0), z_window=None, radius=None, support=floor, floor=None,
                          contact=None, sigma=s, source="estimate:drawer_site_centre")
    # IN_BASKET / IN_CADDY / IN_MICROWAVE: a measured opening
    poly = _poly(_px(ps, "polygon"))
    box = _obb(poly, ref[:2], _px(ps, "extents"), _pf(ps, "yaw"))
    floor = _pf(ps, "floor_z", "z")
    if box is None or floor is None:
        return None
    rim = _pf(ps, "rim_z")
    if rim is None or rim < floor + 0.02:          # no wall rim (a cavity's lower lip): the measured ceiling bounds it
        rim = _pf(ps, "ceiling_z")
    return _mk_region("opening", np.r_[box[0], floor], box[1], box[2], z_window=(floor - _REST, rim), radius=None,
                      support=floor, floor=floor - _DESCENT_FLOOR, contact=None, sigma=s,
                      source=f"measured:{atom.target.part}", polygon=poly)


# ---- verification (perception relations)

_GRIP_PAD = 0.005               # [dd] held: the demo grip-width range widened by 5 mm


def held_relation(width: float, grip_width, *, spot_empty, in_fingers, empty_w: float | None = None,
                  open_w: float | None = None) -> Verdict:
    """held(o): TRUE iff the finger width lies in the demos' grip-width range of o's class (p5 - 5 mm ..
    p95 + 5 mm; without it, between the robot's empty and open widths), o's pre-grasp spot is seen empty and o is not seen
    outside the fingers (in_fingers TRUE or UNKNOWN); FALSE iff the width is at the closed value (<= empty_w), the hand is
    open, or o is still at its spot; else UNKNOWN. spot_empty / in_fingers: Tri | bool | None (None = not looked)."""
    def tri(x) -> Tri:
        return x if isinstance(x, Tri) else Tri.UNKNOWN if x is None else (Tri.TRUE if x else Tri.FALSE)

    ew = float(empty_w if empty_w is not None else config.empty_w(None))
    ow = float(open_w if open_w is not None else config.OPEN_W)
    lo, hi, src = ew, ow, "robot"
    if grip_width is not None and _q(grip_width, 0) is not None and _q(grip_width, -1) is not None:
        lo, hi, src = max(ew, _q(grip_width, 0) - _GRIP_PAD), min(ow, _q(grip_width, -1) + _GRIP_PAD), "demo"
    se, inf = tri(spot_empty), tri(in_fingers)
    ev = {"width": float(width), "range": [lo, hi], "range_source": src, "spot_empty": se.value, "in_fingers": inf.value}
    if width <= ew or width >= ow:
        return Verdict(Tri.FALSE, float(width) - ew, 0.0, reason="closed_on_nothing" if width <= ew else "hand_open",
                       evidence=ev)
    if se is Tri.FALSE:
        return Verdict(Tri.FALSE, reason="object_at_spot", evidence=ev)
    if lo <= width <= hi and se is Tri.TRUE and inf is not Tri.FALSE:
        return Verdict(Tri.TRUE, reason="held", evidence=ev)
    return Verdict(Tri.UNKNOWN, reason="width_out_of_range" if not lo <= width <= hi else "unconfirmed", evidence=ev)


def verify(atom: GoalAtom, registry: Registry, perc: Perception, scene=None, *, hand: HandState,
           looks: list[Look] | None = None, allow_motion: bool = True, last_stop: str | None = None) -> Verdict:
    """Verdict of one atom as a perception relation, measured in `looks` first (allow_motion=False: no arm-moving look;
    nor while the hand holds something or is shut, `_hand_free`); at_limit needs a stall stop in `last_stop`
    plus the measured residual (closed / off = at the mechanical stop). Fresh measurements / parts go to Verdict.meas /
    .parts; no registry write. `scene` is ignored."""
    if atom.kind in TRANSPORT_KINDS:
        return _verify_transport(atom, registry, perc, hand, looks, allow_motion)
    if atom.kind in (K.TURN_ON, K.TURN_OFF):
        return _verify_red(atom, registry, perc, looks, allow_motion, last_stop, hand)
    return _verify_joint(atom, registry, perc, looks, allow_motion, last_stop, hand)


def _hand_free(reg: Registry, hand: HandState) -> bool:
    """An arm-moving look may run: nothing held (registry, hand belief) and the gripper commanded open. Every look travel
    here is a not-holding one (verify holds no carry_z) and commands a[6] = -1: on a holding hand Robot refuses that opening
    and the arm would carry the object at free speed; a shut fist is never moved by a look (perception's rule)."""
    return reg.held() is None and hand.held_id is None and float(hand.cmd) <= 0 and not hand.blocked


def _iter_looks(perc: Perception, looks, *, move: bool, above=None, poi=None):
    """The looks of one verification, taken lazily: the given ones, then (move: motion allowed and the hand free,
    `_hand_free`) a wrist look from above and an agent 1024 after parking, else an agent 1024 at the current pose; each look
    id once."""
    seen: set[int] = set()
    for lk in looks or ():
        if lk is not None and lk.look_id not in seen:
            seen.add(lk.look_id)
            yield lk
    if move and above is not None:
        lk = perc.look_from_above(above[0], above[1], purpose="verify")
        if lk is not None and lk.look_id not in seen:
            seen.add(lk.look_id)
            yield lk
    if move and poi is not None:
        perc.park_arm_if_occluding(np.asarray(poi, float).reshape(-1, 3))
    lk = perc.look(Camera.AGENT, 1024, purpose="verify")
    if lk.look_id not in seen:
        yield lk


def _held_origin(inst: Instance, hand: HandState) -> np.ndarray:
    """Registry.predict's HELD rule from the hand's eef (verify holds no robot): bottom centre = eef - held offset,
    eef z - hang (origin = measured bottom centre)."""
    off = inst.held_offset_xy if inst.held_offset_xy is not None else np.zeros(2)
    hang = inst.hang if inst.hang is not None else 0.0
    e = np.asarray(hand.eef, float)
    return np.array([e[0] - off[0], e[1] - off[1], e[2] - hang])


def _released(o: Measurement, inst: Instance, hand: HandState) -> bool:
    return bool(hand.open) and float(hand.eef[2]) >= o.top_z + _RELEASE_DZ and inst.status is not InstStatus.HELD


def _verify_transport(atom: GoalAtom, reg: Registry, perc: Perception, hand: HandState, looks, allow_motion: bool) -> Verdict:
    k, t = atom.kind, atom.target
    oi = _get(reg, atom.obj)
    if oi is None:
        return Verdict(Tri.UNKNOWN, reason="object_unknown")
    if k is K.IN_DRAWER and reg.in_closed_container(oi.id):
        # the content moves with the drawer; a TRUE made with the drawer open is carried through the Close
        prev = atom.verdict
        if prev is not None and prev.value is Tri.TRUE:
            return Verdict(Tri.TRUE, prev.margin, prev.tol, reason="carried_through_close", evidence={"carried": True})
        return Verdict(Tri.UNKNOWN, reason="drawer_closed", evidence={"carried": False})
    held = oi.status is InstStatus.HELD
    if held and k in _CONTACT:
        return Verdict(Tri.UNKNOWN, reason="held", evidence={"held": True})
    move = allow_motion and not held and _hand_free(reg, hand)
    pred_o = _held_origin(oi, hand) if held else np.asarray(reg.predict(oi.id)[0], float)
    want: dict[int, tuple] = {}            # iid -> (pred origin, size model, keep); only o and the ref ask for more looks
    drivers: list[int] = []
    if not held:
        # keep rule; not the target of an On(object, object): its points in the object's mask pull the centre onto it
        want[oi.id] = (pred_o, _size_model(reg, oi.id), (oi.id,) if k is K.ON_OBJECT else tuple(i for i in (oi.id, t.id) if i is not None))
        drivers.append(oi.id)
    bi = _get(reg, t.id) if k is K.ON_OBJECT else _get(reg, t.ref) if k is K.ON_ZONE else None
    if bi is not None and bi.status in _LIVE and bi.fixture is None:     # a fixture reference does not move: stored
        pb = np.asarray(reg.predict(bi.id)[0], float)
        want[bi.id] = (pb, _size_model(reg, bi.id), tuple(i for i in (bi.id, reg.support_of(bi.id)) if i is not None))
        drivers.append(bi.id)
        if k is K.ON_OBJECT:
            for n in reg.near(pb[:2], 0.10, exclude=(oi.id, bi.id)):         # neighbours for the third-instance test
                cn = _cinfo(n)
                if n.status in _LIVE and n.meas is not None and n.fixture is None and getattr(cn, "fixture_kind", None) is None:
                    want[n.id] = (np.asarray(reg.predict(n.id)[0], float), _size_model(reg, n.id),
                                  tuple(i for i in (n.id, reg.support_of(n.id)) if i is not None))
    _, tm = _model(reg, t.id, None) if k is K.IN_DRAWER else (None, None)
    h_o = _height(reg, oi.id)
    above = (pred_o[:2], float(pred_o[2] + (h_o if h_o is not None else 0.10)))
    meas: dict[int, Measurement] = {}
    cam: dict[int, Camera] = {}            # iid -> camera of the look that measured it (IN_MICROWAVE: TRUE from a wrist look)
    o_held = None
    ps_fresh = None
    used: list[int] = []
    for lk in _iter_looks(perc, looks, move=move, above=above, poi=[pred_o]):
        used.append(lk.look_id)
        for iid, (p, c, keep) in want.items():
            if iid not in meas:
                m = perc.measure(lk, p, c, exclude=reg.exclude_points(keep=keep))
                if m is not None:
                    meas[iid], cam[iid] = m, lk.camera
        if held and o_held is None and lk.camera is Camera.AGENT and not lk.cheap:
            o_held = perc.measure_held(lk, oi, _size_model(reg, oi.id), pred_origin=pred_o,
                                       exclude=reg.exclude_points(keep=(oi.id,), near_xy=np.asarray(hand.eef)[:2], r=0.20))
        if tm is not None and ps_fresh is None:       # IN_DRAWER: the cavity / extension measured in this verification's looks
            ps_fresh = fixtures.refresh_part(tm, t.part, perc, purpose="verify", look=lk)
        if all(i in meas for i in drivers) and (not held or o_held is not None):
            break
    fused = None
    standing = False
    if k is K.ON_OBJECT and bi is not None and bi.id in meas:
        fresh = meas[bi.id]
        stands = _stands_on(fresh, bi.meas, h_o)
        if stands or _fused(fresh, bi.meas):
            if stands:
                config.rule("target_rose", rise=round(float(fresh.top_z) - float(bi.meas.top_z), 3))
            # a resting target does not rise [phys]: the fresh target mask took in the object standing on it (a plate measured
            # 5-7 cm tall, or only the top of a mug on it); its stored measurement is used and the fused one is never stored
            fused = float(fresh.top_z - fresh.bottom_z)
            meas = {i: m for i, m in meas.items() if i != bi.id}
            if stands and oi.id in meas and _over(meas[oi.id], bi.meas):
                # the object's measurement lies on the target: its mask is the target's blob (with or without the
                # object), whose centre is the target's. What rose over the target is the object: its measurement, standing on
                # the target's top. Measured off the target it stays: then something else stands there
                bottom = float(bi.meas.top_z)
                meas[oi.id] = dataclasses.replace(fresh, origin=np.r_[np.asarray(fresh.origin, float)[:2], bottom], bottom_z=bottom)
                standing = True
                config.rule("standing", rise=round(float(fresh.top_z) - float(bi.meas.top_z), 3))
    out_meas = {i: m for i, m in meas.items() if reg.get(i).status in _LIVE}          # never a HELD instance
    parts = {t.id: {t.part: ps_fresh}} if ps_fresh is not None else {}
    o = o_held if held else meas.get(oi.id)
    if k is K.ON_OBJECT:
        bm = (meas.get(bi.id) or bi.meas) if bi is not None else None
        region = _disc_object(bi, bm, 0.5 * float(max(o.extents)) if o is not None else _radius(reg, oi.id), oi.cls) \
            if bm is not None else None
    elif k is K.ON_ZONE:
        rm = (meas.get(bi.id) or bi.meas) if bi is not None else None
        region = _zone_region(atom, reg, perc.table_z, rm)
    else:
        region = region_for(atom, reg, table_z=perc.table_z, parts=parts or None)
    ev: dict = {"look_ids": used, "held": held}
    if fused is not None:
        ev["target_fused_h"] = fused
    if standing:
        ev["object_from_target_mask"] = True
    if o is not None:
        ev.update(o_xyz=[float(v) for v in o.origin], s_o=float(o.sigma_xy), o_bottom_z=float(o.bottom_z))
        ev.update(o_top_z=float(o.top_z), o_ext=[round(float(v), 4) for v in o.extents], o_n=int(o.n_points),
                  o_cam=str(getattr(cam.get(oi.id), "value", None)), pred_o=[round(float(v), 4) for v in pred_o])   # diagnostic
    if region is not None:
        ev.update(region_source=region.source, s_r=float(region.sigma))
    released = o is not None and not held and _released(o, oi, hand)
    if k is K.ON_OBJECT:
        value, margin, tol, reason = _eval_on(o, region, released, ev, between=_third_between(o, bi, oi, meas, reg)
                                              if o is not None and bi is not None and (meas.get(bi.id) or bi.meas) else None)
        if value is Tri.TRUE and _collapsed(o, oi, reg, ev):          # fell over at the target: not accepted
            value, reason = Tri.UNKNOWN, "toppled"
    elif k is K.ON_ZONE:
        value, margin, tol, reason = _eval_zone(o, region, released, held, perc.table_z, ev)
    elif k in _OPENING:
        # an opening holds the object by its walls / floor (no contact term): the hand must have let go (open, not
        # holding), it need not be 5 cm clear yet (a VLA place's release pose verifies the drawer before the full-chain close)
        let_go = o is not None and not held and bool(hand.open) and oi.status is not InstStatus.HELD
        value, margin, tol, reason = _eval_opening(atom, o, region, oi, reg, let_go, perc.table_z, ev,
                                                   Camera.AGENT if held else cam.get(oi.id))
    else:
        value, margin, tol, reason = _eval_on(o, region, released, ev, table_z=perc.table_z, rack=k is K.ON_RACK)
    return Verdict(value, margin, tol, reason=reason, evidence=ev, meas=out_meas, parts=parts)


def _collapsed(o: Measurement | None, oi: Instance, reg: Registry, ev: dict) -> bool:
    """The object's fresh measurement is much lower than its class's measured (median) height
    (config.ON_OBJECT_MIN_HEIGHT_RATIO): it lies on its side at the target. Evidence `height_ratio`. No sized class prior
    (or no measurement): never."""
    f = getattr(reg, "_prior_size", None)
    ps = f(oi) if callable(f) else None
    if o is None or ps is None or float(ps[2]) <= 0:
        return False
    ratio = float(o.top_z - o.bottom_z) / float(ps[2])
    ev["height_ratio"] = round(ratio, 3)
    return ratio < config.ON_OBJECT_MIN_HEIGHT_RATIO


def _stands_on(fresh: Measurement, stored: Measurement | None, h_obj: float | None) -> bool:
    """A resting target whose measured top rose by at least half the object's height has the object standing on it
    (the mask may hold only that top, so its height alone does not show it: `_fused`). No stored measurement (or a lying
    one) or no object height: never."""
    if fresh is None or stored is None or getattr(stored, "lying", False) or h_obj is None:
        return False
    return float(fresh.top_z) - float(stored.top_z) >= max(_FUSE_DZ, 0.5 * float(h_obj))


def _over(o: Measurement, target: Measurement) -> bool:
    """The measured centre of `o` lies on the target's measured footprint."""
    d = float(np.linalg.norm(np.asarray(o.centre_xy, float)[:2] - np.asarray(target.centre_xy, float)[:2]))
    return d < 0.5 * float(max(target.extents))


def _fused(fresh: Measurement, stored: Measurement | None) -> bool:
    """A resting target measured more than _FUSE_DZ taller than its stored measurement took in what stands on it. No stored
    measurement (or a lying one): never."""
    if fresh is None or stored is None or getattr(stored, "lying", False):
        return False
    return float(fresh.top_z - fresh.bottom_z) > float(stored.top_z - stored.bottom_z) + _FUSE_DZ


def _third_between(o: Measurement, bi: Instance, oi: Instance, meas: dict, reg: Registry) -> int | None:
    """A registered movable k (not o, not b) under o's centre, on b or above it and below o (bowl-on-bowl [chk]); fresh
    measurements win over stored ones."""
    bm = meas.get(bi.id) or bi.meas
    for i in sorted(reg.ids()):
        k = reg.get(i)
        if i in (oi.id, bi.id) or k.status not in _LIVE or k.fixture is not None:
            continue
        ck = _cinfo(k)
        km = meas.get(i) or k.meas
        if km is None or getattr(ck, "fixture_kind", None) is not None:
            continue
        under = float(np.linalg.norm(np.asarray(km.centre_xy) - np.asarray(o.centre_xy))) < 0.5 * max(km.extents)
        if under and km.bottom_z >= bm.bottom_z - 0.005 and km.bottom_z < o.bottom_z - 0.002:
            return i
    return None


def _eval_on(o, region, released: bool, ev: dict, *, between: int | None = None, table_z: float | None = None,
             rack: bool = False) -> tuple:
    """on_support(o, S) (plate, bowl, burner disc, cabinet top, rack): TRUE iff released, the bottom inside S's z window
    (resting on its measured surface) and the centre inside the acceptance area by tau (demo end-state radius, else the
    physical fallback); FALSE iff the centre is off S's own measured footprint by tau, the bottom lies below the window by
    more than REST (a lower surface: the table beside it), a third instance lies between, or (rack) it rests on the table;
    else UNKNOWN (band / not released / not resting)."""
    if region is None:
        return Tri.UNKNOWN, None, None, "target_unmeasured"
    if o is None:
        return Tri.UNKNOWN, None, None, "object_unmeasured"
    xy = np.asarray(o.centre_xy, dtype=np.float64)[:2]
    margin = region_margin(xy, region) if region.radius is not None or region.kind != "disc" else -math.inf
    foot = _footprint_margin(xy, region)
    tol = _tau(float(o.sigma_xy), float(region.sigma))
    if ":demo" in region.source and region.radius is not None and math.isfinite(margin):
        # a demo radius is where successful demos ENDED (the success boundary lies at or beyond it): a measured centre
        # within it + tau may truly lie inside it, so the radius test is lenient by tau ("inside S + tau");
        # the physical fallback radius stays strict (inside by tau)
        # TRUE inside the demos' radius; the band beyond it is UNKNOWN (a re-place), not TRUE: with the old + 2 tau a
        # bowl 3-5 cm off the plate's centre, resting on its rim, passed
        margin = min(margin + tol, foot) if region.kind != "disc" else margin + tol
    lo, hi = region.z_window
    b = float(o.bottom_z)
    rests = lo <= b <= hi
    on_table = table_z is not None and abs(b - float(table_z)) <= _REST
    ev.update(margin=margin if math.isfinite(margin) else None, foot_margin=foot, bottom_dz=b - float(region.support_top_z),
              rests=rests, released=released, between=between, accept_radius=region.radius)
    if between is not None:
        return Tri.FALSE, margin, tol, "third_between"
    if foot <= -tol:
        return Tri.FALSE, margin, tol, "off_target"
    if b < lo - _REST:
        return Tri.FALSE, margin, tol, "below_target"
    if rack and on_table:
        return Tri.FALSE, margin, tol, "on_table"
    if margin >= tol and released and rests:
        return Tri.TRUE, margin, tol, "on_target"
    why = ("band" if margin < tol else "not_released" if not released else "not_resting")
    return Tri.UNKNOWN, (margin if math.isfinite(margin) else None), tol, why


def _eval_zone(o, region, released: bool, held: bool, table_z, ev: dict) -> tuple:
    """on_zone(o, rel, ref): TRUE iff released, resting on the table and the centre inside the zone by tau; FALSE iff the
    centre is outside the zone by tau; else UNKNOWN."""
    if region is None:
        return Tri.UNKNOWN, None, None, "zone_unknown"
    if o is None:
        return Tri.UNKNOWN, None, None, "object_unmeasured"
    margin = region_margin(o.centre_xy, region)
    tol = _tau(float(o.sigma_xy), float(region.sigma))
    tz = float(table_z) if table_z is not None else float(region.support_top_z)
    on_table = abs(float(o.bottom_z) - tz) <= _REST
    ev.update(zone_margin=margin, on_table=on_table, released=released)
    if margin <= -tol:
        return Tri.FALSE, margin, tol, "off_zone"
    if margin >= tol and not held and released and on_table:
        return Tri.TRUE, margin, tol, "in_zone"
    return Tri.UNKNOWN, margin, tol, "band" if margin < tol else ("held" if held else "not_resting")


def _eval_opening(atom, o, region, oi, reg, released: bool, table_z, ev: dict, o_cam: Camera | None) -> tuple:
    """in_open (basket, compartment) / in_enclosure (drawer, microwave cavity): TRUE iff let go (`released`: hand open,
    object not held), the centre inside the measured opening by tau and the bottom between the floor (- REST) and the rim; FALSE iff the centre is outside by tau,
    the bottom lies below the floor (on the table under / beside it) or above the rim (on the rim), or it rests on the
    table; the microwave: TRUE only from a wrist look into the opening (an agent look gives at most UNKNOWN), FALSE also
    off the body footprint or on its roof. An unmeasured interior (drawer cavity unseen) gives only the FALSE tests."""
    k = atom.kind
    ti, m = _model(reg, atom.target.id, None)
    if o is None:
        if k is K.IN_MICROWAVE and region is not None:
            return _interior_unmeasured(oi, region, ev, None, None, "interior_unmeasurable")
        return Tri.UNKNOWN, None, None, "object_unmeasured" if region is not None else (
            "no_fixture_model" if m is None else "part_unmeasured")
    tol = _tau(float(o.sigma_xy), float(region.sigma if region is not None else (m.sigma_xy if m is not None else 0.01)))
    b = float(o.bottom_z)
    on_table = table_z is not None and abs(b - float(table_z)) <= _REST
    if k is K.IN_MICROWAVE and m is not None:                 # body / roof FALSE tests need no interior measurement
        out, roof = _mw_outside(o, m, tol)
        ev.update(outside_body=out, on_roof=roof)
        if out or roof:
            return Tri.FALSE, None, tol, "outside_body" if out else "on_roof"
    if region is None:
        return Tri.UNKNOWN, None, None, "no_fixture_model" if m is None else "part_unmeasured"
    measured = region.z_window is not None and (region.support_top_z is not None or region.z_window[0] is not None) and (
        getattr(region, "polygon", None) is not None or float(np.min(np.asarray(region.half)[:2])) > 0)
    if not measured:
        ev.update(on_table=on_table)
        if on_table:
            return Tri.FALSE, None, tol, "on_table"
        return Tri.UNKNOWN, None, tol, "interior_unmeasured"
    margin = region_margin(o.centre_xy, region)
    floor = float(region.support_top_z) if region.support_top_z is not None else float(region.z_window[0]) + _REST
    rim = region.z_window[1]
    below = b < floor - _REST - float(o.sigma_z)
    on_rim = rim is not None and b > float(rim) + _REST
    sits = b <= (float(rim) if rim is not None else floor + _REST + float(o.sigma_z))
    ev.update(margin=margin, floor_dz=b - floor, rim_z=rim, on_table=on_table, released=released)
    if margin <= -tol or below or on_rim or (on_table and table_z is not None and floor - float(table_z) > _REST):
        why = "off_opening" if margin <= -tol else "below_floor" if below else "on_rim" if on_rim else "on_table"
        return Tri.FALSE, margin, tol, why
    if k is K.IN_MICROWAVE and o_cam is not Camera.WRIST:
        ev["o_camera"] = o_cam.value if o_cam is not None else None
        return _interior_unmeasured(oi, region, ev, margin, tol, "agent_look_only")
    if margin >= tol and released and sits:
        return Tri.TRUE, margin, tol, "inside"
    why = "band" if margin < tol else "not_released" if not released else "not_resting"
    return Tri.UNKNOWN, margin, tol, why


def _mw_outside(o: Measurement, m: FixtureModel, tol: float) -> tuple[bool, bool]:
    """(off the microwave body's measured footprint by tau, resting on its measured roof): the body = the "top" part's
    polygon / box; roof = its z. Unmeasured -> (False, False)."""
    top = m.parts.get("top")
    if top is None:
        return False, False
    poly = _poly(_px(top, "polygon"))
    box = _obb(poly, np.asarray(top.ref_point, dtype=np.float64)[:2], _px(top, "extents"), _pf(top, "yaw"))
    out = False
    if box is not None:
        reg = _mk_region("polygon", np.r_[box[0], 0.0], box[1], box[2], z_window=None, radius=None, support=None, floor=None,
                         contact=None, sigma=0.0, source="body", polygon=poly)
        out = region_margin(o.centre_xy, reg) <= -tol
    z = _pf(top, "z")
    roof = z is not None and float(o.bottom_z) >= z - _REST
    return out, roof


def _interior_unmeasured(oi: Instance, region: Region, ev: dict, margin, tol, why: str) -> tuple:
    """UNKNOWN with the dead-reckoned evidence: dr_margin = the stored release estimate's inside margin in the
    measured opening (-1.0 without one), dr_inside = dr_margin >= 0.02."""
    dr = -1.0
    if oi.meas is not None and region is not None:
        dr = float(region_margin(oi.meas.centre_xy, region))
    ev.update(dr_margin=dr, dr_inside=bool(dr >= 0.02))
    return Tri.UNKNOWN, margin, tol, why


def _part_value(ps: PartState, drawer: bool) -> float | None:
    x = _pf(ps, "extension" if drawer else "theta")
    if x is None and ps.joint is not None:
        x = -float(ps.joint)
    return x


def open_need(atom: GoalAtom, m: FixtureModel | None) -> tuple[float, str]:
    """Extension (m) / door angle (rad) that counts as OPEN: a precondition atom's own e_need; else the demos' end-state
    p5 of the open label(s); else the pull-travel / door-arc prior x 0.8 [dd]; else the [dd] fallback."""
    drawer = atom.kind is K.OPEN_DRAWER
    if drawer and atom.source == "precondition" and "e_need" in (atom.raw or {}):
        return float(atom.raw["e_need"]), "precondition"
    es = end_state(atom.kind, None)
    key = "extension" if drawer else "theta"
    if es is not None and es.get(key) is not None:
        return float(es[key][0]), "demo"
    pr = fixture_prior(m, "pull_travel" if drawer else "door_arc") if m is not None else None
    v = _q(pr, 1) if pr is not None else None
    if v is not None:
        return 0.8 * v, "prior"
    return (_OPEN_E if drawer else _MW_OPEN_MIN), "fallback"


def closed_residual(kind: K) -> tuple[float, str]:
    """Largest residual extension (m) / door angle (rad) of a CLOSED drawer / door: the demos' end-state p95 of the close
    label(s), else the [dd] fallback (closed = pushed to the stop, the residual only guards a false at_limit)."""
    drawer = kind is K.CLOSE_DRAWER
    es = end_state(kind, None)
    key = "extension" if drawer else "theta"
    if es is not None and es.get(key) is not None:
        return max(float(es[key][2]), 0.0), "demo"
    return (_CLOSE_E if drawer else _CLOSE_THETA), "fallback"


def _verify_joint(atom: GoalAtom, reg: Registry, perc: Perception, looks, allow_motion: bool, last_stop,
                  hand: HandState) -> Verdict:
    """open(drawer / door) and closed(drawer / door) from the measured extension e / door angle theta: the given looks, then
    an agent 1024 with the arm parked, then refresh_part's own look; the park and the own look only with a free hand
    (`_hand_free`). OPEN TRUE iff x >= open_need + sigma; CLOSED is never TRUE alone: at_limit = the last push stalled
    (pushed to the mechanical stop) AND x <= closed_residual + sigma; FALSE iff x >= residual + sigma."""
    k, t = atom.kind, atom.target
    _, m = _model(reg, t.id, None)
    if m is None or (t.part not in m.parts and not fixtures.remeasurable(m.kind, t.part)):
        return Verdict(Tri.UNKNOWN, reason="no_fixture_model")
    # a part the fit missed but a re-measure may find (fixtures.REMEASURABLE: the microwave door) is measured here
    # rather than reported as no model (the door was never re-measured, so a closed door could never be judged)
    ref = (np.asarray(m.parts[t.part].ref_point, float) if t.part in m.parts
           else np.r_[np.asarray(m.origin, float)[:2], float(m.origin[2])])
    drawer = k in (K.OPEN_DRAWER, K.CLOSE_DRAWER)
    ps, used = None, []
    for lk in looks or ():
        if lk is None or lk.look_id in used:
            continue
        used.append(lk.look_id)
        ps = fixtures.refresh_part(m, t.part, perc, purpose="verify", look=lk)
        if ps is not None and _part_value(ps, drawer) is not None:
            break
    move = allow_motion and _hand_free(reg, hand)     # no parking / own look while holding or with the hand shut
    if ps is None or _part_value(ps, drawer) is None:
        if move:
            perc.park_arm_if_occluding(ref.reshape(1, 3))
        lk = perc.look(Camera.AGENT, 1024, purpose="verify")
        if lk.look_id not in used:
            used.append(lk.look_id)
            ps = fixtures.refresh_part(m, t.part, perc, purpose="verify", look=lk)
    if (ps is None or _part_value(ps, drawer) is None) and move:      # the agent view misses the part: its own look
        ps = fixtures.refresh_part(m, t.part, perc, purpose="verify")
    parts = {t.id: {t.part: ps}} if ps is not None else {}
    x = _part_value(ps, drawer) if ps is not None else None
    if x is None:
        return Verdict(Tri.UNKNOWN, reason="joint_unmeasured", evidence={"look_ids": used}, parts=parts)
    s = float(ps.joint_sigma if ps.joint_sigma is not None else (_pf(ps, "sigma_xy") or 0.0))
    ev = {"look_ids": used, "extension" if drawer else "theta": x, "sigma": s, "last_stop": last_stop}
    if k in (K.OPEN_DRAWER, K.OPEN_MICROWAVE):
        # open iff x >= need - sigma ("extension >= demo pull p10 - tau"; need = what demos reached); FALSE iff
        # x <= need / 2; between: band
        need, src = open_need(atom, m)
        margin = x - need
        v = Tri.TRUE if margin >= -s else Tri.FALSE if x <= 0.5 * need else Tri.UNKNOWN
        ev.update(need=need, need_source=src)
        return Verdict(v, margin, s, reason={Tri.TRUE: "open", Tri.FALSE: "not_open", Tri.UNKNOWN: "band"}[v], evidence=ev,
                       parts=parts)
    res, src = closed_residual(k)
    margin = res - x                                                   # never TRUE (closed = at the stop)
    ev.update(residual=res, residual_source=src)
    if margin <= -s:
        return Verdict(Tri.FALSE, margin, s, reason="not_closed", evidence=ev, parts=parts)
    at_limit = last_stop in _STALL_STOPS and x <= res + s              # pushed to the mechanical stop
    return Verdict(Tri.UNKNOWN, margin, s, at_limit=at_limit, reason="at_limit" if at_limit else "sub_resolution",
                   evidence=ev, parts=parts)


def lit_threshold(m: FixtureModel | None) -> tuple[float | None, str]:
    """Red fraction of the burner disc above which a stove is lit: midpoint of the demos' before (p95) / after (p5) red
    fractions of "turn on the stove" (end_state), else the after p5 / 2, else fixture_priors glow "on_frac", else None
    (perception's own red_count decision)."""
    es = end_state(K.TURN_ON, None)
    if es is not None and es.get("red_threshold") is not None:
        return float(es["red_threshold"]), "demo"
    if es is not None and es.get("red_frac") is not None:
        lo_on = float(es["red_frac"][0])
        if es.get("red_frac_before") is not None:
            return 0.5 * (lo_on + float(es["red_frac_before"][2])), "demo"
        return 0.5 * lo_on, "demo_on_only"
    g = fixture_prior(m, "glow") if m is not None else None
    if isinstance(g, dict) and g.get("on_frac") is not None:
        return float(g["on_frac"]), "prior"
    return None, "perception"


def _red_count(perc: Perception, look: Look, g, exclude):
    """perc.red_count on the measured burner disc (its measured radius when perception takes one)."""
    c, z, r, _ = g
    if r is not None:
        try:
            return perc.red_count(look, c, z, exclude=exclude, radius=r)
        except TypeError:
            pass
    return perc.red_count(look, c, z, exclude=exclude)


def _lit(perc: Perception, look: Look, m: FixtureModel, g, exclude) -> tuple[Tri, dict]:
    """lit(stove) on one agent look: UNKNOWN when the burner disc is not visible enough (perception's region rule: occluded
    by a pot, out of view); else the red fraction against `lit_threshold` (perception's own decision without one)."""
    rc = _red_count(perc, look, g, exclude)
    thr, src = lit_threshold(m)
    frac = float(rc.red_px) / float(rc.region_px) if rc.region_px > 0 else 0.0
    vis = float(getattr(rc, "visible", 1.0))
    ev = {"red_px": int(rc.red_px), "region_px": int(rc.region_px), "res": int(rc.res), "red_frac": frac,
          "red_thr": thr, "red_thr_source": src, "red": rc.on.value, "visible": vis}
    if thr is None or rc.on is Tri.UNKNOWN:      # perception's visibility rule (occluded / small disc) or no demo threshold
        return rc.on, ev
    if frac >= thr:
        return Tri.TRUE, ev
    # too little of the disc visible: "not enough red" is no evidence of off (the same rule as perception's)
    return (Tri.UNKNOWN if vis < config.RED["min_visible_frac"] else Tri.FALSE), ev


def _verify_red(atom: GoalAtom, reg: Registry, perc: Perception, looks, allow_motion: bool, last_stop,
                hand: HandState) -> Verdict:
    """lit / off(stove) by the red fraction of the measured burner disc, agent looks only, arm parked when motion is allowed
    and the hand is free (`_hand_free`; a failed burner place leaves the held pot over the stove). TURN_OFF is never
    TRUE alone: at_limit = no red AND the knob turn ended at its mechanical stop (last_stop "knob_stall")."""
    inst, m = _model(reg, atom.target.id, None)
    g = _burner_geom(m) if m is not None else None
    if g is None:
        return Verdict(Tri.UNKNOWN, reason="no_fixture_model")
    ex = reg.exclude_points(near_xy=g[0], r=0.15, flat_unnamed_h=config.FLAT_PIECE_H)
    v, ev, used = None, {}, []
    for lk in looks or ():
        if lk.camera is Camera.AGENT and lk.look_id not in used:
            used.append(lk.look_id)
            v, ev = _lit(perc, lk, m, g, ex)
            if v is not Tri.UNKNOWN:
                break
    if v is None or v is Tri.UNKNOWN:
        if allow_motion and _hand_free(reg, hand):
            perc.park_arm_if_occluding(np.array([[g[0][0], g[0][1], g[1]]]))
        lk = perc.look(Camera.AGENT, 1024, purpose="verify")
        if lk.look_id not in used:
            used.append(lk.look_id)
            v, ev = _lit(perc, lk, m, g, ex)
    ev = {"look_ids": used, **ev, "last_stop": last_stop}
    if atom.kind is K.TURN_ON:
        return Verdict(v, reason={Tri.TRUE: "red_on", Tri.FALSE: "red_off", Tri.UNKNOWN: "red_region_small"}[v], evidence=ev)
    if v is Tri.TRUE:
        return Verdict(Tri.FALSE, reason="red_on", evidence=ev)
    at_limit = v is Tri.FALSE and last_stop == "knob_stall"           # turned to the stop and no glow
    return Verdict(Tri.UNKNOWN, at_limit=at_limit, reason="at_limit" if at_limit else "sub_resolution", evidence=ev)


# ---- step factories (the ONLY places that build Steps)

def expand(atoms: list[GoalAtom], order: list[int], registry: Registry, *, sids: Iterator[int], origin: str = "plan"
           ) -> list[Step]:
    """Steps for the atoms in `order` (GoalAtom.idx): push ON_ZONE -> one PUSH, other transport kinds -> transport_steps,
    fixture kinds -> FIXTURE; every step gets atom = idx and this origin."""
    by_idx = {a.idx: a for a in atoms}
    steps: list[Step] = []
    for i in order:
        a = by_idx[i]
        if a.kind is K.ON_ZONE and a.manner == "push":                 # any class; non-plates expand via pick_place
            steps.append(Step(sid=next(sids), kind=StepKind.PUSH, atom=a.idx, obj=a.obj, target=a.target, origin=origin))
        elif a.kind in TRANSPORT_KINDS:
            steps += transport_steps(a, origin=origin, sids=sids)
        else:
            steps.append(fixture_step(a, origin=origin, sids=sids))
    return steps


def preconditions(step: Step, atoms: list[GoalAtom], registry: Registry, perc: Perception, *, sids: Iterator[int],
                  robot_base: np.ndarray) -> tuple[list[GoalAtom], list[Step], str | None, list[tuple[str, str]]]:
    """open:<cab>:<part> / open:<mw> / clear:<target id> / close_clear:<cab>:<part> before `step`, bounded by step.pre_count /
    atom.pre_count; returns (new atoms numbered from len(atoms), steps, blocked, notes of preconditions not inserted)."""
    new: list[GoalAtom] = []
    steps: list[Step] = []
    notes: list[tuple[str, str]] = []
    t = step.target
    if step.kind is StepKind.FIXTURE and step.op == "close" and t is not None and (t.part or "").endswith("_drawer"):
        return new, steps, _close_clear(t, registry), notes
    if step.kind is not StepKind.GRASP or step.next_atom is None or not 0 <= step.next_atom < len(atoms):
        return new, steps, None, notes
    a = atoms[step.next_atom]
    if a.kind is K.IN_DRAWER:
        key = f"open:{a.target.id}:{a.target.part}"
        n = step.pre_count.get(key, 0)
        if n < 2:                                                      # drawer open: at most twice per parent
            _, m = _model(registry, a.target.id, None)
            if m is None or a.target.part not in m.parts:
                notes.append((key, "no_method"))                       # no cabinet model: nothing can open it
                step.pre_count[key] = 2
            else:
                ps = m.parts[a.target.part]
                e_need = 2 * _radius(registry, a.obj) + 0.02             # [phys + dd] the object's footprint + 2 cm room
                pt = _q(fixture_prior(m, "pull_travel"), -1)
                if pt is not None:
                    e_need = min(e_need, 0.95 * pt)                      # never more than the demos' full pull travel
                x = _part_value(ps, True)
                if x is None or x < e_need:                              # unmeasured first
                    pa = GoalAtom(idx=len(atoms), kind=K.OPEN_DRAWER, obj=None,
                                  target=TargetRef(id=a.target.id, part=a.target.part), manner=None, source="precondition",
                                  raw={"e_need": round(e_need, 4), "parent_sid": step.sid})
                    new.append(pa)
                    steps.append(fixture_step(pa, origin="precondition", sids=sids))
                    step.pre_count[key] = n + 1
    elif a.kind is K.IN_MICROWAVE:
        key = f"open:{a.target.id}"
        _, m = _model(registry, a.target.id, None)
        ps = m.parts.get("door") if m is not None else None
        x = _part_value(ps, False) if ps is not None else None
        if step.pre_count.get(key, 0) < 1 and x is not None:            # unmeasured door: proceed
            if x < _MW_OPEN_MIN:
                notes.append((key, "no_method"))                       # no open-microwave method, never a query
                step.pre_count[key] = 1
    elif a.kind in (K.ON_OBJECT, K.ON_BURNER) and registry.held() is None:   # holding: deferred, not counted
        tid = a.target.id
        key = f"clear:{tid}"
        if a.pre_count.get(key, 0) < 1:                                # once per ATOM
            goal = {b.obj for b in atoms if b.kind in TRANSPORT_KINDS and b.target.id == tid and b.obj is not None
                    and b.status not in ("failed", "skipped")}
            ks = [i for i in sorted(registry.ids()) if i not in goal and i not in (step.obj, tid)
                  and registry.support_of(i) == tid]
            if ks:
                a.pre_count[key] = 1
                for k in ks:
                    if registry.put_back_origin(k, a.target, robot_base=robot_base, table_z=perc.table_z) is None:
                        notes.append((key, "no_spot"))                  # still counted
                    else:
                        steps += put_back_steps(k, grasp=True, origin="precondition", sids=sids, avoid=a.target)
    return new, steps, None, notes


def drawer_ceiling(m: FixtureModel, part: str) -> float | None:
    """The z of what lies above a drawer's opening, MEASURED: the part's "ceiling_z"; else halfway between its handle and
    the next higher drawer's handle (equal faces, handles centred: the next face's lower edge); else the cabinet top
    surface ("top" part z); None if none is measured."""
    ps = m.parts.get(part)
    if ps is None:
        return None
    c = _pf(ps, "ceiling_z")
    if c is not None:
        return c
    hz = float(np.asarray(_px(ps, "handle") if _px(ps, "handle") is not None else ps.ref_point, dtype=np.float64)[2])
    above = []
    for name, q in m.parts.items():
        if name != part and name.endswith("_drawer"):
            z = float(np.asarray(_px(q, "handle") if _px(q, "handle") is not None else q.ref_point, dtype=np.float64)[2])
            if z > hz + 0.01:
                above.append(z)
    if above:
        return hz + 0.5 * (min(above) - hz)
    return _pf(m.parts.get("top"), "z")


def _close_clear(t: TargetRef, reg: Registry) -> str | None:
    """close_clear: an IN_FIXTURE object of (cab, part) with top_z above the measured drawer ceiling + 0.005, from the
    stored measurements only (no look, no motion: the full-start chain survives), is logged and the close runs all the
    same. A refused close ends the task and a tried one stalls at worst (a standing object may tip over on the cabinet
    face). Always None."""
    _, m = _model(reg, t.id, None)
    if m is None:
        return None
    c = drawer_ceiling(m, t.part)
    if c is None:
        return None
    for i in sorted(reg.ids()):
        k = reg.get(i)
        if (k.status is InstStatus.IN_FIXTURE and k.container_id == t.id and k.container_part == t.part
                and k.meas is not None and k.meas.top_z >= c + 0.005):
            config.rule("close_over", over=round(float(k.meas.top_z) - c, 3), sigma_z=float(k.meas.sigma_z))
    return None


def transport_steps(atom: GoalAtom, *, origin: str, sids: Iterator[int]) -> list[Step]:
    """[GRASP(obj, atom=idx, next_atom=idx), PLACE(obj, target, atom=idx)]."""
    return [Step(sid=next(sids), kind=StepKind.GRASP, atom=atom.idx, obj=atom.obj, target=None, next_atom=atom.idx,
                 origin=origin),
            Step(sid=next(sids), kind=StepKind.PLACE, atom=atom.idx, obj=atom.obj, target=atom.target, origin=origin)]


def put_back_steps(k: int, *, grasp: bool, origin: str, sids: Iterator[int], avoid: TargetRef | None = None) -> list[Step]:
    """[GRASP(k)] if grasp + [PUT_BACK(k, target=avoid)], both with atom None; avoid = the target k must leave, None =
    back to its pre-grasp origin."""
    steps = [Step(sid=next(sids), kind=StepKind.GRASP, atom=None, obj=k, target=None, next_atom=None, origin=origin)] \
        if grasp else []
    steps.append(Step(sid=next(sids), kind=StepKind.PUT_BACK, atom=None, obj=k, target=avoid, origin=origin))
    return steps


def fixture_step(atom: GoalAtom, *, origin: str, sids: Iterator[int]) -> Step:
    """FIXTURE(op = config.KIND_OP[atom.kind], target = atom.target, atom = idx)."""
    return Step(sid=next(sids), kind=StepKind.FIXTURE, atom=atom.idx, obj=None, target=atom.target,
                op=config.KIND_OP[atom.kind], origin=origin)


# ---- paired spots (measured sizes)

def pair_spots(atoms: list[GoalAtom], registry: Registry, scene=None, *, robot_base: np.ndarray) -> dict[int, np.ndarray]:
    """{GoalAtom.idx: spot xy} for the transport atoms sharing one target: spots along one axis u, centre distance = the two
    MEASURED footprints' half extents along u + 1 cm, each clipped into the target's acceptance area minus its own half
    extent (clearance first); a missing key uses the region centre. `scene` is ignored."""
    groups: dict[tuple, list[GoalAtom]] = {}
    for a in atoms:
        if a.kind in _PAIR_KINDS and a.status != "skipped" and a.obj is not None and a.target.id is not None:
            groups.setdefault((a.target.id, a.target.part), []).append(a)
    out: dict[int, np.ndarray] = {}
    for grp in groups.values():
        if len(grp) < 2:
            continue
        reg = region_for(grp[0], registry, table_z=0.0)               # table_z is read for ON_ZONE only
        if reg is not None:
            out.update(_pair_group(grp, reg, registry, np.asarray(robot_base, float)))
    return out


def _origin_xy(reg: Registry, iid: int) -> np.ndarray:
    """The stored centre (a placed object: the post-place verification's measurement, else its set_released estimate)."""
    inst = reg.get(iid)
    if inst.meas is not None:
        return np.asarray(inst.meas.centre_xy, float)[:2]
    return np.asarray(reg.predict(iid)[0], float)[:2]


def _pickup_xy(reg: Registry, iid: int) -> np.ndarray:
    pg = reg.pre_grasp_origin(iid)
    return np.asarray(pg, float)[:2] if pg is not None else _origin_xy(reg, iid)


def _half_ext(reg: Registry, iid: int, ang: float) -> tuple[float, float]:
    """Half extents of the object's MEASURED footprint along / across the heading ang (yaw None -> axis-aligned); the class
    prior's measured size when the instance is unmeasured; 0.04 [dd] without either."""
    inst = reg.get(iid)
    m = inst.meas
    u = np.array([math.cos(ang), math.sin(ang)])
    v = np.array([-u[1], u[0]])
    if m is not None:
        return edge_along(m, u), edge_along(m, v)
    size = getattr(_cinfo(inst), "size", None)
    if size:
        return 0.5 * float(size[0]), 0.5 * float(size[0])            # yaw unknown: the long side either way
    return 0.04, 0.04


def _pair_group(grp: list[GoalAtom], reg: Region, registry: Registry, robot_base: np.ndarray) -> dict[int, np.ndarray]:
    c = np.asarray(reg.centre, float)[:2]
    placed = [a for a in grp if a.status in _PLACED]
    held = next((a for a in grp if registry.get(a.obj).status is InstStatus.HELD), None)
    first = placed[0] if placed else held or grp[0]
    # axis u: perpendicular to the HELD pot's MEASURED handle line (a pot held by its handle lands anywhere along that line,
    # so it must not point at the other pot; nothing held: the first's), else to the line robot base -> region centre;
    # signed so that the first object's spot (+u) is the one nearer its pick-up position
    hi = registry.get((held or first).obj)
    h = hi.meas.extra.get("handle_axis") if hi.meas is not None else None
    d = np.asarray(h, float)[:2] if h is not None else c - robot_base[:2]
    u = np.array([-d[1], d[0]])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.array([0.0, 1.0])
    if (_pickup_xy(registry, first.obj) - c) @ u < 0:
        u = -u
    ang = math.atan2(u[1], u[0])
    seq = [first] + [a for a in grp if a is not first]
    ext = {a.idx: _half_ext(registry, a.obj, ang) for a in seq}

    def need(x: GoalAtom, y: GoalAtom) -> float:              # centre distance along u for footprints _PAIR_CLEAR apart
        return ext[x.idx][0] + ext[y.idx][0] + _PAIR_CLEAR

    n = len(seq)
    gap = max(need(seq[i], seq[i + 1]) for i in range(n - 1))
    spots = {a.idx: c + u * gap * ((n - 1) / 2 - i) for i, a in enumerate(seq)}
    if n == 2 and len(placed) == 1:          # second spot from where the first object stands
        p1, b = _origin_xy(registry, first.obj), seq[1]
        s = float((c - p1) @ u)
        side = math.copysign(1.0, s) if abs(s) > 0.005 else -1.0          # beyond p1, on the side of the centre
        spots[b.idx] = _clip_spot(p1 + side * u * gap, reg, ext[b.idx], ang)
        g = float((spots[b.idx] - p1) @ u)
        if side * g < need(first, b):                                      # clearance wins over the clip
            spots[b.idx] = spots[b.idx] + u * (side * need(first, b) - g)
    else:
        for a in seq:
            spots[a.idx] = _clip_spot(spots[a.idx], reg, ext[a.idx], ang)
        if n == 2:
            g = float((spots[seq[0].idx] - spots[seq[1].idx]) @ u)
            if g < need(seq[0], seq[1]):                                   # clearance wins: push both apart along u
                dd = 0.5 * (need(seq[0], seq[1]) - g)
                spots[seq[0].idx] = spots[seq[0].idx] + u * dd
                spots[seq[1].idx] = spots[seq[1].idx] - u * dd
    return {i: np.asarray(v, float) for i, v in spots.items()}


def _clip_spot(spot: np.ndarray, reg: Region, half_obj: tuple[float, float], ang: float) -> np.ndarray:
    """Clip a spot into the target's acceptance area: a disc -> |spot - c| <= its acceptance radius; an opening -> its
    measured box shrunk by the object's half extents (the footprint inside the opening); a flat polygon -> its box (the
    centre on the support). The object half extents (along / across u = heading ang) are rotated into the box frame."""
    c = np.asarray(reg.centre, float)[:2]
    d = np.asarray(spot, float)[:2] - c
    if reg.kind == "disc":                     # the acceptance radius, or the target's own disc minus the object's half size
        r = max(float(reg.radius or 0.0), float(reg.half[0]) - 2.0 * max(half_obj))
        n = float(np.linalg.norm(d))
        return c + (d if n <= r or n < 1e-9 else d * (r / n))
    R2 = np.asarray(reg.R, float)[:2, :2]
    lim = np.asarray(reg.half, float)[:2].copy()
    if reg.kind == "opening":
        a = ang - math.atan2(R2[1, 0], R2[0, 0])
        ca, sa = abs(math.cos(a)), abs(math.sin(a))
        lim = lim - np.array([half_obj[0] * ca + half_obj[1] * sa, half_obj[0] * sa + half_obj[1] * ca])
    lim = np.maximum(lim, 0.0)
    q = R2.T @ d
    return c + R2 @ np.clip(q, -lim, lim)


def affected_atoms(step: Step, atoms: list[GoalAtom]) -> list[int]:
    """Atoms whose target or obj equals the step's target / obj (re-verified after the step)."""
    t = step.target
    ids = {i for i in (step.obj, t.id if t else None, t.ref if t else None) if i is not None}
    return [a.idx for a in atoms if a.idx != step.atom and ids & {i for i in (a.obj, a.target.id, a.target.ref) if i is not None}]
