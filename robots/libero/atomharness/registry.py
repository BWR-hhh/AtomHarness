"""Instance registry: integer IDs from the scan to the end, association, held / released bookkeeping,
and the single rules for "stands on", closed containers, put-back destinations and the `exclude` point arrays.
origins are measured bottom centres; sizes are the instance's own measurements, the class prior
(config.classes(), MEASURED on training layouts) only when none exists; no asset / CAD field is read.

It stores, predicts and derives; every state transition has exactly one calling owner. History entries
{env_step, origin, status, why, look_id} are appended on every status / origin change and never rewritten.
"""
from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment

from robots.libero.atomharness import (  # noqa: F401  (run-time edges of the deps column)
    config,
    geometry,
    perception,
)
from robots.libero.atomharness.schema import (
    Association,
    FixtureModel,
    Instance,
    InstStatus,
    Measurement,
    NamedObject,
    PartState,
    TableRow,
    TargetRef,
)

if TYPE_CHECKING:
    from robots.libero.atomharness.robot import Robot

RESTING, HELD, IN_FIXTURE, LOST, UNKNOWN = (InstStatus.RESTING, InstStatus.HELD, InstStatus.IN_FIXTURE, InstStatus.LOST,
                                            InstStatus.UNKNOWN)
_PLACED = (RESTING, IN_FIXTURE)       # statuses with a believed pose on a support
# predict sigmas: HELD / released 0.02, IN_FIXTURE 0.05, LOST 0.10 (UNKNOWN: as LOST)
SIGMA_HELD, SIGMA_IN_FIXTURE, SIGMA_LOST = 0.02, 0.05, 0.10
GATE_MIN, GATE_K, HEIGHT_W, AMBIG_M = 0.06, 3.0, 3.0, 0.01   # associate [dd]: gate, cost 0.03 m per 0.01 m height, near-tie
# associate's class test for a class-agnostic detection: heights more than GATE_MIN / HEIGHT_W = 0.02 m apart (the height
# term alone fills the minimum gate) are not the same object (a bowl dropped onto a plate is never "the plate")
HEIGHT_GATE = GATE_MIN / HEIGHT_W
HELD_OFFSET_MAX, HANG_RANGE, REFRESH_MIN = 0.12, (0.02, 0.30), 0.008   # set_held / refresh_held ([api])
HANG_REFRESH = (0.0, HANG_RANGE[1])   # refresh_held: the measured hang (gives the 0.02 floor to set_held only)
SUPPORT_DZ, SUPPORT_FRAC, SUPPORT_GRID = 0.02, 0.5, 0.01      # support_of (grid [dd])
DUP_TOL = 0.02                        # [dd] exclude_points duplicate net: union z span <= class height + this (= executor ABSORB_TOL)
PB_OFF, PB_RING, PB_BOX, PB_REACH = 0.01, 0.03, 0.10, 0.80    # put_back_origin ([dd]; reach = the test)
PB_HEADINGS = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
LARGE_M = 0.15                        # the scan's `large` rule, reused for provisional instances
UNKNOWN_SIZE = 0.05                   # [dd] an instance with neither a measurement nor a sized class prior: a 5 cm cube
CLOSED = {"drawer": 0.01, "door": 0.05}   # [phys/sensor] closed = residual below this (e m / theta rad) when config has none
# an object's origin is its measured BOTTOM CENTRE; no class origin offset exists anywhere in this module,
# and class knowledge is only the MEASURED prior of config.classes() (classes.json; size None = no size prior)
# the object state a same_as merge moves to the surviving (lower) ID when the planner's old ID is the higher one: old's
# identity (class, name, `large`) with the merged measurement / status / hold; crop, fixture model, aliases and history stay
_MERGED = ("cls", "name", "large", "meas", "pred_origin", "pred_sigma", "last_seen_step", "status", "container_id",
           "container_part", "held_offset_xy", "hang", "hold_w")


def _xy(v) -> np.ndarray:
    return np.asarray(v, dtype=float).reshape(-1)[:2].copy()


def _large(m: Measurement) -> bool:
    """The scan's `large` rule on a measurement: a side or the height above LARGE_M."""
    return max(m.extents) > LARGE_M or (m.top_z - m.bottom_z) > LARGE_M


def _box(m: Measurement) -> tuple[np.ndarray, float, np.ndarray]:
    """Measured xy box: centre, long-axis yaw (None -> 0), half sizes (support_of)."""
    return _xy(m.centre_xy), float(m.yaw or 0.0), np.abs(np.asarray(m.extents, dtype=float)) / 2.0


def _part_reach(ps: PartState, c: np.ndarray) -> float | None:
    """xy reach of a measured part from its centre c: max distance to its polygon vertices, else its radius, else half the
    diagonal of its extents; None when the part carries no outline."""
    ex = ps.extra if isinstance(ps.extra, dict) else {}
    poly = ex.get("polygon") or ex.get("cavity_polygon")
    if poly:
        P = np.asarray(poly, dtype=float).reshape(-1, 2)
        return float(np.max(np.linalg.norm(P - np.asarray(c, dtype=float)[:2], axis=1)))
    if ex.get("radius"):
        return float(ex["radius"])
    if ex.get("extents"):
        e = np.asarray(ex["extents"], dtype=float)
        return float(0.5 * math.hypot(e[0], e[1]))
    return None


def _overlap_frac(small: tuple, big: tuple) -> float:
    """Share of a SUPPORT_GRID cell-centre grid over box `small` (at least its centre) that lies inside box `big`."""
    c, yaw, h = small
    n = [max(1, int(round(2.0 * hh / SUPPORT_GRID))) for hh in h]
    u = -h[0] + (np.arange(n[0]) + 0.5) * (2.0 * h[0] / n[0])
    v = -h[1] + (np.arange(n[1]) + 0.5) * (2.0 * h[1] / n[1])
    uu, vv = (a.ravel() for a in np.meshgrid(u, v, indexing="ij"))
    cs, sn = math.cos(yaw), math.sin(yaw)
    dx, dy = c[0] + cs * uu - sn * vv - big[0][0], c[1] + sn * uu + cs * vv - big[0][1]
    cs2, sn2 = math.cos(big[1]), math.sin(big[1])
    inside = (np.abs(cs2 * dx + sn2 * dy) <= big[2][0] + 1e-9) & (np.abs(-sn2 * dx + cs2 * dy) <= big[2][1] + 1e-9)
    return float(inside.mean())


class Registry:
    """Instances by integer ID: assigned once in scan order, never reused; class and name only by naming / relabel (a same_as
    merge moves the old ID's to the surviving ID)."""

    def __init__(self):
        self._inst: dict[int, Instance] = {}     # every ID ever assigned (merged-away IDs included)
        self._alias: dict[int, int] = {}         # merged-away id -> the id it is an alias of
        self._next = 0
        self._fit_failed: dict[int, str] = {}    # id -> the gate of its fixtures.fit that RAN and returned None (set_fixture)

    # ---- internals
    def _resolve(self, iid: int) -> int:
        iid = int(iid)
        if iid not in self._inst:
            raise KeyError(f"registry: no instance #{iid}")
        return self._alias.get(iid, iid)

    def _live(self) -> list[Instance]:
        return [self._inst[i] for i in sorted(self._inst) if i not in self._alias]

    @staticmethod
    def _ci(inst: Instance):
        """The class record (measured prior) of inst's class, None for "unknown" / "other" / an unlisted class."""
        try:
            return config.classes().get(inst.cls)
        except Exception:  # noqa: BLE001  (no class list: class-free)
            return None

    def _movable(self, inst: Instance) -> bool:
        """Class prior kind "movable" (fixture_kind None); classes "unknown" / "other" (no record): not `large`."""
        ci = self._ci(inst)
        if ci is None:
            return not inst.large
        if getattr(ci, "fixture_kind", None) is not None:
            return False
        return getattr(ci, "kind", "movable") != "fixture"

    @staticmethod
    def _stored_origin(inst: Instance) -> np.ndarray:
        return np.asarray(inst.meas.origin if inst.meas is not None else inst.pred_origin, dtype=float).copy()

    def _prior_size(self, inst: Instance) -> tuple[float, float, float] | None:
        """The class prior's MEASURED median size (l, w, h), None without a sized prior."""
        ci = perception.sized(self._ci(inst))
        return None if ci is None else tuple(float(v) for v in ci.size)

    def height(self, iid: int) -> float | None:
        """The instance's measured height (top_z - bottom_z of its stored measurement), else its class prior's, else None."""
        inst = self.get(iid)
        if inst.meas is not None:
            return float(inst.meas.top_z - inst.meas.bottom_z)
        ps = self._prior_size(inst)
        return None if ps is None else ps[2]

    def size_model(self, iid: int):
        """The size model perception.measure / measure_held take for iid: its own measurement (extents l >= w
        and height, source "instance") with the class prior's shape / symmetric_yaw / grip_width; a lying or occluded
        measurement keeps the class prior's size when there is one; None without either."""
        inst = self.get(iid)
        ci = self._ci(inst)
        m = inst.meas
        size = None
        if m is not None and not m.lying and not m.occluded and m.n_points > 0:
            l, w = sorted((float(m.extents[0]), float(m.extents[1])), reverse=True)
            h = float(m.top_z - m.bottom_z)
            if min(l, w, h) > 0.0:
                size = (l, w, h)
        if size is None:
            size = self._prior_size(inst)
        if size is None:
            return None
        if ci is not None:
            return dataclasses.replace(ci, size=size, source="instance")
        return perception.ClassPrior(key=inst.cls, size=size, source="instance")

    def _half_size(self, inst: Instance) -> float:
        """r_k of put_back_origin: half the larger measured footprint side, else of the class prior, else UNKNOWN_SIZE / 2."""
        if inst.meas is not None and max(inst.meas.extents) > 0:
            return 0.5 * float(max(inst.meas.extents))
        ps = self._prior_size(inst)
        return 0.5 * max(ps[0], ps[1]) if ps is not None else 0.5 * UNKNOWN_SIZE

    def _drawer_travel(self, inst: Instance) -> tuple[float, np.ndarray] | None:
        """(extension, outward face normal xy) of the STORED drawer part an IN_FIXTURE instance is in; None for any other
        container part (a microwave / caddy content does not move with a joint) or an unmeasured extension."""
        if inst.status is not IN_FIXTURE or inst.container_id is None or inst.container_part is None:
            return None
        fm = self.get(inst.container_id).fixture
        ps = fm.parts.get(inst.container_part) if fm is not None else None
        if ps is None or ps.extra.get("type") != "drawer":
            return None
        e = ps.extra.get("extension", None if ps.joint is None else -float(ps.joint))
        n = ps.extra.get("face_normal", fm.front)
        if e is None or n is None:
            return None
        n = _xy(n)
        return float(e), n / max(float(np.linalg.norm(n)), 1e-9)

    def _anchor(self, inst: Instance) -> None:
        """IN_FIXTURE: the drawer extension at which the stored origin was taken (predict carries the origin from there)."""
        t = self._drawer_travel(inst)
        inst.extra["stored_ext"] = None if t is None else t[0]

    def _part_centre(self, fid: int | None, part: str | None) -> np.ndarray | None:
        """Centre of a STORED fixture part: drawer extra["site_centre"] (follows the stored joint), else ref_point."""
        if fid is None or part is None or int(fid) not in self._inst:
            return None
        fm = self.get(fid).fixture
        ps = fm.parts.get(part) if fm is not None else None
        if ps is None:
            return None
        return np.asarray(ps.extra.get("site_centre", ps.ref_point), dtype=float).copy()

    @staticmethod
    def _log(inst: Instance, env_step: int, why: str, look_id: int | None = None) -> None:
        o = inst.meas.origin if inst.meas is not None else inst.pred_origin
        inst.history.append({"env_step": int(env_step), "origin": [float(x) for x in np.asarray(o, dtype=float)[:3]],
                             "status": inst.status.value, "why": why, "look_id": look_id})

    @staticmethod
    def _store(inst: Instance, meas: Measurement, env_step: int | None = None) -> None:
        inst.meas = meas
        inst.pred_origin = np.asarray(meas.origin, dtype=float).copy()
        inst.pred_sigma = float(meas.sigma_xy)
        if env_step is not None:
            inst.last_seen_step = int(env_step)

    @staticmethod
    def _drop_hold(inst: Instance) -> None:
        inst.held_offset_xy = inst.hang = inst.hold_w = None

    def _new(self, meas: Measurement, *, large: bool, why: str) -> Instance:
        iid = self._next
        self._next += 1
        # add / add_unassociated get no env_step: -1 in history and last_seen_step
        inst = Instance(id=iid, cls="unknown", name="", large=bool(large), meas=meas, status=RESTING,
                        pred_origin=np.asarray(meas.origin, dtype=float).copy(), pred_sigma=float(meas.sigma_xy),
                        last_seen_step=-1)
        self._inst[iid] = inst
        self._log(inst, -1, why, meas.look_id)
        return inst

    # ---- writers (one calling owner each)
    def add(self, meas: Measurement, *, large: bool, points: np.ndarray | None = None) -> Instance:
        """Register a scan instance under the next ID (scan order), RESTING, first history entry;
        points -> extra["scan_points"]."""
        inst = self._new(meas, large=large, why="scan")
        if points is not None:
            pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
            if len(pts) > config.SCAN_POINTS_MAX:      # cap (perception subsamples already)
                pts = pts[np.linspace(0, len(pts) - 1, config.SCAN_POINTS_MAX).astype(int)]
            inst.extra["scan_points"] = pts
        return inst

    def set_crop(self, iid: int, png: bytes) -> None:
        """Store the crop of iid (after add: the crop label needs the id)."""
        self.get(iid).crop_png = png

    def set_fixture(self, iid: int, model: FixtureModel | None, *, failed: str | None = None) -> None:
        """Store the fixtures.fit result of iid (fit time only). failed = the gate of a fit that RAN and returned None
        (the executor's _fits); recorded only with model None, read by fit_failed (the degraded-mode trigger)."""
        inst = self.get(iid)
        inst.fixture = model
        if model is not None:
            self._fit_failed.pop(inst.id, None)
        elif failed is not None:
            self._fit_failed[inst.id] = str(failed)

    def fit_failed(self, iid: int) -> str | None:
        """The failed-fit gate recorded for iid (aliases resolve), None when its fit returned a model or never ran (a
        pooled fixture piece, an untouched instance)."""
        return self._fit_failed.get(self._resolve(iid))

    def set_part(self, iid: int, ps: PartState, *, why: str, env_step: int) -> None:
        """Replace fixture.parts[ps.name] of iid; origin, yaw, front and the other parts unchanged.
        ValueError if iid has no FixtureModel."""
        inst = self.get(iid)
        if inst.fixture is None:
            raise ValueError(f"registry.set_part: #{inst.id} has no FixtureModel (part {ps.name!r}, why {why!r})")
        inst.fixture.parts[ps.name] = ps
        inst.last_seen_step = max(inst.last_seen_step, int(env_step))

    def merge(self, new_id: int, old_id: int, *, why: str, env_step: int) -> None:
        """same_as answer: new_id is old_id seen again. The merged instance has old_id's class and name and new_id's
        measurement (a HELD old_id keeps its own, a HELD new_id stays HELD: the hand holds it), whichever of the two
        IDs the planner called old; it is kept under the LOWER ID, the other becomes its alias (get() resolves it,
        ids() / held() name the lower one). History stays per ID; when the hold moves to the surviving ID, the held one's
        pre-grasp origin is appended to the survivor's history first (why "<why>:pre_grasp"), so pre_grasp_origin and
        put_back_origin still read where the object in the hand was grasped."""
        n, o = self._resolve(new_id), self._resolve(old_id)
        if n == o:
            return
        new, old = self._inst[n], self._inst[o]
        holder = n if new.status is HELD else (o if old.status is HELD else None)   # whose hold the merged instance keeps
        moved = old.status is not HELD and new.meas is not None
        if moved:                                  # new's measurement moves to old's identity
            self._store(old, new.meas, env_step)
            if new.status is HELD:
                old.held_offset_xy, old.hang, old.hold_w = new.held_offset_xy, new.hang, new.hold_w
                old.status, old.container_id, old.container_part = HELD, None, None
            elif new.status in _PLACED:
                old.status, old.container_id, old.container_part = new.status, new.container_id, new.container_part
            elif old.status in (LOST, UNKNOWN):
                old.status, old.container_id, old.container_part = RESTING, None, None
        keep, gone = min(n, o), max(n, o)          # "alias on merge keeps the lower ID" = the older registration
        dst, src = self._inst[keep], self._inst[gone]
        if dst is not old:                         # old is the higher ID: the merged state moves to the surviving lower ID
            for f in _MERGED:
                v = getattr(old, f)
                setattr(dst, f, v.copy() if isinstance(v, np.ndarray) else v)
        pg = self.pre_grasp_origin(gone) if holder == gone else None   # gone is not an alias yet: its own history
        if pg is not None:
            dst.history.append({"env_step": int(env_step), "origin": [float(x) for x in pg[:3]], "status": RESTING.value,
                                "why": f"{why}:pre_grasp", "look_id": None})
        if moved or dst is not old:
            self._log(dst, env_step, why, new.meas.look_id if moved else None)
        dst.aliases.extend(x for x in [gone, *src.aliases] if x not in dst.aliases)
        src.meas, src.status, src.container_id, src.container_part = None, UNKNOWN, None, None
        self._drop_hold(src)
        src.extra["alias_of"] = keep
        self._log(src, env_step, why)
        for k, v in list(self._alias.items()):
            if v == gone:
                self._alias[k] = keep
        self._alias[gone] = keep
        for inst in self._inst.values():
            if inst.container_id == gone:
                inst.container_id = keep

    def absorb(self, part: int, into: int, *, why: str) -> None:
        """Naming-time duplicate merge of two movable pieces of ONE object (the executor's only, after
        apply_naming): `into` keeps its class, name, `large`, measurement, status, fixture model and crop in EITHER ID order
        (unlike merge, whose survivor is the lower ID); `part` becomes an alias of `into` (get(part) resolves to it, ids()
        drops it, its aliases and the containers naming it move to `into`); part's scan points join into's (capped).
        History stays per ID: part gets one entry (why). ValueError when either is not movable or part is HELD."""
        p, t = self._resolve(part), self._resolve(into)
        if p == t:
            return
        src, dst = self._inst[p], self._inst[t]
        if not (self._movable(src) and self._movable(dst)):
            raise ValueError(f"registry.absorb: #{p} -> #{t}: movables only ({src.cls}, {dst.cls})")
        if src.status is HELD:
            raise ValueError(f"registry.absorb: #{p} is HELD")
        pts = [np.asarray(x, dtype=np.float32).reshape(-1, 3) for x in (dst.extra.get("scan_points"),
                                                                         src.extra.get("scan_points")) if x is not None]
        if len(pts) == 2:
            u = np.concatenate(pts)
            if len(u) > config.SCAN_POINTS_MAX:          # cap, uniform as add()
                u = u[np.linspace(0, len(u) - 1, config.SCAN_POINTS_MAX).astype(int)]
            dst.extra["scan_points"] = u
        elif pts and dst.extra.get("scan_points") is None:
            dst.extra["scan_points"] = pts[0].copy()
        dst.aliases.extend(x for x in [p, *src.aliases] if x not in dst.aliases)
        src.meas, src.status, src.container_id, src.container_part = None, UNKNOWN, None, None
        self._drop_hold(src)
        src.extra["alias_of"] = t
        self._log(src, src.last_seen_step, f"{why}:absorbed_into:{t}")
        for k, v in list(self._alias.items()):
            if v == p:
                self._alias[k] = t
        self._alias[p] = t
        for inst in self._inst.values():
            if inst.container_id == p:
                inst.container_id = t

    def apply_naming(self, objects: list[NamedObject], classes: dict) -> list[str]:
        """Set class and name from the planner's NamedObjects; returns the problems (missing / unknown ids or classes)."""
        problems: list[str] = []
        for o in objects:
            iid, cls = o.get("id"), o.get("cls")
            if iid is None:
                problems.append(f"missing id in {dict(o)}")
                continue
            try:
                inst = self.get(int(iid))
            except (KeyError, TypeError, ValueError):
                problems.append(f"unknown id {iid}")
                continue
            if not cls:
                problems.append(f"missing class for id {iid}")
            elif cls not in classes and cls != "other":
                problems.append(f"unknown class {cls!r} for id {iid}")
            else:
                inst.cls, inst.name = str(cls), str(o.get("name") or "")
        return problems

    def update(self, iid: int, meas: Measurement, *, why: str, env_step: int) -> None:
        """RESTING / IN_FIXTURE: replace the stored measurement, keep the status; HELD: ignored."""
        inst = self.get(iid)
        if inst.status is HELD:
            return
        if inst.status in (LOST, UNKNOWN):          # re-found by a fresh measurement: resting where it was measured
            inst.status, inst.container_id, inst.container_part = RESTING, None, None
        self._store(inst, meas, env_step)
        self._anchor(inst)
        self._log(inst, env_step, why, meas.look_id)

    def set_held(self, iid: int, *, eef: np.ndarray, width: float, env_step: int) -> None:
        """RESTING -> HELD: held_offset_xy = eef_xy - origin_xy (|.| <= 0.12, else None), hang = eef_z - bottom_z (clip
        [0.02, 0.30]) from the last pre-grasp measurement, hold_w = width."""
        inst = self.get(iid)
        h = self.held()
        if h is not None and h != inst.id:
            raise ValueError(f"registry.set_held: #{h} is already HELD (asked #{inst.id})")
        eef = np.asarray(eef, dtype=float)
        off, hang = None, None
        if inst.meas is not None:
            o = eef[:2] - _xy(inst.meas.origin)
            off = o if float(np.linalg.norm(o)) <= HELD_OFFSET_MAX else None
            hang = float(np.clip(eef[2] - inst.meas.bottom_z, *HANG_RANGE))   # = eef_z - origin z (bottom centre)
        inst.held_offset_xy, inst.hang, inst.hold_w = off, hang, float(width)
        inst.status, inst.container_id, inst.container_part = HELD, None, None
        inst.last_seen_step = int(env_step)
        self._log(inst, env_step, "held")

    def turn_held(self, iid: int, angle: float) -> np.ndarray:
        """The hand turned by `angle` (rad, world z) with iid in it: its held offset turns along; the new offset."""
        inst = self.get(iid)
        c, s, o = math.cos(angle), math.sin(angle), _xy(inst.held_offset_xy)
        inst.held_offset_xy = np.array([c * o[0] - s * o[1], s * o[0] + c * o[1]])
        return inst.held_offset_xy.copy()

    def refresh_held(self, iid: int, meas: Measurement, *, eef: np.ndarray, env_step: int) -> dict:
        """In-hand re-measure: the new held offset / hang replace the old ones when the mask is valid and the change exceeds
        0.008 m. Returns the residual {"iid", "d_offset_xy", "d_hang", "applied"}."""
        inst = self.get(iid)
        out = {"iid": inst.id, "d_offset_xy": [0.0, 0.0], "d_hang": 0.0, "applied": False}
        if inst.status is not HELD or meas is None or meas.n_points <= 0:
            return out
        eef = np.asarray(eef, dtype=float)
        new_off = eef[:2] - _xy(meas.origin)
        new_hang = float(np.clip(eef[2] - meas.bottom_z, *HANG_REFRESH))    # butter gripped 1 cm up: 0.01, not 0.02
        old_off = np.zeros(2) if inst.held_offset_xy is None else _xy(inst.held_offset_xy)
        old_hang = new_hang if inst.hang is None else float(inst.hang)
        d_off, d_hang = new_off - old_off, new_hang - old_hang
        out.update(d_offset_xy=[float(d_off[0]), float(d_off[1])], d_hang=float(d_hang))
        # an offset beyond the set_held bound means the mask is not the held object: kept, not applied
        valid = float(np.linalg.norm(new_off)) <= HELD_OFFSET_MAX
        changed = (inst.held_offset_xy is None or inst.hang is None
                   or max(float(np.linalg.norm(d_off)), abs(d_hang)) > REFRESH_MIN)
        if valid and changed:
            inst.held_offset_xy, inst.hang = new_off, new_hang
            out["applied"] = True
        inst.last_seen_step = max(inst.last_seen_step, int(env_step))
        return out

    def add_unassociated(self, meas: Measurement, *, crop: bytes | None, why: str) -> Instance:
        """New PROVISIONAL ID after the scan: cls "unknown", name "", RESTING, extra["provisional"] = True, crop kept."""
        inst = self._new(meas, large=_large(meas), why=why)
        inst.extra["provisional"] = True
        inst.crop_png = crop
        return inst

    def set_released(self, iid: int, *, est_origin: np.ndarray, sigma: float, container_id: int | None, env_step: int,
                     container_part: str | None = None) -> None:
        """Move the stored measurement with the origin to est_origin (sigma_xy = sigma); container_id + container_part (both or
        neither, else ValueError) -> IN_FIXTURE, neither -> RESTING. HELD, or RESTING / IN_FIXTURE in the
        deferred-identity correction only, which is the one call that moves a placed instance back to its own
        pre_grasp_origin with no container: any other release of an instance that is not HELD raises ValueError (a place
        method that ran with an empty hand never writes its release spot over a resting object)."""
        if (container_id is None) != (container_part is None):
            raise ValueError("registry.set_released: container_id and container_part both or neither")
        inst = self.get(iid)
        if inst.status not in (HELD, RESTING, IN_FIXTURE):
            raise ValueError(f"registry.set_released: #{inst.id} is {inst.status.value}")
        was_held = inst.status is HELD
        est = np.asarray(est_origin, dtype=float).reshape(-1)[:3].copy()
        if not was_held:
            pre = self.pre_grasp_origin(inst.id)
            if container_id is not None or pre is None or not np.allclose(est, np.asarray(pre, dtype=float)[:3], atol=1e-9):
                raise ValueError(f"registry.set_released: #{inst.id} is {inst.status.value}, not HELD; only the "
                                 "deferred-identity correction back to its pre_grasp_origin, no container")
        m = inst.meas
        if m is None:                                  # no stored box: the prior box standing at est (none: a 5 cm cube)
            size = self._prior_size(inst) or (UNKNOWN_SIZE, UNKNOWN_SIZE, UNKNOWN_SIZE)
            m = Measurement(origin=est.copy(), top_z=float(est[2] + size[2]), bottom_z=float(est[2]),
                            centre_xy=est[:2].copy(), yaw=None, extents=(float(max(size[:2])), float(min(size[:2]))),
                            sigma_xy=float(sigma), sigma_z=float(sigma), n_points=0, look_id=-1)
        else:                                          # dead-reckoned: the whole box moves with the origin
            d = est - np.asarray(m.origin, dtype=float)
            m = dataclasses.replace(m, origin=est.copy(), top_z=float(m.top_z + d[2]), bottom_z=float(m.bottom_z + d[2]),
                                    centre_xy=_xy(m.centre_xy) + d[:2], sigma_xy=float(sigma), extra=dict(m.extra))
        self._store(inst, m, env_step)
        if container_id is not None:
            inst.status, inst.container_id, inst.container_part = IN_FIXTURE, self._resolve(container_id), container_part
        else:
            inst.status, inst.container_id, inst.container_part = RESTING, None, None
        self._anchor(inst)
        self._drop_hold(inst)
        self._log(inst, env_step, "released" if was_held else "deferred_identity")

    def set_status(self, iid: int, status: InstStatus, *, why: str, env_step: int) -> None:
        """Set the status of iid and append a history entry."""
        inst = self.get(iid)
        status = InstStatus(status)
        if status is HELD:
            raise ValueError("registry.set_status: HELD only through set_held")
        if status is IN_FIXTURE and inst.container_id is None:
            raise ValueError("registry.set_status: IN_FIXTURE needs a container (set_released)")
        if inst.status is HELD:
            self._drop_hold(inst)
        if status is not IN_FIXTURE:
            inst.container_id = inst.container_part = None
        inst.status = status
        inst.last_seen_step = max(inst.last_seen_step, int(env_step))
        self._log(inst, env_step, why)

    # ---- reads
    def get(self, iid: int) -> Instance:
        """The instance of iid (a merged-away ID resolves to the instance it is an alias of)."""
        return self._inst[self._resolve(iid)]

    def ids(self) -> list[int]:
        """The registered IDs (merged-away aliases excluded; get() resolves them)."""
        return [i.id for i in self._live()]

    def __iter__(self):
        """Iterate over the registered instances (ID order, aliases excluded)."""
        return iter(self._live())

    def predict(self, iid: int, robot: Robot | None = None) -> tuple[np.ndarray, float]:
        """(origin = bottom centre, sigma) by status: RESTING last origin; HELD from robot.eef_pos, held offset and hang
        (origin z = eef_z - hang), 0.02 (ValueError without robot); released estimate 0.02; IN_FIXTURE the stored
        origin (the release estimate, then the post-place measurements) carried along by its drawer's travel since it was
        stored (the content rides with the drawer box), 0.05; LOST 0.10."""
        inst = self.get(iid)
        if inst.status is HELD:
            if robot is None:
                raise ValueError(f"registry.predict: #{inst.id} is HELD; pass the robot")
            eef = np.asarray(robot.eef_pos, dtype=float)
            off = np.zeros(2) if inst.held_offset_xy is None else _xy(inst.held_offset_xy)
            hang = HANG_RANGE[0] if inst.hang is None else float(inst.hang)
            return np.array([eef[0] - off[0], eef[1] - off[1], eef[2] - hang]), SIGMA_HELD
        origin = self._stored_origin(inst)
        if inst.status is IN_FIXTURE:
            t, e0 = self._drawer_travel(inst), inst.extra.get("stored_ext")
            if t is not None and e0 is not None:
                origin[:2] += (t[0] - float(e0)) * t[1]
            return origin, SIGMA_IN_FIXTURE
        if inst.status is RESTING:           # a released instance carries sigma_xy = its release sigma (set_released)
            return origin, float(inst.meas.sigma_xy if inst.meas is not None else inst.pred_sigma)
        return origin, SIGMA_LOST

    def associate(self, look_id: int, detections: list[Measurement], candidates: list[int]) -> Association:
        """Hungarian assignment within the gate max(0.06, 3 pred_sigma); same-class near-ties (< 0.01 m) are ambiguous, never
        assigned. Writes nothing; every detection index is in exactly one of the three lists.

        wants candidates of the sought instance's class (all for "unknown"); the caller builds `candidates` (the
        executor's relocation passes every live ID). The detections are class-agnostic proposals, so the class rule is
        enforced here on what a detection shows: a fixture-class or `large` unknown instance (pose from the fit) is
        never assigned, and only a `large` detection inside its gate is that fixture seen again (`ambiguous`: never a new
        ID); a movable is in a detection's gate only when their heights differ by <= HEIGHT_GATE (0.02 m)."""
        cands: list[tuple[Instance, np.ndarray, float, float | None, bool]] = []
        seen: set[int] = set()
        for c in candidates:
            inst = self.get(c)
            if inst.id in seen or self.in_closed_container(inst.id):    # in a closed drawer / door: not associated
                continue
            seen.add(inst.id)
            # a HELD candidate is one the caller suspects dropped (relocation); no robot here: its stored pose as if LOST
            p, s = (self._stored_origin(inst), SIGMA_LOST) if inst.status is HELD else self.predict(inst.id)
            ps = self._prior_size(inst)
            h = (inst.meas.top_z - inst.meas.bottom_z) if inst.meas is not None else (ps[2] if ps is not None else None)
            cands.append((inst, p, max(GATE_MIN, GATE_K * s), h, self._movable(inst)))
        nd, nc = len(detections), len(cands)
        cost = np.full((nd, nc), np.inf)
        absorb = np.zeros((nd, nc), dtype=bool)     # a large detection in a fixture's gate: in a gate, never assigned
        for d, m in enumerate(detections):
            hd, big = float(m.top_z - m.bottom_z), _large(m)
            for j, (_inst, p, g, hc, movable) in enumerate(cands):
                dxy = float(np.linalg.norm(_xy(m.origin) - p[:2]))
                if dxy > g:
                    continue
                if not movable:
                    absorb[d, j] = big
                elif hc is None or abs(hd - hc) <= HEIGHT_GATE:
                    cost[d, j] = dxy + (HEIGHT_W * abs(hd - hc) if hc is not None else 0.0)
        ambiguous: dict[int, list[int]] = {}
        blocked: set[int] = set()                  # candidates of a near-tie: never assigned, keep their stored pose
        for d in range(nd):
            by_cls: dict[str, list[int]] = {}
            for j in np.flatnonzero(np.isfinite(cost[d])):
                by_cls.setdefault(cands[j][0].cls, []).append(int(j))
            tie: list[int] = []
            for js in by_cls.values():
                js.sort(key=lambda j: cost[d, j])
                close = [j for j in js if cost[d, j] - cost[d, js[0]] < AMBIG_M]
                if len(close) >= 2:
                    tie += close
            if tie:
                ambiguous[d] = sorted(cands[j][0].id for j in tie)
                blocked.update(tie)
        rows = [d for d in range(nd) if d not in ambiguous]
        cols = [j for j in range(nc) if j not in blocked]
        assigned: dict[int, Measurement] = {}
        done: set[int] = set()
        if rows and cols:
            sub = cost[np.ix_(rows, cols)]
            for a, b in zip(*linear_sum_assignment(np.where(np.isfinite(sub), sub, 1e6))):
                if np.isfinite(sub[a, b]):
                    assigned[cands[cols[b]][0].id] = detections[rows[a]]
                    done.add(rows[a])
        unassociated: list[int] = []
        for d in rows:
            if d in done:
                continue
            js = np.flatnonzero(np.isfinite(cost[d]) | absorb[d])
            if len(js):        # inside a gate but not assigned (lost the assignment, tie, a fixture): never a new ID
                ambiguous[d] = sorted(cands[j][0].id for j in js)
            else:
                unassociated.append(d)
        return Association(assigned=assigned, ambiguous=sorted(ambiguous.items()), unassociated=unassociated)

    def held(self) -> int | None:
        """The ID the registry believes is in the hand (HELD), else None. It is a live ID: a caller holding an ID that a
        same_as merge made an alias compares get(iid).id with it, never the raw ID."""
        return next((i.id for i in self._live() if i.status is HELD), None)

    def near(self, xy, r: float, *, exclude: tuple = ()) -> list[Instance]:
        """Instances within r (xy) of xy, except the IDs in exclude."""
        excl = {self._resolve(e) for e in exclude if e is not None and int(e) in self._inst}
        p = _xy(xy)
        hits = []
        for inst in self._live():
            if inst.id in excl or inst.status is HELD:     # a HELD instance's stored pose is its pre-grasp spot
                continue
            d = float(np.linalg.norm(self._stored_origin(inst)[:2] - p))
            if d <= r:
                hits.append((d, inst.id, inst))
        return [h[2] for h in sorted(hits, key=lambda h: (h[0], h[1]))]

    def exclude_points(self, keep: tuple[int, ...] = (), *, near_xy: np.ndarray | None = None, r: float | None = None,
                       flat_unnamed_h: float | None = None) -> list[np.ndarray]:
        """The ONLY producer of `exclude` arrays: geometry.footprint_points(meas) of every RESTING / IN_FIXTURE movable
        instance with a stored meas that is not in keep and, with near_xy, has its centre_xy within r of it.
        Duplicate safety net: an instance that is a probable duplicate of a movable kept one (its class the
        kept one's or "unknown" / "other", >= SUPPORT_FRAC of the smaller xy box inside the other, z ranges overlapping or
        within SUPPORT_DZ) is not excluded either: its footprint would cut the kept object's own points."""
        if near_xy is not None and r is None:
            raise ValueError("registry.exclude_points: near_xy needs r")
        kept = {self._resolve(k) for k in keep if k is not None and int(k) in self._inst}
        mine = [self._inst[k] for k in sorted(kept)
                if self._inst[k].meas is not None and self._inst[k].status in _PLACED and self._movable(self._inst[k])]
        c = None if near_xy is None else _xy(near_xy)
        out = []
        for inst in self._live():
            if inst.id in kept or inst.status not in _PLACED or inst.meas is None or not self._movable(inst):
                continue
            if c is not None and float(np.linalg.norm(_xy(inst.meas.centre_xy) - c)) > r:
                continue
            # flat_unnamed_h (the burner glow test): an unnamed piece thinner than this is surface relief, not an occluder
            if (flat_unnamed_h is not None and inst.cls in ("other", "unknown")
                    and abs(float(inst.meas.top_z) - float(inst.meas.bottom_z)) < flat_unnamed_h):
                continue
            if any(self._duplicate(inst, k) for k in mine):
                continue
            out.append(np.asarray(geometry.footprint_points(inst.meas), dtype=np.float32).reshape(-1, 3))
        return out

    @staticmethod
    def _duplicate(o: Instance, k: Instance) -> bool:
        """o is a probable duplicate (another piece) of the kept movable k: class k's or unnamed, xy boxes overlapping by
        >= SUPPORT_FRAC of the smaller box (support_of's grid test), z ranges overlapping or <= SUPPORT_DZ apart, and one
        object's height together: the union z span <= k's height (its class prior's measured height, else its own measured
        height) + DUP_TOL. An object resting on a kept plate is no duplicate of it (it stays excluded)."""
        if o.cls != k.cls and o.cls not in ("unknown", "other"):
            return False
        a, b = o.meas, k.meas
        gap = max(float(a.bottom_z), float(b.bottom_z)) - min(float(a.top_z), float(b.top_z))
        if gap > SUPPORT_DZ:
            return False
        ci = perception.sized(config.classes().get(k.cls)) if k.cls not in ("unknown", "other") else None
        h_k = float(ci.size[2]) if ci is not None else float(b.top_z - b.bottom_z)
        span = max(float(a.top_z), float(b.top_z)) - min(float(a.bottom_z), float(b.bottom_z))
        if span > h_k + DUP_TOL:
            return False
        ba, bb = _box(a), _box(b)
        small, big = (ba, bb) if float(a.extents[0] * a.extents[1]) <= float(b.extents[0] * b.extents[1]) else (bb, ba)
        return _overlap_frac(small, big) >= SUPPORT_FRAC

    def in_closed_container(self, iid: int) -> bool:
        """The ONLY closed-container test: IN_FIXTURE and the stored part CLOSE_AFTER_PLACE[container_part] has a
        measured joint and is closed (extension / theta below AT_LIMIT_RESIDUAL); the caddy never."""
        inst = self.get(iid)
        if inst.status is not IN_FIXTURE or inst.container_id is None:
            return False
        cap = getattr(config, "CLOSE_AFTER_PLACE", None) or {"interior": "door"}
        p = cap.get(inst.container_part, inst.container_part if str(inst.container_part).endswith("_drawer") else None)
        fm = self.get(inst.container_id).fixture
        ps = fm.parts.get(p) if (p is not None and fm is not None) else None
        if ps is None or ps.joint is None:
            return False
        lim = getattr(config, "AT_LIMIT_RESIDUAL", None) or CLOSED
        if p == "door":
            return float(ps.extra.get("theta", -ps.joint)) < float(lim.get("door", CLOSED["door"]))
        return float(ps.extra.get("extension", -ps.joint)) < float(lim.get("drawer", CLOSED["drawer"]))

    def pre_grasp_origin(self, iid: int) -> np.ndarray | None:
        """The last RESTING origin of iid before its latest HELD (history)."""
        h = self.get(iid).history
        last = next((i for i in range(len(h) - 1, -1, -1) if h[i]["status"] == HELD.value), None)
        if last is None:
            return None
        return next((np.asarray(e["origin"], dtype=float) for e in reversed(h[:last]) if e["status"] == RESTING.value), None)

    def _avoid_disc(self, k: Instance, avoid: TargetRef) -> tuple[np.ndarray, float]:
        """(c_a, r_a) of the target k must leave, from its stored state."""
        if avoid.id is None:        # a table zone: no zone geometry here -> the spot k stands on now
            if k.meas is None:
                return self._stored_origin(k)[:2], 0.0
            return _xy(k.meas.centre_xy), 0.5 * max(k.meas.extents)
        a = self.get(avoid.id)
        c = self._part_centre(a.id, avoid.part)
        if c is not None:           # the MEASURED part outline: polygon reach from its centre, radius, or half extents
            ps = a.fixture.parts.get(avoid.part) if a.fixture is not None else None
            r = _part_reach(ps, c) if ps is not None else None
            if r is not None:
                return c[:2], r
            return c[:2], (0.5 * max(a.meas.extents) if a.meas is not None else 0.0)
        if a.meas is None:
            return self._stored_origin(a)[:2], 0.0
        return _xy(a.meas.centre_xy), 0.5 * max(a.meas.extents)

    def put_back_origin(self, iid: int, avoid: TargetRef | None, *, robot_base: np.ndarray, table_z: float
                        ) -> np.ndarray | None:
        """The ONLY put-back destination rule: avoid None -> pre_grasp_origin; else the newest RESTING history origin
        OFF avoid and FREE, else the first FREE ring spot around avoid, else None. The FREE box spans the stored origins
        of all instances AND k's own RESTING history origins (+ 0.10 m): the deferred-identity correction has already moved
        k's stored origin onto avoid, so the stored origins alone may leave k's pre-place pose (rule (1)) outside it."""
        k = self.get(iid)
        if avoid is None:
            return self.pre_grasp_origin(k.id)
        c_a, r_a = self._avoid_disc(k, avoid)
        r_k = self._half_size(k)
        others = [np.asarray(geometry.footprint_points(o.meas), dtype=float).reshape(-1, 3)[:, :2] for o in self._live()
                  if o.id != k.id and o.status in _PLACED and o.meas is not None]
        occ = np.concatenate(others) if others else np.zeros((0, 2))
        resting = [np.asarray(e["origin"], dtype=float) for e in k.history if e["status"] == RESTING.value]
        origins = np.array([self._stored_origin(o)[:2] for o in self._live()] + [o[:2] for o in resting])
        lo, hi = origins.min(axis=0) - PB_BOX, origins.max(axis=0) + PB_BOX
        base = _xy(robot_base)

        def free(p: np.ndarray) -> bool:
            if float(np.linalg.norm(p - base)) > PB_REACH or np.any(p < lo) or np.any(p > hi):
                return False
            return not (len(occ) and float(np.min(np.linalg.norm(occ - p, axis=1))) < r_k + PB_OFF)

        for o in reversed(resting):                       # (1) the pose k had before it reached avoid
            if float(np.linalg.norm(o[:2] - c_a)) >= r_a + r_k + PB_OFF and free(o[:2]):
                return o.copy()
        ref = resting[-1][:2] if resting else self._stored_origin(k)[:2]
        v = ref - c_a if float(np.linalg.norm(ref - c_a)) >= 0.01 else base - c_a
        h = math.atan2(v[1], v[0])
        rad = r_a + r_k + PB_RING
        z = float(table_z)                                # the origin is the bottom centre: on the table
        for dh in PB_HEADINGS:                            # (2) the first free ring spot around avoid
            p = c_a + rad * np.array([math.cos(h + math.radians(dh)), math.sin(h + math.radians(dh))])
            if free(p):
                return np.array([p[0], p[1], z])
        return None

    def support_of(self, iid: int) -> int | None:
        """The ONLY "stands on" rule, derived on every call: IN_FIXTURE -> container_id; fixture classes -> None;
        RESTING -> the instance whose top_z is within 0.02 m of its bottom_z with >= 50 % of the smaller xy box overlapping."""
        inst = self.get(iid)
        if inst.status is IN_FIXTURE:
            return None if inst.container_id is None else self._resolve(inst.container_id)
        if inst.status is not RESTING or inst.meas is None or not self._movable(inst):   # fixtures / basket: table
            return None
        m = inst.meas
        mine, a_mine = _box(m), float(m.extents[0] * m.extents[1])
        best: tuple[float, int] | None = None
        for o in self._live():
            if o.id == inst.id or o.status not in _PLACED or o.meas is None:
                continue
            dz = abs(float(o.meas.top_z) - float(m.bottom_z))
            if dz > SUPPORT_DZ:
                continue
            theirs = _box(o.meas)
            small, big = (mine, theirs) if a_mine <= float(o.meas.extents[0] * o.meas.extents[1]) else (theirs, mine)
            if _overlap_frac(small, big) >= SUPPORT_FRAC and (best is None or dz < best[0]):
                best = (dz, o.id)
        return None if best is None else best[1]

    def table_rows(self) -> list[TableRow]:
        """One TableRow per instance for the planner prompts."""
        rows: list[TableRow] = []
        for iid in sorted(self._inst):
            inst = self.get(iid)                          # a merged-away ID shows the instance it is an alias of
            m = inst.meas
            o = self._stored_origin(inst)
            size = [0.0, 0.0, 0.0] if m is None else [m.extents[0], m.extents[1], m.top_z - m.bottom_z]
            notes = [t for t, on in (("large", inst.large), ("lying", m is not None and m.lying),
                                     ("occluded", m is not None and m.occluded),
                                     ("provisional", bool(self._inst[iid].extra.get("provisional")))) if on]
            if iid != inst.id:
                notes.append(f"alias_of:{inst.id}")
            rows.append(TableRow(id=iid, cls=inst.cls, name=inst.name, size_cm=[round(100.0 * float(s), 1) for s in size],
                                 xyz=[round(float(x), 3) for x in o[:3]],
                                 top_z=round(float(m.top_z if m is not None else o[2]), 3), stands_on=self.support_of(iid),
                                 status=inst.status.value, notes=",".join(notes)))
        return rows

    def to_json(self) -> dict:
        """JSON form of the registry."""
        return {"next_id": self._next, "held": self.held(), "aliases": {str(k): v for k, v in sorted(self._alias.items())},
                "instances": [self._inst[i].to_json() for i in sorted(self._inst)]}
