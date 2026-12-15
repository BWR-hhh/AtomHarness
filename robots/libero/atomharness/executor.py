"""The episode loop: scan -> plan -> fits -> agenda of goal steps, each run through its method ladder
(precondition -> method -> start -> execute -> verify -> recover), then the final check, then result.json.

The executor is the single writer of every receipt but `plan_invalid`, of registry poses / fixture parts from
`Verdict.meas` / `.parts` / `StartResult.parts`, of `ctx.last_attempt`, `ctx.next_step`, `GoalAtom.verdict`, and the only
module that builds Steps from a recovery `Decision` (through the goals factories).
"""
from __future__ import annotations

import collections
import dataclasses
import fnmatch
import itertools
import logging
import math
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from robots.libero.atomharness.llm import LLM
from robots.libero.atomharness import config, contracts, fixtures, geometry, goals, log, motion, perception  # noqa: F401
from robots.libero.atomharness import agent as agent_mod
from robots.libero.atomharness import methods as methods_mod, planner as planner_mod, primitives, prompts, recovery  # noqa: F401
from robots.libero.atomharness import registry as registry_mod, robot as robot_mod, schema, skill, video as video_mod  # noqa: F401
from robots.libero.atomharness.schema import (CHUNK_METHODS, VLA_GRASP_METHODS, VLA_METHODS, VLA_PLACE_METHODS, Action, Attempt,
                                     BudgetExceeded,
                                     Camera, EpisodeAbort, Fail, InstStatus, Mask, NotApplicable, Outcome, PredKind, StepKind,
                                     TRANSPORT_KINDS, Tri, Verdict, to_jsonable)

if TYPE_CHECKING:
    from robots.libero.atomharness.log import PhaseClock
    from robots.libero.atomharness.planner import Planner
    from robots.libero.atomharness.recovery import RecoveryPolicy
    from robots.libero.atomharness.runtime import Runtime
    from robots.libero.atomharness.schema import GoalAtom, Look, MethodContext, QueryAnswer, Step

CLOSED = ("done", "done_at_limit")
GIVEN_UP = ("failed", "skipped")
TRUE_FIXTURE_KINDS = (PredKind.OPEN_DRAWER, PredKind.OPEN_MICROWAVE, PredKind.TURN_ON)   # the only kinds can make TRUE
HAND_RULE_KINDS = (StepKind.GRASP, StepKind.FIXTURE, StepKind.PUSH)   # steps the hand rules guard (FIXTURE: table)
OCCLUDED_REASONS = frozenset({"red_region_small"})   # an UNKNOWN whose evidence region was hidden (a pan on the burner)
BAND_REASONS = frozenset({"band", "rack_band"})   # verify reasons "inside the region, only under tau"
ENCLOSED_KINDS = frozenset({PredKind.IN_DRAWER, PredKind.IN_MICROWAVE})   # no re-seat out of these on a band
HAND_PUT_BACKS_PER_STEP = 2     # [dd] put-backs the hand rule pushes for one step before it gives the step up (no livelock)
DROP_DZ = 0.02                  # [dd] as the place postcheck (methods): a bottom this far below the in-hand bottom is resting
CROP_HALF_FRAC = 1 / 40         # [dd] half side of the fallback crop window (fraction of the look size) without a mask
UNNAMED = ("unknown", "other")  # classes without a ClassInfo: a provisional ID / a non-goal object ("all, for unknown")
J_MOVED = {"drawer": 0.01, "door": 0.05}   # = methods._J_MOVED (FIXTURE "J unchanged": < 0.01 m / < 0.05 rad)
OPEN_KINDS = (PredKind.OPEN_DRAWER, PredKind.OPEN_MICROWAVE)
LOST_START_REASONS = ("object_not_measured",)   # StartResult.reason of a refused start that is LOST, not unreachable
# fixture piece pooling at the fit (asset geometry only, never registry.merge) [dd]
POOL_RANK = {"stove": 0, "basket": 0, "caddy": 0, "rack": 0, "cabinet": 1, "microwave": 1}   # strict rules first
#                                 (the rack pools its pieces as basket / caddy, before cabinet / microwave)
POOL_H_TOL = 0.02               # basket / caddy union: class height + this
BODY_FRAC = 0.5                 # cabinet / microwave: same-class piece with footprint area AND height >= this x class: a body
ABSORB_TOL = 0.02               # naming duplicates: union within sorted class xy + this, class height + this

logger = logging.getLogger(__name__)


class _EndEpisode(Exception):
    """A planner give_up under the alternative "end_episode": the episode ends normally at once."""


def _tilt_yaw_deg(rot) -> tuple[float | None, float | None]:
    """(tilt, yaw) in degrees of a wrist rotation, by the conventions."""
    try:
        R = rot.as_matrix()
        return (math.degrees(math.acos(max(-1.0, min(1.0, -R[2, 2])))), math.degrees(math.atan2(R[1, 0], R[0, 0])))
    except Exception:  # noqa: BLE001
        return None, None


def _fmt_deg(v) -> str:
    try:
        return f"{float(v):.2f}"
    except (TypeError, ValueError):
        return str(v)


def _large(m) -> bool:
    """The scan's `large` rule (registry.LARGE_M) on a measurement: a fixture-sized blob."""
    return max(m.extents) > registry_mod.LARGE_M or (m.top_z - m.bottom_z) > registry_mod.LARGE_M


def _split_problems(problems) -> tuple[list[str], list[str]]:
    """(errors, warnings) of a planner / goals problem list by prefix: "E_*" are
    errors (receipt `problems`); every other entry (the planner's W_* notes, normalize's part_fixed / top_assumed) is a
    warning (receipt `warnings`)."""
    errors, warnings = [], []
    for p in problems or ():
        (errors if str(p).startswith("E_") else warnings).append(p)
    return errors, warnings


def _pts(inst) -> np.ndarray:
    """The finite scan points of an instance ((0, 3) without)."""
    p = inst.extra.get("scan_points") if inst is not None else None
    P = np.zeros((0, 3)) if p is None else np.asarray(p, dtype=np.float64).reshape(-1, 3)
    return P[np.isfinite(P).all(axis=1)]


def _corners(m) -> np.ndarray:
    """(4, 2) corners of a measured xy box (centre_xy, long axis at yaw (None -> 0), extents)."""
    y = float(m.yaw or 0.0)
    u, v = np.array([math.cos(y), math.sin(y)]), np.array([-math.sin(y), math.cos(y)])
    hu, hv = (abs(float(e)) / 2.0 for e in m.extents)
    c = np.asarray(m.centre_xy, dtype=np.float64).reshape(-1)[:2]
    return np.array([c + a * hu * u + b * hv * v for a in (-1, 1) for b in (-1, 1)])


def _union(ms) -> tuple[np.ndarray, float, tuple[float, float], float, float]:
    """Union of measured boxes: (centre, yaw, (L1 >= L2), bottom_z, top_z) of the min-area rectangle of their corners."""
    c, y, (l1, l2) = geometry.min_area_rect(np.concatenate([_corners(m) for m in ms]))
    return c, float(y), (float(l1), float(l2)), min(float(m.bottom_z) for m in ms), max(float(m.top_z) for m in ms)


def _fits_class(ms, ci, tol_xy: float, tol_z: float) -> bool:
    """The union of the boxes lies within the sorted MEASURED class footprint + tol_xy and the class height + tol_z
    (classes.json p50 size, our perception on training layouts); a class without a measured size never fits (no pooling)."""
    if ci is None or ci.size is None:
        return False
    _, _, (l1, l2), lo, hi = _union(ms)
    s1, s2 = sorted((float(ci.size[0]), float(ci.size[1])), reverse=True)
    return l1 <= s1 + tol_xy and l2 <= s2 + tol_xy and hi - lo <= float(ci.size[2]) + tol_z


def _inside_frac(small, big) -> float:
    """Share of a 1 cm grid (cell centres, at least the box centre) over measured xy box `small` inside measured box
    `big` (the grid test of registry.support_of)."""
    cs, ys = np.asarray(small.centre_xy, dtype=np.float64)[:2], float(small.yaw or 0.0)
    h = [abs(float(e)) / 2.0 for e in small.extents]
    n = [max(1, int(round(2.0 * hh / 0.01))) for hh in h]
    u = -h[0] + (np.arange(n[0]) + 0.5) * (2.0 * h[0] / n[0])
    v = -h[1] + (np.arange(n[1]) + 0.5) * (2.0 * h[1] / n[1])
    uu, vv = (a.ravel() for a in np.meshgrid(u, v, indexing="ij"))
    P = cs + np.c_[math.cos(ys) * uu - math.sin(ys) * vv, math.sin(ys) * uu + math.cos(ys) * vv]
    q = np.abs(_rot(P - np.asarray(big.centre_xy, dtype=np.float64)[:2], float(big.yaw or 0.0)))
    hb = [abs(float(e)) / 2.0 + 1e-9 for e in big.extents]
    return float(((q[:, 0] <= hb[0]) & (q[:, 1] <= hb[1])).mean())


def _rot(v: np.ndarray, yaw: float) -> np.ndarray:
    """xy offsets v expressed in the frame at yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(v, dtype=np.float64) @ np.array([[c, -s], [s, c]])


def _disabled(spec) -> frozenset[str]:
    """--disable-methods: a comma list (or an iterable) of METHOD_IDS; an item with "*" is a pattern over them ("vla_*" =
    every VLA method: the no-VLA run). A pattern that matches nothing is an error, as an unknown id."""
    if not spec:
        return frozenset()
    items = spec.split(",") if isinstance(spec, str) else list(spec)
    out: set[str] = set()
    bad: set[str] = set()
    for it in (s.strip() for s in items if s and s.strip()):
        if "*" in it:
            hit = set(fnmatch.filter(schema.METHOD_IDS, it))
            (out.update(hit) if hit else bad.add(it))
        else:
            out.add(it)
    out = frozenset(out)
    bad |= out - set(schema.METHOD_IDS)
    if bad:
        raise ValueError(f"--disable-methods: unknown method ids {sorted(bad)}")
    return out


class Episode:
    """One episode over a Runtime: builds the LLM, MethodContext, Planner (prefix from prompts.prefix,
    task_language=rt.task_language), RecoveryPolicy, the single sid counter and the PhaseClock."""
    rt: Runtime                   # the cell's services (rt.robot / rt.perc / rt.receipts ...; predict passes rt.robot)
    t0: float                       # time.time() at the start of __init__ (result wall_s base)
    sids: itertools.count           # the episode's single Step id counter (every goals factory gets sids=self.sids)
    ctx: MethodContext
    llm: LLM                        # run.py reads llm.stats() through Episode
    prefix: str                     # the planner SYSTEM prefix (run.py writes prefix.txt)
    planner: Planner
    policy: RecoveryPolicy
    clock: PhaseClock
    steps: list[Step]               # every Step built this episode, appended when a goals factory returns it
    atoms: list[GoalAtom]           # = self.ctx.atoms, the SAME list object: only ever extended in place

    def __init__(self, rt: Runtime, args):
        """Build the episode's LLM, MethodContext (empty atom list), Planner, RecoveryPolicy,
        self.sids = itertools.count() and PhaseClock; t0 = time.time() first. Wires Robot's guard to this episode: its
        HELD term reads the registry (held_fn), a refused opening is logged here (on_open_refused, `_open_refused`)."""
        self.t0 = time.time()
        self.rt, self.args = rt, args
        out = Path(rt.output_dir)
        a = lambda name, default=None: getattr(args, name, default)   # noqa: E731  (tests pass a partial namespace)
        self.llm = LLM(a("model", "gpt-6-astra"), reasoning_effort=a("reasoning_effort", "low"), log_path=str(out / "llm.jsonl"),
                       base_url=os.environ[a("llm_base_url_env")] if a("llm_base_url_env") else None,
                       api_key=os.environ[a("llm_api_key_env")] if a("llm_api_key_env") else None,
                       max_completion_tokens=a("max_completion_tokens", 4000))
        b = config.BUDGETS
        self.budgets = dataclasses.replace(
            b, max_llm_calls=int(a("max_llm_calls", b.max_llm_calls)), max_queries=int(a("max_queries", b.max_queries)),
            wall_s=float(a("time_budget_s", b.wall_s)), env_steps=int(a("env_step_cap", b.env_steps)))
        classes = config.classes()
        self.ctx = schema.MethodContext(
            robot=rt.robot, perc=rt.perc, reg=registry_mod.Registry(), scene=None, atoms=[],
            contracts=contracts.load_table(), classes=classes, assets={}, labels=config.labels(),
            budgets=self.budgets, receipts=rt.receipts, art=rt.art, disabled=_disabled(a("disable_methods")),
            vla_chunks=not bool(a("no_vla_chunks", False)))           # --no-vla-chunks = every chunk by its micro
        self.atoms = self.ctx.atoms
        rt.robot.held_fn = lambda: self.ctx.reg.held() is not None     # no opening of a HELD hand outside a release
        rt.robot.on_open_refused = self._open_refused
        self.prefix = prompts.prefix(rt.task_language, classes)    # no demonstration block, no memory leaves
        self.planner = planner_mod.Planner(self.llm, self.prefix, self.budgets, rt.receipts, rt.task_language)
        self.policy = recovery.RecoveryPolicy(self.budgets)
        # its own client of the same model (the planner's call / query budgets are not touched)
        self.agent_on = bool(a("agent_takeover", False))
        self.agent_llm = (LLM(a("model", "gpt-6-astra"), reasoning_effort=a("reasoning_effort", "low"),
                              log_path=str(out / "agent_llm.jsonl"),
                              base_url=os.environ[a("llm_base_url_env")] if a("llm_base_url_env") else None,
                              api_key=os.environ[a("llm_api_key_env")] if a("llm_api_key_env") else None,
                              max_completion_tokens=a("max_completion_tokens", 4000)) if self.agent_on else None)
        self.agent_state = {"takeovers": 0, "turns": 0, "per_atom": {}, "outcomes": []}
        self.na_reasons: dict[int, dict[str, str]] = {}     # step sid -> {method: why not applicable} (agent text only)
        self.agent_memory: list = []                        # earlier takeovers of this episode (agent text only)
        self.sids = itertools.count()
        self.clock = log.PhaseClock(rt.robot, rt.receipts)
        self.steps = []
        # bookkeeping of this module only
        self.method_runs = 0
        self.final_rounds = 0
        self.queries: list[dict] = []
        self.recovery_counts: collections.Counter = collections.Counter()
        self.fail_counts: collections.Counter = collections.Counter()
        self.plan_result = None
        self.stopped_after: str | None = None
        self.timeout = False
        self.error: str | None = None
        self.tb: str | None = None
        self.end_reason = ""
        self.laid_down: set[int] = set()     # objects pushed over in a drawer
        self._last_stop: dict[int, str | None] = {}   # atom idx -> stop of its latest Attempt (last_stop of E1 / F1)
        self._last_att: dict[int, Attempt] = {}       # atom idx -> its latest Attempt (the closing method of an at-limit atom)
        self._e1_pending = None                       # (place step, done-before set): E1 deferred past the full-start close
        self._at_limit_rerun: set[int] = set()        # F2: at-limit atoms whose closing method was re-run once
        self._rerun_closed: dict[int, str] = {}       # sid of such a re-run step -> the closed status it must not lose
        self._stop_final = False
        self._hand_put_backs: collections.Counter = collections.Counter()
        self._scan_looks: dict = {}                   # look_id -> scan Look while the ScanResult lives (naming re-measure)
        self._scan_item_looks: dict[int, list[int]] = {}   # instance id -> the scan looks its masks come from (fixture fits)

    # ------------------------------------------------------------------------------------------------ small helpers
    def _r(self, event: str, **fields) -> None:
        self.rt.receipts.add(event, **fields)

    def _planner_warnings(self) -> list[str]:
        """Planner.last_warnings: the W_* notes of the last plan() / query() result (QueryAnswer has no field for them)."""
        return list(getattr(self.planner, "last_warnings", None) or ())

    @staticmethod
    def _uniq(*lists) -> list:
        return list(dict.fromkeys(x for lst in lists for x in (lst or ())))

    def _recovery(self, sid, atom, fail, decision, *, count_fail: bool = False, **fields) -> None:
        """Every `recovery` receipt goes through here, so result.json recovery_counts agree with the receipts: one count
        per line under its decision (a refused re-seat under "<decision>:refused", an annotation line under
        "<decision>:<reason>"); fail_counts too when the failure was not counted with its Attempt."""
        key = decision.value if isinstance(decision, Action) else str(decision)
        if fields.get("applied") is False:
            key += ":refused"
        elif fields.get("note"):
            key += f":{fields.get('reason')}"
        self.recovery_counts[key] += 1
        if count_fail and fail is not None:
            self.fail_counts[fail.value if isinstance(fail, Fail) else str(fail)] += 1
        self._r("recovery", sid=sid, atom=atom, fail=fail, decision=decision, **fields)

    def _look_meta(self, look_ids) -> dict:
        """observe fields camera / res of the looks behind a measurement (None once a look left the LRU)."""
        ids = list(look_ids)
        cams, ress = [], []
        for lid in ids:
            lk = self._scan_looks.get(lid) or self.rt.perc.get_look(lid)
            cams.append(lk.camera.value if lk is not None else None)
            ress.append(lk.res if lk is not None else None)
        if len(ids) == 1:
            return {"camera": cams[0], "res": ress[0]}
        return {"camera": cams, "res": ress}

    def _crop_at(self, look: Look, rc, *, label: str) -> bytes:
        """Close-up crop of the instance under pixel rc (SAM3 point mask), else of a window around rc; never the whole look."""
        perc = self.rt.perc
        H, W = look.rgb.shape[:2]
        r, c = int(np.clip(int(rc[0]), 0, H - 1)), int(np.clip(int(rc[1]), 0, W - 1))
        m = perc.point_mask(look, (r, c))
        if m is None:
            h = max(4, int(round(max(H, W) * CROP_HALF_FRAC)))
            win = np.zeros((H, W), dtype=bool)
            win[max(0, r - h):r + h + 1, max(0, c - h):c + h + 1] = True
            m = Mask(look_id=look.look_id, mask=win, score=0.0, n_px=int(win.sum()), prompt_rc=(r, c))
        return perc.crop(look, m, label=label)

    def _built(self, steps) -> list:
        """Register Steps a goals factory returned: self.steps + one `step` receipt each."""
        steps = list(steps)
        for s in steps:
            self.steps.append(s)
            self._r("step", sid=s.sid, kind=s.kind, atom=s.atom, obj=s.obj, target=s.target, op=s.op, origin=s.origin)
        return steps

    def _push(self, agenda: deque, new_steps, then=()) -> list:
        """Register `new_steps` (fresh from a goals factory) and push them, then `then` (existing steps), to the front."""
        new_steps = self._built(new_steps)
        agenda.extendleft(reversed(new_steps + list(then)))
        return new_steps

    def _skippable(self, step: Step) -> bool:
        """pop rule: plan / precondition steps of a closed or given-up atom, other origins of a given-up atom."""
        if step.status != "pending":
            return True
        if step.atom is None:
            return False
        st = self.atoms[step.atom].status
        return st in CLOSED + GIVEN_UP if step.origin in ("plan", "precondition") else st in GIVEN_UP

    def _hand(self):
        return methods_mod.hand_state(self.ctx)

    def _hand_free(self) -> bool:
        """An arm-moving look of the executor may run (as goals._hand_free): nothing held (registry, hand belief) and the
        gripper commanded open; a not-holding look travel commands a[6] = -1 (Robot refuses that opening on a holding hand)."""
        hs = self._hand()
        return self.ctx.reg.held() is None and hs.held_id is None and float(hs.cmd) <= 0 and not hs.blocked

    def _open_refused(self, info: dict) -> None:
        """Robot's guard refused a gripper-open command of a holding hand outside motion.release (once per run of refused
        steps): receipt `error`, where `open_refused` (why "held" / "blocked", width, the commanded a[6])."""
        self._r("error", where="open_refused", error=f"gripper-open command refused ({info.get('why')})", **info)

    def _cls(self, iid: int):
        return self.ctx.classes.get(self.ctx.reg.get(iid).cls)

    def _goal_atoms(self) -> list[GoalAtom]:
        """Atoms F1-F3 and result.json consider: precondition atoms excluded."""
        if config.PRECONDITION_ATOMS_IN_GOAL:
            return list(self.atoms)
        return [a for a in self.atoms if a.source != "precondition"]

    def _no_query(self, step: Step, atom: GoalAtom | None) -> bool:
        """Steps that never ask the planner: a precondition step or atom, a step without an atom (a put-back
        GRASP: its object is no atom's instance, the `lost` trigger) and the optional re-run of a closed atom (F2's at-limit
        pass)."""
        return (step.origin == "precondition" or atom is None or atom.source == "precondition"
                or step.sid in self._rerun_closed)

    def _pending_transport_atom_of(self, k: int, exclude: int | None = None) -> int | None:
        for a in self.atoms:
            if a.obj == k and a.kind in TRANSPORT_KINDS and a.status == "pending" and a.idx != exclude:
                return a.idx
        return None

    # ------------------------------------------------------------------------------------------------ registry writes
    def apply_fresh(self, meas: dict, parts: dict, *, why: str) -> None:
        """registry.update for every {iid: Measurement} and registry.set_part for every {iid: {part: PartState}}; one receipt
        `observe` (purpose = why) when either is non-empty. The executor's only path to update / set_part."""
        if not meas and not parts:
            return
        reg, es = self.ctx.reg, int(self.rt.robot.env_steps)
        measured, pj, errors, held = {}, {}, [], []
        applied = {}
        # parts first: an object measured in a drawer is anchored at the extension seen in the same looks (registry.predict)
        for fid, pmap in (parts or {}).items():
            for name, ps in pmap.items():
                try:
                    reg.set_part(fid, ps, why=why, env_step=es)
                    pj.setdefault(fid, {})[name] = {"joint": ps.joint, "joint_sigma": ps.joint_sigma, "ref_point": ps.ref_point,
                                                    **{k: ps.extra[k] for k in ("source", "radius") if k in ps.extra}}
                except (KeyError, ValueError) as e:
                    errors.append(f"set_part {fid}.{name}: {type(e).__name__}: {e}")
        for iid, m in (meas or {}).items():
            try:
                if reg.get(iid).status is InstStatus.HELD:      # update() ignores it: never logged as measured
                    held.append(iid)
                    continue
                reg.update(iid, m, why=why, env_step=es)
                measured[iid] = {"origin": m.origin, "sigma": m.sigma_xy, "look_id": m.look_id}
                applied[iid] = m
            except (KeyError, ValueError) as e:
                errors.append(f"update {iid}: {type(e).__name__}: {e}")
        look_ids = sorted({m.look_id for m in (meas or {}).values()})
        self._r("observe", purpose=why, look_id=look_ids[0] if len(look_ids) == 1 else look_ids, **self._look_meta(look_ids),
                measured=measured, parts=pj, **({"held_ignored": held} if held else {}),
                **({"errors": errors} if errors else {}))
        self._new_supports(applied, why=why)

    def _new_supports(self, meas: dict, *, why: str) -> None:
        """A measurement that saw an unregistered support below its object (`extra["new_support_rc"]`, a bowl on
        a ramekin) -> that support measured class-agnostically on the same look, associated, and registered with
        `add_unassociated` when it matches no instance (receipt `observe`, purpose `new_support`)."""
        reg, perc = self.ctx.reg, self.rt.perc
        for iid, m in meas.items():
            rc = (m.extra or {}).get("new_support_rc")
            if rc is None or reg.support_of(iid) is not None:       # already standing on a registered instance
                continue
            look = self._scan_looks.get(m.look_id) or perc.get_look(m.look_id)
            r, c = int(rc[0]), int(rc[1])
            p = None if look is None else np.asarray(look.world[r, c], dtype=np.float64)
            ms = None
            if p is not None and np.isfinite(p).all():
                ms = perc.measure(look, p, None, exclude=reg.exclude_points())
            new_ids, assigned = [], []
            if ms is not None:
                cands = [i for i in reg.ids() if i != iid and reg.get(i).status is not InstStatus.HELD]   # never the
                asc = reg.associate(look.look_id, [ms], cands)                               # object above it
                assigned = sorted(asc["assigned"])
                if asc["unassociated"]:
                    ni = reg.add_unassociated(ms, crop=None, why="new_support")
                    reg.set_crop(ni.id, self._crop_at(look, (r, c), label=f"#{ni.id}"))
                    new_ids.append(ni.id)
            self._r("observe", purpose="new_support", why=why, look_id=m.look_id,
                    **(self._look_meta([m.look_id]) if look is not None else {"camera": None, "res": None}),
                    above=iid, rc=[r, c], measured=ms is not None, new_ids=new_ids, assigned=assigned)

    def _relocate(self, iid: int, *, why: str) -> dict:
        """relocation (DROPPED / LOST / REOBSERVE): wrist 512 straight down + agent 1024 at the prediction (a HELD
        instance: the rest spot below the fingers), then agent re-proposals associated by the registry against the sought
        class's candidates (`_relocate_candidates`; a `large` detection is a fixture seen again and skipped; ambiguous never
        assigned, unassociated -> provisional IDs with a close-up crop). Returns {"found", "new_ids", "ambiguous"}; the
        found instance is RESTING with the fresh measurement; one only listed as ambiguous keeps its status, pose and sigma
        unless it was HELD; else LOST."""
        reg, perc, robot = self.ctx.reg, self.rt.perc, self.rt.robot
        es = int(robot.env_steps)
        inst = reg.get(iid)
        ci = self.ctx.classes.get(inst.cls)
        was_held = inst.status is InstStatus.HELD
        if was_held:        # a dropped object rests below the fingers, not at the in-hand (carry height) prediction
            pred = self._rest_spot(iid)
        else:
            pred = reg.predict(iid, robot)[0]
        exclude = reg.exclude_points(keep=(iid,))
        looks = [perc.look(Camera.WRIST, 512, purpose=f"relocate:{why}"),
                 perc.look(Camera.AGENT, 1024, purpose=f"relocate:{why}")]
        m = None
        for lk in looks:
            m = perc.measure(lk, pred, ci, exclude=exclude)
            if m is not None and not methods_mod._fits_class(m, ci):   # never a blob of another size (lying too)
                m = None
            if m is not None:
                break
        new_ids, ambiguous, assigned, n_large = [], [], {}, 0
        if m is not None:
            assigned = {iid: m}
        else:
            agent = looks[1]
            dets, props = [], []
            for p in perc.proposals(agent, min_h=0.015):
                md = perc.measure(agent, p.xyz, None, exclude=exclude)
                if md is None:
                    continue
                if _large(md):          # a fixture seen again: never the sought movable, never a new ID
                    n_large += 1
                    continue
                dets.append(md)
                props.append(p)
            cands = self._relocate_candidates(iid)
            asc = reg.associate(agent.look_id, dets, cands) if dets else {"assigned": {}, "ambiguous": [], "unassociated": []}
            assigned = dict(asc["assigned"])
            if iid in assigned and not methods_mod._fits_class(assigned[iid], ci):   # the sought class's size only
                del assigned[iid]
            ambiguous = [(d, list(c)) for d, c in asc["ambiguous"]]
            for j in asc["unassociated"]:
                ni = reg.add_unassociated(dets[j], crop=None, why=f"reobserve:{why}")
                reg.set_crop(ni.id, self._crop_at(agent, (props[j].row, props[j].col), label=f"#{ni.id}"))   # close-up
                new_ids.append(ni.id)
        found = iid in assigned
        for i in assigned:
            if reg.get(i).status in (InstStatus.HELD, InstStatus.LOST, InstStatus.UNKNOWN):
                reg.set_status(i, InstStatus.RESTING, why=why, env_step=es)
        # an ambiguous instance keeps its stored pose, sigma and status; a HELD one whose hand was found empty
        # cannot stay HELD
        in_ambiguous = any(iid in c for _, c in ambiguous)
        if not found and reg.get(iid).status is not InstStatus.LOST and (was_held or not in_ambiguous):
            reg.set_status(iid, InstStatus.LOST, why=why, env_step=es)
        self.apply_fresh(assigned, {}, why=f"reobserve:{why}")
        self._r("observe", purpose=f"relocate:{why}", look_id=[lk.look_id for lk in looks],
                camera=[lk.camera.value for lk in looks], res=[lk.res for lk in looks], target=iid, found=found,
                ambiguous=ambiguous, new_ids=new_ids, large_skipped=n_large)
        return {"found": found, "new_ids": new_ids, "ambiguous": ambiguous}

    def _relocate_candidates(self, iid: int) -> list[int]:
        """"candidates = instances of the same class (or all, for unknown)" for a relocation: the
        sought iid (also while HELD: the drop suspect) and every other non-HELD movable of its class or unnamed ("unknown" /
        "other"); every movable when the sought class is itself unnamed. Never a fixture-class instance, the basket or a
        `large` unnamed one (their pose is the fit's), so a dropped bowl can never be assigned to the plate."""
        reg = self.ctx.reg
        cls = reg.get(iid).cls
        out = []
        for i in reg.ids():
            inst = reg.get(i)
            if i == iid:
                out.append(i)
                continue
            ci = self.ctx.classes.get(inst.cls)
            movable = ci.fixture_kind is None if ci is not None else not inst.large      # the movable test
            if (inst.status is not InstStatus.HELD and movable
                    and (cls in UNNAMED or inst.cls == cls or inst.cls in UNNAMED)):
                out.append(i)
        return out

    def _rest_spot(self, iid: int) -> np.ndarray:
        """Where a dropped HELD object would rest: below the fingers (eef xy - held offset) at the table level + its
        origin = the measured bottom centre (the support level of the place postcheck's drop confirmation)."""
        inst = self.ctx.reg.get(iid)
        eef = np.asarray(self.rt.robot.eef_pos, dtype=np.float64)
        off = np.zeros(2) if inst.held_offset_xy is None else np.asarray(inst.held_offset_xy, dtype=np.float64)[:2]
        return np.array([eef[0] - off[0], eef[1] - off[1],
                         float(self.rt.perc.table_z)])

    def _drop_check(self, iid: int, target, *, open_hand: bool):
        """DROPPED confirmation by a look (a width-only reading is never acted on): a wrist look down + a cheap agent
        look. The object measured resting below the fingers (with the hand open: measured anywhere) -> ("dropped", m); measured
        at the in-hand prediction with the hand closed -> ("held", None); a closed hand with neither: the relocation of a
        grasp that shut on nothing (`_left_behind`) -> ("dropped", m) or ("not_found", None). Receipt field `at`:
        "rest_spot" / "in_hand" / "pre_grasp" / None."""
        reg, perc, robot = self.ctx.reg, self.rt.perc, self.rt.robot
        inst, ci = reg.get(iid), self._cls(iid)
        eef = np.asarray(robot.eef_pos, dtype=np.float64)
        keep = (iid,) if target is None or target.id is None else (iid, target.id)
        looks = [perc.look(Camera.WRIST, 512, purpose="drop_check"), perc.cheap_look(Camera.AGENT, purpose="drop_check")]
        hang = inst.hang if inst.hang is not None else 0.05
        verdict, found, at = "not_found", None, None
        for lk in looks:
            m = perc.measure(lk, self._rest_spot(iid), ci, exclude=reg.exclude_points(keep=keep))
            if m is not None and not methods_mod._fits_class(m, ci):  # a blob of another size is not the dropped object
                m = None
            if m is not None and (open_hand or m.bottom_z < eef[2] - hang - DROP_DZ):
                verdict, found, at = "dropped", m, "rest_spot"
                break
        if verdict == "not_found" and inst.status is InstStatus.HELD:
            pred = reg.predict(iid, robot)[0]
            for lk in looks:
                m = perc.measure(lk, pred, ci, exclude=reg.exclude_points(keep=keep))
                if m is not None:
                    verdict, found, at = ("dropped", m, "in_hand") if open_hand else ("held", None, "in_hand")
                    break
        if verdict == "not_found" and not open_hand and inst.status is InstStatus.HELD:
            found = self._left_behind(iid, looks, eef, hang)
            if found is not None:
                verdict, at = "dropped", "pre_grasp"
        self._r("observe", purpose="drop_check", look_id=[lk.look_id for lk in looks],
                camera=[lk.camera.value for lk in looks], res=[lk.res for lk in looks], target=iid, open_hand=open_hand,
                result=verdict, at=at)
        return verdict, found

    def _left_behind(self, iid: int, looks: list, eef: np.ndarray, hang: float):
        """A closed hand found holding nothing visible (`maybe_empty`, the object neither below nor between the fingers)
        may be shut on nothing: a thin "hold" the identity check could not refute (HELD written on an empty hand). The
        relocation of such a grasp looks where it left the object, at its pre-grasp origin, in the drop-check looks: measured
        there resting (bottom below the in-hand bottom) and no other movable within NEIGHBOUR_R of that spot absent in the
        agent look (one absent would be in the hand) -> that Measurement; else None: a thin hold the hand hides
        is no evidence of a drop, the PLACE runs holding. Every other instance's footprint is excluded, the place
        target's too."""
        reg, perc = self.ctx.reg, self.rt.perc
        pg = reg.pre_grasp_origin(iid)
        if pg is None:
            return None
        ci, excl = self._cls(iid), reg.exclude_points(keep=(iid,))
        for lk in looks:
            m = perc.measure(lk, pg, ci, exclude=excl)
            if m is None or not m.bottom_z < eef[2] - hang - DROP_DZ:
                continue
            near = []
            for o in reg.near(np.asarray(pg, dtype=np.float64)[:2], config.NEIGHBOUR_R, exclude=(iid,)):
                oc = self.ctx.classes.get(o.cls)
                movable = oc.fixture_kind is None if oc is not None else not o.large       # the movable test
                if movable:
                    near.append(o)
            if any(perc.presence(looks[-1], o) is Tri.FALSE for o in near):
                return None
            return m
        return None

    def _landed(self, iid: int, m, *, why: str) -> bool:
        """HELD -> RESTING from the confirming measurement of a drop (table: the executor, `set_status` + `update`), so
        the update is not ignored; no measurement -> the relocation. True when the object was found."""
        reg = self.ctx.reg
        if m is None:
            return self._relocate(iid, why=why)["found"]
        if reg.get(iid).status is InstStatus.HELD:
            reg.set_status(iid, InstStatus.RESTING, why=why, env_step=int(self.rt.robot.env_steps))
        self.apply_fresh({iid: m}, {}, why=why)
        return True

    # ------------------------------------------------------------------------------------------------ verification
    def _log_verify(self, atom: GoalAtom | None, v: Verdict, step: Step | None, *, last_stop, purpose: str) -> None:
        """The ONLY verify logging point: receipt `verify`, and GoalAtom.verdict."""
        self._r("verify", sid=step.sid if step is not None else None, atom=atom.idx if atom is not None else None,
                kind=atom.kind if atom is not None else (step.kind if step is not None else None), value=v.value,
                margin=v.margin, tol=v.tol, at_limit=v.at_limit, last_stop=last_stop, reason=v.reason, evidence=v.evidence,
                purpose=purpose)
        if atom is not None:
            atom.verdict = v

    def _verify(self, atom: GoalAtom, step: Step | None, *, why: str, looks=None, allow_motion: bool = True) -> Verdict:
        """goals.verify of one atom outside a postcheck (already-true, E1, F1, drop / reobserve checks): fresh poses and parts
        applied first, then logged once. allow_motion=False (the agent's post-`vla` check): no arm-moving look."""
        last_stop = self._last_stop.get(atom.idx)
        v = goals.verify(atom, self.ctx.reg, self.rt.perc, None, hand=self._hand(), looks=looks, last_stop=last_stop,
                         allow_motion=allow_motion)
        self.apply_fresh(v.meas, v.parts, why=why)
        self._log_verify(atom, v, step, last_stop=last_stop, purpose=why)
        return v

    @staticmethod
    def _comfortable(v: Verdict | None) -> bool:
        """TRUE with margin >= 2 tau where a margin exists (already-true, DROPPED / F3 (a))."""
        return v is not None and v.value is Tri.TRUE and (v.margin is None or v.tol is None or v.margin >= 2 * v.tol)

    @staticmethod
    def _margin_key(a: GoalAtom) -> float:
        """F2 / F3 order: margin / tau of atom.verdict, smallest first; an unmeasured margin first of all."""
        v = a.verdict
        if v is None or v.margin is None:
            return -math.inf
        return v.margin / v.tol if v.tol else v.margin

    # ------------------------------------------------------------------------------------------------ run
    def run(self) -> dict:
        """Scan, plan, fits, agenda loop (already-true check, preconditions, run_step, E1), final check; returns the result
        dict and always writes result.json. Never raises."""
        robot = self.rt.robot
        try:
            if not getattr(robot, "fk_ok", True):
                self._r("error", where="robot_fk", error="FK flange check failed: capsule robot mask")
            if not getattr(robot, "rot_from_states", True):     # Robot logs nothing itself
                dev = getattr(robot, "rot_dev_deg", None)
                self._r("error", where="robot_rot", rot_dev_deg=dev,
                        error=f"states[3:6] differ from robot0_eef_quat by {_fmt_deg(dev)} deg: eef_rot reads raw_obs once "
                              "per env step")
            order = self._front_end()
            if order is not None:
                agenda = deque(self._built(goals.expand(self.atoms, order, self.ctx.reg, sids=self.sids, origin="plan")))
                self._agenda_loop(agenda)
                if not robot.done:                  # step guard only: the final check runs whenever the episode goes on
                    self.final_check(agenda)
        except _EndEpisode as e:
            self.end_reason = str(e)
        except BudgetExceeded as e:
            self.timeout = True
            self.end_reason = f"budget:{e.args[0] if e.args else ''}"
        except Exception as e:  # noqa: BLE001  (EnvRPCError, EpisodeAbort, any bug: the result is still written)
            self.error = f"{type(e).__name__}: {e}"
            self.tb = traceback.format_exc()[-3000:]
            self.end_reason = "error"
            self._r("error", where="run", error=self.error)
        return self._finish()

    def _front_end(self) -> list[int] | None:
        """steps 1-2 (frozen order): scan -> registry IDs + crops; plan -> naming, re-measure, normalize, fix_order;
        fits -> keep atoms. Returns the execution order (GoalAtom.idx), or None when the episode ends here."""
        reg, perc, rt, classes = self.ctx.reg, self.rt.perc, self.rt, self.ctx.classes
        stop_after = getattr(self.args, "stop_after", None)
        with self.clock.phase("scan"):
            scan = perc.scan()
            looks = {lk.look_id: lk for lk in scan.looks}
            self._scan_looks = looks
            ids = []
            for item in scan.items:
                inst = reg.add(item.meas, large=item.large, points=item.points)
                ids.append(inst.id)
                self._scan_item_looks[inst.id] = [int(k) for k in item.masks]
                best = looks.get(item.best_look_id) or perc.get_look(item.best_look_id) or scan.agent_look
                reg.set_crop(inst.id, perc.crop(best, item.masks.get(item.best_look_id), label=f"#{inst.id}"))
            self._r("scan", looks=[lk.look_id for lk in scan.looks], table_z=scan.table_z, scene_top=scan.scene_top,
                    safe_z=scan.safe_z, n_proposals=scan.n_proposals, n_instances=len(ids),
                    instances=[{"id": i, "xyz": reg.get(i).meas.origin,
                                "size": [*reg.get(i).meas.extents, reg.get(i).meas.top_z - reg.get(i).meas.bottom_z],
                                "large": reg.get(i).large} for i in ids])
        if stop_after == "scan":
            self.stopped_after, self.end_reason = "scan", "stopped_after:scan"
            return None
        with self.clock.phase("plan"):
            aid = scan.agent_look.look_id
            agent_png = perc.annotate_agent(scan.agent_look, reg, masks={i: it.masks[aid] for i, it in zip(ids, scan.items)
                                                                           if aid in it.masks})
            crops = [reg.get(i).crop_png or b"" for i in ids]
            rt.art.save_bytes("planner/agent.png", agent_png)
            for i, c in zip(ids, crops):
                rt.art.save_bytes(f"planner/crop_{i:02d}.png", c)
            plan = self.planner.plan(reg, scan, agent_png, crops)
            self.plan_result = plan
            plan_errors, plan_warnings = _split_problems(plan.problems)
            if not plan.ok:
                self.error, self.end_reason = "plan_invalid", "plan_invalid"
                self._r("plan", call=self.planner.calls, ok=False, problems=plan_errors,
                        warnings=self._uniq(plan_warnings, self._planner_warnings()), ambiguity=plan.ambiguity)
                return None
            warnings = list(reg.apply_naming(plan.objects, classes))
            absorbed = self._absorb_duplicates(plan.goal)            # before the class re-measure
            goal = plan.goal
            if absorbed:                                             # the planner's IDs name the survivors again
                goal = self._live_goal(plan.goal)
                self._canonical_ids(deque())
            self._naming_remeasure(scan, ids, looks)
            new, problems = goals.normalize(goal, reg, classes, first_idx=len(self.atoms))
            self.atoms.extend(new)                                       # in place
            order, order_warnings = goals.fix_order(new, plan.order)     # positions in, GoalAtom.idx out
        keep = []
        if stop_after != "plan":
            with self.clock.phase("fit"):
                self._fits(scan)
                keep = goals.keep_atoms(reg, self.atoms, perc, look=scan.agent_look)   # needs the fitted burner
                self.atoms.extend(keep)
                order = [a.idx for a in keep] + list(order)              # keep atoms first
        norm_errors, norm_warnings = _split_problems(problems)
        self._r("plan", call=self.planner.calls, ok=True, objects=plan.objects, goal=[a.to_json() for a in self.atoms],
                order=order, order_fixed=order_warnings, keep_atoms=[a.idx for a in keep], ambiguity=plan.ambiguity,
                problems=plan_errors + norm_errors,
                warnings=self._uniq(warnings, plan_warnings, self._planner_warnings(), norm_warnings),
                **({"absorbed": absorbed} if absorbed else {}))
        del scan, looks                                                  # the 4 scan looks and masks go
        self._scan_looks = {}
        if stop_after in ("plan", "fit"):
            self.stopped_after, self.end_reason = stop_after, f"stopped_after:{stop_after}"
            return None
        return list(order)

    def _naming_remeasure(self, scan, ids: list[int], looks: dict) -> None:
        """Re-measure every named movable instance once with its class rule on its best scan look; an
        ID absorbed into another is not re-measured (its survivor is, on the survivor's own best look)."""
        reg, perc = self.ctx.reg, self.rt.perc
        fresh = {}
        for i, item in zip(ids, scan.items):
            inst = reg.get(i)
            if inst.id != i:                                            # an alias since absorb
                continue
            ci = self.ctx.classes.get(inst.cls)
            if ci is None or ci.fixture_kind is not None:               # fixtures / basket: fixtures.fit is their rule
                continue
            look = looks.get(item.best_look_id) or scan.agent_look
            sup = reg.support_of(i)
            keep = (i,) if sup is None else (i, sup)
            pred = self._class_origin(inst.meas, ci) if inst.meas is not None else reg.predict(i)[0]
            m = perc.measure(look, pred, ci, exclude=reg.exclude_points(keep=keep))
            if m is not None:
                fresh[i] = m
        self.apply_fresh(fresh, {}, why="naming")

    @staticmethod
    def _goal_ids(plan_goal) -> set[int]:
        """Every instance ID a parsed goal names (obj, target id, zone ref)."""
        out: set[int] = set()
        for pa in plan_goal or ():
            t = pa.get("target") or {}
            for v in (pa.get("obj"), t.get("id"), t.get("ref")):
                if isinstance(v, int) and not isinstance(v, bool):
                    out.add(int(v))
        return out

    def _absorb_duplicates(self, plan_goal) -> list[dict]:
        """After naming, the pieces of ONE movable object become one instance through
        Registry.absorb (never merge): each named movable, largest measured box first, absorbs (nearest first) the RESTING
        movables of its own class or of class "unknown" / "other" (never two different named classes, never two unnamed)
        while the union of their measured xy boxes stays within the sorted class footprint + ABSORB_TOL and their z span
        within the class height + ABSORB_TOL (no z-touch test). Two IDs the plan's goal both names (over each member's alias
        set) are distinct objects to the planner: never one group. A root already processed is never a later root's
        candidate (no chain: the survivor stays the root with the largest box). Pieces of ANOTHER object stay out: an
        unnamed piece inside a fixture-class instance (_in_fixture: >= SUPPORT_FRAC of its xy box inside that box, top <=
        the fixture's top + SUPPORT_DZ; those are the pieces the fit pools), and a flat piece the root stands on (support_of
        and lower than BODY_FRAC x the root's class height). The survivor keeps its class, name, measurement, fixture and
        crop; returns [{"part", "into", "part_cls"}] (receipt `plan` field `absorbed`)."""
        reg, classes = self.ctx.reg, self.ctx.classes
        in_goal = self._goal_ids(plan_goal)

        def movable(x) -> bool:
            ci = classes.get(x.cls)
            return ci.fixture_kind is None if ci is not None else not x.large

        def vol(x) -> float:
            m = x.meas
            return abs(float(m.extents[0]) * float(m.extents[1])) * max(0.0, float(m.top_z) - float(m.bottom_z))

        live = [reg.get(i) for i in reg.ids()]
        cand = [x for x in live if x.meas is not None and x.status is InstStatus.RESTING and movable(x)]
        roots = sorted((x for x in cand if x.cls not in UNNAMED and classes.get(x.cls) is not None),
                       key=lambda x: (-vol(x), x.id))
        def named(x) -> bool:                                   # the plan's goal names x or one of its aliases
            return any(i in in_goal for i in (x.id, *getattr(x, "aliases", ())))

        gone: set[int] = set()
        done: set[int] = set()
        out: list[dict] = []
        for r in roots:
            if r.id in gone:
                continue
            ci = classes[r.cls]
            c0 = np.asarray(r.meas.centre_xy, dtype=np.float64)[:2]
            sup = reg.support_of(r.id)
            others = sorted((x for x in cand if x.id != r.id and x.id not in gone and x.id not in done
                             and (x.cls == r.cls or x.cls in UNNAMED)),
                            key=lambda x: (float(np.linalg.norm(np.asarray(x.meas.centre_xy, dtype=np.float64)[:2] - c0)),
                                           x.id))
            group = [r]
            for x in others:
                if named(x) and any(named(g) for g in group):
                    continue
                if x.cls in UNNAMED and self._in_fixture(x, (), z=True):
                    continue
                if sup == x.id and ci.size is not None and \
                        float(x.meas.top_z) - float(x.meas.bottom_z) < BODY_FRAC * float(ci.size[2]):
                    continue
                if _fits_class([g.meas for g in (*group, x)], ci, ABSORB_TOL, ABSORB_TOL):
                    group.append(x)
            for x in group[1:]:
                reg.absorb(x.id, r.id, why="naming_duplicate")
                gone.add(x.id)
                out.append({"part": x.id, "into": r.id, "part_cls": x.cls})
            done.add(r.id)
        return out

    def _in_fixture(self, x, skip, *, z: bool) -> bool:
        """x lies inside a fixture-class instance not in `skip`: >= SUPPORT_FRAC of its measured xy box inside that
        instance's measured box (support_of's grid test); with z, also x's top <= that instance's top + SUPPORT_DZ (a
        piece of it, not an object standing on it)."""
        reg, classes = self.ctx.reg, self.ctx.classes
        skip = set(skip)
        for i in reg.ids():
            f = reg.get(i)
            ci = classes.get(f.cls)
            if f.id == x.id or f.id in skip or f.meas is None or ci is None or ci.fixture_kind is None:
                continue
            if z and float(x.meas.top_z) > float(f.meas.top_z) + registry_mod.SUPPORT_DZ:
                continue
            if _inside_frac(x.meas, f.meas) >= registry_mod.SUPPORT_FRAC:
                return True
        return False

    def _in_class_disc(self, x, skip) -> bool:
        """x's measured centre lies within the inscribed
        disc of ANOTHER fixture-class instance's class footprint (radius min(class size xy) / 2) around that instance's
        measured centre: a piece of that fixture (a fragment seed's own measured box is smaller than its fixture), never a
        cabinet / microwave part."""
        reg, classes = self.ctx.reg, self.ctx.classes
        skip = set(skip)
        cx = np.asarray(x.meas.centre_xy, dtype=np.float64)[:2]
        for i in reg.ids():
            f = reg.get(i)
            ci = classes.get(f.cls)
            if f.id == x.id or f.id in skip or f.meas is None or ci is None or ci.fixture_kind is None or ci.size is None:
                continue
            r = 0.5 * min(float(ci.size[0]), float(ci.size[1]))
            if float(np.linalg.norm(cx - np.asarray(f.meas.centre_xy, dtype=np.float64)[:2])) <= r:
                return True
        return False

    def _live_goal(self, plan_goal) -> list:
        """The parsed goal with every instance ID (obj, target id / ref) naming the live instance (absorbed IDs ->
        their survivor), so goals.normalize, which accepts registered (live) IDs only, keeps those atoms."""
        reg = self.ctx.reg

        def live(v):
            if isinstance(v, bool) or not isinstance(v, int):
                return v
            try:
                return reg.get(v).id
            except (KeyError, TypeError, ValueError):
                return v

        out = []
        for pa in plan_goal or ():
            q = dict(pa)
            if "obj" in q:
                q["obj"] = live(q["obj"])
            t = q.get("target")
            if isinstance(t, dict):
                q["target"] = {k: (live(v) if k in ("id", "ref") else v) for k, v in t.items()}
            out.append(q)
        return out

    @staticmethod
    def _class_origin(m, ci) -> np.ndarray:
        """The origin of every object is its measured BOTTOM CENTRE, the scan Measurement's own
        (centre_xy, bottom z); no class origin rule (ci unused)."""
        return np.array([float(m.centre_xy[0]), float(m.centre_xy[1]), float(m.bottom_z)])

    def _fits(self, scan) -> None:
        """One fixtures.fit per PHYSICAL fixture (fixture-class / basket instances); dedicated looks only for the targeted
        ones. A fixture scanned as several pieces is pooled first from asset geometry
        (`_fit_groups`; the registry is never merged): the holder's fit gets a copy of its instance with the pieces' points
        (stove: extra["knob_points"] (N, 3) + scan_points of the anchor and slivers; cabinet / microwave:
        extra["part_points"] [(Ni, 3), ...] for fixtures to attach; basket / caddy: the union's scan_points and measured box)
        and extra["pooled_ids"]; children = the instances standing on any member; a fixture-class piece gets no own fit,
        only the receipt `fixture_fit` {id, kind, ok None, part_of, reason "part_of:<holder>"}, and the atoms that target it
        are retargeted to the holder (field retargeted_atoms of that receipt). Unfragmented fixtures: the calls and receipts
        as before (no extra key, no pooled_ids field).
        A fit that returned None is recorded in the registry with its gate (set_fixture(failed=)).
        A failed fit's receipt also carries look_ids (scan look, then the dedicated look if one was taken) and fit_fail,
        the {gate, numbers, look_id} record fixtures wrote for the None; both keys are absent on ok fits, except
        when the dedicated-look refit failed and fixtures returned the preliminary model, its look agreeing:
        ok True plus refit_failed = the refit's gate, source "preliminary" and fit_fail = its record ("refit_failed": True,
        "pre_check"). Each dedicated look of a targeted fit is saved at trace level std (perception.persist)."""
        reg, perc = self.ctx.reg, self.rt.perc
        targeted = {a.target.id for a in self.atoms if a.target is not None and a.target.id is not None}
        part_of, pools = self._fit_groups(scan.table_z, targeted)
        moved = self._retarget_pieces(part_of)
        for i in reg.ids():
            inst = reg.get(i)
            ci = self.ctx.classes.get(inst.cls)
            if ci is None or ci.fixture_kind is None:
                continue
            if i in part_of:                                    # a piece: the holder's model is this fixture's model
                h = part_of[i]
                self._r("fixture_fit", id=i, kind=ci.fixture_kind, ok=None, part_of=h, reason=f"part_of:{h}",
                        **({"retargeted_atoms": moved[i]} if moved.get(i) else {}))
                continue
            pool = pools.get(i)
            group = {i} | set(pool["pooled_ids"] if pool is not None else ())
            children = [reg.get(j).extra["scan_points"] for j in reg.ids()
                        if j not in group and reg.support_of(j) in group and reg.get(j).extra.get("scan_points") is not None]
            # fixtures writes the failed gate only into an extra that already holds "fit_fail": a copy with its own extra
            # dict, so the registry's instance is never written (writers table)
            scan_lids = sorted({lid for j in group for lid in self._scan_item_looks.get(j, ())})
            if pool is None:
                asked = dataclasses.replace(inst, extra={**inst.extra, "fit_fail": None, "scan_look_ids": scan_lids})
            else:
                asked = dataclasses.replace(inst, meas=pool["meas"], extra={**inst.extra, **pool["extra"], "fit_fail": None,
                                                                         "scan_look_ids": scan_lids})
            take = bool(group & targeted)
            # no facing prior: the facing is measured or unknown
            model = fixtures.fit(asked, perc, table_z=scan.table_z, prior=None, take_look=take, children=children)
            fail = asked.extra.get("fit_fail") if model is None else None   # None only if fixtures returned None silently
            # the failed-fit record (Registry.fit_failed): only here, only for a fit that RAN and returned None
            reg.set_fixture(i, model, failed=None if model is not None else ((fail or {}).get("gate") or "unrecorded"))
            pooled = {"pooled_ids": list(pool["pooled_ids"])} if pool is not None else {}
            if model is None:
                ids = [asked.meas.look_id] if asked.meas is not None else []   # the same order as FixtureModel.look_ids
                if fail is not None and fail.get("look_id") is not None:
                    ids.append(fail["look_id"])
                self._persist_fit_looks(ids[1:] if take else [])
                self._r("fixture_fit", id=i, kind=ci.fixture_kind, ok=False, n_children=len(children), look_ids=ids,
                        fit_fail=fail, **pooled)
                continue
            self._persist_fit_looks(list(model.look_ids)[1:] if take else [])
            top = model.parts.get("top")
            ff = asked.extra.get("fit_fail")                    # set on an ok fit only by a failed refit
            refit = ({"refit_failed": ff.get("gate"), "source": ff.get("source", "preliminary"), "fit_fail": ff}
                     if isinstance(ff, dict) and ff.get("refit_failed") else {})
            self._r("fixture_fit", id=i, kind=model.kind, ok=True, origin=model.origin, yaw_deg=math.degrees(model.yaw),
                    front=model.front, facing_source=model.facing_source,
                    parts={n: {"joint": p.joint, "ref_point": p.ref_point,
                               **{k: p.extra[k] for k in ("source", "radius") if k in p.extra}} for n, p in model.parts.items()},
                    sigma={"xy": model.sigma_xy, "yaw": model.sigma_yaw}, level=None if top is None else top.ref_point[2],
                    n_children=len(children), look_ids=model.look_ids, **pooled, **refit)

    def _persist_fit_looks(self, look_ids) -> None:
        """Save the dedicated look(s) of a targeted fit at trace level std: perception.persist(look_id) once each
        (absent on a Perception without it)."""
        persist = getattr(self.rt.perc, "persist", None)
        if persist is None:
            return
        for lid in dict.fromkeys(int(x) for x in look_ids if x is not None):
            persist(lid)

    def _retarget_pieces(self, part_of: dict[int, int]) -> dict[int, list[int]]:
        """Atoms whose target is a pooled fixture piece act on its holder: target.id rewritten to the holder (the model
        lives there; the registry keeps both IDs). Returns {piece: [atom idx]}; the piece's receipt logs them."""
        moved: dict[int, list[int]] = {}
        for a in self.atoms:
            t = a.target
            if t is None or t.id is None or t.id not in part_of:
                continue
            moved.setdefault(int(t.id), []).append(int(a.idx))
            a.target = dataclasses.replace(t, id=part_of[t.id])
        return moved

    def _fit_groups(self, table_z: float, targeted: set) -> tuple[dict[int, int], dict[int, dict]]:
        """The pieces of each physical fixture, from asset geometry and the stored scan measurements only.
        Fixture-class instances in the order: the strict kinds (stove, basket, caddy, rack) before cabinet / microwave (whose
        unnamed candidates then never include a piece a strict pool claimed), targeted first within each, then ID; each one not yet claimed starts a group by its kind's rule (_union_group,
        _parts_group; the rack by _union_group). A piece is claimed by one group (cabinet / microwave candidates of class
        "unknown" / "other" stay free: fixtures decides their attachment). Returns ({fixture-class piece: holder},
        {holder: {"pooled_ids", "extra", "meas"}}); a fixture whose group is itself alone is in neither."""
        reg, classes = self.ctx.reg, self.ctx.classes
        objs = {a.obj for a in self.atoms if getattr(a, "obj", None) is not None}

        def kind(j):
            ci = classes.get(reg.get(j).cls)
            return None if ci is None else ci.fixture_kind

        fx = [j for j in reg.ids() if kind(j) is not None]
        order = sorted(fx, key=lambda j: (POOL_RANK.get(kind(j), 2), j not in targeted, j))
        claimed: set[int] = set()
        part_of: dict[int, int] = {}
        pools: dict[int, dict] = {}
        for s in order:
            if s in claimed or s in part_of:
                continue
            k = kind(s)
            if k not in POOL_RANK or reg.get(s).meas is None or not len(_pts(reg.get(s))):
                continue

            def free(j, s=s):
                inst = reg.get(j)
                return (j != s and j not in claimed and j not in objs and inst.meas is not None
                        and inst.status is InstStatus.RESTING and len(_pts(inst)) > 0)

            cands = [j for j in reg.ids() if free(j)]
            if k in ("stove", "basket", "caddy", "rack"):     # one generic union rule (no asset stove template)
                g = self._union_group(s, cands)
            else:
                g = self._parts_group(s, cands)
            if g is None:
                continue
            holder, pool = g
            members = [holder, *pool["pooled_ids"]]
            for j in members:
                if j != holder and kind(j) is not None:
                    part_of[j] = holder
                if j == holder or kind(j) is not None or k not in ("cabinet", "microwave"):
                    claimed.add(j)
            pools[holder] = pool
        return part_of, pools

    def _union_group(self, s: int, cands: list[int]) -> tuple[int, dict] | None:
        """Stove / basket / caddy / rack pieces (the stove too): the same class or "unknown" / "other", not
        standing on the group (support_of), added nearest first while the union of the measured boxes stays within the
        sorted MEASURED class footprint (classes.json; none -> no pooling) + 2 (sigma_i +
        sigma_j) (the two largest sigmas of the group) and the class height + POOL_H_TOL (no same-look clash test: the
        union bound alone, a later refinement). The pooled copy carries the union's points and its measured box (centre,
        yaw, extents, bottom / top; origin = centre at the bottom, the class-agnostic scan convention), so the dedicated
        look aims at the union. Holder = s."""
        reg = self.ctx.reg
        si = reg.get(s)
        ci = self.ctx.classes[si.cls]
        c0 = np.asarray(si.meas.centre_xy, dtype=np.float64)[:2]
        pool = [j for j in cands if reg.get(j).cls == si.cls or reg.get(j).cls in UNNAMED]
        pool.sort(key=lambda j: (float(np.linalg.norm(np.asarray(reg.get(j).meas.centre_xy, dtype=np.float64)[:2] - c0)), j))
        group = [s]
        for j in pool:
            if reg.support_of(j) in group:                   # stands on the fixture: a child, not a piece
                continue
            ms = [reg.get(x).meas for x in (*group, j)]
            sig = sorted((float(m.sigma_xy) for m in ms), reverse=True)
            if _fits_class(ms, ci, 2.0 * (sig[0] + sig[1]), POOL_H_TOL):
                group.append(j)
        if len(group) == 1:
            return None
        ms = [reg.get(x).meas for x in group]
        c, y, (l1, l2), lo, hi = _union(ms)
        meas = dataclasses.replace(si.meas, origin=np.array([c[0], c[1], lo]), centre_xy=np.asarray(c, dtype=np.float64),
                                   yaw=y, extents=(l1, l2), top_z=hi, bottom_z=lo,
                                   n_points=int(sum(int(m.n_points) for m in ms)), extra=dict(si.meas.extra))
        pooled = sorted(group[1:])
        extra = {"scan_points": np.concatenate([_pts(reg.get(x)) for x in group]).astype(np.float32),
                 "pooled_ids": list(pooled)}
        return s, {"pooled_ids": pooled, "extra": extra, "meas": meas}

    def _parts_group(self, s: int, cands: list[int]) -> tuple[int, dict] | None:
        """Cabinet / microwave parts: candidates within the class footprint diagonal of the body, of class "unknown"
        / "other" or of the body's class but not body-like (a body-like piece has both its measured footprint area and
        height >= BODY_FRAC x the class's: a second cabinet; a handle, drawer face, open drawer or door piece is not), not
        standing on the body; fixtures decides their attachment (extra["part_points"], one array per candidate). A s that
        is not body-like is a part of the nearest body-like same-class instance within that radius when there is one
        (holder = that body); a body-like same-class neighbour is never a part (it keeps its own fit). An unnamed candidate
        inside ANOTHER fixture-class instance's box (_in_fixture, xy only: wine-rack fragments beside a cabinet) is not a
        part; pieces claimed by a strict pool (stove, basket, caddy) never reach here (they are not free)."""
        reg = self.ctx.reg
        si = reg.get(s)
        ci = self.ctx.classes[si.cls]
        if ci.size is None:                                  # no measured class prior: no pooling (fixtures attaches parts)
            return None
        r = float(math.hypot(ci.size[0], ci.size[1]))

        def body_like(j):
            m = reg.get(j).meas
            return (abs(float(m.extents[0]) * float(m.extents[1])) >= BODY_FRAC * float(ci.size[0]) * float(ci.size[1])
                    and float(m.top_z) - float(m.bottom_z) >= BODY_FRAC * float(ci.size[2]))

        def dist(i, j):
            return float(np.linalg.norm(np.asarray(reg.get(i).meas.centre_xy, dtype=np.float64)[:2]
                                        - np.asarray(reg.get(j).meas.centre_xy, dtype=np.float64)[:2]))

        body = s
        if not body_like(s):
            bodies = sorted((dist(s, j), j) for j in cands if reg.get(j).cls == si.cls and body_like(j) and dist(s, j) <= r)
            body = bodies[0][1] if bodies else s
        own = {body, s} | {j for j in cands if reg.get(j).cls == si.cls and not body_like(j) and dist(body, j) <= r}
        parts = [j for j in [s, *cands] if j != body and dist(body, j) <= r and reg.support_of(j) != body
                 and ((reg.get(j).cls in UNNAMED and not self._in_fixture(reg.get(j), own, z=False)
                       and not self._in_class_disc(reg.get(j), own))
                      or (reg.get(j).cls == si.cls and not body_like(j)))]
        if not parts:
            return None
        parts.sort()
        extra = {"part_points": [_pts(reg.get(j)).astype(np.float32) for j in parts], "pooled_ids": list(parts)}
        return body, {"pooled_ids": list(parts), "extra": extra, "meas": reg.get(body).meas}

    # ------------------------------------------------------------------------------------------------ agenda
    def _agenda_loop(self, agenda: deque) -> None:
        """Pop, skip rule, already-true check, preconditions, run_step, E1 (deferred past a full-start close)."""
        robot = self.rt.robot
        while agenda and not robot.done:
            self.check_budget()
            step = agenda.popleft()
            if self._skippable(step):
                if step.status == "pending":
                    step.status = "skipped"
                continue
            atom = self.atoms[step.atom] if step.atom is not None else None
            if self._already_true(step, atom) or self._preconditions(step, atom, agenda):
                self._end_rerun(step, atom)
                continue
            self.ctx.next_step = agenda[0] if agenda else None          # the ONLY writer
            done_before = {a.idx for a in self.atoms if a.status == "done"}
            pending_e1, self._e1_pending = self._e1_pending, None
            self.clock.sid = step.sid
            try:
                self.run_step(step, agenda)
            finally:
                self.clock.sid = None
            self._end_rerun(step, atom)
            if robot.done:                                              # the step guard: the episode has ended
                break
            if pending_e1 is not None:
                self._e1(*pending_e1, agenda)
            if step.kind in (StepKind.PLACE, StepKind.PUSH, StepKind.FIXTURE):
                if self._close_chain_next(step, agenda) or self._left_in_cavity(step, agenda):
                    self._e1_pending = (step, done_before)               # no arm-moving look before the close /
                else:                                                    # before the GRASP start pulls the hand out
                    self._e1(step, done_before, agenda)
        if self._e1_pending is not None and not robot.done:
            pending, self._e1_pending = self._e1_pending, None
            self._e1(*pending, agenda)

    def _close_chain_next(self, step: Step, agenda: deque) -> bool:
        """methods.full_close_next for a PLACE that just ran, with the close still at the agenda front."""
        if step.kind is not StepKind.PLACE or not step.attempts or not agenda or agenda[0] is not self.ctx.next_step:
            return False
        last = step.attempts[-1]
        vla_released = last.method in VLA_PLACE_METHODS and last.stop == "released"
        return bool(vla_released and methods_mod.full_close_next(step, self.ctx, vla_released=True))

    @staticmethod
    def _left_in_cavity(step: Step, agenda: deque) -> bool:
        """A PLACE whose VLA run left the hand inside a microwave cavity (place_retreat skipped for the close's full start,
        outcome NOT_SEATED: methods marks Outcome.detail["in_cavity"]) and whose decision did not go on to that close (a
        RESEAT: its GRASP is next, and the GRASP start pulls the hand out along +front first, methods): E1 waits until that
        next step has run, so no E1 look (park, look_from_above) rises into the cavity roof before the exit."""
        return (step.kind is StepKind.PLACE and bool(agenda) and bool(step.attempts)
                and bool(step.attempts[-1].outcome.detail.get("in_cavity")))

    def _already_true(self, step: Step, atom: GoalAtom | None) -> bool:
        """FIXTURE steps of origin plan / precondition whose kind can verify TRUE (never CLOSE_* / TURN_OFF)."""
        if (atom is None or step.kind is not StepKind.FIXTURE or step.origin not in ("plan", "precondition")
                or atom.kind not in TRUE_FIXTURE_KINDS):
            return False
        with self.clock.phase("verify"):
            v = self._verify(atom, step, why="already_true")
        if not self._comfortable(v):
            return False
        atom.status, step.status = "done", "done"
        self._r("skip", sid=step.sid, atom=atom.idx, reason="already_true")
        return True

    def _lay_down(self, step: Step) -> None:
        """Before a drawer close, the object of an In(this drawer) atom that is taller than the opening and was left in the
        cavity is pushed over, once (it rides in lying or not at all). By the atom and the measured height, not by the object's
        status or its last look: a bottle standing in a drawer is often unseen (LOST) or mismeasured."""
        t = step.target
        if step.kind is not StepKind.FIXTURE or step.op != "close" or t is None or not (t.part or "").endswith("_drawer"):
            return
        reg = self.ctx.reg
        model = goals._model(reg, t.id, None)[1]
        if model is None:
            return
        for a in self.atoms:
            if (a.kind is not PredKind.IN_DRAWER or a.obj is None or a.target is None or a.target.id != t.id
                    or a.target.part != t.part or a.obj in self.laid_down):
                continue
            inst = reg.get(a.obj)
            if inst.status is InstStatus.HELD or inst.meas is None or not self._hand_free():
                continue
            with self.clock.phase("primitive"):
                _, m = methods_mod._measure_obj(self.ctx, a.obj, "lay_down", write=False)
                c = (m if m is not None else inst.meas).centre_xy
                tall = primitives.stands_too_tall(self.ctx, a.obj, model, t.part, c)
                if tall is None:
                    continue
                self.laid_down.add(a.obj)
                p = primitives.topple_in_drawer(self.ctx, a.obj, model, t.part, c, *tall)
            self._r("prim", sid=step.sid, name=p.name, stopped_by=p.stopped_by, steps=p.steps, ok_mech=p.ok_mech,
                    evidence=p.evidence)

    def _preconditions(self, step: Step, atom: GoalAtom | None, agenda: deque) -> bool:
        """goals.preconditions -> notes, blocked (the step never runs) or inserted steps in front of it."""
        reg, robot = self.ctx.reg, self.rt.robot
        self._lay_down(step)
        new_atoms, pre, blocked, notes = goals.preconditions(step, self.atoms, reg, self.rt.perc, sids=self.sids,
                                                             robot_base=robot.robot_base)
        for key, reason in notes or ():
            self._r("precondition", sid=step.sid, key=key, reason=reason)          # nothing inserted for them
        if blocked:
            step.status = "failed"
            if atom is not None:
                atom.status = "failed"
            self._r("precondition", sid=step.sid, inserted=[], reason=blocked)
            return True
        if pre:
            self.atoms.extend(new_atoms)                                           # already numbered
            self._push(agenda, pre, then=[step])
            self._r("precondition", sid=step.sid, inserted=[s.sid for s in pre], atoms=[a.idx for a in new_atoms],
                    reason="inserted")
            return True
        return False

    def _e1(self, step: Step, done_before: set, agenda: deque) -> None:
        """E1 do-not-disturb: re-verify the atoms the step may have disturbed that were done before it."""
        for i in goals.affected_atoms(step, self.atoms):
            a = self.atoms[i]
            if i == step.atom or i not in done_before or a.status != "done":
                continue
            with self.clock.phase("verify"):
                v = self._verify(a, step, why="E1")
            if v.value is not Tri.FALSE:
                continue
            if a.kind in TRANSPORT_KINDS:
                # push_reseat's body; a refused re-seat (budget, closed container) is logged there once, as
                # "reseat:refused" with this disturbance, and never also counted as a RESEAT
                if self._reseat(i, agenda, sid=step.sid, fail=Fail.DISTURBED, cause="E1"):
                    self._recovery(step.sid, i, Fail.DISTURBED, Action.RESEAT, count_fail=True, reason="E1")
                continue
            a.status = "pending"                                    # a fixture atom: its FIXTURE step again, never a RESEAT
            self._push(agenda, [goals.fixture_step(a, origin="recovery", sids=self.sids)])
            self._recovery(step.sid, i, Fail.DISTURBED, "fixture_step", count_fail=True, reason="E1")

    # ------------------------------------------------------------------------------------------------ one step
    def run_step(self, step: Step, agenda: deque) -> None:
        """Walk the step's method ladder: applicable -> start -> execute -> postcheck -> Attempt -> RecoveryPolicy.decide,
        and apply the Decision by building steps ONLY with the goals factories."""
        ctx, reg, robot = self.ctx, self.ctx.reg, self.rt.robot
        atom = self.atoms[step.atom] if step.atom is not None else None
        if step.kind in HAND_RULE_KINDS and self._hand_rules(step, atom, agenda):
            return
        if step.kind is StepKind.PLACE and self._empty_hand_before_place(step, atom, agenda):
            return
        methods = methods_mod.ladder(step, ctx)
        dk: dict = {}                                                # receipt key kept empty
        c = self.policy.counters(step.sid)
        mi, variant = c.method_idx, c.variant
        while mi < len(methods):
            c.method_idx, c.variant = mi, variant                   # a re-pushed step resumes here
            self.check_budget()
            m = methods[mi]
            spec = m.spec
            mid = spec.mid
            ok, why = m.applicable(step, ctx)
            self._r("method", sid=step.sid, method=mid, rung=spec.rung, label=spec.label, mode=spec.mode, applicable=ok,
                    reason=why, **dk)
            if not ok:
                self.na_reasons.setdefault(step.sid, {})[mid] = str(why)
                mi, variant = mi + 1, 0
                continue
            self.na_reasons.get(step.sid, {}).pop(mid, None)       # only the latest walk's reasons
            if mid not in c.variants:                               # ONCE per (step, method), before its first start
                starts, dropped = m.variants(step, ctx)
                c.variants[mid] = list(starts)
                self._r("method", sid=step.sid, method=mid, rung=spec.rung, label=spec.label, mode=spec.mode,
                        applicable=True, reason="", dropped_starts=dropped, **dk)
            seq = c.variants[mid]
            nv = len(seq)
            if not 0 <= variant < nv:
                mi, variant = mi + 1, 0
                continue
            s0, t0 = int(robot.env_steps), time.time()
            try:
                with self.clock.phase("start"):
                    sr = m.start(step, ctx, seq, variant)           # re-observes; VLA methods then move
            except NotApplicable as e:                              # after its fresh re-observation: no attempt
                self._r("method", sid=step.sid, method=mid, rung=spec.rung, label=spec.label, mode=spec.mode,
                        applicable=False, reason=e.args[0] if e.args else "", detail=e.args[1] if len(e.args) > 1 else None,
                        after_observe=True, **dk)
                self.na_reasons.setdefault(step.sid, {})[mid] = str(e.args[0] if e.args else "")
                mi, variant = mi + 1, 0
                continue
            self.method_runs += 1
            variant = c.variant = sr.variant                        # a skipped conditional entry moves the index
            self.apply_fresh({}, sr.parts, why=f"start:{mid}")      # BEFORE execute
            self._log_start(step, spec, sr, seq)
            res = None
            if sr.ok:
                with self.clock.phase("vla" if mid in VLA_METHODS else "chunks" if mid in CHUNK_METHODS else "primitive"):
                    res = m.execute(step, ctx, sr)
                self._log_exec(step, res)
                if res.mech == "expand":                            # pick_place: the executor builds the steps
                    self._push(agenda, goals.transport_steps(atom, origin=step.origin, sids=self.sids))
                    step.status = "expanded"
                    return
                with self.clock.phase("identity" if step.kind is StepKind.GRASP else "verify"):
                    outcome = m.postcheck(step, ctx, sr, res)
                if (outcome.fail is Fail.DROPPED and step.obj is not None and step.obj in outcome.verdict.meas
                        and reg.get(step.obj).status is InstStatus.HELD):
                    # table: HELD -> RESTING from the confirming look, so the update below lands (update ignores HELD)
                    reg.set_status(step.obj, InstStatus.RESTING, why="dropped", env_step=int(robot.env_steps))
                self.apply_fresh(outcome.verdict.meas, outcome.verdict.parts, why=f"postcheck:{step.kind.value}")
                stop = res.vla.stop if res.vla is not None else (res.prim.stopped_by if res.prim is not None else None)
            else:
                outcome = self._start_failed(sr)
                stop = "start_unreachable"
            # still HELD after this attempt: a PLACE object lost now was dropped (the DROPPED rows), else released
            held_end = step.obj is not None and reg.get(step.obj).status is InstStatus.HELD
            att = Attempt(n=len(step.attempts) + 1, method=mid, variant=sr.variant, obj=step.obj, target=step.target,
                          label=sr.label, mode=sr.pose.mode if sr.pose is not None else None, start_err_m=sr.err_m,
                          env_steps=int(robot.env_steps) - s0, wall_s=round(time.time() - t0, 3), stop=stop,
                          eef_end=np.array(robot.eef_pos, dtype=np.float64), outcome=outcome,
                          chunks=list((res.detail or {}).get("chunk_summary") or ()) if res is not None else [])
            step.attempts.append(att)
            ctx.last_attempt = att                                  # the ONLY writer of last_attempt
            if step.atom is not None:
                self._last_stop[step.atom] = stop
                self._last_att[step.atom] = att
            if step.kind is StepKind.GRASP:
                self._r("identity", sid=step.sid, target=step.obj, verdict=outcome.verdict, held=reg.held(),
                        fail=outcome.fail, evidence=outcome.verdict.evidence)
            else:                                                   # the ONLY postcheck verify logging point
                self._log_verify(atom, outcome.verdict, step, last_stop=stop, purpose=f"postcheck:{step.kind.value}")
            self._held_residuals(step, outcome, res)
            if outcome.fail is not None:
                self.fail_counts[outcome.fail.value] += 1
            if robot.done and not outcome.ok:
                # the step guard: the episode ended (success flag, truncation or step cap: never told apart) before
                # this attempt closed its atom; no recovery decision is taken for a run that can no longer act, so the
                # step / atom keep their status (no "failed" written by the end of the episode)
                return
            if outcome.fail is Fail.WRONG_INSTANCE and atom is not None:
                atom.wrong_instance += 1
            deferred = None
            if (step.kind is StepKind.PLACE and outcome.fail is Fail.WRONG_INSTANCE
                    and outcome.detail.get("deferred_identity")):
                deferred = self._correct_deferred(step, outcome)     # every one, before its decision
            if outcome.fail is Fail.DROPPED and step.obj is not None and reg.get(step.obj).status is InstStatus.HELD:
                self._relocate(step.obj, why="dropped")             # no confirming measurement came back: relocate
            no_query = self._no_query(step, atom)
            d = self.policy.decide(step, outcome, method=mid, variant=sr.variant, n_variants=nv,
                                   methods_left=len(methods) - mi - 1, atom=atom,
                                   queries_left=0 if no_query else self.planner.queries_left, hand=outcome.hand,
                                   holding_goal_of=self._holding_goal_of(step))
            self._log_recovery(step, outcome.fail, d, mid, sr.variant, c)
            nxt = self._apply(d, step, atom, outcome, att, agenda, mi, variant, nv, c, deferred=deferred, sr=sr)
            if nxt is None:
                return
            mi, variant, rebuild = nxt
            if rebuild:
                methods = methods_mod.ladder(step, ctx)
            # a PLACE never runs a method again once its object left the hand (REOBSERVE found it, a same_as merge, an
            # identity continue / relabel): the place methods would close the empty gripper and travel
            if step.kind is StepKind.PLACE and step.obj is not None and reg.get(step.obj).status is not InstStatus.HELD:
                self._place_unheld(step, atom, agenda, dropped=held_end, mid=mid, variant=sr.variant, nv=nv, c=c,
                                   att=att)
                return
            # "hard rules inside the loop": an attempt may leave the hand holding (a second WRONG_INSTANCE answered
            # continue / relabel, a fixture run that ended pinching something); the next start would open it
            if step.kind in HAND_RULE_KINDS:
                c.method_idx, c.variant = mi, variant               # a re-pushed step resumes here
                if self._hand_rules(step, atom, agenda):
                    return
        c.method_idx, c.variant = mi, 0
        self._exhausted(step, atom, methods, agenda)

    def _start_failed(self, sr) -> Outcome:
        """The Outcome of a start() that returned ok=False (no execute, no postcheck): START_UNREACHABLE; a VLA start whose
        fresh measurement found nothing at the object's stored pose ("object_not_measured") -> LOST ("P not
        found": REOBSERVE / relocation, not the next variant); a VLA place start that carried a deferred identity
        (StartPose.notes["deferred_identity"]) keeps it pending for the next attempt of the step (detail
        "deferred_identity_pending", as methods' NOT_RELEASED / structural START_UNREACHABLE)."""
        fail = Fail.LOST if sr.reason in LOST_START_REASONS else Fail.START_UNREACHABLE
        detail = {}
        if sr.pose is not None and sr.pose.notes.get("deferred_identity"):
            detail["deferred_identity_pending"] = True
        return Outcome(False, Verdict(Tri.UNKNOWN, reason=sr.reason), fail, self._hand(), self.rt.robot.done,
                       detail=detail)

    def _log_start(self, step: Step, spec, sr, seq: list[str]) -> None:
        pose = sr.pose
        tilt, yaw = _tilt_yaw_deg(pose.rot) if pose is not None else (None, None)
        h = self.ctx.contracts.get(tuple(sr.contract[:2])) if sr.contract is not None else None   # (label, sub[, mode])
        self._r("start", sid=step.sid, method=spec.mid, variant=sr.variant,
                variant_name=seq[sr.variant] if 0 <= sr.variant < len(seq) else None, skipped=sr.skipped,
                mode=pose.mode if pose is not None else None, target_xyz=pose.xyz if pose is not None else None,
                target_tilt_deg=tilt, target_yaw_deg=yaw, err_m=sr.err_m, ori_err_deg=sr.ori_err_deg,
                eef_speed_mps=sr.eef_speed_mps, n_records=h.n if h is not None else None, ok=sr.ok,
                reason=sr.reason, label=sr.label, **self._chunk_plan(sr))

    @staticmethod
    def _chunk_plan(sr) -> dict:
        """The start receipt's fields of a chunked method: the chunk plan (kind, prompt, route) and its anchor."""
        ch = getattr(sr, "chunked", None) or {}
        if not ch:
            return {}
        a = ch.get("anchor")
        return {"chunk_plan": ch.get("routes"),
                "anchor": None if a is None else {"xyz": a.xyz, "ref": a.ref, "sigma": a.sigma, "yaw": a.yaw, **a.src}}

    def _log_exec(self, step: Step, res) -> None:
        for rec in (res.detail or {}).get("chunks") or ():     # one `chunk` receipt per chunk attempt
            self._r("chunk", sid=step.sid, **rec)
        if res.vla is not None:
            v = res.vla
            dz = float(v.eef_end[2] - v.eef_start[2]) if v.eef_end is not None and v.eef_start is not None else None
            self._r("vla", sid=step.sid, label=v.label, chunks=v.chunks, stop=v.stop, widths=list(v.widths)[-3:],
                    close_frac=list(v.close_frac)[-3:], dz=dz, terminated=v.terminated)
        if res.prim is not None:
            p = res.prim
            self._r("prim", sid=step.sid, name=p.name, stopped_by=p.stopped_by, steps=p.steps, ok_mech=p.ok_mech,
                    evidence=p.evidence)

    def _held_residuals(self, step: Step, outcome: Outcome, res) -> None:
        """The receipt of a held-object residual: check_grasp's detail / set_down's evidence "held_residual"."""
        for r in (outcome.detail.get("held_residual"),
                  res.prim.evidence.get("held_residual") if res is not None and res.prim is not None else None):
            if r:
                self._r("observe", sid=step.sid, purpose="held_residual", camera=None, res=None, held_residual=r)

    def _log_recovery(self, step: Step, fail, d, method: str, variant: int, c, *, count_fail: bool = False) -> None:
        self._recovery(step.sid, step.atom, fail, d.action, count_fail=count_fail, qtype=d.qtype, method=method,
                       variant=variant, params=d.params, reason=d.reason,
                       counters={"per_method_attempts": dict(c.per_method_attempts), "same_fail_run": c.same_fail_run,
                                 "last_fail": c.last_fail, "variant": c.variant, "method_idx": c.method_idx})

    def _holding_goal_of(self, step: Step) -> int | None:
        held = self.ctx.reg.held()
        if held is None or held == step.obj:
            return None
        return self._pending_transport_atom_of(held, exclude=step.atom)

    # ------------------------------------------------------------------------------------------------ hard rules
    def _hand_rules(self, step: Step, atom: GoalAtom | None, agenda: deque) -> bool:
        """hard rules before a GRASP (and, by the FIXTURE table, a FIXTURE / PUSH step): an unregistered blocked hand is
        resolved by methods.resolve_blocked_hand; the target held -> skip to the PLACE; another held instance k -> run its
        pending atom now (GRASP only) or put it back first. True when the step was handed over."""
        reg = self.ctx.reg
        held = reg.held()
        if held is None and self._hand().blocked:
            held = methods_mod.resolve_blocked_hand(self.ctx)       # the HELD write stays in methods.py
            self._r("observe", sid=step.sid, purpose="blocked_hand", camera=Camera.AGENT.value, res=256, held=held)
        if held is None:
            return False
        if step.kind is StepKind.GRASP:
            if held == step.obj:
                step.status = "done"
                self._r("skip", sid=step.sid, atom=step.atom, reason="already_held")
                return True
            j = self._pending_transport_atom_of(held, exclude=step.atom)
            if j is not None:
                self._run_atom_now(j, step, agenda)
                self._recovery(step.sid, step.atom, None, Action.RUN_ATOM_NOW, params={"atom": j, "k": held},
                               reason="hand_holds")
                return True
        self._hand_put_backs[step.sid] += 1
        if self._hand_put_backs[step.sid] > HAND_PUT_BACKS_PER_STEP:   # the put-backs did not empty the hand
            step.status = "failed"
            if atom is not None and atom.status not in CLOSED:
                atom.status = "failed"
            self._recovery(step.sid, step.atom, None, Action.FAIL_ATOM, params={"k": held}, reason="put_back_failed")
            return True
        self._push(agenda, goals.put_back_steps(held, grasp=False, origin="recovery", sids=self.sids), then=[step])
        self._recovery(step.sid, step.atom, None, Action.PUT_BACK_THEN_RETRY, params={"k": held}, reason="hand_holds")
        return True

    def _run_atom_now(self, j: int, step: Step, agenda: deque) -> None:
        """j's GRASP (agenda step with kind GRASP and atom == j) done; j's PLACE + this step to the front. j's PLACE
        still pending further down the agenda is superseded by the pushed one: marked skipped, so it never runs later with
        an empty hand (a phantom drop and re-grasp after j's new PLACE ended unresolved)."""
        for s in agenda:
            if s.atom != j or s.status != "pending":
                continue
            if s.kind is StepKind.GRASP:
                s.status = "done"
            elif s.kind is StepKind.PLACE:
                s.status = "skipped"
                self._r("skip", sid=s.sid, atom=j, reason="superseded")
        new = goals.transport_steps(self.atoms[j], origin="recovery", sids=self.sids)
        new[0].status = "skipped"                                   # its GRASP is the hold we already have
        self._built(new)
        agenda.extendleft(reversed(list(new[1:]) + [step]))

    def _empty_hand_before_place(self, step: Step, atom: GoalAtom | None, agenda: deque) -> bool:
        """A PLACE with an empty hand (`hand.open`, or `maybe_empty` confirmed by a look) is a drop: the DROPPED row
        (the object located from the confirming look, else relocated; already TRUE with margin >= 2 tau -> done;
        else REGRASP within regrasps_after_drop, else FAIL_ATOM)."""
        reg = self.ctx.reg
        if step.obj is None or atom is None:
            return False
        hs = self._hand()
        if not (hs.open or hs.maybe_empty):
            return False
        if reg.get(step.obj).status is InstStatus.HELD:
            # positive evidence only: the object seen resting below the fingers, or left at its pre-grasp origin by
            # a grasp shut on nothing; still in the hand, or a closed hand with the object seen nowhere -> no drop, the
            # PLACE runs holding (its own postcheck catches a real drop)
            how, m = self._drop_check(step.obj, step.target, open_hand=hs.open)
            if how == "held" or (how == "not_found" and not hs.open):
                return False
            self._landed(step.obj, m, why="dropped")
        elif not hs.open:
            return False
        elif atom.status != "pending":      # placed / released by another step since (RUN_ATOM_NOW): a stale PLACE, no drop
            step.status = "skipped"
            self._r("skip", sid=step.sid, atom=atom.idx, reason="superseded")
            return True
        v = None
        if reg.get(step.obj).status is not InstStatus.LOST:
            with self.clock.phase("verify"):
                v = self._verify(atom, step, why="dropped")
        if self._comfortable(v):
            step.status, atom.status = "done", "done"
            decision = Action.DONE
        else:
            step.status = "failed"
            decision = Action.REGRASP if self._reseat(atom.idx, agenda, regrasp=True) else Action.FAIL_ATOM
            if decision is Action.FAIL_ATOM:
                atom.status = "failed"
        self._recovery(step.sid, atom.idx, Fail.DROPPED, decision, count_fail=True, reason="empty_hand_before_place")
        return True

    def _place_unheld(self, step: Step, atom: GoalAtom | None, agenda: deque, *, dropped: bool, mid: str, variant: int,
                      nv: int, c, att: Attempt) -> None:
        """A PLACE whose ladder would resume although its object is no longer HELD (REOBSERVE found it, a `same_as` merge, an
        identity `continue` / `relabel`): PLACE LOST "REOBSERVE; then as above". No place method runs again (it would
        close the empty gripper, travel to the insert start and, on "released", write the release spot over the object's
        pose); the atom is verified at the object's fresh pose and the PLACE rows decide on that verdict: closes ->
        DONE; the object left a closed hand (still HELD at the end of the attempt) -> DROPPED (DONE with margin >= 2 tau,
        else REGRASP / FAIL_ATOM); FALSE (or LOST) -> OFF_REGION (RESEAT / FAIL_ATOM); UNKNOWN -> NOT_SEATED (RESEAT /
        ACCEPT_UNKNOWN). The step ends here, so the attempt this decide counts once more is never read by counter rule C."""
        reg, robot = self.ctx.reg, self.rt.robot
        if atom is None:                                            # no PLACE is built without an atom (goals factories)
            self._fail(step, None)
            return
        v = None
        if reg.get(step.obj).status is not InstStatus.LOST:
            with self.clock.phase("verify"):
                v = self._verify(atom, step, why="place_unheld")
        lost = v is None
        if v is None:
            v = Verdict(Tri.UNKNOWN, reason="object_lost")
        if dropped:
            fail = Fail.DROPPED
        elif v.closes_atom:
            fail = None
        else:
            fail = Fail.OFF_REGION if lost or v.value is Tri.FALSE else Fail.NOT_SEATED
        outcome = Outcome(fail is None, v, fail, self._hand(), robot.done, detail={"place_unheld": True})
        d = self.policy.decide(step, outcome, method=mid, variant=variant, n_variants=nv, methods_left=0, atom=atom,
                               queries_left=0, hand=outcome.hand)
        self._log_recovery(step, fail, d, mid, variant, c)
        if self._apply(d, step, atom, outcome, att, agenda, 0, 0, nv, c) is not None:   # not a PLACE row that ends
            self._fail(step, atom)                                                        # the step: never resume

    # ------------------------------------------------------------------------------------------------ decisions
    def _apply(self, d, step: Step, atom: GoalAtom | None, outcome: Outcome, att: Attempt, agenda: deque, mi: int,
               variant: int, nv: int, c, *, deferred=None, sr=None):
        """Apply a Decision. Returns None when run_step ends, else (mi, variant, rebuild_ladder). `deferred` =
        the (k, measurement) of this attempt's deferred-identity registry correction; `sr` = its StartResult."""
        A = d.action
        if A is Action.DONE:
            self._done(step, atom, outcome, att)
            return None
        if A is Action.RETRY_SAME:
            return mi, variant, False
        if A is Action.RETRY_VARIANT:
            return (mi, variant + 1, False) if variant + 1 < nv else (mi + 1, 0, False)
        if A is Action.NEXT_METHOD:
            return mi + 1, 0, False
        if A is Action.PUT_BACK_THEN_RETRY:
            if step.kind is StepKind.PLACE and d.params.get("grasp"):
                k, m = deferred if deferred is not None else self._correct_deferred(step, outcome)
                self._deferred_identity(step, atom, k, m, agenda)
                return None
            k = d.params.get("k", self.ctx.reg.held())
            if k is None:
                return mi, variant, False
            self._push(agenda, goals.put_back_steps(k, grasp=False, origin="recovery", sids=self.sids), then=[step])
            return None
        if A is Action.RUN_ATOM_NOW:
            self._run_atom_now(d.params["atom"], step, agenda)
            return None
        if A in (Action.REGRASP, Action.RESEAT):
            step.status = "failed"
            if step.atom is not None:
                self.push_reseat(step.atom, agenda, regrasp=A is Action.REGRASP)
            return None
        if A is Action.REOBSERVE:
            return self._reobserve(step, atom, agenda, mi, variant, c, sr=sr)
        if A is Action.ACCEPT_UNKNOWN:
            step.status = "done"
            if atom is not None:
                atom.status = "unresolved"
            return None
        if A is Action.ASK_PLANNER:
            return self._ask_in_step(d.qtype or "no_method", step, atom, agenda, mi, variant, c, deferred=deferred)
        if A is Action.FAIL_ATOM:
            self._fail(step, atom)
            return None
        if A is Action.ABORT:
            raise EpisodeAbort(d.reason or "abort")
        raise EpisodeAbort(f"unknown recovery action {A!r}")

    def _fail(self, step: Step, atom: GoalAtom | None) -> None:
        step.status = "failed"
        if atom is not None:
            atom.status = "failed"

    def _done(self, step: Step, atom: GoalAtom | None, outcome: Outcome, att: Attempt | None) -> None:
        """DONE: a GRASP is followed by carry_up unless the full-start place chain holds; any other step closes its
        atom by its verdict (TRUE -> done, at_limit -> done_at_limit; UNKNOWN never closes)."""
        step.status = "done"
        if step.kind is StepKind.GRASP:
            vla_grasped = att is not None and att.method in VLA_GRASP_METHODS and att.stop == "grasped"
            if not methods_mod.full_place_next(step, self.ctx, vla_grasped=vla_grasped):
                iid = self.ctx.reg.held()
                if iid is not None:
                    with self.clock.phase("primitive"):
                        pr = primitives.carry_up(self.ctx, iid)
                    self._r("prim", sid=step.sid, name=pr.name, stopped_by=pr.stopped_by, steps=pr.steps, ok_mech=pr.ok_mech,
                            evidence=pr.evidence)
            return
        if atom is None or step.kind is StepKind.PUT_BACK:
            return
        v = outcome.verdict
        atom.status = "done" if v.value is Tri.TRUE else ("done_at_limit" if v.closes_atom else "unresolved")

    def _correct_deferred(self, step: Step, outcome: Outcome) -> tuple[int | None, object]:
        """The registry correction of a PLACE WRONG_INSTANCE of a deferred identity,
        made for EVERY such outcome before its decision is applied (the identity query's CURRENT SCENE and crops, a
        relabel / revise_goal answer, FAIL_ATOM and F1 read this registry): the target t back to RESTING at its pre-grasp
        pose; the placed instance k = detail["k"] updated with the verdict's measurement of the placed object, else a
        provisional instance from it; no such measurement -> k (if any) LOST, nothing added. Returns (k, that measurement)."""
        reg, robot = self.ctx.reg, self.rt.robot
        es = int(robot.env_steps)
        t, k = step.obj, outcome.detail.get("k")
        origin = reg.pre_grasp_origin(t)
        if origin is not None:
            reg.set_released(t, est_origin=origin, sigma=0.02, container_id=None, env_step=es)
        m = outcome.verdict.meas.get(t)                             # never a hard index
        new_ids = []
        if m is not None:
            if k is not None:
                reg.update(k, m, why="deferred_identity", env_step=es)
            else:
                k = reg.add_unassociated(m, crop=None, why="deferred_identity").id
                new_ids.append(k)
        elif k is not None:
            reg.set_status(k, InstStatus.LOST, why="deferred_identity", env_step=es)
        self._r("observe", sid=step.sid, purpose="deferred_identity", look_id=m.look_id if m is not None else None,
                **(self._look_meta([m.look_id]) if m is not None else {"camera": None, "res": None}), target=t, placed=k,
                measured=m is not None, new_ids=new_ids)
        return k, m

    def _deferred_identity(self, step: Step, atom: GoalAtom | None, k: int | None, m, agenda: deque) -> None:
        """PUT_BACK_THEN_RETRY of a deferred identity, after `_correct_deferred` gave (k, m): k put back
        off the target, then this atom's GRASP + PLACE again (atom pending)."""
        robot, perc = self.rt.robot, self.rt.perc
        reg = self.ctx.reg
        if atom is not None:
            atom.status = "pending"
        reason, new = "", []
        if m is None:
            reason = "no_meas"
        elif reg.put_back_origin(k, step.target, robot_base=robot.robot_base, table_z=perc.table_z) is None:
            reason = "no_spot"
        else:
            new += goals.put_back_steps(k, grasp=True, origin="recovery", sids=self.sids, avoid=step.target)
        if atom is not None:
            new += goals.transport_steps(atom, origin="recovery", sids=self.sids)
        self._push(agenda, new)
        step.status = "failed"
        if reason:      # annotates the PUT_BACK_THEN_RETRY decision already logged (no put-back pushed)
            self._recovery(step.sid, step.atom, Fail.WRONG_INSTANCE, Action.PUT_BACK_THEN_RETRY, note=True,
                           params={"k": k, "grasp": True}, reason=reason)

    def _reobserve(self, step: Step, atom: GoalAtom | None, agenda: deque, mi: int, variant: int, c, *, sr=None):
        """REOBSERVE: a FIXTURE verdict unmeasured -> once more from the other camera (wrist above the part; with a holding or
        shut hand the wrist look where the arm is): closes ->
        done, else counter rule C on the re-observed verdict (`_fixture_rule_c`); an object not found -> relocation; found ->
        retry where counter rule C put it (`_resume_found`; a PLACE whose object left the hand ends in run_step), ambiguous ->
        ASK_PLANNER("identity"), else ASK_PLANNER("lost") (neither for a step that never queries: it fails). A PUT_BACK
        is never retried."""
        reg, perc = self.ctx.reg, self.rt.perc
        if step.kind is StepKind.FIXTURE and atom is not None:
            look = None
            fid, part = step.target.id if step.target else None, step.target.part if step.target else None
            model = reg.get(fid).fixture if fid is not None else None
            ps = model.parts.get(part) if model is not None and part is not None else None
            # J before (FIXTURE rows) = the start's fresh part (applied before execute), else the stored one
            before = ((sr.parts.get(fid) or {}).get(part) if sr is not None and sr.parts else None) or ps
            if ps is not None and self._hand_free():             # a holding or shut hand never travels for a look
                look = perc.look_from_above(np.asarray(ps.ref_point)[:2], float(ps.ref_point[2]), purpose="reobserve")
            if look is None:
                look = perc.look(Camera.WRIST, 512, purpose="reobserve")
            with self.clock.phase("verify"):
                v = self._verify(atom, step, why="reobserve", looks=[look])
            if v.closes_atom:
                step.status = "done"
                atom.status = "done" if v.value is Tri.TRUE else "done_at_limit"
                return None
            return self._fixture_rule_c(step, atom, v, before, mi, variant, c)
        if step.obj is None:
            return mi, variant, False
        r = self._relocate(step.obj, why="lost")
        if step.kind is StepKind.PUT_BACK:
            step.status = "done"                                    # no retry; the parent step continues
            return None
        if r["found"]:
            return self._resume_found(step, mi, variant, c)
        amb = sorted({i for _, cands in r["ambiguous"] if step.obj in cands for i in cands})
        if amb:
            return self._ask_in_step("identity", step, atom, agenda, mi, variant, c, ids=amb)
        return self._ask_in_step("lost", step, atom, agenda, mi, variant, c, ids=[step.obj] + r["new_ids"])

    @staticmethod
    def _resume_found(step: Step, mi: int, variant: int, c):
        """Where a step resumes once its LOST object is found again (REOBSERVE found, a `same_as` merge): counter rule C's
        choice for that LOST, which the policy's counters already hold (no second decide; recovery returns
        REOBSERVE only while rule C keeps the method): the second LOST in a row (same_fail_run 2) -> the next variant
        (RETRY_VARIANT; none left -> the next method), else the same method / variant (RETRY_SAME)."""
        if c.last_fail is Fail.LOST and c.same_fail_run == 2:
            nv = len(c.variants.get(step.attempts[-1].method) or ()) if step.attempts else 0
            return (mi, variant + 1, False) if variant + 1 < nv else (mi + 1, 0, False)
        return mi, variant, False

    def _fixture_fail(self, step: Step, atom: GoalAtom, v: Verdict, before) -> Fail:
        """FIXTURE rows of a verdict that does not close the atom (as methods._fixture_outcome): FALSE -> PARTIAL when
        the joint moved (>= J_MOVED, never for the knob) else NO_EFFECT; OPEN_* UNKNOWN with a measured joint -> PARTIAL;
        else UNMEASURABLE."""
        fid, part = step.target.id, step.target.part
        after = (v.parts.get(fid) or {}).get(part)
        measured = after is not None and after.joint is not None
        if v.value is Tri.FALSE:
            moved = (measured and part != "knob" and before is not None and before.joint is not None
                     and abs(after.joint - before.joint) >= J_MOVED["door" if part == "door" else "drawer"])
            return Fail.PARTIAL if moved else Fail.NO_EFFECT
        if atom.kind in OPEN_KINDS and measured:
            return Fail.PARTIAL
        return Fail.UNMEASURABLE

    def _fixture_rule_c(self, step: Step, atom: GoalAtom, v: Verdict, before, mi: int, variant: int, c):
        """FIXTURE UNMEASURABLE "REOBSERVE once ...; still UNKNOWN -> counter rule C": the re-observed verdict
        re-classifies this attempt (`_fixture_fail`: a now measured FALSE is NO_EFFECT / PARTIAL) and counter rule C runs on
        the policy's counters, which already hold this attempt (no second decide): k = the run of identical fails at the end
        of this method's attempts with this attempt's re-classified fail (written back as same_fail_run / last_fail, so the
        next decide continues it), n = its attempts; k >= 3 or n >= attempts_per_method -> NEXT_METHOD, k == 2 ->
        RETRY_VARIANT (none left -> NEXT_METHOD), else RETRY_SAME. One `recovery` receipt for this decision."""
        last = step.attempts[-1]
        mid = last.method
        f = self._fixture_fail(step, atom, v, before)
        k = 0
        for a in reversed(step.attempts):
            fa = f if a is last else a.outcome.fail
            if a.method != mid or a.outcome.ok or fa is not f:
                break
            k += 1
        n = c.per_method_attempts.get(mid, 0)
        nv = len(c.variants.get(mid) or ())
        c.same_fail_run, c.last_fail = k, f
        if k >= 3 or n >= self.budgets.attempts_per_method or (k == 2 and variant + 1 >= nv):
            action, nxt = Action.NEXT_METHOD, (mi + 1, 0, False)
            c.same_fail_run, c.last_fail = 0, None                   # a new method starts a new fail run
        elif k == 2:
            action, nxt = Action.RETRY_VARIANT, (mi, variant + 1, False)
        else:
            action, nxt = Action.RETRY_SAME, (mi, variant, False)
        self._recovery(step.sid, step.atom, f, action, method=mid, variant=variant,
                       reason=f"reobserve: {f.value} k={k} n={n}")
        return nxt

    def _exhausted(self, step: Step, atom: GoalAtom | None, methods: list, agenda: deque) -> None:
        """Ladder exhausted: the executor's NO_METHOD outcome, no Attempt; ASK_PLANNER("no_method") or FAIL_ATOM; a
        step that never queries (a precondition step, a put-back GRASP, the re-run of a closed atom) fails instead (the
        parent proceeds)."""
        robot = self.rt.robot
        outcome = Outcome(False, Verdict(Tri.UNKNOWN, reason="no_method"), Fail.NO_METHOD, self._hand(), robot.done)
        no_query = self._no_query(step, atom)
        mid = methods[-1].spec.mid if methods else ""
        d = self.policy.decide(step, outcome, method=mid, variant=0, n_variants=0, methods_left=0, atom=atom,
                               queries_left=0 if no_query else self.planner.queries_left, hand=outcome.hand)
        c = self.policy.counters(step.sid)
        self._log_recovery(step, Fail.NO_METHOD, d, mid, 0, c, count_fail=True)
        if d.action is Action.ASK_PLANNER and not no_query:
            nxt = self._ask_in_step(d.qtype or "no_method", step, atom, agenda, len(methods), 0, c)
            if nxt is not None:                                     # an answer that resumes / restarts the ladder
                c.method_idx, c.variant = nxt[0], nxt[1]
                if nxt[0] < len(methods) or nxt[2]:
                    agenda.appendleft(step)
                    return
                self._fail(step, atom)
            return
        if d.action is Action.ABORT:
            raise EpisodeAbort(d.reason or "abort")
        self._fail(step, atom)

    # ------------------------------------------------------------------------------------------------ planner queries
    def _event_text(self, qtype: str, step: Step | None, atom: GoalAtom | None) -> str:
        """The generated QUESTION text: event, IDs, classes, names, what was tried (method ids, never VLA labels)."""
        reg = self.ctx.reg

        def who(i):
            if i is None:
                return "-"
            try:
                inst = reg.get(i)
                return f"#{i} ({inst.cls}{', ' + repr(inst.name) if inst.name else ''})"
            except (KeyError, IndexError):
                return f"#{i}"
        parts = [qtype]
        if step is not None:
            parts.append(f"step {step.sid} {step.kind.value} of {who(step.obj)}"
                         + (f" -> {who(step.target.id)}{'.' + step.target.part if step.target.part else ''}"
                            if step.target is not None and step.target.id is not None else ""))
            tried = [f"{a.method}: {a.outcome.fail.value if a.outcome.fail else 'ok'}" for a in step.attempts]
            if tried:
                parts.append("tried " + ", ".join(tried))
        if atom is not None:
            parts.append(f"goal atom {atom.idx} {atom.kind.value} (status {atom.status})")
        return "; ".join(parts)

    def _query(self, qtype: str, step: Step | None, atom: GoalAtom | None, ids: list[int]) -> QueryAnswer | None:
        """One query with a fresh annotated agent image + the crops of `ids`; None when refused or unanswered."""
        reg, perc = self.ctx.reg, self.rt.perc
        if self.planner.queries_left <= 0:
            self._r("budget", what="llm_calls", used=self.planner.calls, limit=self.budgets.max_llm_calls, qtype=qtype)
            return None
        with self.clock.phase("planner_query"):
            look = perc.look(Camera.AGENT, 1024, purpose=f"query:{qtype}")
            images = [perc.annotate_agent(look, reg)]
            with_crop = []
            for i in dict.fromkeys(i for i in ids if i is not None):
                png = reg.get(i).crop_png
                if png:
                    images.append(png)
                    with_crop.append(i)
            extra = {"event": self._event_text(qtype, step, atom), "ids": with_crop}
            return self.planner.query(qtype, reg, self.atoms, self.steps, self.rt.receipts.tail(10), images, extra)

    def _log_query(self, qtype: str, ans: QueryAnswer | None, action: str) -> None:
        """Receipt `query` once per applied answer; `warnings` = the planner's W_* notes of THIS reply (none when no
        reply was accepted: a query refused here never reached the planner, so its last_warnings are an older reply's)."""
        self.queries.append({"qtype": qtype, "answer": ans.answer if ans is not None else None})
        self._r("query", qtype=qtype, call=self.planner.calls, answer=ans.answer if ans is not None else None,
                atom=ans.atom if ans is not None else None, action=action, reason=ans.reason if ans is not None else None,
                warnings=self._planner_warnings() if ans is not None else [])

    def _revise(self, ans: QueryAnswer, qtype: str, agenda: deque) -> list[int]:
        """revise_goal: the replaced atoms skipped (pending ones for no_method / identity, the whole planner goal for
        contradiction), the new atoms numbered from len(atoms) with origin `revised`, their steps pushed to the front."""
        replaced = [a.idx for a in self.atoms if a.source in ("planner", "revised") and a.status != "skipped"
                    and (qtype == "contradiction" or a.status not in CLOSED)]
        for i in replaced:
            self.atoms[i].status = "skipped"
        new, problems = goals.normalize(ans.goal or [], self.ctx.reg, self.ctx.classes, first_idx=len(self.atoms),
                                        source="revised")
        self.atoms.extend(new)                                      # in place
        order = ans.order if ans.order is not None else [p["pos"] for p in (ans.goal or [])]
        rev_order, warnings = goals.fix_order(new, order)
        steps = goals.expand(self.atoms, rev_order, self.ctx.reg, sids=self.sids, origin="revised")
        self._push(agenda, steps)
        errors, norm_warnings = _split_problems(problems)
        self._r("plan", call=self.planner.calls, ok=True, revised=True, qtype=qtype, replaced=replaced,
                goal=[a.to_json() for a in new], order=rev_order, order_fixed=warnings, problems=errors,
                warnings=self._uniq(self._planner_warnings(), norm_warnings))
        return replaced

    def agent_merge(self, new_id: int, old_id: int) -> bool:
        """The agent's candidate re-measure found its lost object on a provisional ID the system gave that blob: the
        two are one instance (as a planner same_as). Only when old_id is the lower ID (it survives): no atom / step ID
        changes. False = not merged."""
        reg = self.ctx.reg
        if reg.get(new_id).id == reg.get(old_id).id or int(reg.get(new_id).id) < int(reg.get(old_id).id):
            return False
        reg.merge(int(new_id), int(old_id), why="agent_same_as", env_step=int(self.rt.robot.env_steps))
        return True

    def _agent_handback(self, out: str, step: Step, atom: GoalAtom, c):
        """The executor's side of an agent hand-back: retry = the ladder again on the scene the agent left;
        done = the atom verified by _verify and closed there; grasped = the GRASP step done as after the harness's own grasp."""
        if out == "retry":
            self.na_reasons.pop(step.sid, None)
            self._reset_counters(c, atom)
            return (0, 0, True)
        if out == "grasped":      # the agent holds the GRASP step's object (methods.check_grasp set HELD)
            self._done(step, atom, Outcome(True, Verdict(Tri.TRUE, reason="agent_grasp"), None, self._hand(), self.rt.robot.done),
                       None)      # the step is done exactly as after the harness's own grasp (carry_up); the chain goes on
        return None

    def _ask_in_step(self, qtype: str, step: Step, atom: GoalAtom | None, agenda: deque, mi: int, variant: int, c,
                     ids: list[int] | None = None, *, deferred=None):
        """ASK_PLANNER from run_step: query, then the answer table. Returns None (step ends) or (mi, variant, rebuild).
        A step that never queries (`_no_query`: "a precondition never causes a planner query", a put-back GRASP whose
        object is no atom's instance, the re-run of a closed atom) is not asked: it fails (its atom, if any, too) and the
        parent proceeds; receipt `recovery` FAIL_ATOM, reason "no_query:<qtype>". `deferred` = the (k, measurement) of the
        registry correction of a PLACE's deferred-identity WRONG_INSTANCE (the second one asks `identity`): an identity
        `continue` then resumes that row's recovery ("resume" with wrong_instance reset; the PLACE itself cannot
        resume, k left the hand at the target): k put back off the target, then the atom's GRASP + PLACE
        (`_deferred_identity`, as PUT_BACK_THEN_RETRY {"k", "grasp": True}); query action "continue_deferred_identity"."""
        reg, robot = self.ctx.reg, self.rt.robot
        if self._no_query(step, atom):
            self._recovery(step.sid, step.atom, None, Action.FAIL_ATOM, reason=f"no_query:{qtype}")
            self._fail(step, atom)
            return None
        if qtype == "no_method" and self.agent_on and atom is not None:      # the agent first, the planner after
            out = agent_mod.takeover(self, step, atom)
            if out in ("retry", "done", "grasped"):
                return self._agent_handback(out, step, atom, c)
        if ids is None:
            ids = [i for i in (step.obj, step.target.id if step.target is not None else None) if i is not None]
        ans = self._query(qtype, step, atom, ids)
        kind = ans.answer if ans is not None else None
        unverified_skip = False
        if kind == "skip_atom" and qtype == "lost" and atom is not None and ans.atom == step.atom:
            # skipping the lost object's own atom is the planner's claim that the atom holds already. The
            # harness's own check accepts it; otherwise the answer is the planner's give_up (the agent's turn when on)
            if self._verify(atom, step, why="skip_atom").value is not Tri.TRUE:
                kind, unverified_skip = "give_up", True
        if qtype == "lost" and self.agent_on and atom is not None and kind in (None, "give_up"):
            # the planner gave up on a lost object (or could not be asked): the agent looks for it before the atom fails
            out = agent_mod.takeover(self, step, atom, "lost")
            if robot.done:                                       # the episode ended during the takeover: nothing more to write
                self._log_query(qtype, ans, "agent_episode_done")
                return None
            if out in ("retry", "done", "grasped"):
                self._log_query(qtype, ans, f"agent_{out}")
                return self._agent_handback(out, step, atom, c)
        if kind == "same_as" and qtype == "lost":
            for new, old in ans.same_as.items():
                reg.merge(int(new), int(old), why="same_as", env_step=int(robot.env_steps))
            self._canonical_ids(agenda)                             # atoms / steps built before the merge
            self._log_query(qtype, ans, "merge_resume")
            return self._resume_found(step, mi, variant, c)         # as REOBSERVE found: counter rule C goes on
        if kind == "skip_atom" and ans.atom is not None:
            target = self.atoms[ans.atom]
            target.status = "skipped"
            held = reg.held()
            if held is not None and held == target.obj:              # never drop it
                self._push(agenda, goals.put_back_steps(held, grasp=False, origin="recovery", sids=self.sids))
            if ans.atom == step.atom:
                step.status = "skipped"
                self._log_query(qtype, ans, "skip_atom")
                return None
            self._fail(step, atom)                                  # another atom skipped: this one has no way on
            self._log_query(qtype, ans, "skip_atom+fail_atom")
            return None
        if kind == "give_up" and qtype in ("lost", "no_method"):
            if config.GIVE_UP_ACTION.get(qtype) == "end_episode":
                self._log_query(qtype, ans, "skip_unverified+end_episode" if unverified_skip else "end_episode")
                raise _EndEpisode(f"planner_give_up:{qtype}")
            self._fail(step, atom)
            self._log_query(qtype, ans, "skip_unverified+fail_atom" if unverified_skip else "fail_atom")
            return None
        if kind == "revise_goal" and qtype in ("no_method", "identity", "contradiction"):
            replaced = self._revise(ans, qtype, agenda)
            step.status = "skipped" if step.atom in replaced else "failed"
            self._log_query(qtype, ans, "revise_goal")
            return None
        if kind == "relabel" and qtype == "identity":
            reg.apply_naming(ans.relabel, self.ctx.classes)
            self._reset_counters(c, atom)
            self._log_query(qtype, ans, "relabel_restart")
            return 0, 0, True
        if kind == "continue" and qtype == "identity":
            how = config.CONTINUE_ACTION.get("identity", "resume")
            if atom is not None:
                atom.wrong_instance = 0
            if how != "fail_atom" and deferred is not None:
                self._deferred_identity(step, atom, *deferred, agenda)
                self._log_query(qtype, ans, "continue_deferred_identity")
                return None
            if how == "restart_ladder":
                self._reset_counters(c, atom)
                self._log_query(qtype, ans, "continue_restart")
                return 0, 0, True
            if how == "fail_atom":
                self._fail(step, atom)
                self._log_query(qtype, ans, "continue_fail_atom")
                return None
            self._log_query(qtype, ans, "continue_resume")
            return mi, variant, False
        self._fail(step, atom)                                      # none (or an answer not allowed here) -> FAIL_ATOM
        self._log_query(qtype, ans, "fail_atom")
        return None

    def _canonical_ids(self, agenda: deque) -> dict[int, int]:
        """After `same_as` merges (one instance under the lower ID, the other ID its alias) every instance ID the
        executor holds names the live ID again, so the live-ID tests (registry.held() / ids() / support_of, `a.obj == k`)
        meet the atoms and steps built before the merge: obj, target.id and target.ref of every atom and of every step
        (self.steps and the agenda; TargetRef is frozen: replaced), the ID in their pre_count keys ("open:<id>[:<part>]",
        "clear:<id>"; two keys that become one keep the larger count) and obj / target / outcome.hand.held_id of every
        Attempt (ctx.last_attempt included: full_start_ok, place_full_ok and hand_state compare them with the step's IDs).
        Receipts already written keep the IDs of their time. Returns {merged-away ID: live ID} of the IDs rewritten."""
        reg = self.ctx.reg
        moved: dict[int, int] = {}

        def live(i):
            if i is None or isinstance(i, bool):
                return i
            try:
                j = reg.get(int(i)).id
            except (KeyError, TypeError, ValueError):
                return i
            if j == i:
                return i
            moved[int(i)] = j
            return j

        def ref(t):
            if t is None:
                return None
            tid, tref = live(t.id), live(t.ref)
            return t if (tid, tref) == (t.id, t.ref) else dataclasses.replace(t, id=tid, ref=tref)

        def counts(d: dict) -> None:
            out: dict = {}
            for k, v in d.items():
                head, sep, rest = str(k).partition(":")
                num, sep2, tail = rest.partition(":")
                if sep and num.isdigit():
                    k = f"{head}:{live(int(num))}{sep2}{tail}"
                out[k] = max(out[k], v) if k in out else v
            if out != d:
                d.clear()
                d.update(out)

        for a in self.atoms:
            a.obj, a.target = live(a.obj), ref(a.target)
            counts(a.pre_count)
        seen: set[int] = set()
        for s in itertools.chain(self.steps, agenda):
            if id(s) in seen:
                continue
            seen.add(id(s))
            s.obj, s.target = live(s.obj), ref(s.target)
            counts(s.pre_count)
        for att in itertools.chain((t for s in self.steps for t in s.attempts), [self.ctx.last_attempt],
                                   self._last_att.values()):
            if att is None or id(att) in seen:
                continue
            seen.add(id(att))
            att.obj, att.target = live(att.obj), ref(att.target)
            if att.outcome is not None and att.outcome.hand is not None:
                att.outcome.hand.held_id = live(att.outcome.hand.held_id)
        return moved

    @staticmethod
    def _reset_counters(c, atom: GoalAtom | None) -> None:
        c.method_idx = c.variant = 0
        c.per_method_attempts.clear()
        c.same_fail_run = 0
        c.last_fail = None
        c.variants.clear()
        if atom is not None:
            atom.wrong_instance = 0

    # ------------------------------------------------------------------------------------------------ final check
    def final_check(self, agenda: deque) -> None:
        """Final check (flag-free): at most budgets.final_rounds rounds of F1 (park, look,
        verify every live atom) and F2 (repair FALSE / unresolved / at-limit atoms); a round without a repair ends it, and
        then the harness stops. Nothing here reads env.terminated: the loop runs under the step guard (robot.done) only."""
        robot = self.rt.robot
        rounds = 0
        while not robot.done and not self._stop_final:
            if any(not self._skippable(s) for s in agenda):         # open steps first (a revised pass is not a round)
                self._agenda_loop(agenda)
                continue
            agenda.clear()
            if rounds >= self.budgets.final_rounds:
                break
            self.check_budget()
            rounds += 1
            self.final_rounds = rounds
            with self.clock.phase("final_check"):
                verdicts = self._f1()
            if robot.done:
                break
            touched: set[int] = set()
            band: list[dict] = []
            repairs = self._f2(agenda, touched, band)
            for i in touched:
                self.atoms[i].final_tries += 1
            self._r("final_check", round=rounds, verdicts=verdicts, repairs=repairs, revised=False,
                    **({"skipped_band": band} if band else {}))
            if not repairs:
                break

    def _f1(self) -> dict:
        """F1: park the arm (holding: carried at carry_z; a shut hand with nothing registered: no park), one agent
        1024 look, verify every goal atom that is not failed / skipped."""
        reg, perc, robot = self.ctx.reg, self.rt.perc, self.rt.robot
        live = [a for a in self._goal_atoms() if a.status not in GIVEN_UP]
        pts = []
        for a in live:
            for i in (a.obj, a.target.id if a.target is not None else None):
                if i is not None:
                    try:
                        pts.append(reg.predict(i, robot)[0])
                    except (KeyError, ValueError):
                        pass
        held = reg.held()
        if pts and (held is not None or self._hand_free()):        # a shut hand with nothing registered never parks
            perc.park_arm_if_occluding(np.asarray(pts, dtype=np.float64).reshape(-1, 3), holding_iid=held,
                                       carry_z=primitives.carry_z(self.ctx, held) if held is not None else None)
        look = perc.look(Camera.AGENT, 1024, purpose="final_check")
        verdicts = {}
        for a in live:
            v = self._verify(a, None, why="final_check", looks=[look])
            verdicts[a.idx] = v.value.value
            if v.value is Tri.TRUE:
                a.status = "done"
            elif v.closes_atom:
                a.status = "done_at_limit"
            elif v.value is Tri.FALSE:
                a.status = "pending"                                # FALSE: not achieved; F2 repairs it
            elif a.status not in CLOSED:
                a.status = "unresolved"
            # an UNKNOWN never closes an atom and never re-opens one a TRUE closed (a keep TURN_ON whose rings the pots
            # hide in the one F1 look): it stays done, F3 can run; its verdict is logged all the same
        return verdicts

    def _repair_closing(self, a: GoalAtom, agenda: deque) -> bool:
        """Run an atom's closing method again: a transport atom by push_reseat, a fixture atom by its FIXTURE step. A FALSE
        fixture atom runs its ladder from the current state; a CLOSED (at-limit) one re-runs its closing method once (F2's
        at-limit pass): the step starts at the rung of the method of the atom's latest Attempt (the one whose stop gave the
        at-limit evidence), never at rung 1 (TURN_OFF: the stand-in "turn on the stove" would light an off stove), and
        the re-run is optional: it never asks the planner and, when it ends without closing, the atom keeps its closed
        status (`_end_rerun`)."""
        if a.kind in TRANSPORT_KINDS:
            return self._reseat(a.idx, agenda)
        closed = a.status if a.status in CLOSED else None
        if closed is None:
            a.status = "pending"
        step = goals.fixture_step(a, origin="final_check", sids=self.sids)
        if closed is not None:
            self._rerun_closed[step.sid] = closed
            last = self._last_att.get(a.idx)
            mids = [m.spec.mid for m in methods_mod.ladder(step, self.ctx)] if last is not None else []
            if last is not None and last.method in mids:
                self.policy.counters(step.sid).method_idx = mids.index(last.method)   # run_step resumes here
        self._push(agenda, [step])
        return True

    def _end_rerun(self, step: Step, atom: GoalAtom | None) -> None:
        """A finished re-run of a closed atom's closing method (`_repair_closing`) that did not close it again (FAIL_ATOM,
        an exhausted ladder, ACCEPT_UNKNOWN, a close_clear block): the atom keeps its closed status (the re-run was optional;
        the next F1 round re-verifies it); receipt `recovery` DONE, note, reason "rerun_kept_closed"."""
        closed = self._rerun_closed.get(step.sid)
        if closed is None or atom is None or step.status == "pending":   # not a re-run, or re-pushed: not finished
            return
        del self._rerun_closed[step.sid]
        if atom.status in CLOSED:
            return
        was, atom.status = atom.status, closed
        self._recovery(step.sid, atom.idx, None, Action.DONE, note=True, reason="rerun_kept_closed",
                       params={"status": closed, "was": was})

    def _f2(self, agenda: deque, touched: set, band: list | None = None) -> list[dict]:
        """F2: FALSE atoms, then every unresolved transport atom (smallest margin / tau first), then the at-limit atoms once.
        An unresolved "band" atom never out of an enclosed container and else only by elimination (`_band_skip`; -> `band`)."""
        repairs = []
        live = [a for a in self._goal_atoms() if a.status not in GIVEN_UP]
        for a in live:
            if a.verdict is not None and a.verdict.value is Tri.FALSE and a.status == "pending":
                if self._repair_closing(a, agenda):
                    touched.add(a.idx)
                    repairs.append({"atom": a.idx, "why": "false"})
        for a in sorted((a for a in live if a.status == "unresolved" and a.kind in TRANSPORT_KINDS and a.idx not in touched),
                        key=self._margin_key):
            why = self._band_skip(a)
            if why is not None:
                if band is not None:
                    band.append({"atom": int(a.idx), "why": why})
                continue
            if self._reseat(a.idx, agenda):
                touched.add(a.idx)
                repairs.append({"atom": a.idx, "why": "unresolved"})
        for a in live:
            if a.status == "done_at_limit" and a.idx not in self._at_limit_rerun and a.idx not in touched:
                self._at_limit_rerun.add(a.idx)
                if self._repair_closing(a, agenda):
                    touched.add(a.idx)
                    repairs.append({"atom": a.idx, "why": "at_limit"})
        return repairs

    def _band_skip(self, a: GoalAtom) -> str | None:
        """An unresolved transport atom
        whose latest verdict is UNKNOWN inside its region only under tau ("band"): (a) inside an ENCLOSED container (IN_DRAWER /
        IN_MICROWAVE, every box margin > 0) it is never re-seated (a GRASP out of a drawer / cavity is constrained and risks
        a TRUE placement) -> "enclosed_band"; (b) any other band atom is not re-seated while another goal atom is given up
        ("failed": a re-seat cannot make the episode succeed then) -> "other_failed" (an other OPEN atom, a second
        band atom included, never blocks it: F2 re-seats them smallest margin first, as before). None: re-seat as before."""
        v = a.verdict
        if v is None or v.value is not Tri.UNKNOWN or v.reason not in BAND_REASONS:
            return None
        mg = (v.evidence or {}).get("box_margins")
        if a.kind in ENCLOSED_KINDS and mg is not None and all(float(x) > 0 for x in mg):
            return "enclosed_band"
        if self._other_failed(a):
            return "other_failed"
        return None

    def _other_failed(self, a: GoalAtom) -> bool:
        """Another goal atom (precondition atoms excluded) was given up (status "failed")."""
        return any(b.status == "failed" for b in self._goal_atoms() if b.idx != a.idx)

    # ------------------------------------------------------------------------------------------------ budgets, reseats
    def check_budget(self) -> None:
        """Raise BudgetExceeded when the wall time, env steps or method runs budget is used up."""
        b, robot = self.budgets, self.rt.robot
        wall = time.time() - self.t0
        if b.wall_s - wall < config.E2_MIN_WALL_S:                  # E2: no new method when < 120 s / 300 steps remain
            self._exceeded("wall", round(wall, 1), b.wall_s)
        if b.env_steps - int(robot.env_steps) < config.E2_MIN_ENV_STEPS:
            self._exceeded("env_steps", int(robot.env_steps), b.env_steps)
        if self.method_runs >= b.total_method_runs:
            self._exceeded("method_runs", self.method_runs, b.total_method_runs)

    def _exceeded(self, what: str, used, limit) -> None:
        self._r("budget", what=what, used=used, limit=limit)
        raise BudgetExceeded(what)

    def push_reseat(self, i: int, agenda: deque, *, regrasp: bool = False) -> None:
        """The only way a RESEAT (regrasp=False) / REGRASP (regrasp=True) enters the agenda (Episode block):
        if counters allow and the object is not in a closed container, atom i -> "pending", reseats / regrasps += 1, its
        transport_steps(origin="recovery") pushed to the front of `agenda`; else the atom keeps its status."""
        self._reseat(i, agenda, regrasp=regrasp)

    def _reseat(self, i: int, agenda: deque, *, regrasp: bool = False, sid: int | None = None, fail: Fail | None = None,
                cause: str | None = None) -> bool:
        """push_reseat's body; True when applied. A refusal is logged once (receipt `recovery`, applied False, under
        "<decision>:refused"), with the caller's step, the failure that asked for it (counted) and its cause (E1)."""
        a = self.atoms[i]
        if a.obj is None or a.kind not in TRANSPORT_KINDS:
            return False
        b = self.budgets
        used, limit = (a.regrasps, b.regrasps_after_drop) if regrasp else (a.reseats, b.reseats_per_atom)
        why = "budget" if used >= limit else ("closed_container" if self.ctx.reg.in_closed_container(a.obj) else "")
        if why:
            self._recovery(sid, i, fail, Action.REGRASP if regrasp else Action.RESEAT, applied=False, reason=why,
                           count_fail=fail is not None, **({"cause": cause} if cause else {}))
            return False
        a.status = "pending"
        if regrasp:
            a.regrasps += 1
        else:
            a.reseats += 1
        self._push(agenda, goals.transport_steps(a, origin="recovery", sids=self.sids))
        return True

    # ------------------------------------------------------------------------------------------------ result
    def _guard(self, fn, default=None):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001  (the result must still be written)
            print(f"[executor] {getattr(fn, '__name__', fn)}: {type(e).__name__}: {e}", file=sys.stderr)
            return default

    def _result(self, terminated: bool) -> dict:
        rt, args, reg, robot = self.rt, self.args, self.ctx.reg, self.rt.robot
        a = lambda name, default=None: getattr(args, name, default)   # noqa: E731
        wall = round(time.time() - self.t0, 1)
        t_start = a("t_start")
        plan = self.plan_result
        res = {
            "terminated": terminated, "success": terminated, "suite": a("suite"), "task": a("task"), "seed": a("seed"),
            "task_language": rt.task_language, "wall_s": wall,
            "total_wall_s": round(time.time() - t_start, 1) if t_start else wall,
            "env_steps": self._guard(lambda: int(robot.env_steps), None),
            **self._guard(self.llm.stats, {}),
            "vla_endpoint": a("vla_endpoint"), "sam3_endpoint": a("sam3_endpoint"),
            "plan": None if plan is None else to_jsonable({"objects": plan.objects, "goal": plan.goal, "order": plan.order,
                                                           "ambiguity": plan.ambiguity, "ok": plan.ok}),
            "atoms": [{"idx": x.idx, "kind": x.kind.value, "obj": x.obj, "target": to_jsonable(x.target),
                       "status": x.status, "source": x.source,
                       "verdict": x.verdict.to_json() if x.verdict is not None else None} for x in self._goal_atoms()],
            "steps": [{"sid": s.sid, "kind": s.kind.value, "atom": s.atom, "origin": s.origin, "status": s.status,
                       "attempts": [{"method": t.method, "variant": t.variant,
                                     "fail": t.outcome.fail.value if t.outcome.fail is not None else None,
                                     "verdict": t.outcome.verdict.value.value, "stop": t.stop, "env_steps": t.env_steps,
                                     "wall_s": t.wall_s, "chunks": list(t.chunks)} for t in s.attempts]}
                      for s in self.steps],
            "vla_chunks": bool(getattr(self.ctx, "vla_chunks", True)),
            "registry": self._guard(reg.to_json, None),
            "recovery_counts": dict(self.recovery_counts), "fail_counts": dict(self.fail_counts), "queries": self.queries,
            "agent": {"on": self.agent_on, **{k: (dict(v) if isinstance(v, dict) else v) for k, v in self.agent_state.items()},
                      **({"llm": self.agent_llm.stats()} if self.agent_llm is not None else {})},
            "budgets_used": {"wall_s": wall, "env_steps": self._guard(lambda: int(robot.env_steps), None),
                             "method_runs": self.method_runs, "llm_calls": self._guard(lambda: self.planner.calls, None),
                             "queries": len(self.queries), "final_rounds": self.final_rounds,
                             "budgets": self.budgets.to_json()},
            "timeout": self.timeout, "error": self.error,
            "phase_budget": self.clock.totals(), "perception": self._guard(rt.perc.stats, {}),
        }
        if self.tb:
            res["traceback"] = self.tb
        if self.stopped_after:
            res["stopped_after"] = self.stopped_after
        return res

    def _finish(self) -> dict:
        """Result dict, video.close, receipt `end`, result.json."""
        rt = self.rt
        terminated = False if self.stopped_after else bool(self._guard(lambda: rt.robot.terminated, False))
        result = self._guard(lambda: self._result(terminated), None)
        if result is None:
            result = {"terminated": terminated, "success": terminated, "error": self.error or "result construction failed",
                      "timeout": self.timeout, "wall_s": round(time.time() - self.t0, 1)}
        result["video"] = self._guard(rt.video.close, None) if getattr(rt, "video", None) is not None else None
        reason = self.end_reason or ("terminated" if terminated else "agenda_done")
        self._r("end", terminated=terminated, reason=reason)
        out = Path(rt.output_dir)
        self._guard(lambda: log.write_result(out / "result.json", result, receipts_path=out / "receipts.jsonl"))
        return result
