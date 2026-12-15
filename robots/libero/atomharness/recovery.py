"""State-based recovery policy: a pure decision table over the attempt outcome, the arguments and the
policy's own per-step counters. No I/O, never builds a Step: the executor applies every Decision and increments the
per-atom counters (reseats, regrasps, wrong_instance) itself.
"""
from __future__ import annotations

from robots.libero.atomharness.schema import (Action, Budgets, Decision, Fail, GoalAtom, HandState, Outcome, PredKind, Step,
                                     StepCounters, StepKind, Tri)

# recovery imports schema only: the two numbers it needs are copies, asserted equal to config by T-rec
RESEAT_ACCEPT_D = 0.025     # = config.RESEAT_ACCEPT_D: an ON_OBJECT placement within this is not re-seated at once
ON_OBJECT_R = 0.03          # = config.ON_OBJECT_R: LIBERO's 3 cm On rule; d = ON_OBJECT_R - margin when no evidence "d"


class RecoveryPolicy:
    """transition tables, counter rule C and the accept rules over one StepCounters per step sid; unit-tested
    table-driven (T-rec)."""

    def __init__(self, budgets: Budgets):
        self.budgets = budgets
        self._c: dict[int, StepCounters] = {}
        self._method: dict[int, str] = {}       # method of the current fail run (counter rule C is per step AND method)
        self._reobserved: dict[int, int] = {}   # UNMEASURABLE re-observations per step (once)

    def counters(self, sid: int) -> StepCounters:
        """The persistent StepCounters of step sid (a re-pushed step resumes at its method / variant); the executor writes
        method_idx / variant back and may reset them in place (answers)."""
        c = self._c.get(sid)
        if c is None:
            c = self._c[sid] = StepCounters(per_method_attempts={}, same_fail_run=0, last_fail=None, variant=0,
                                            method_idx=0, variants={})
        return c

    def decide(self, step: Step, outcome: Outcome, *, method: str, variant: int, n_variants: int, methods_left: int,
               atom: GoalAtom | None, queries_left: int, hand: HandState, holding_goal_of: int | None = None) -> Decision:
        """Next action after an attempt (or the executor's exhausted-ladder NO_METHOD outcome): variant / n_variants index
        StepCounters.variants[method]; methods_left = rungs after this one; queries_left picks ASK_PLANNER vs FAIL_ATOM;
        holding_goal_of = atom j whose object is the wrongly held instance (WRONG_INSTANCE -> RUN_ATOM_NOW {"atom": j, "k": k})."""
        if outcome.fail is Fail.NO_METHOD:                      # the exhausted ladder: no attempt to count
            return self._no_method(step, atom, queries_left, outcome.verdict.reason or "no_method")
        c = self.counters(step.sid)
        self._count(c, step.sid, method, outcome)
        # no rule reads the env success flag; the executor stops deciding once robot.done (the step guard) is set
        a = _Args(method, variant, n_variants, methods_left, atom, queries_left, hand, holding_goal_of)
        if step.kind is StepKind.GRASP:
            d = self._grasp(step, outcome, c, a)
        elif step.kind is StepKind.PUT_BACK:
            d = self._put_back(outcome)
        elif step.kind is StepKind.FIXTURE:
            d = self._fixture(step, outcome, c, a)
        elif step.kind in (StepKind.PLACE, StepKind.PUSH):
            d = self._place(step, outcome, c, a)
        else:
            d = Decision(Action.ABORT, reason=f"unknown step kind {step.kind!r}")
        if d.action is Action.NEXT_METHOD:                      # a new method starts a new fail run
            c.same_fail_run, c.last_fail = 0, None
        return d

    # ------------------------------------------------------------------------------------------------ counters
    def _count(self, c: StepCounters, sid: int, method: str, outcome: Outcome) -> None:
        if self._method.get(sid) != method:
            c.same_fail_run, c.last_fail = 0, None
            self._method[sid] = method
        c.per_method_attempts[method] = c.per_method_attempts.get(method, 0) + 1
        if outcome.ok:
            c.same_fail_run, c.last_fail = 0, None
        elif outcome.fail is not None and outcome.fail is c.last_fail:
            c.same_fail_run += 1
        else:
            c.same_fail_run, c.last_fail = 1, outcome.fail

    def _rule_c(self, step: Step, c: StepCounters, a: "_Args", why: str) -> Decision:
        """Counter rule C: k == 1 -> RETRY_SAME; k == 2 -> RETRY_VARIANT (none left -> NEXT_METHOD); k >= 3 or
        n >= attempts_per_method -> NEXT_METHOD; past the last rung -> the NO_METHOD handling."""
        n, k = c.per_method_attempts.get(a.method, 0), c.same_fail_run
        if k >= 3 or n >= self.budgets.attempts_per_method:
            return self._next(step, a, f"{why}: k={k} n={n}")
        if k == 2:
            return self._variant(step, a, f"{why}: same fail twice")
        return Decision(Action.RETRY_SAME, reason=f"{why}: k={k} n={n}")

    def _variant(self, step: Step, a: "_Args", why: str) -> Decision:
        if a.variant + 1 < a.n_variants:
            return Decision(Action.RETRY_VARIANT, reason=why)
        return self._next(step, a, f"{why}; no variant left")

    def _next(self, step: Step, a: "_Args", why: str) -> Decision:
        if a.methods_left > 0:
            return Decision(Action.NEXT_METHOD, reason=why)
        return self._no_method(step, a.atom, a.queries_left, f"{why}; ladder exhausted")

    def _no_method(self, step: Step, atom: GoalAtom | None, queries_left: int, why: str) -> Decision:
        """Ladder exhausted -> ASK_PLANNER("no_method") for a planner atom with queries left, else FAIL_ATOM; a precondition
        step never queries."""
        if queries_left > 0 and atom is not None and atom.source != "precondition" and step.origin != "precondition":
            return Decision(Action.ASK_PLANNER, qtype="no_method", reason=why)
        return Decision(Action.FAIL_ATOM, reason=why)

    def _identity(self, queries_left: int, why: str) -> Decision:
        if queries_left > 0:
            return Decision(Action.ASK_PLANNER, qtype="identity", reason=why)
        return Decision(Action.FAIL_ATOM, reason=f"{why}; no queries left")

    # ------------------------------------------------------------------------------------------------ tables
    def _grasp(self, step: Step, o: Outcome, c: StepCounters, a: "_Args") -> Decision:
        if o.ok:
            return Decision(Action.DONE, reason=f"identity {o.verdict.value.value}")
        f = o.fail
        if f is Fail.WRONG_INSTANCE:
            k = o.detail.get("k", a.hand.held_id)
            if a.holding_goal_of is not None:                   # k is the object of pending transport atom j: run j now
                return Decision(Action.RUN_ATOM_NOW, params={"atom": a.holding_goal_of, "k": k},
                                reason="holding the object of a pending atom")
            if a.atom is not None and a.atom.wrong_instance >= 2:
                return self._identity(a.queries_left, "wrong instance twice")
            then = self._rule_c(step, c, a, "wrong instance")
            self._resume_at(c, then)
            return Decision(Action.PUT_BACK_THEN_RETRY, params={"k": k}, reason=f"put back k, then {then.action.value}")
        if f is Fail.LOST:
            return self._lost(step, c, a, "target not found")
        if f is Fail.START_UNREACHABLE:
            return self._unreachable(step, c, a)
        return self._rule_c(step, c, a, f.value if f is not None else "failed")

    def _place(self, step: Step, o: Outcome, c: StepCounters, a: "_Args") -> Decision:
        if o.ok:
            return Decision(Action.DONE, reason="verdict closes the atom")
        f, v, atom, b = o.fail, o.verdict, a.atom, self.budgets
        if f is Fail.DROPPED:
            if v.value is Tri.TRUE and v.margin is not None and v.tol is not None and v.margin >= 2 * v.tol:
                return Decision(Action.DONE, reason="dropped into the target (margin >= 2 tau)")
            if atom is not None and atom.regrasps < b.regrasps_after_drop:
                return Decision(Action.REGRASP, reason="dropped")
            return Decision(Action.FAIL_ATOM, reason="dropped; regrasps exhausted")
        if f in (Fail.OFF_REGION, Fail.ON_TOP):
            if atom is not None and atom.reseats < b.reseats_per_atom:
                return Decision(Action.RESEAT, reason=f.value)
            return Decision(Action.FAIL_ATOM, reason=f"{f.value}; reseats exhausted")
        if f is Fail.NOT_SEATED:
            if v.evidence.get("dr_inside") is True:            # microwave interior unmeasurable: no re-grasp inside
                return Decision(Action.ACCEPT_UNKNOWN, reason="dr_inside")
            if atom is not None and atom.reseats < b.reseats_per_atom and _reseat_now(v, atom):
                return Decision(Action.RESEAT, reason="not seated: margin outside the accept rule")
            return Decision(Action.ACCEPT_UNKNOWN, reason="not seated: within the accept rule")
        if f is Fail.WRONG_INSTANCE:                            # deferred identity after a full-start place
            if atom is not None and atom.wrong_instance >= 2:
                return self._identity(a.queries_left, "deferred identity: wrong instance twice")
            return Decision(Action.PUT_BACK_THEN_RETRY, params={"k": o.detail.get("k"), "grasp": True},
                            reason="deferred identity: the target is still at its pre-grasp pose")
        if f is Fail.LOST:
            if step.kind is StepKind.PLACE:
                # "REOBSERVE; then as above": a relocated (or same_as-merged) object never resumes a place method (the
                # executor ends the step on the PLACE rows of its fresh verdict), so there is no LOST loop for counter rule C
                # to bound; an object still registered HELD (the drop check found it nowhere) is relocated before any
                # other place method could start with the registry saying HELD and the hand empty
                return Decision(Action.REOBSERVE, reason="placed object not found: relocate, the place never resumes")
            return self._lost(step, c, a, "pushed object not found")
        if f is Fail.PARTIAL:              # RETRY_SAME, counted: counter rule C (home -> operate)
            return self._rule_c(step, c, a, "partial push")
        if f is Fail.START_UNREACHABLE:
            return self._unreachable(step, c, a)
        return self._rule_c(step, c, a, f.value if f is not None else "failed")

    def _fixture(self, step: Step, o: Outcome, c: StepCounters, a: "_Args") -> Decision:
        if o.ok:
            return Decision(Action.DONE, reason="verdict closes the atom")
        f = o.fail
        if f is Fail.WRONG_DIRECTION:          # knob_turn(-1) next, with 1.45 rad read from step.attempts
            return self._next(step, a, "wrong direction")
        if f is Fail.PARTIAL:              # RETRY_SAME, counted: counter rule C (home -> operate after a PARTIAL)
            return self._rule_c(step, c, a, "partial")
        if f is Fail.UNMEASURABLE:
            structural = bool(o.detail.get("structural")) or (a.atom is not None and a.atom.kind is PredKind.TURN_OFF)
            if not structural and not self._reobserved.get(step.sid):
                self._reobserved[step.sid] = 1
                return Decision(Action.REOBSERVE, reason="unmeasured: one look from the other camera")
            return self._rule_c(step, c, a, "unmeasurable" + (" (structural)" if structural else ""))
        if f is Fail.START_UNREACHABLE:
            return self._unreachable(step, c, a)
        return self._rule_c(step, c, a, f.value if f is not None else "failed")

    def _put_back(self, o: Outcome) -> Decision:
        """PUT_BACK rows: never retried; a toppled or dropped object is registered as measured (the executor applies
        Verdict.meas / relocates it); a lost one is relocated by REOBSERVE (no retry), the parent step continues."""
        if o.ok:
            return Decision(Action.DONE, reason="released and resting")
        if o.fail is Fail.DISTURBED:
            return Decision(Action.DONE, reason="put back toppled: registered, never retried")
        if o.fail is Fail.DROPPED:         # the executor moves it HELD -> RESTING / LOST from the confirming look
            return Decision(Action.DONE, reason="put back dropped: registered, never retried")
        if o.fail is Fail.LOST:
            return Decision(Action.REOBSERVE, reason="put back lost: relocate, never retried")
        return Decision(Action.FAIL_ATOM, reason=f"put back {o.fail.value if o.fail else 'failed'}: never retried")

    def _lost(self, step: Step, c: StepCounters, a: "_Args", why: str) -> Decision:
        """LOST (GRASP / PUSH; a PLACE always relocates, `_place`): REOBSERVE while counter rule C keeps this method
        (RETRY_SAME / RETRY_VARIANT); the executor resumes a found object where rule C's choice puts it (the second LOST
        in a row: the next variant) with no second decide, so a LOST that recurs while the relocation keeps
        finding the object would otherwise never reach k >= 3 / n >= attempts_per_method. Rule C's NEXT_METHOD /
        no-method handling is returned as it is (the next start re-observes)."""
        then = self._rule_c(step, c, a, f"lost: {why}")
        if then.action in (Action.RETRY_SAME, Action.RETRY_VARIANT):
            return Decision(Action.REOBSERVE, reason=f"{why}; rule C keeps the method ({then.reason})")
        return then

    def _unreachable(self, step: Step, c: StepCounters, a: "_Args") -> Decision:
        """START_UNREACHABLE: RETRY_VARIANT, then NEXT_METHOD, within attempts_per_method."""
        n = c.per_method_attempts.get(a.method, 0)
        if n >= self.budgets.attempts_per_method:
            return self._next(step, a, f"start unreachable: n={n}")
        return self._variant(step, a, "start unreachable")

    def _resume_at(self, c: StepCounters, then: Decision) -> None:
        """PUT_BACK_THEN_RETRY re-pushes the step after the put-back; counter rule C's choice for this failure is written
        into the counters, where the re-pushed step resumes (run_step reads method_idx / variant)."""
        if then.action is Action.RETRY_VARIANT:
            c.variant += 1
        elif then.action is not Action.RETRY_SAME:            # NEXT_METHOD, or past the last rung (NO_METHOD on re-pop)
            c.method_idx, c.variant = c.method_idx + 1, 0
            c.same_fail_run, c.last_fail = 0, None


class _Args:
    __slots__ = ("method", "variant", "n_variants", "methods_left", "atom", "queries_left", "hand", "holding_goal_of")

    def __init__(self, method, variant, n_variants, methods_left, atom, queries_left, hand, holding_goal_of):
        self.method, self.variant, self.n_variants, self.methods_left = method, variant, n_variants, methods_left
        self.atom, self.queries_left, self.hand, self.holding_goal_of = atom, queries_left, hand, holding_goal_of


def _reseat_now(v, atom: GoalAtom) -> bool:
    """NOT_SEATED: re-seat now iff the estimated margin < -tau/2, or ON_OBJECT with d > RESEAT_ACCEPT_D."""
    if v.margin is not None and v.tol is not None and v.margin < -v.tol / 2:
        return True
    if atom.kind is PredKind.ON_OBJECT:
        d = v.evidence.get("d")
        if d is None and v.margin is not None:
            d = ON_OBJECT_R - v.margin
        return d is not None and d > RESEAT_ACCEPT_D
    return False
