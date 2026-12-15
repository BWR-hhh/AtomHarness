"""The LLM agent that takes over a goal atom after its methods are exhausted.

When a step's method ladder is exhausted (the executor's NO_METHOD query, `Episode._ask_in_step("no_method")`) an online
LLM agent takes over that step's GOAL ATOM for a few actions and then hands back:
  - "retry": the executor runs the step's own ladder again (counters reset) on the scene the agent left;
  - "done":  the executor's own verification of the atom (`Episode._verify`, the same check as everywhere) passed: the atom
             is closed and the agenda goes on with the next atom;
  - anything else (the agent gives up, runs out of turns, an error): the executor's old path, the planner query.
The trigger is the executor's own "no method left" (no simulator truth, no list of tasks or cells); nothing here names a
task, an object or a suite. The agent never produces robot actions: every motion is the harness's motion law
(motion.travel / servo / lift / close_gripper / release) with a target the agent chose. The VLA is reached through
"retry" (the ladder's pieces). No task memory: the agent sees the current images, the registry, what the ladder tried in
this step and its own actions of this takeover.

The agent is told the ladder's not-applicable methods and their reasons, the atoms and their last check, the fixtures'
measured parts, the reach of a stalled move and earlier takeovers of the same atom, and it gets a check after each `vla`.
An unseen part is shown as the system's default estimate, not as measured; a held object is shown where the measured hold
puts it. `retry` is refused while the step's object is recorded lost. The agent is also called when a LOST query's
planner answer is give_up / none.
Switch: run.py --agent-takeover (scripts/run_episode.sh: CONFIG=atomharness). No budget of its own: Episode.check_budget bounds it. Its LLM is a second client of the same
model, so the planner's call / query budgets are untouched. Receipts: event "agent" (one per turn) and "agent_end".
"""
from __future__ import annotations

import io
import json

import numpy as np

from robots.libero.atomharness import config, geometry, methods, motion, skill
from robots.libero.atomharness.schema import Camera, ExecResult, PrimResult, Step, StepKind, Tri

TOOLS = ("move", "nudge", "turn", "pose", "close", "open", "lift", "relocate", "candidates", "vla", "retry", "done", "give_up")

SYSTEM = """You control a Franka Panda arm on a table, as a short repair inside a rule-based manipulation system.
The system could not finish ONE sub-goal with its own methods and hands this sub-goal to you. Change the situation with a few
low-level actions, then hand back. You never output joint or velocity commands: you choose a tool and its target, the
system's controller executes it.

World frame: metres, +z up. Poses below are in this frame. The end-effector position `eef` is the point between the
fingertips' base; to grasp an object from above, the eef usually ends 0.01-0.03 m below the object's top (`grasp_eef`
in the object table is the system's own estimate of that point). Image 1: the fixed front camera, objects labelled with
their #id. Image 2: the wrist camera looking along the gripper.

Tools (reply with exactly one per turn):
  move      {"xyz": [x, y, z]}            travel there: rise to a safe height, cross, descend. Use it to go above things.
                                          Optional "tilt_deg" and "toward_deg" set the gripper's attitude on arrival (see pose).
  nudge     {"dxyz": [dx, dy, dz]}        straight-line move relative to the current eef, each |component| <= 0.10.
  turn      {"deg": d}                    rotate the wrist about the vertical axis by d degrees (the fingers close across
                                          the gripper's width; turn so that they close across the object's narrow side).
  pose      {"tilt_deg": t, "toward_deg": a}   re-orient the gripper in place. tilt_deg: 0 = fingers pointing straight down
                                          (the default), 90 = fingers horizontal. toward_deg: the horizontal direction the
                                          fingers point to when tilted (0 = +x, 90 = +y, 180 = -x, -90 = -y). A tilted or
                                          horizontal gripper reaches into an opening from its side, takes an object lying on
                                          its side, or grasps something by its side instead of from above.
  close     {"object": id}                close the fingers on that object. The system then lifts 0.06 and checks by a
                                          look that the object came along; if it did not, it lets go.
  open      {}                            open the fingers in place (this releases a held object here).
  lift      {"dz": h}                     raise the eef by h (0.02-0.25), keeping the grip.
  relocate  {"object": id}                look again and re-measure that object (after it moved, fell or was lost).
  candidates {}                           list everything the depth camera sees standing out of the table, each with a letter
                                          (drawn on the next front image), its position and size. Use it when `relocate`
                                          cannot find an object you can see: then relocate {"object": id, "candidate": "C"}
                                          tells the system which blob the object is, and it is measured there.
  vla       {"instruction": text, "chunks": n}   let the learned visuomotor policy act by itself for n action chunks
                                          (default 20, at most 40; one chunk is five control steps, and
                                          picking something up usually takes 20-40 chunks). It follows a short
                                          instruction phrased like the task instruction: the task instruction itself, or one
                                          part of it ("pick up the <object>", "put the <object> in / on the <place>",
                                          "open / close the <thing>", "turn on the <thing>"), naming things as the task does.
                                          It sees the cameras, moves the arm and opens / closes the fingers on its own. It is a
                                          try without a guarantee (it often ends with nothing done and can push things over);
                                          it has helped with operating a mechanism and with a motion the scripted tools could
                                          not reach. It works best started near the place of action. Afterwards, if the hand
                                          is empty and open, the system re-measures the sub-goal's object and checks the
                                          sub-goal (shown in the result); `relocate` anything else that moved, and if it now
                                          holds the object use
                                          `close {"object": id}` to have the grasp checked and registered.
  retry     {}                            hand back to the system. Three cases:
                                          - failed GRASP step and you now HOLD its object (your own `close` succeeded):
                                            the grasp counts as done and the system carries on with its next step (the
                                            place). This is the preferred repair of a failed grasp.
                                          - failed GRASP step, hand empty and open: the system runs its grasp methods
                                            again from the first one, on the scene as you left it.
                                          - failed PLACE step, the object still in the hand: the system runs its place
                                            methods again from the first one (its own approach to the target; not a
                                            continuation of your motion).
  done      {}                            you believe the sub-goal itself now holds; the hand must be empty. The system
                                          verifies it; if the verification disagrees you get the result and may continue.
  give_up   {}                            nothing useful can be done.

How to repair, by the failed step:
- GRASP failed (typically the system could not reach its own approach pose): grasp the object yourself - `move` above its
  grasp_eef (0.08-0.10 higher), `nudge` down to it, `close` - and as soon as `close` says "holding", `retry`. Do NOT carry
  or place it yourself: the system's own place methods follow. If the object lies on its side or the fingers cannot close
  around it, grasp a thinner part or `turn` the wrist first.
- PLACE failed with the object in the hand: bring it to the target yourself, release it there (`open`), then `done`.
  If you cannot, `retry` lets the system run its place methods again from the first one.
- Something else (a mechanism to operate, an object to push): change what blocks the system with a few moves, then `retry`.
- LOST (the system lost track of the object and its planner gave up or could not be asked): find it (`relocate`, else
  `candidates` and `relocate` by letter); then `retry` (a PLACE step needs the object in the hand again: `close` on it
  first, or put it on the target yourself), or `done` when the sub-goal already holds. `retry` is refused while the object
  is still recorded lost.
If your own `close` fails twice, `vla` may try that part. An object that fell over or is recorded "lost": `relocate` it first.
The failed-step line lists the system's methods that were not applicable, with the reason. When a move result says the
target is beyond the arm's reach, the same move will not get there. The last two earlier takeovers of this sub-goal in
this episode are listed (their last actions): do not repeat what already failed. Keep it short: every turn costs time. Do
not disturb objects that are not part of the sub-goal unless they are in the way.

Reply with one JSON object only:
{"thought": "<one or two sentences>", "tool": "<name>", "args": {...}}"""


def _f(v, n=3):
    return [round(float(x), n) for x in np.asarray(v, dtype=float).reshape(-1)]


def _png_rgb(rgb) -> bytes | None:
    try:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


class Takeover:
    """One takeover of one goal atom. `ep` is the executor Episode (duck-typed: ctx.reg, rt.robot, rt.perc, _verify, _relocate,
    _landed, _event_text, check_budget, _r)."""

    def __init__(self, ep, step, atom, llm, qtype="no_method"):
        self.ep, self.step, self.atom, self.llm, self.qtype = ep, step, atom, llm, qtype
        self.history: list[str] = []
        self.turns = 0
        self.env0 = int(ep.rt.robot.env_steps)
        self._cands = None                                      # (look, {letter: (Proposal, base z)}) of the last `candidates`, until the arm moves

    # ---------------------------------------------------------------------------------------------- observation
    def _who(self, i) -> str:
        if i is None:
            return "-"
        try:
            inst = self.ep.ctx.reg.get(i)
            return f"#{i} ({inst.cls}{', ' + repr(inst.name) if inst.name else ''})"
        except (KeyError, IndexError):
            return f"#{i}"

    def _goal_text(self) -> str:
        a, s = self.atom, self.step
        tgt = getattr(a, "target", None)
        t = ""
        if tgt is not None:
            t = f" -> {self._who(getattr(tgt, 'id', None))}" + (f".{tgt.part}" if getattr(tgt, "part", None) else "") \
                + (f" [{tgt.rel}]" if getattr(tgt, "rel", None) else "")
        raw = getattr(a, "raw", None)
        said = getattr(self.ep.rt, "task_language", "")          # prompt content only: nothing here branches on it
        na = (getattr(self.ep, "na_reasons", None) or {}).get(s.sid) or {}
        last = getattr(a, "verdict", None)
        return (f"task instruction: {said}\n" + f"sub-goal (atom {a.idx}): {a.kind.value} of {self._who(getattr(a, 'obj', None))}{t}"
                + (f"; as planned: {json.dumps(raw, default=str)[:300]}" if raw else "")
                + (f"; its last check: {last.value.value}" + (f" ({last.reason})" if getattr(last, 'reason', '') else "")
                   if last is not None and getattr(last, "value", None) is not None else "")
                + f"\nfailed step: {s.kind.value} of {self._who(s.obj)}; " + self.ep._event_text(self.qtype, s, a)
                + ("; not applicable: " + ", ".join(f"{k} ({v})" for k, v in na.items()) if na else "")
                + self._atoms_text() + self._earlier_text())

    def _atoms_text(self) -> str:
        """Every goal atom with its status (so the agent knows what is done and must not be disturbed)."""
        atoms = getattr(self.ep, "atoms", None) or []
        rows = [f"atom {x.idx}: {x.kind.value} of {self._who(getattr(x, 'obj', None))}"
                + (f" -> {self._who(getattr(x.target, 'id', None))}" if getattr(x, "target", None) is not None
                   and getattr(x.target, "id", None) is not None else "") + f" [{x.status}]" for x in atoms]
        return ("\nall sub-goals: " + "; ".join(rows)) if rows else ""

    def _earlier_text(self) -> str:
        """What earlier takeovers of this atom in this episode did (within-episode only; no task memory)."""
        mem = [m for m in (getattr(self.ep, "agent_memory", None) or []) if m[0] == self.atom.idx]
        if not mem:
            return ""
        return "\nearlier takeovers of this sub-goal: " + " || ".join(
            f"({k + 1}) step {kind}, ended {out}: " + " / ".join(h[:140] for h in hist[-6:]) for k, (_a, kind, out, hist) in
            enumerate(mem[-2:]))

    def _objects(self) -> str:
        reg, ctx = self.ep.ctx.reg, self.ep.ctx
        rows = []
        for inst in reg:
            m = inst.meas
            if reg.held() == inst.id:
                rows.append(f"#{inst.id} {inst.cls}{' ' + repr(inst.name) if inst.name else ''} status=held ({self._in_hand(inst)})"
                            f"{' extents=' + str(_f(m.extents)) if m is not None else ''}")
                continue
            if m is None:
                rows.append(f"#{inst.id} {inst.cls} status={inst.status.value} (no measurement)")
                continue
            grasp = ""
            try:
                from robots.libero.atomharness import chunks
                ref = np.array([m.centre_xy[0], m.centre_xy[1], m.top_z], float)
                grasp = f" grasp_eef={_f(chunks.pick_anchor(ctx, ref, float(m.sigma_xy), None).xyz)}"
            except Exception:  # noqa: BLE001
                pass
            rows.append(f"#{inst.id} {inst.cls}{' ' + repr(inst.name) if inst.name else ''} status={inst.status.value} "
                        f"centre_xy={_f(m.centre_xy)} top_z={float(m.top_z):.3f} bottom_z={float(m.bottom_z):.3f} "
                        f"extents={_f(m.extents)}{self._axis(m)}{' LYING' if m.lying else ''}{' large/fixture' if inst.large else ''}{grasp}"
                        + self._fixture(inst))
        return "\n".join(rows)

    def _in_hand(self, inst) -> str:
        """Where the held object is by the system's measured hold (registry.predict: the eef minus the held offset, the
        bottom `hang` below the eef)."""
        try:
            o = np.asarray(self.ep.ctx.reg.predict(inst.id, self.ep.rt.robot)[0], float)
        except Exception:  # noqa: BLE001
            return "in the hand; its position relative to the eef is not measured"
        hang = getattr(inst, "hang", None)
        return (f"in the hand: its bottom centre at about {_f(o)}"
                + (f", {float(hang):.3f} m below the eef" if hang is not None else "; how far below the eef is not measured"))

    @staticmethod
    def _fixture(inst) -> str:
        """The fixture model the system measured (front heading, parts with their joint / region heights and the env step
        of the measurement). Information only."""
        fm = getattr(inst, "fixture", None)
        if fm is None:
            return ""
        out = f"\n    fixture {fm.kind}: front_deg=" + (f"{float(np.degrees(np.arctan2(fm.front[1], fm.front[0]))):.0f}"
                                                     if fm.front is not None else "unknown")
        for name, ps in (fm.parts or {}).items():
            ex = ps.extra or {}
            # no door angle (whether the door is open is the sub-goal's
            # own check, listed with the sub-goals); a sliding part's extension stays
            j = f" extension_m={float(ex['extension']):.3f}" if ex.get("extension") is not None else ""
            hz = "".join(f" {k}={float(ex[k]):.3f}" for k in ("floor_z", "ceiling_z", "rim_z") if ex.get(k) is not None)
            # a part the looks never saw is the system's default estimate, not a measurement
            seen = ("not seen: the system's default estimate" if ex.get("source") == "default"
                    else f"measured at step {int(ps.measured_step)}")
            out += f"; {name} at {_f(ps.ref_point)}{j}{hz} ({seen})"
        return out

    @staticmethod
    def _axis(m) -> str:
        """Long-axis heading and, when measured, the handle position (for the wrist turn of a grasp)."""
        out = ""
        yaw = getattr(m, "yaw", None)
        if yaw is not None:
            out += f" long_axis_deg={float(np.degrees(float(yaw))):.0f}"
        h = (getattr(m, "extra", None) or {}).get("handle_xy")
        if h is not None:
            out += f" handle_xy={_f(h)}"
        return out

    def _robot(self) -> str:
        robot, reg = self.ep.rt.robot, self.ep.ctx.reg
        held = reg.held()
        return (f"eef={_f(robot.eef_pos)} gripper_width={float(robot.gripper_width):.4f} "
                f"fingers={'closed' if float(getattr(robot, 'gripper_cmd', -1.0)) > 0 else 'open'} "
                f"holding={self._who(held) if held is not None else 'nothing registered'} "
                f"safe_height_z={float(self.ep.rt.perc.safe_z):.3f}{self._attitude()}"
                + (" NOTE: registered as holding, but the fingers may be shut on nothing (width at or below the empty width of "
                   "its class): check" if held is not None and float(robot.gripper_width) <= self._empty_w(held) else ""))

    def _empty_w(self, iid) -> float:
        try:
            return float(config.empty_w((getattr(self.ep.ctx, "classes", None) or {}).get(self.ep.ctx.reg.get(iid).cls)))
        except Exception:  # noqa: BLE001
            return float(config.empty_w(None))

    def _attitude(self) -> str:
        try:
            R = self.ep.rt.robot.eef_rot.as_matrix()
            return f" tilt_deg={float(np.degrees(geometry.tilt_of(R))):.0f} wrist_yaw_deg={float(np.degrees(geometry.yaw_of(R))):.0f}"
        except Exception:  # noqa: BLE001
            return ""

    def _rot(self, args):
        """The wrist rotation asked by "tilt_deg" / "toward_deg" (None when neither is given): geometry.rot_from_tilt_yaw_az
        with the current wrist yaw."""
        if args.get("tilt_deg") is None and args.get("toward_deg") is None:
            return None
        t = float(args.get("tilt_deg") or 0.0)
        if not (0.0 <= t <= 90.0):
            raise ValueError("tilt_deg must be in [0, 90]")
        az = args.get("toward_deg")
        yaw = float(geometry.yaw_of(self.ep.rt.robot.eef_rot.as_matrix()))
        return geometry.rot_from_tilt_yaw_az(float(np.radians(t)), yaw, None if az is None else float(np.radians(float(az))))

    def _letters(self, png: bytes) -> bytes:
        """The candidates' letters drawn on the front image (same look as the list)."""
        look, props = self._cands
        try:
            from PIL import Image, ImageDraw
            im = Image.open(io.BytesIO(png)).convert("RGB")
            s, dr = im.size[0] / float(look.res), None
            dr = ImageDraw.Draw(im)
            for letter, (p, _b) in props.items():
                x, y = float(p.col) * s, float(p.row) * s
                dr.rectangle([x - 9, y - 9, x + 9, y + 9], fill=(255, 255, 0), outline=(0, 0, 0))
                dr.text((x - 4, y - 7), letter, fill=(0, 0, 0))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()
        except Exception:  # noqa: BLE001
            return png

    def _images(self) -> list[bytes]:
        perc, reg = self.ep.rt.perc, self.ep.ctx.reg
        out = []
        try:
            if self._cands is not None:                     # the candidates' own look, with their letters
                out.append(self._letters(perc.annotate_agent(self._cands[0], reg)))
            else:
                look = perc.look(Camera.AGENT, 1024, purpose="agent")
                out.append(perc.annotate_agent(look, reg))
        except Exception as e:  # noqa: BLE001
            self.history.append(f"(front image failed: {type(e).__name__})")
        try:
            w = _png_rgb(perc.look(Camera.WRIST, 512, purpose="agent").rgb)
            if w:
                out.append(w)
        except Exception:  # noqa: BLE001
            pass
        return out

    def _user_text(self) -> str:
        hist = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(self.history)) or "(none yet)"
        return (f"{self._goal_text()}\n\nrobot: {self._robot()}\n\nobjects:\n{self._objects()}\n\n"
                f"your actions so far in this takeover:\n{hist}\n\nReply with the JSON object.")

    # ---------------------------------------------------------------------------------------------- tools
    def _holding(self) -> bool:
        robot = self.ep.rt.robot
        return self.ep.ctx.reg.held() is not None or float(getattr(robot, "gripper_cmd", -1.0)) > 0

    def _grip(self) -> float:
        return 1.0 if float(getattr(self.ep.rt.robot, "gripper_cmd", -1.0)) > 0 else -1.0

    def _mv(self, r, target=None) -> str:
        robot = self.ep.rt.robot
        out = f"{r.stopped_by}, eef now {_f(robot.eef_pos)} (error {float(r.err_m):.3f} m)"
        if r.stopped_by in ("reached", "done") or float(r.err_m) < config.POSTURE_STALL_M:
            return out
        try:                                                    # why it stopped short -- the arm's reach (information only)
            base = robot.robot_base
            st = geometry.arm_stretch(robot.eef_pos, base)
            out += f"; arm stretch here {st:.3f}"
            if target is not None:
                tg = geometry.arm_stretch(target, base)
                out += f", at the target {tg:.3f} (a hand-down arm stops for good at {config.REACH_MAX})"
                if tg > config.REACH_MAX:
                    out += ": the target is beyond the arm's reach"
            q = getattr(robot, "joints", None)
            if q is not None and config.JOINT_HI[3] - float(q[3]) < config.JOINT_LOCK_MARGIN:
                # joint 4 on its upper stop is the elbow folded past its longest reach -- a joint limit of this posture,
                # not the arm's reach
                out += (f"; joint 4 is on its upper limit ({float(q[3]):.2f} rad): a joint limit of this arm posture, "
                        "not the arm's reach")
            elif q is not None and float(q[3]) > config.ELBOW_STRAIGHT:
                out += f"; the elbow is nearly straight (joint 4 {float(q[3]):.2f} rad)"
        except Exception:  # noqa: BLE001
            pass
        return out

    def t_move(self, args) -> str:
        xyz = np.asarray(args.get("xyz"), dtype=float).reshape(3)
        if not np.all(np.isfinite(xyz)):
            return "refused: xyz is not finite"
        robot, perc = self.ep.rt.robot, self.ep.rt.perc
        return "move: " + self._mv(motion.travel(robot, xyz, rot=self._rot(args), holding=self._holding(), safe_z=float(perc.safe_z)), xyz)

    def t_pose(self, args) -> str:
        rot = self._rot(args)
        if rot is None:
            return "refused: give tilt_deg (and toward_deg when tilt_deg >= 10)"
        r = motion.orient(self.ep.rt.robot, rot, gripper=self._grip())
        return f"pose: {r.stopped_by} (orientation error {float(r.ori_err_deg):.1f} deg);{self._attitude()}"

    def t_candidates(self, args) -> str:
        """What stands out of the table in the front depth image (perception.proposals), lettered."""
        perc = self.ep.rt.perc
        look = perc.look(Camera.AGENT, 1024, purpose="agent_candidates")
        trip = perc._proposals(look, min_h=0.015, max_n=12)    # (Proposal, base level z, border): measure at the base
        props = {chr(ord("A") + i): (t[0], float(t[1])) for i, t in enumerate(trip[:20])}
        if not props:
            return "candidates: nothing found"
        self._cands = (look, props)
        return "candidates (letters are on the front image of the next turn): " + "; ".join(
            f"{k}: xyz={_f(p.xyz)} height={float(p.height):.3f} pixels={int(p.n_px)}" for k, (p, _b) in props.items())

    def _relocate_candidate(self, iid: int, letter: str) -> str:
        if self._cands is None or letter not in self._cands[1]:
            return "refused: no such candidate (call candidates first; the list is dropped when the arm moves)"
        look, props = self._cands
        reg = self.ep.ctx.reg
        if reg.held() == iid:
            return f"refused: #{iid} is registered as held"
        p, base = props[letter]                                 # the predicted BOTTOM centre (measure's contract), not the blob median
        prov = [i.id for i in reg if (getattr(i, "extra", None) or {}).get("provisional") and i.id != iid]
        m = self.ep.rt.perc.measure(look, np.array([float(p.xyz[0]), float(p.xyz[1]), base]), None,
                                    exclude=reg.exclude_points(keep=(iid, *prov)))
        if m is None:
            return f"relocate #{iid} at candidate {letter}: could not be measured there"
        merged = []
        for j in prov:                  # a provisional ID the system gave this blob is the agent's object seen again
            mj = getattr(reg.get(j), "meas", None)
            if mj is not None and np.all(np.abs(np.asarray(mj.centre_xy, float) - np.asarray(m.centre_xy, float))
                                         <= 0.5 * float(max(m.extents))):
                if hasattr(self.ep, "agent_merge") and self.ep.agent_merge(j, iid):
                    merged.append(j)
        self.ep.apply_fresh({iid: m}, {}, why="agent_candidate")
        return (f"relocate #{iid} at candidate {letter}: measured, centre_xy={_f(m.centre_xy)} top_z={float(m.top_z):.3f} "
                f"extents={_f(m.extents)}{' LYING' if m.lying else ''}" + (f"; merged the system's new id(s) {merged} into #{iid}"
                                                                          if merged else ""))

    def t_nudge(self, args) -> str:
        d = np.asarray(args.get("dxyz"), dtype=float).reshape(3)
        if not np.all(np.isfinite(d)) or float(np.max(np.abs(d))) > config.AGENT_NUDGE_M + 1e-9:
            return f"refused: each |component| must be <= {config.AGENT_NUDGE_M}"
        robot = self.ep.rt.robot
        vmax = config.HOLD_STEP if self._holding() else config.FREE_STEP
        tgt = np.asarray(robot.eef_pos, float) + d
        return "nudge: " + self._mv(motion.servo(robot, tgt, gripper=self._grip(), vmax=vmax), tgt)

    def t_turn(self, args) -> str:
        from scipy.spatial.transform import Rotation
        deg = float(args.get("deg"))
        if not np.isfinite(deg) or abs(deg) > 180:
            return "refused: |deg| must be <= 180"
        robot = self.ep.rt.robot
        r = motion.orient(robot, Rotation.from_euler("z", deg, degrees=True) * robot.eef_rot, gripper=self._grip())
        return f"turn: {r.stopped_by} (orientation error {float(r.ori_err_deg):.1f} deg)"

    def t_close(self, args) -> str:
        """Close on the named object, then the harness's own grasp check (methods.check_grasp, the only HELD writer after a
        grasp): lift 0.06, a look, the object gone from its spot -> HELD; still there -> let go in place.
        The check needs the lift: an object just gripped is still seen at its spot."""
        robot, reg = self.ep.rt.robot, self.ep.ctx.reg
        if reg.held() is not None:
            return f"refused: #{reg.held()} is already registered as held"
        iid = args.get("object")
        try:
            iid = int(iid)
            reg.get(iid)
        except Exception:  # noqa: BLE001
            return "refused: name the id of the object you are grasping"
        eef = np.asarray(robot.eef_pos, float).copy()
        w = float(motion.close_gripper(robot))
        if w <= config.EMPTY_W:
            return f"close: fingers shut on nothing (width {w:.4f}); open before the next try"
        if w >= config.OPEN_W:                                      # jammed open, e.g. around a body as wide as the gripper
            motion.release(robot, reason="put_back")
            return (f"close: the fingers did not close (width {w:.4f}): what is between them is as wide as the open gripper. "
                    f"Grasp a thinner part (a rim, a handle, the narrow side) or turn the wrist; fingers are open now")
        step = Step(sid=self.step.sid, kind=StepKind.GRASP, atom=self.atom.idx, obj=iid, target=None, origin="recovery")
        res = ExecResult(mech="ran", detail={}, terminated=bool(getattr(robot, "done", False)),
                         prim=PrimResult(name="agent_close", ok_mech=True, stopped_by="closed", steps=0,
                                         evidence={"z_close": float(eef[2]), "xy_close": [float(eef[0]), float(eef[1])]}))
        o = methods.check_grasp(step, self.ep.ctx, None, res)
        v = getattr(o, "verdict", None)
        if v is not None and (getattr(v, "meas", None) or getattr(v, "parts", None)) and hasattr(self.ep, "apply_fresh"):
            self.ep.apply_fresh(v.meas, v.parts, why="agent_close")
        held = reg.held()
        if held is not None:
            return (f"close: holding #{held} (width {w:.4f}; checked by a 0.06 lift and a look)"
                    + ("" if held == iid else f"; note: you named #{iid}"))
        why = o.fail.value if getattr(o, "fail", None) is not None else getattr(v, "reason", "") or "not held"
        return (f"close: fingers stopped at width {w:.4f}, but the grasp check says #{iid} is not held ({why}); "
                f"fingers are {'closed' if self._grip() > 0 else 'open'} now")

    def t_open(self, args) -> str:
        robot, reg = self.ep.rt.robot, self.ep.ctx.reg
        held = reg.held()
        r = motion.release(robot, reason="put_back")
        if held is None:
            return f"open: {r.stopped_by} (width {float(robot.gripper_width):.4f}); nothing was registered as held"
        found = self.ep._landed(held, None, why="agent_open")
        return f"open: released #{held}; " + ("re-measured where it rests" if found else "it was NOT found afterwards (lost)")

    def t_lift(self, args) -> str:
        dz = float(args.get("dz"))
        if not (0.0 < dz <= 0.25):
            return "refused: dz must be in (0, 0.25]"
        return "lift: " + self._mv(motion.lift(self.ep.rt.robot, dz, holding=self._holding()))

    def t_relocate(self, args) -> str:
        iid = int(args.get("object"))
        if args.get("candidate") is not None:
            return self._relocate_candidate(iid, str(args.get("candidate")).strip().upper()[:1])
        if self.ep.ctx.reg.held() is not None or self._grip() > 0:
            return "refused: relocate needs an empty, open hand"
        out = self.ep._relocate(iid, why="agent_relocate")
        return f"relocate #{iid}: found={bool(out.get('found'))} new_ids={list(out.get('new_ids') or [])}"

    def t_vla(self, args) -> str:
        """The learned policy acts for n chunks on a free instruction (skill.run_vla, no early stop). The registry
        learns of a release by the executor's own path (Episode._landed); a grasp is registered only by `close` (check_grasp)."""
        text = str(args.get("instruction") or "").strip()
        if not (3 <= len(text) <= 160):
            return "refused: give a short instruction"
        try:
            n = int(args.get("chunks") or 20)
        except (TypeError, ValueError):
            return "refused: chunks must be a number"
        n = max(1, min(n, config.AGENT_VLA_CHUNKS))
        robot, reg = self.ep.rt.robot, self.ep.ctx.reg
        held0 = reg.held()
        r = skill.run_vla(robot, text, "agent", max_chunks=n, stop=lambda c, rb, a, trace: None)
        w, shut = float(robot.gripper_width), self._grip() > 0
        note, landed = "", None
        if held0 is not None and (not shut or w >= config.OPEN_W or w <= config.EMPTY_W):
            found = self.ep._landed(held0, None, why="agent_vla")
            landed = held0
            note = f"; it let go of #{held0}: " + ("re-measured where it rests" if found else "NOT found afterwards (lost)")
        elif held0 is None and shut and config.EMPTY_W < w < config.OPEN_W:
            note = "; the fingers are closed on something: use close {\"object\": id} to have the grasp checked and registered"
        after = self._after_vla(skip_obj=landed)
        return (f"vla: ran {int(r.chunks)} chunks ({int(r.env_steps)} steps), stop={r.stop}; eef now {_f(robot.eef_pos)}, "
                f"gripper_width={w:.4f}, fingers {'closed' if shut else 'open'}{note}" + after)

    def _after_vla(self, skip_obj=None) -> str:
        """With an empty, open hand, the sub-goal's object re-measured and the sub-goal checked (the executor's own
        _verify; nothing is closed here: `done` does that). Saves the `relocate` turn that followed most `vla` calls."""
        reg, a = self.ep.ctx.reg, self.atom
        if reg.held() is not None or self._grip() > 0:
            return ". Objects may have moved: relocate the ones you need"
        out = ""
        obj = getattr(a, "obj", None)
        try:
            if obj is not None and obj != skip_obj and not getattr(reg.get(obj), "large", False):
                r = self.ep._relocate(obj, why="agent_vla")
                out += f"; #{obj} re-measured: found={bool(r.get('found'))}"
                m = reg.get(obj).meas
                if r.get("found") and m is not None:
                    out += f" centre_xy={_f(m.centre_xy)} top_z={float(m.top_z):.3f}{' LYING' if m.lying else ''}"
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ in ("BudgetExceeded", "EpisodeAbort", "_EndEpisode"):
                raise
        try:
            v = self.ep._verify(a, self.step, why="agent_vla", allow_motion=False)     # no arm-moving look
            out += f"; sub-goal check now: {v.value.value}" + (f" ({v.reason})" if getattr(v, "reason", "") else "")
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ in ("BudgetExceeded", "EpisodeAbort", "_EndEpisode"):
                raise
        return out + ". Other objects may have moved: relocate the ones you need"

    def _retry_ok(self) -> str | None:
        """None = the hand-back is allowed; else the reason it is refused. A failed GRASP step may be handed back
        HOLDING its object (the agent grasped it, methods.check_grasp registered it): the step is then done and the chain goes on
        with the next step (`grasped`, set by run)."""
        held, s = self.ep.ctx.reg.held(), self.step
        try:                            # the ladder again on an object the system cannot find fails the same way
            if s.obj is not None and getattr(self.ep.ctx.reg.get(s.obj).status, "value", None) == "lost":
                return f"#{s.obj} is still recorded lost: find it first (relocate, or candidates + relocate by letter)"
        except Exception:  # noqa: BLE001
            pass
        if s.kind is StepKind.PLACE:
            return None if held == s.obj else f"a PLACE step needs #{s.obj} in the hand (holding: {held})"
        if s.kind is StepKind.GRASP and held is not None and held == s.obj:
            return None                                             # handed back holding
        if held is not None:
            return f"a {s.kind.value} step needs an empty hand, or (GRASP) its own object #{s.obj} in the hand (holding #{held})"
        if self._grip() > 0:
            return "the fingers are closed: open first"
        return None

    def _done_check(self) -> tuple[bool, str]:
        if self.ep.ctx.reg.held() is not None:
            return False, "done refused: something is still registered as held"
        v = self.ep._verify(self.atom, self.step, why="agent_check")
        ok = v.value is Tri.TRUE or bool(v.closes_atom)
        if ok:
            self.step.status = "done"
            self.atom.status = "done" if v.value is Tri.TRUE else "done_at_limit"
        return ok, f"verification: {v.value.value}" + (f" ({v.reason})" if getattr(v, "reason", "") else "")

    # ---------------------------------------------------------------------------------------------- loop
    def run(self) -> str:
        ep = self.ep
        out, why = "give_up", "episode_done"
        while True:                                             # bounded by the episode's own budgets (check_budget)
            if getattr(ep.rt.robot, "done", False):
                why = "episode_done"
                break
            ep.check_budget()                                   # raises BudgetExceeded: the episode's own budgets rule
            self.turns += 1
            rec = self.llm.ask(SYSTEM, self._user_text(), self._images(), tag=f"agent:{self.atom.idx}:{self.turns}")
            p = rec.get("parsed") if isinstance(rec, dict) else None
            tool = (p or {}).get("tool")
            args = (p or {}).get("args") or {}
            thought = str((p or {}).get("thought") or "")[:240]
            if tool not in TOOLS or not isinstance(args, dict):
                res = f"invalid reply ({rec.get('error') or 'no valid tool'})"
                self.history.append(res)
                ep._r("agent", sid=self.step.sid, atom=self.atom.idx, turn=self.turns, tool=str(tool), args={}, result=res,
                      thought=thought)
                continue
            if tool == "give_up":
                res, out, why = "give_up", "give_up", "agent"
            elif tool == "retry":
                bad = self._retry_ok()
                res = "retry refused: " + bad if bad else "retry"
                if not bad:
                    out, why = "retry", "agent"
                    if self.step.kind is StepKind.GRASP and ep.ctx.reg.held() == self.step.obj:
                        out, res = "grasped", "handed back holding: the grasp step is done, the system continues with the next step"
            elif tool == "done":
                ok, res = self._done_check()
                if ok:
                    out, why = "done", "verified"
            else:
                if tool in ("move", "nudge", "turn", "pose", "close", "open", "lift", "vla"):
                    self._cands = None
                try:
                    res = getattr(self, "t_" + tool)(args)
                except Exception as e:  # noqa: BLE001
                    if type(e).__name__ in ("BudgetExceeded", "EpisodeAbort", "_EndEpisode"):
                        raise
                    res = f"{tool} failed: {type(e).__name__}: {str(e)[:160]}"
            self.history.append(f"{tool} {json.dumps(args, default=str)} -> {res}")
            ep._r("agent", sid=self.step.sid, atom=self.atom.idx, turn=self.turns, tool=tool, args=args, result=res,
                  thought=thought, env_step=int(ep.rt.robot.env_steps))
            if why in ("agent", "verified"):
                break
        ep._r("agent_end", sid=self.step.sid, atom=self.atom.idx, outcome=out, why=why, turns=self.turns,
              env_steps=int(ep.rt.robot.env_steps) - self.env0, qtype=self.qtype)
        mem = getattr(ep, "agent_memory", None)
        if isinstance(mem, list):                               # within-episode only
            mem.append((self.atom.idx, self.step.kind.value, out, list(self.history)))
        return out


def takeover(ep, step, atom, qtype: str = "no_method") -> str:
    """Called by Episode._ask_in_step for a no_method query (also a lost query the planner gave up / did not answer)
    when the switch is on. Returns "retry" / "done" / "grasped" / "give_up" ("give_up": the caller's old path)."""
    st = ep.agent_state
    if atom is None:
        return "give_up"
    st["takeovers"] += 1
    st["per_atom"][atom.idx] = st["per_atom"].get(atom.idx, 0) + 1
    t = Takeover(ep, step, atom, ep.agent_llm, qtype)
    try:
        out = t.run()
    finally:
        st["turns"] += t.turns
    st["outcomes"].append(out)
    return out
