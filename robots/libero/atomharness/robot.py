"""Stepping core over LiberoPrimitives: proprioception, the ONLY path to primitives._step_env
(no step after the episode ended), the guard on every scripted step (no gripper opening of a holding hand outside
motion.release), raw_obs filtered to SAFE_RAW_KEYS, renders in the natural orientation, VLA chunks that keep their
actions, and step hooks (video).
"""
from __future__ import annotations

import collections
import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from robots.libero.atomharness import config, geometry
from robots.libero.atomharness.schema import Camera, EnvRPCError
from rpent.utils.rpc import RpcError

if TYPE_CHECKING:
    from collections.abc import Callable

    from robots.libero.atomharness.schema import PrimitivesLike
    from robots.libero.atomharness.video import EpisodeVideo

SAFE_RAW_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos",
                 "agentview_image", "agentview_depth", "robot0_eye_in_hand_image", "robot0_eye_in_hand_depth")
ROT_CHECK_DEG = 0.5                 # states[3:6] vs robot0_eef_quat at construction
FK_TOOL_M, FK_TOL_M = 0.10, 0.03    # FK flange + 0.10 m along the tool axis within 0.03 m of robot0_eef_pos
_RPC_ERRORS = (RpcError, OSError)   # transport failures: HTTP wraps timeouts in RpcError, sockets raise TimeoutError / OSError

logger = logging.getLogger(__name__)


class Robot:
    """One episode's robot. At construction: home pose, robot_base = home_pos - ROBOT_HOME_IN_BASE (never from the
    simulator), the states-vs-quat orientation check and the once-per-episode FK check (fk_ok); Robot logs nothing."""

    env_steps: int                                  # counted here (every step / len(actions) per chunk)
    home_pos: np.ndarray                            # captured right after the runtime reset
    home_rot: Rotation
    robot_base: np.ndarray                          # home_pos - ROBOT_HOME_IN_BASE
    fk_ok: bool                                     # FK flange + 0.10 m tool axis within 0.03 m of robot0_eef_pos
    gripper_cmd: float                              # last a[6] sent (HandState.cmd)
    width_hist: collections.deque[float]            # last 3 gripper widths (one per step / per chunk), for methods.hand_state
    rot_from_states: bool                           # construction check passed: eef_rot from states[3:6], else from raw_obs
    rot_dev_deg: float                              # states[3:6] vs robot0_eef_quat at construction, deg (receipt)
    # guard of step() ("the executor refuses any other opening while hand.blocked")
    held_fn: Callable[[], bool] | None              # registry belief "an instance is HELD" (executor.Episode wires
                                                    # reg.held() is not None); None: the proprio (blocked) term only
    release_reason: str | None                      # the reason of the running motion.release, None outside it: the only
                                                    # state in which step() sends the opening of a holding hand
    open_refused: int                               # env steps whose gripper-open command the guard refused (a[6] -> 0)
    on_open_refused: Callable[[dict], None] | None  # called once per run of refused steps with {why, width, a6}
                                                    # (executor: receipt `error`, where `open_refused`); Robot holds
                                                    # no Receipts

    def __init__(self, primitives: PrimitivesLike, *, step_cap: int, video: EpisodeVideo | None):
        if primitives._last_obs is None:
            raise ValueError("Robot: the primitives were never reset (no last obs)")
        self.p, self.env = primitives, primitives.env
        self.step_cap, self.video = int(step_cap), video
        self.env_steps = 0
        self._hooks: list = []
        self._meta_cache: dict[int, dict] = {}
        self.gripper_cmd = -1.0                     # the server's reset ends with 15 open-gripper steps [api]
        self.width_hist = collections.deque([self.gripper_width], maxlen=3)
        self.held_fn, self.release_reason, self.on_open_refused = None, None, None
        self.open_refused, self._refusing = 0, False
        raw = self.safe_raw_obs()
        r_states = Rotation.from_rotvec(np.asarray(self.p._last_obs["states"][3:6], dtype=np.float64))
        r_quat = Rotation.from_quat(np.asarray(raw["robot0_eef_quat"], dtype=np.float64))
        dev = float(np.degrees((r_states.inv() * r_quat).magnitude()))
        self.rot_from_states, self.rot_dev_deg = dev < ROT_CHECK_DEG, dev
        self._rot_cache = (self.env_steps, r_quat)  # fallback eef_rot: one raw_obs read per env step, not per call
        if not self.rot_from_states:                # python log only: Robot holds no Receipts; the executor's receipt
            logger.warning("Robot: states[3:6] differ from robot0_eef_quat by %.2f deg; eef_rot reads raw_obs", dev)
        self.home_pos = self.eef_pos.copy()
        self.home_q = np.asarray(raw["robot0_joint_pos"], dtype=np.float64).copy() if "robot0_joint_pos" in raw else None
        self.home_rot = r_states if self.rot_from_states else r_quat
        self.robot_base = self.home_pos - np.asarray(config.ROBOT_HOME_IN_BASE, dtype=np.float64)
        self.fk_ok = self._fk_check(raw)
        if video is not None:
            self.add_step_hook(video.on_step)

    def _fk_check(self, raw: dict) -> bool:
        if "robot0_joint_pos" not in raw:
            return False
        pts = np.asarray(geometry.panda_link_points(np.asarray(raw["robot0_joint_pos"], dtype=np.float64), self.robot_base))
        axis = pts[-1] - pts[-2]                    # flange = link-7 frame + 0.107 m along its z: the tool axis
        tool = pts[-1] + FK_TOOL_M * axis / np.linalg.norm(axis)
        return bool(np.linalg.norm(tool - np.asarray(raw["robot0_eef_pos"], dtype=np.float64)) < FK_TOL_M)

    # ---- proprioception (no RPC)
    @property
    def eef_pos(self) -> np.ndarray:
        """Grip-site position, primitives._last_obs_eef_pos (no RPC)."""
        return np.asarray(self.p._last_obs_eef_pos, dtype=np.float64)

    @property
    def eef_rot(self) -> Rotation:
        """Rotation.from_rotvec(_last_obs["states"][3:6]); if the construction check failed, robot0_eef_quat of a
        safe_raw_obs() read, cached per env step (the sim does not move between steps; servo reads eef_rot twice a step)."""
        if self.rot_from_states:
            return Rotation.from_rotvec(np.asarray(self.p._last_obs["states"][3:6], dtype=np.float64))
        if self._rot_cache[0] != self.env_steps:
            self._rot_cache = (self.env_steps,
                               Rotation.from_quat(np.asarray(self.safe_raw_obs()["robot0_eef_quat"], dtype=np.float64)))
        return self._rot_cache[1]

    @property
    def gripper_width(self) -> float:
        """Finger separation, primitives._last_obs_gripper (no RPC)."""
        return float(self.p._last_obs_gripper)

    def _joint(self, i: int) -> float | None:
        """Joint i angle (rad, proprioception); None without a reading."""
        try:
            return float(np.asarray(self.safe_raw_obs()["robot0_joint_pos"], dtype=np.float64)[i])
        except (KeyError, IndexError, *_RPC_ERRORS):
            return None

    @property
    def joints(self) -> np.ndarray | None:
        """The 7 joint angles (rad, proprioception); None without a reading."""
        try:
            return np.array(self.safe_raw_obs()["robot0_joint_pos"], dtype=np.float64)
        except (KeyError, *_RPC_ERRORS):
            return None

    @property
    def elbow(self) -> float | None:
        return self._joint(3)

    @property
    def wrist_joint(self) -> float | None:
        return self._joint(6)

    @property
    def done(self) -> bool:
        """env.terminated or env.truncated or env_steps >= step_cap."""
        return bool(self.env.terminated or self.env.truncated or self.env_steps >= self.step_cap)

    @property
    def terminated(self) -> bool:
        """The env's episode-done flag (env.terminated)."""
        return bool(self.env.terminated)

    # ---- stepping: the only callers of primitives._step_env and env.chunk_step
    def step(self, action: np.ndarray) -> bool:
        """One env step: False and no RPC when done; else primitives._step_env(action) after the guard (`_guard_open`: a
        gripper-open command of a holding hand outside motion.release is sent as a[6] = 0), env_steps += 1, hooks("step")."""
        if self.done:
            return False
        a = self._guard_open(np.asarray(action, dtype=np.float32).reshape(7))
        try:
            self.p._step_env(a)
        except _RPC_ERRORS as e:                    # a step is not idempotent: never retried
            raise EnvRPCError(f"env.step: {e}") from e
        self.env_steps += 1
        self._after(float(a[6]))
        self._call_hooks("step", self.p._last_obs)
        return True

    def vla_chunk(self, label: str) -> np.ndarray | None:
        """One VLA chunk for `label` (None when done): predict with options={"mode": "eval"}, assert (T, 7) (else
        EnvRPCError), chunk_step, set_obs(last obs), env_steps += T, hooks("chunk"); returns the executed actions.
        Not filtered by the guard: a VLA run is the place / grasp / fixture contract of its method (the policy opens the
        hand itself in a place or a fixture operation; skill.py judges "released"), and edited actions would leave the
        trained distribution."""
        if self.done:
            return None
        obs = dict(self.p._last_obs)                # as tools._vlm_chunk, without touching _last_obs itself
        obs["task_descriptions"] = label
        obs.setdefault("extra_view_images", None)
        actions = np.asarray(self.p.model.predict(obs, options={"mode": "eval"}))
        if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) == 0:   # never reshape
            raise EnvRPCError(f"vla chunk shape {actions.shape}")
        all_frames = self.video is not None and getattr(self.video, "mode", None) == "full"
        try:
            out = self.env.chunk_step(actions, return_all_frames=all_frames)[0]
        except _RPC_ERRORS as e:
            raise EnvRPCError(f"env.chunk_step: {e}") from e
        frames = list(out) if isinstance(out, (list, tuple)) else [out]
        self.p.set_obs(frames[-1])
        self.env_steps += len(actions)
        self._refusing = False                      # a VLA chunk ends a run of refused scripted steps
        self._after(float(actions[-1, 6]))
        for f in frames:                            # full video: every frame of the chunk in order, else the last one
            self._call_hooks("chunk", f)
        return actions

    def _holding(self) -> str | None:
        """Why an opening now would let go of something: "held" (held_fn: the registry holds an instance) or "blocked"
        (HandState.blocked of an unregistered hold: empty_w(None) < width < OPEN_W, within STABLE_W of the previous width);
        None when the fingers are open (width >= OPEN_W: nothing can be held) or already opening (a release under way, e.g.
        the end of a VLA place before the registry hears of it)."""
        w = self.gripper_width
        prev = self.width_hist[-2] if len(self.width_hist) >= 2 else w
        if w >= config.OPEN_W or w - prev > config.STABLE_W:
            return None
        if self.held_fn is not None and self.held_fn():
            return "held"
        if w > config.empty_w(None) and abs(w - prev) <= config.STABLE_W:
            return "blocked"
        return None

    def _guard_open(self, a: np.ndarray) -> np.ndarray:
        """A gripper-open command (a[6] < 0) while the gripper was last commanded shut and the hand holds something
        (`_holding`) is refused outside motion.release (release_reason None): sent as a[6] = 0, which holds the finger target
        [api] (the arm motion itself runs). Counted in open_refused; on_open_refused (and one python logging warning)
        once per run of refused steps. An empty shut fist (a missed grasp) opens as commanded."""
        why = self._holding() if a[6] < 0 and self.gripper_cmd > 0 and self.release_reason is None else None
        if why is None:
            self._refusing = False
            return a
        info = {"why": why, "width": round(self.gripper_width, 4), "a6": float(a[6])}
        a = a.copy()
        a[6] = 0.0
        self.open_refused += 1
        if not self._refusing:
            self._refusing = True
            logger.warning("Robot: gripper-open command refused (%s, width %.4f)", why, info["width"])
            if self.on_open_refused is not None:
                self.on_open_refused(info)
        return a

    def _after(self, grip: float) -> None:
        if grip != 0:                               # a[6] acts by its sign; 0 holds the finger target [api]
            self.gripper_cmd = 1.0 if grip > 0 else -1.0
        self.width_hist.append(self.gripper_width)

    def _call_hooks(self, kind: str, obs: dict) -> None:
        for fn in self._hooks:
            fn(kind, obs)

    # ---- observations and renders
    def _rpc(self, name: str, fn, *args, **kw):
        """A read-only env RPC, retried once on a transport failure, then EnvRPCError."""
        try:
            return fn(*args, **kw)
        except _RPC_ERRORS:
            try:
                return fn(*args, **kw)
            except _RPC_ERRORS as e:
                raise EnvRPCError(f"env.{name}: {e}") from e

    def safe_raw_obs(self) -> dict:
        """One raw_obs RPC with the keys filtered to SAFE_RAW_KEYS."""
        raw = self._rpc("raw_obs", self.env.raw_obs)
        return {k: raw[k] for k in SAFE_RAW_KEYS if k in raw}

    def render(self, camera: Camera, res: int) -> tuple[np.ndarray, np.ndarray, dict]:
        """(rgb_natural, depth_metric, meta) of a res x res render, both flipped to natural ([::-1]); retries once on an RPC
        timeout, then raises EnvRPCError."""
        # imported here so that `import robot` stays light
        from robots.libero import tools

        cam, res = Camera(camera), int(res)
        rgb, d = self._rpc("render_camera", self.env.render_camera, cam.value, res, res, depth=True)
        meta = self.camera_meta(cam, res)
        rgb_nat = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[::-1])
        depth = np.ascontiguousarray(tools._metric_depth(d, meta)[::-1])
        return rgb_nat, depth, meta

    def camera_meta(self, camera: Camera, res: int) -> dict:
        """Camera K / extrinsic meta; cached for AGENT (static), fetched per call for WRIST."""
        cam, res = Camera(camera), int(res)
        if cam is Camera.AGENT and res in self._meta_cache:
            return self._meta_cache[res]
        meta = self._rpc("get_camera_meta", self.env.get_camera_meta, cam.value, res, res)
        if meta is None:
            raise EnvRPCError(f"env.get_camera_meta: no meta for {cam.value} at {res} px")
        if cam is Camera.AGENT:
            self._meta_cache[res] = meta
        return meta

    def add_step_hook(self, fn) -> None:
        """Register fn(kind: "step" | "chunk", obs: dict), called after every step / chunk."""
        if fn not in self._hooks:                   # the video hook may be registered here and again by its owner
            self._hooks.append(fn)
