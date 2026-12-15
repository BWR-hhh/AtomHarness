"""Perception: looks (renders and cheap raw_obs looks), SAM3 point masks,
class-agnostic proposals, measurements (origin = the measured BOTTOM CENTRE; sizes only from MEASURED priors,
data/classes.json, or the instance's own measurements; no CAD class geometry), the scan, the red count, and the
The blob / handle / scene functions are pure functions of arrays.

Geometry comes only from natural images and their depth; never the policy image. No simulator truth, no Receipts,
no registry writes: measurements and masks are returned to the caller.
"""
from __future__ import annotations

import collections
import dataclasses
import functools
import io
import json
import logging
import math
import time
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from robots.libero.atomharness import config, geometry, motion
from robots.libero.atomharness.schema import (Camera, Instance, Look, Mask, Measurement, Proposal, RedCount, Sam3Like,
                                     ScanItem, ScanResult, Tri)

if TYPE_CHECKING:
    from robots.libero.atomharness.log import ArtifactWriter
    from robots.libero.atomharness.registry import Registry
    from robots.libero.atomharness.robot import Robot

logger = logging.getLogger(__name__)    # python log only (run.py: INFO -> python.log): the scan fate log


# ---------------------------------------------------------------------------------------------------- class priors
# no CAD class geometry. The only class knowledge perception reads is the MEASURED category prior of
# data/classes.json (built from our own perception on training layouts). An object's origin is
# its measured BOTTOM CENTRE (body centre xy, bottom z); there is no CAD body origin and no class origin offset.
CLASSES_FILE = "classes.json"


@dataclasses.dataclass(frozen=True)
class ClassPrior:
    """Measured category prior of one class (classes.json "classes"[key]) or of one instance (Registry.size_model:
    source "instance", size = the instance's own measured extents + height). Perception duck-reads .key, .size,
    .symmetric_yaw and .shape only; size None = no size prior (live measurement only)."""
    key: str
    kind: str = "movable"                               # "movable" | "fixture"
    description: str = ""
    shape: str = "other"                                # bowl|plate|mug|can|box|bottle|pot|pan|book|other
    size: tuple[float, float, float] | None = None      # median measured extents (l >= w, h), m
    size_p10: tuple[float, float, float] | None = None
    size_p90: tuple[float, float, float] | None = None
    symmetric_yaw: bool = False
    grip_width: tuple[float, float, float] | None = None   # (p5, median, p95) demo gripper width at close (proprio)
    n: int = 0
    source: str = "classes"                          # "classes" | "instance"


def _tup(v, n: int = 3):
    if v is None:
        return None
    try:
        t = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        return None
    return t if len(t) == n and all(math.isfinite(x) and x > 0 for x in t) else None


@functools.lru_cache(maxsize=None)
def _classes_file() -> dict | None:
    """PLACEHOLDER-AWARE LOADER: data/classes.json, or None while group D has not written it (then every caller falls
    back to live measurement: no class size anywhere). A malformed file is an error, not a silent fallback."""
    p = config.DATA_DIR / CLASSES_FILE
    if not p.exists():
        return None
    with open(p) as f:
        d = json.load(f)
    if not isinstance(d, dict) or not isinstance(d.get("classes"), dict):
        raise ValueError(f"{CLASSES_FILE}: expected an object with a 'classes' object")
    return d


@functools.lru_cache(maxsize=None)
def class_priors() -> dict[str, ClassPrior]:
    """All measured class priors ({} while classes.json is absent)."""
    d = _classes_file()
    if d is None:
        return {}
    out = {}
    for key, c in d["classes"].items():
        if not isinstance(c, dict):
            continue
        gw = _tup(c.get("grip_width"))
        out[key] = ClassPrior(key=key, kind=str(c.get("kind", "movable")), description=str(c.get("description", "")),
                              shape=str(c.get("shape", "other")), size=_tup(c.get("size")),
                              size_p10=_tup(c.get("size_p10")), size_p90=_tup(c.get("size_p90")),
                              symmetric_yaw=bool(c.get("symmetric_yaw", False)), grip_width=gw, n=int(c.get("n", 0) or 0))
    return out


def class_prior(cls: str | None) -> ClassPrior | None:
    """The measured prior of class key `cls`, None when unknown / absent (live measurement only)."""
    if not cls:
        return None
    return class_priors().get(str(cls))


def sized(cls) -> "ClassPrior | None":
    """`cls` when it carries a usable size prior (3 positive extents), else None: every size-dependent branch of this
    module runs only on a sized prior; the class-agnostic branch otherwise."""
    if cls is None:
        return None
    s = getattr(cls, "size", None)
    return cls if _tup(s) is not None else None

_ABOVE_SEE = 0.15           # [dd] look_from_above: closer than this over the target's top the wrist sees only a part of it
_EXCL_R = 0.015             # 1.5 cm exclusion around `exclude` points (3-D in measure, xy in red_count)
# robot mask [dd]: the geometry defaults (r_link 0.07, r_eef 0.10) left the hand ends (y +-0.10 m, up to 0.16 m from the
# grip site) and the base housings / mount plate as proposals in recorded agent looks; measured
# there: r_link 0.10, r_eef 0.15, a column of 0.17 m around the base up to base_z + 0.45 and the 0.25 m mount plate remove
# them, and no object or fixture of the 80 layouts comes that close to the base
_R_LINK, _R_EEF = 0.10, 0.15
_PEDESTAL = (0.17, 0.45)    # xy radius around the base, height above base_z
_MOUNT = (0.25, 0.01)
_FINGER_BELOW = 0.02        # robot0_eef_pos is the grip site; recorded looks show no robot point > 0.009 m below it, so a
                            # point > 0.02 m under it and within _R_EEF is the scene (a held object, the object below)
# finger model [dd], measured in the eef frame (x, y = finger axis, z = approach) on 97 recorded agent looks
# whose hand sphere holds no scene point (open width 0.079-0.080): the hand's lower face lies 0.030-0.035 m behind the grip
# site; in front of it only the two fingers: |x| <= 0.011, |y| from width/2 - 0.001 to width/2 + 0.025, up to 0.0095 m
# beyond the grip site. In that band (approach > -_PALM, inside _R_EEF) a point is the robot only inside a pad box (margins
# 2-5 mm) at the finger separation of the look: a held or just-released object between / below the fingers stays
_PALM = 0.03
_PAD_X, _PAD_IN, _PAD_OUT, _PAD_TIP = 0.014, 0.004, 0.030, 0.014
_CAPSULE_R = 0.10           # fk_ok False -> polyline [base + (0, 0, 0.333), eef] with r_link 0.10 (the base
                            # segment added: the pedestal stands in the proposal band in the kitchen scenes)
_RED_R = 0.07               # [dd] red_count disc radius when no measured burner radius is given (generic hob burner)
_UNKNOWN_H = 0.15           # class unknown -> height 0.15, clip radius 0.15
_UNKNOWN_TRIES = (0.04, 0.10, _UNKNOWN_H)   # [dd] no size prior: predicted top heights tried for the prompt pixel
_LOW_FIT = 0.5              # [dd] a class-rule measurement lower than this x the class's smallest dimension (the
                            # lowest any resting pose of the class stands, lying included) is not the object (= the height
                            # part of methods._DROP_FIT): a plate (1.7 cm) read where a bowl (5.3 cm) was predicted
_SCAN_GATE = 0.30           # [dd] class-agnostic xy gate of the scan: the 0.30 x 0.30 m mask limit
_SCAN_MAX = 18              # [dd]: at most 18 instances
_LARGE = 0.15               # [dd]: > 0.15 m extent or tall -> `large`
_RESIDUAL_PX = 200          # [dd] uncovered blob pixels (full resolution, after a 3x3 opening) prompted again in the scan
_RESIDUAL_MAX = 3           # [dd] residual prompts per proposal blob
_RESIDUAL_MIN_W = 0.02      # [dd] a residual detection narrower than this is a sliver of something hidden: no item
_ABOVE_RES = 512            # look_from_above: wrist 512
_LEGEND = "robot at top; image right = robot's left (+y); image bottom = toward camera (+x)"
# measure_held: the in-hand mask must be the WHOLE held object (class sizes / the finger model only):
HELD_R = 0.12               # in-hand crop around the eef (xy), widened to the held object's own reach (_held_radius)
_HELD_SUPPORT_GAP = 0.02    # mask points more than this below the believed bottom (eef_z - hang) are the support underneath
                            # (a white mug's mask merged the white plate 5 cm below it at the set_down pre-descent pose)
_HELD_BOTTOM_DROP = 0.02    # a whole mask's bottom lies more than this below the grip site (_FINGER_BELOW: no robot point
                            # lies that low; a cap / gable-top mask next to the fingers ends ~1 cm below it) ...
_HELD_SPAN_FRAC = 0.5       # ... and its points span at least this x the class height (the visible part below the palm)
_HELD_WHOLE_MIN_H = 0.08    # both tests only for a class TALLER than this. Geometry:
                            # a top grasp stops with the palm on the object's top, the grip site _PALM + 0.005 = 0.035 under
                            # it, so the least real hang is h - 0.035; it stays above _HELD_BOTTOM_DROP for every class
                            # with h > 0.055, and no class lies in (0.055, 0.08] (bowls 0.053, ramekin 0.043; cans 0.083+):
                            # bowls held at the rim (hang 0.018-0.022) and the short boxes keep the old refresh
_HELD_HANG_JUMP = 0.03      # |eef_z - bottom - believed hang| above this: not the held object (the believed hang is kept)


class Perception:
    """Looks, point masks, proposals and measurements over one Robot and one SAM3 client.
    Keeps at most `keep_looks` looks in an LRU and its own render / look-travel counters."""

    table_z: float | None           # set by scan()
    scene_top: float | None
    safe_z: float                   # min(max(scene_top + 0.08, table_z + 0.15), home_z + 0.12) [api]

    def __init__(self, robot: Robot, sam3: Sam3Like, art: "ArtifactWriter", *, keep_looks: int = 6, trace_level: str = "std"):
        """`sam3`: point-prompt segmenter (Sam3Like); `art`: writer of persisted looks; `trace_level` "std" persists
        PNGs, "full" PNG + float16 world npz [api]."""
        self.robot, self.sam3, self.art = robot, sam3, art
        self.keep_looks, self.trace_level = max(1, int(keep_looks)), trace_level
        self.table_z = self.scene_top = None
        self.safe_z = float(robot.home_pos[2])      # provisional until the scan: the home height is clear of the scene
        self._looks: collections.OrderedDict[int, Look] = collections.OrderedDict()
        self._links: dict[int, tuple[np.ndarray, float]] = {}   # look_id -> (robot polyline at capture, r_link)
        self._hands: dict[int, tuple[np.ndarray, float]] = {}   # look_id -> (eef rotation, finger separation) at capture
        self._next_id = 0
        self.retry_s = 2.0                          # SAM3 RPC error -> one retry after 2 s
        self._stats = {"renders": 0, "render_wall_s": 0.0, "cache_hits": 0, "cheap_looks": 0, "look_travel_steps": 0,
                       "look_travel_wall_s": 0.0, "sam3_calls": 0, "sam3_errors": 0}

    # ------------------------------------------------------------------------------------------------------------ looks

    def look(self, camera: Camera, res: int = 1024, *, purpose: str, persist: bool = False) -> Look:
        """Render `camera` at `res` -> Look with a float32 world map (NaN where non-finite, all-zero or outside WORKSPACE).
        Returns the LRU look of the same (camera, res) while env_step == robot.env_steps (config.LOOK_CACHE)."""
        cam, res = Camera(camera), int(res)
        lk = self._cached(cam, res, cheap=False)
        if lk is None:
            t0 = time.time()
            rgb, depth, meta = self.robot.render(cam, res)
            self._stats["renders"] += 1
            self._stats["render_wall_s"] += time.time() - t0
            lk = self._new_look(cam, res, rgb, depth, meta, purpose, cheap=False, joints=None)
        if persist:
            self._persist(lk)
        return lk

    def get_look(self, look_id: int) -> Look | None:
        """The look with this id; None once evicted from the LRU."""
        return self._looks.get(int(look_id))

    def cached_looks(self) -> list[Look]:
        """The full renders still in the LRU, oldest first (not the 256 px per-chunk looks)."""
        return [lk for lk in self._looks.values() if not lk.cheap]

    def persist(self, look_id: int) -> bool:
        """Save the look `look_id` through the persisted-look path of the scan looks: looks/<id>_<camera>_<res>_<purpose>
        PNG, plus the float16 world npz at trace "full" [api] (the executor saves its dedicated fixture-fit
        looks at trace std). True when its PNG is saved (now or before); False once the look left the LRU, without
        an artifact writer, or when the writer saved nothing."""
        lk = self.get_look(look_id)
        if lk is None:
            return False
        self._persist(lk)
        return "png" in lk.saved

    def cheap_look(self, camera: Camera = Camera.AGENT, *, purpose: str) -> Look:
        """256 px look from robot.safe_raw_obs() image + depth of `camera`, flipped to natural, metric depth -> world, same
        NaN rules; no render. Every per-chunk check uses it, never obs["main_images"]."""
        from robots.libero import tools             # read-only; imported here so that importing perception stays light
        cam = Camera(camera)
        lk = self._cached(cam, 256, cheap=True)
        if lk is not None:
            return lk
        raw = self.robot.safe_raw_obs()
        meta = self.robot.camera_meta(cam, 256)
        rgb = np.ascontiguousarray(np.asarray(raw[f"{cam.value}_image"], dtype=np.uint8)[::-1])
        depth = np.ascontiguousarray(tools._metric_depth(np.asarray(raw[f"{cam.value}_depth"])[::-1], meta))
        self._stats["cheap_looks"] += 1
        return self._new_look(cam, 256, rgb, depth, meta, purpose, cheap=True, joints=raw.get("robot0_joint_pos"))

    def _cached(self, cam: Camera, res: int, *, cheap: bool) -> Look | None:
        if not config.LOOK_CACHE:
            return None
        for lk in reversed(self._looks.values()):   # nothing moved since: the same image (receipt-free)
            if lk.camera is cam and lk.res == res and lk.cheap == cheap and lk.env_step == self.robot.env_steps:
                self._looks.move_to_end(lk.look_id)
                self._stats["cache_hits"] += 1
                return lk
        return None

    def _new_look(self, cam, res, rgb, depth, meta, purpose, *, cheap, joints) -> Look:
        lk = Look(self._next_id, cam, res, int(self.robot.env_steps), np.asarray(rgb, dtype=np.uint8), _world_map(depth, meta),
                  np.array(meta["intrinsic_K"], dtype=np.float64), np.array(meta["extrinsic_cam2world"], dtype=np.float64),
                  np.array(self.robot.eef_pos, dtype=np.float64), purpose, cheap)
        self._next_id += 1
        self._links[lk.look_id] = self._robot_polyline(joints)
        hand = self._hand_pose()
        if hand is not None:
            self._hands[lk.look_id] = hand
        self._looks[lk.look_id] = lk
        while len(self._looks) > self.keep_looks:   # at most keep_looks looks referenced here
            self._looks.popitem(last=False)
        while len(self._links) > 64:                # the polylines (9 x 3) outlive the LRU: scan looks are measured later
            self._links.pop(next(iter(self._links)))
        while len(self._hands) > 64:
            self._hands.pop(next(iter(self._hands)))
        return lk

    def _hand_pose(self) -> tuple[np.ndarray, float] | None:
        """(eef rotation matrix, finger separation) now, for the finger model of _robot_mask; None if unreadable."""
        try:
            R = np.asarray(self.robot.eef_rot.as_matrix(), dtype=np.float64)
            w = float(self.robot.gripper_width)
        except Exception:  # noqa: BLE001  (no pose: _robot_mask keeps the world-z rule for this look)
            return None
        return (R, w) if R.shape == (3, 3) and np.isfinite(R).all() and math.isfinite(w) else None

    def _robot_polyline(self, joints) -> tuple[np.ndarray, float]:
        """Robot polyline at capture time: the FK link points, else the shoulder-eef capsule."""
        if getattr(self.robot, "fk_ok", False):
            try:
                if joints is None:
                    joints = self.robot.safe_raw_obs().get("robot0_joint_pos")
                if joints is not None:
                    return geometry.panda_link_points(np.asarray(joints, dtype=np.float64), self.robot.robot_base), _R_LINK
            except Exception:  # noqa: BLE001  (a failed joint read only weakens the mask: capsule fallback)
                pass
        return _capsule(self.robot.robot_base, self.robot.eef_pos), _CAPSULE_R

    def _persist(self, lk: Look) -> None:
        if self.art is None or "png" in lk.saved:
            return
        name = f"looks/{lk.look_id:03d}_{lk.camera.value}_{lk.res}_{lk.purpose}"
        p = self.art.save_png(name, lk.rgb)
        if p:
            lk.saved["png"] = p
        if self.trace_level == "full":
            q = self.art.save_npz16(name + "_world", lk.world)
            if q:
                lk.saved["world"] = q

    def _robot_mask(self, lk: Look, pts: np.ndarray) -> np.ndarray:
        """Robot points of `pts` (..., 3) in look `lk`: the polyline captured with the look (FK links or capsule) and the hand
        sphere; a point more than _FINGER_BELOW under the grip site is never the robot (held objects, the scene below). With
        the hand pose of the look known, the part of the sphere in front of the palm (approach > -_PALM) is the robot
        only inside the two finger pad boxes at the look's finger separation: an object between or just below the fingers
        (held, or released at the place pose) is kept."""
        link, r_link = self._links.get(lk.look_id) or (_capsule(self.robot.robot_base, lk.eef_pos), _CAPSULE_R)
        m = geometry.robot_mask_points(pts, link, lk.eef_pos, r_link=r_link, r_eef=_R_EEF)
        p, b, e = np.asarray(pts), np.asarray(self.robot.robot_base, dtype=np.float64), np.asarray(lk.eef_pos, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            rb = np.hypot(p[..., 0] - b[0], p[..., 1] - b[1])
            m |= ((rb <= _PEDESTAL[0]) & (p[..., 2] <= b[2] + _PEDESTAL[1])) | ((rb <= _MOUNT[0]) & (p[..., 2] <= b[2] + _MOUNT[1]))
            d = p - e
            near = (d ** 2).sum(-1) <= _R_EEF ** 2
            under = (p[..., 2] < e[2] - _FINGER_BELOW) & near
            hand = self._hands.get(lk.look_id)
            if hand is None:                        # pose unknown (a look made elsewhere): the world-z rule only
                return m & ~under
            R, width = hand
            s = d @ R[:, 2]                         # along the approach axis, + beyond the grip site
            band = near & (s > -_PALM)
            fy = np.abs(d @ R[:, 1])
            pad = (band & (np.abs(d @ R[:, 0]) <= _PAD_X) & (fy >= 0.5 * width - _PAD_IN) & (fy <= 0.5 * width + _PAD_OUT)
                   & (s <= _PAD_TIP))
        return (m & ~under & ~band) | pad

    # ------------------------------------------------------------------------------------------------------------ motion

    def _counted(self, fn, *a, **kw):
        """Run a look-travel motion, billing its env steps and wall time to the look-travel counters."""
        s0, t0 = self.robot.env_steps, time.time()
        try:
            return fn(*a, **kw)
        finally:
            self._stats["look_travel_steps"] += self.robot.env_steps - s0
            self._stats["look_travel_wall_s"] += time.time() - t0

    def _fist(self) -> bool:
        """The gripper was last commanded shut (Robot.gripper_cmd > 0, HandState.cmd): a not-holding look travel (gripper
        -1) would open it on whatever it holds."""
        return float(getattr(self.robot, "gripper_cmd", -1.0)) > 0

    def look_from_above(self, xy, z_target_top: float, *, purpose: str, height: float | None = None,
                        holding: bool = False, carry_z: float | None = None) -> Look | None:
        """Wrist look from `height` (default clip(home_z + 0.15 - z_target_top, 0.10, 0.30)) above `xy`, tilt 0 at the
        current yaw. None when holding with tilt > 15 deg or the pose is not reached (err > 0.02): the caller takes
        an agent 1024 look. A closed hand (robot.gripper_cmd > 0) with `holding` False never moves (the not-holding
        travel commands the gripper open): None."""
        if not holding and self._fist():
            return None
        home_z = float(self.robot.home_pos[2])
        if height is None:
            height = float(np.clip(home_z + 0.15 - float(z_target_top), 0.10, 0.30))
        R = self.robot.eef_rot.as_matrix()
        if holding and geometry.tilt_of(R) > math.radians(15.0):
            return None                             # a tilted grasp is not re-oriented for a wrist look
        rot = geometry.rot_from_tilt_yaw_az(0.0, geometry.yaw_of(R), None)
        # a look from higher than the arm reaches straightens the elbow, and no motion gets it out of that pose
        reach = geometry.z_at_stretch(xy, self.robot.robot_base, config.REACH_STRETCH)
        if reach < float(z_target_top) + _ABOVE_SEE:          # no pose from which the wrist sees it: the caller's agent look
            config.rule("look_skip", reach=round(reach, 3), top=round(float(z_target_top), 3))
            return None
        z = min(float(z_target_top) + height, reach)
        if z < float(z_target_top) + height - 1e-3:
            config.rule("look", want=round(float(z_target_top) + height, 3), z=round(z, 3))
        target = np.array([float(xy[0]), float(xy[1]), z])
        grip = 1.0 if holding else -1.0
        safe = float(carry_z) if holding and carry_z is not None else self.safe_z

        def go():
            motion.travel(self.robot, target, rot=rot, holding=holding, safe_z=safe)
            if _ori_err_deg(self.robot.eef_rot, rot) > 3.0:   # orient, then the final servo: the camera looks straight down
                motion.orient(self.robot, rot, gripper=grip)
                motion.servo(self.robot, target, rot=rot, gripper=grip,
                             vmax=config.HOLD_STEP if holding else config.FREE_STEP)
        self._counted(go)
        if self.robot.done or float(np.linalg.norm(self.robot.eef_pos - target)) > 0.02:
            return None
        return self.look(Camera.WRIST, _ABOVE_RES, purpose=purpose)

    def look_toward(self, target, from_dir, *, purpose: str, dist: float = 0.30, elevation_deg: float = 40.0,
                    res: int = _ABOVE_RES) -> Look | None:
        """OBLIQUE wrist look at `target` (world xyz) from the side `from_dir` (xy unit, the camera's side, e.g. a fixture's
        measured front normal): the hand `dist` from the target at `elevation_deg` above the horizontal, the approach (=
        camera) axis tilted to point at the target, heading along the view direction (a vertical face, its
        handles and an open door are seen at a grazing angle from above). Never with a closed hand (no motion); None
        when the pose is not reached (position error > 0.03 m or orientation error > 10 deg): the caller falls back."""
        if self._fist():
            return None
        n = np.asarray(from_dir, dtype=np.float64).reshape(-1)[:2]
        if not np.isfinite(n).all() or float(np.linalg.norm(n)) < 1e-6:
            return None
        n = n / float(np.linalg.norm(n))
        el = math.radians(float(np.clip(elevation_deg, 15.0, 80.0)))
        t = np.asarray(target, dtype=np.float64).reshape(3)
        cam = t + float(dist) * np.r_[math.cos(el) * n, math.sin(el)]
        az = math.atan2(-n[1], -n[0])
        rot = geometry.rot_from_tilt_yaw_az(math.pi / 2 - el, az, az)

        def go():
            motion.travel(self.robot, cam, rot=rot, holding=False, safe_z=max(self.safe_z, float(cam[2])))
            if _ori_err_deg(self.robot.eef_rot, rot) > 3.0:
                motion.orient(self.robot, rot, gripper=-1.0)
                motion.servo(self.robot, cam, rot=rot, gripper=-1.0, vmax=config.FREE_STEP)
        self._counted(go)
        if (self.robot.done or float(np.linalg.norm(self.robot.eef_pos - cam)) > 0.03
                or _ori_err_deg(self.robot.eef_rot, rot) > 10.0):
            return None
        return self.look(Camera.WRIST, int(res), purpose=purpose)

    def park_arm_if_occluding(self, points_w: np.ndarray, *, holding_iid: int | None = None, carry_z: float | None = None) -> bool:
        """Eef within 0.25 m (xy) of a point of interest and below table_z + 0.35 -> travel to (home_x, home_y,
        safe_z), holding at `carry_z`. True if the arm moved. A closed hand (robot.gripper_cmd > 0) without `holding_iid`
        never moves (the not-holding travel commands the gripper open): False."""
        p = np.asarray(points_w, dtype=np.float64)
        if p.size == 0 or (holding_iid is None and self._fist()):
            return False
        p = p.reshape(-1, p.shape[-1])[:, :2]
        p = p[np.isfinite(p).all(1)]
        eef = self.robot.eef_pos
        tz = self.table_z if self.table_z is not None else float(self.robot.home_pos[2]) - 0.27   # [api] before the scan
        if not len(p) or eef[2] >= tz + 0.35 or float(np.min(np.linalg.norm(p - eef[:2], axis=1))) >= 0.25:
            return False
        holding = holding_iid is not None
        z = float(carry_z) if holding and carry_z is not None else self.safe_z
        home = self.robot.home_pos
        self._counted(motion.travel, self.robot, np.array([home[0], home[1], z]), holding=holding, safe_z=z)
        return True

    # ------------------------------------------------------------------------------------------------------- masks, pixels

    def point_mask(self, look: Look, rc: tuple[int, int], *, min_score: float = 0.0) -> Mask | None:
        """sam3.segment(rgb, point=[row, col], min_score=min_score) on the look's natural RGB; not found or empty -> None.
        SAM3 RPC errors: one retry after 2 s, then None."""
        H, W = look.rgb.shape[:2]
        r, c = int(np.clip(int(rc[0]), 0, H - 1)), int(np.clip(int(rc[1]), 0, W - 1))
        res = None
        for attempt in range(2):
            self._stats["sam3_calls"] += 1
            try:
                res = self.sam3.segment(look.rgb, point=[r, c], min_score=float(min_score))
                break
            except (ValueError, TypeError, KeyError):
                raise                               # argument / harness bugs, not RPC errors
            except Exception:  # noqa: BLE001  (RPC / transport failure: retry once, then no mask -> UNKNOWN downstream)
                self._stats["sam3_errors"] += 1
                if attempt == 0 and self.retry_s > 0:
                    time.sleep(self.retry_s)
        if res is None or not getattr(res, "found", False) or getattr(res, "mask", None) is None:
            return None
        m = np.asarray(res.mask, dtype=bool)
        if m.shape != (H, W) or not m.any():
            return None
        return Mask(look.look_id, m, float(res.score or 0.0), int(m.sum()), (r, c))

    def nearest_pixel(self, look: Look, top_xyz, *, height: float, max_xy: float = 0.04) -> tuple[int, int] | None:
        """Around the projection of the predicted visible top centre `top_xyz`, the valid pixel nearest in xy whose z lies in
        [top_z - height - 0.01, top_z + 0.03]; None if that xy distance > `max_xy` (an xy gate, never 3-D)."""
        return _nearest(look, top_xyz, height=height, max_xy=max_xy)

    # ------------------------------------------------------------------------------------------------------------ proposals

    def _table_z_of(self, look: Look) -> float:
        if self.table_z is not None:
            return float(self.table_z)
        z = look.world[..., 2]
        lv = geometry.flat_level(z[np.isfinite(z)], upper_frac=1.0)   # before the scan: the look's dominant level
        if lv is None:
            raise ValueError("proposals: no table level (no valid depth)")
        return float(lv)

    def proposals(self, look: Look, *, min_h: float = 0.008, max_n: int = 12) -> list[Proposal]:
        """Class-agnostic proposals, robot points removed: level 1 = components between table_z + min_h and table_z + 0.40
        in WORKSPACE; level 2 = parts above a blob's flat level + 0.015 and two-level splits. Largest first."""
        return [p for p, _base, _edge in self._proposals(look, min_h=min_h, max_n=max_n)]

    def _proposals(self, look: Look, *, min_h: float, max_n: int, pixels: bool = False, log: str | None = None
                   ) -> list[tuple]:
        """(Proposal, base level z, touches the image border) triples; the base level is the support level of a level-2
        proposal (table_z for level 1). `pixels`: 4-tuples with the blob's pixels (rows, cols, down) at full resolution
        (the scan re-prompts the part no mask covered). `log` (the scan fate log tag): the proposals beyond `max_n` are
        logged at INFO."""
        tz = self._table_z_of(look)
        down = 2 if look.res >= 512 else 1          # down=2 at 512 / 1024
        w = look.world[::down, ::down].astype(np.float64)
        z = w[..., 2]
        with np.errstate(invalid="ignore"):
            band = np.isfinite(z) & (z > tz + min_h) & (z < tz + 0.40)
        ii = np.nonzero(band)
        rob = self._robot_mask(look, w[ii])
        band[ii[0][rob], ii[1][rob]] = False
        lab, _n = ndimage.label(band, structure=np.ones((3, 3), dtype=int))
        out: list[tuple[Proposal, float, bool]] = []
        H, W = band.shape
        for i, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None:
                continue
            ys, xs = np.nonzero(lab[sl] == i)
            if len(ys) < 12:                        # min_px
                continue
            ys, xs = ys + sl[0].start, xs + sl[1].start
            pts = w[ys, xs]
            edge = bool(sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W)
            split = _split_levels(pts[:, 2], down)
            if split is None:
                parts = [(np.arange(len(ys)), 1, tz, None)]
            else:                                   # two flat levels > 0.015 apart: split at the gap, whatever the extent
                thr, lower, upper = split
                parts = [(k, lvl, base, top) for sel, lvl, base, top in ((pts[:, 2] <= thr, 1, tz, None),
                                                                          (pts[:, 2] > thr, 2, lower, upper))
                         for k in _components(ys, xs, sel, 12)]
            for k, lvl, base, top in parts:
                out.append((self._proposal(look, ys[k], xs[k], pts[k], base, lvl, down), base, edge,
                            (ys[k] * down, xs[k] * down, down)))
                # level 2 inside every part too: a split cabinet's upper part is its top WITH the bowl standing on it.
                # The upper part's flat level is the split's upper level: its z range starts at the gap, so the upper
                # 30% of flat_level would hold only the bowl
                flat = top if top is not None else geometry.flat_level(pts[k, 2])
                if flat is not None:
                    kk = k[pts[k, 2] > flat + 0.015]
                    out += [(self._proposal(look, ys[kk[c]], xs[kk[c]], pts[kk[c]], flat, 2, down), flat, edge,
                             (ys[kk[c]] * down, xs[kk[c]] * down, down))
                            for c in _components(ys[kk], xs[kk], np.ones(len(kk), dtype=bool), 12)]
        out.sort(key=lambda pb: -pb[0].n_px)
        n = max(0, int(max_n))
        if log is not None and len(out) > n:
            logger.info("scan proposals %s: %d beyond max_n %d dropped: %s", log, len(out) - n, n,
                        ", ".join(f"rc={_rc_s((p.row, p.col))} n_px {p.n_px} xyz=({p.xyz[0]:.3f},{p.xyz[1]:.3f},{p.xyz[2]:.3f})"
                                  f" level {p.level}" for p, *_r in out[n:]))
        return [o if pixels else o[:3] for o in out[:n]]

    def _proposal(self, look: Look, ys, xs, pts, base: float, level: int, down: int) -> Proposal:
        my, mx = float(np.median(ys)), float(np.median(xs))
        k = int(np.argmin((ys - my) ** 2 + (xs - mx) ** 2))   # a blob pixel (the median pixel may lie outside a ring)
        lo, hi = np.percentile(pts[:, :2], 2, axis=0), np.percentile(pts[:, :2], 98, axis=0)
        return Proposal(look.look_id, int(ys[k]) * down, int(xs[k]) * down, np.median(pts, axis=0),
                        ((round(float(lo[0]), 4), round(float(hi[0]), 4)), (round(float(lo[1]), 4), round(float(hi[1]), 4))),
                        int(len(ys) * down * down), float(np.percentile(pts[:, 2], 95) - base), int(level))

    # ------------------------------------------------------------------------------------------------------------ measure

    def measure(self, look: Look, pred_origin, cls: ClassPrior | None, *, support_z: float | None = None, gate: float = 0.08,
                exclude: list[np.ndarray] = ()) -> Measurement | None:
        """Measurement of the object whose BOTTOM CENTRE is predicted at `pred_origin` (origin = measured bottom centre;
        `cls` = a measured size prior (ClassPrior, Registry.size_model) or None): nearest_pixel -> point_mask -> gated points
        minus robot and `exclude` points (1.5 cm), depth-component fallback for oversized masks. support_z None -> the
        measured flat level; < 30 points -> None. A point mask flush with its own ring level (a print on
        the object's face) is replaced by the depth component of the face above the next support (_flush_face; the given
        support_z, else table_z), extra["grown"] = "flush_face". In _measure_mask, an agent side bottom of a part
        of a standing object (cap, lid, rim) is no bottom. A height (top_z - bottom_z) below _LOW_FIT x the class's
        smallest dimension disagrees with the class -> None (the flat plate under a missed bowl is no bowl), unless a
        registered instance lies over it (_covered: the 1.5 cm exclusion cut its top, a bowl on a cookie box)."""
        cls = sized(cls)
        po = np.asarray(pred_origin, dtype=np.float64).reshape(3)
        # the visible top = the bottom centre + the height (the prior's measured height, else the unknown-class height)
        h = float(cls.size[2]) if cls is not None else _UNKNOWN_H
        if cls is not None:
            # size-aware gate [dd]: the 0.08 default cut a frying pan body (r ~0.10) or a plate to a disc around the
            # prediction; the mask still bounds the points
            gate = max(float(gate), 0.5 * math.hypot(float(cls.size[0]), float(cls.size[1])) + 0.02)
        ex = _stack(exclude)
        # a pixel of another registered instance is no prompt (its points are excluded anyway); none free -> any pixel
        boxes = _inst_boxes(exclude)
        # no size prior: the height is unknown, so the predicted top is tried low to high [dd] (projecting a 0.15 m top
        # moves the pixel window off a 5 cm object in an oblique agent look); the first pixel ON the object (above the
        # predicted bottom + 5 mm) wins, else the last pixel found
        rc = None
        for hh in ((h,) if cls is not None else _UNKNOWN_TRIES):
            t = po + (0.0, 0.0, hh)
            r1 = (_nearest(look, t, height=hh, skip=boxes) if boxes else None) or self.nearest_pixel(look, t, height=hh)
            if r1 is not None:
                rc = r1
                z1 = float(look.world[r1[0], r1[1], 2])
                if cls is not None or (math.isfinite(z1) and z1 > float(po[2]) + 0.005):
                    break
        if rc is None:
            return None
        m = self.point_mask(look, rc)
        if m is None:
            return None
        # flush face: a print on the object's face is grown to its depth component; the caller's support_z plays
        # the scan's level_z (the next support below the face)
        fw: dict = {}
        m_sup = support_z
        g = self._flush_face(look, m.mask, rc, support_z, level_kind="instance", why=fw)
        mask, kind = m.mask, None
        if g is not None:
            mask, support_z, kind = g
        if fw:                                      # (the text names a given support_z replaced by the table)
            logger.info("measure L%d %s rc=%s: %s", look.look_id, cls.key if cls is not None else "-", _rc_s(rc), fw["flush"])
        if g is not None and support_z is not None and m_sup is not None and kind == "table":
            logger.info("measure L%d %s rc=%s: flush face grown above the table; the given support_z %.4f is replaced by "
                        "the table %.4f", look.look_id, cls.key if cls is not None else "-", _rc_s(rc), m_sup, support_z)
        out = self._measure_mask(look, mask, rc, po, cls, support_z=support_z, gate=gate, exclude=ex, support_kind=kind)
        if out is not None and g is not None:
            out.extra["grown"] = "flush_face"
        if (out is not None and cls is not None and out.top_z - out.bottom_z < _LOW_FIT * min(float(v) for v in cls.size)
                and not _covered(np.asarray(out.origin, dtype=np.float64), out.top_z, ex, cls)):
            return None                             # a registered instance on it cuts its top: not a disagreement
        return out

    def _measure_mask(self, look: Look, mask: np.ndarray, rc, po: np.ndarray, cls: ClassPrior | None, *,
                      support_z: float | None, gate: float, exclude: np.ndarray | None,
                      level_z: float | None = None, why: dict | None = None, support_kind: str | None = None,
                      side_ok: bool = True) -> Measurement | None:
        """The measurement on a given mask (shared by measure() and scan(); `level_z` = the level-2 proposal
        level). `support_kind` names a given support_z (default "instance"; the flush-face growth passes its base's kind).
        `side_ok` False: no agent side bottom (the scan's part mask whose new-support mask is its whole object). `why`
        (the scan fate log only): gets "none" (why None was returned, with the support, the ring count and the mask's z
        p10 / p90), "occ" (the occluded rule that fired, footprint with its fraction and robot share), "excl" (points
        removed by `exclude`) and "part" (the part rule fired); it changes nothing."""
        W = look.world
        H_img, W_img = mask.shape
        extra: dict = {}
        ring: dict = {}
        if support_z is None:                       # the flat level just outside the mask outline
            support_z, kind = self._support_level(look, mask, rc, why=ring), "flat_level"
            if support_z is not None:               # a level above most of the object (a taller neighbour's top) is no support
                zm = W[mask][:, 2]
                zm = zm[np.isfinite(zm)]
                if len(zm) and support_z > float(np.percentile(zm, 10)) + 0.01:
                    ring["dropped"] = support_z
                    support_z = None
            if support_z is None:
                support_z, kind = (level_z, "flat_level") if level_z is not None else (self.table_z, "table")
        else:
            kind = support_kind or "instance"
        if support_z is not None and self.table_z is not None and abs(support_z - self.table_z) < 0.01:
            kind = "table"
        sup = -np.inf if support_z is None else float(support_z)
        rr, cc = np.nonzero(mask)
        mp = W[rr, cc].astype(np.float64)
        with np.errstate(invalid="ignore"):
            keep = np.isfinite(mp).all(1) & (mp[:, 2] > sup + 0.005)
        border = bool(rr.min() == 0 or cc.min() == 0 or rr.max() == H_img - 1 or cc.max() == W_img - 1)
        clip = None
        if cls is not None:                         # merged with a neighbour or the support: > 2.5x the nominal footprint
            if _area(mp[keep, :2]) > 2.5 * float(cls.size[0]) * float(cls.size[1]):
                clip = 0.6 * max(float(v) for v in cls.size)
        elif keep.any():
            lo, hi = np.percentile(mp[keep, :2], 2, axis=0), np.percentile(mp[keep, :2], 98, axis=0)
            if (hi - lo).max() > 0.30 or border:
                clip = _UNKNOWN_H
        n_valid = int(keep.sum())
        if clip is not None:                        # depth-connected component containing rc above support + 0.008
            comp = _component_at(W, rc, sup + 0.008)
            if comp is None or not (comp & mask).any():
                if why is not None:
                    why["none"] = "no depth component at the prompt"
                return None
            mask = comp = comp & mask               # the mask's part connected to rc above the support
            rr, cc = np.nonzero(comp)
            mp = W[rr, cc].astype(np.float64)
            keep = np.hypot(mp[:, 0] - po[0], mp[:, 1] - po[1]) <= clip
            border = bool(rr.min() == 0 or cc.min() == 0 or rr.max() == H_img - 1 or cc.max() == W_img - 1)
            extra["fallback"] = "depth_component"
        with np.errstate(invalid="ignore"):
            keep &= np.hypot(mp[:, 0] - po[0], mp[:, 1] - po[1]) <= gate
        n_gate = int(keep.sum())
        if keep.any():
            keep[keep] &= ~self._robot_mask(look, mp[keep])
        n_robot = int(keep.sum())
        cut = None
        if exclude is not None and len(exclude) and keep.any():
            before = keep.copy()
            keep[keep] &= ~_near(mp[keep], exclude, _EXCL_R)
            cut = mp[before & ~keep, :2]            # mask points removed as another instance's (or next to it)
        if why is not None:
            why["excl"] = 0 if cut is None else len(cut)
        if int(keep.sum()) < 30:
            if why is not None:
                zq = W[mask][:, 2].astype(np.float64)
                zq = zq[np.isfinite(zq)]
                zs = f"{np.percentile(zq, 10):.4f}/{np.percentile(zq, 90):.4f}" if len(zq) else "-"
                why["none"] = (f"{int(keep.sum())} pts < 30 (valid above support {n_valid}"
                               f"{', depth component' if clip is not None else ''}, in gate {n_gate}, not robot {n_robot},"
                               f" not excluded {int(keep.sum())}); support {kind} "
                               f"{'-' if support_z is None else f'{float(support_z):.4f}'} (ring n {ring.get('n', '-')}"
                               f"{'' if 'dropped' not in ring else ', ring level %.4f above mask z p10 + 0.01' % ring['dropped']}"
                               f"), mask z p10/p90 {zs}")
            return None
        pts, prr, pcc = mp[keep], rr[keep], cc[keep]
        top_z = float(np.percentile(pts[:, 2], 95))
        # the hand right above (release / grasp pose, the class box / circle) or a registered instance standing on a
        # box (a bowl on a cookie box: the class box) hides the far part from the camera; a covered round support (a
        # ramekin under a bowl) shows its tapered lower wall only, whose radius is not the class radius: as before
        hidden = cls is not None and not border and (self._hand_hides(look, mask, pts, top_z, cls)
                                                     or (not cls.symmetric_yaw and _covered(po, top_z, exclude, cls)))
        # bottom: side-measured in an agent look whose mask reaches its lowest visible row unoccluded, else the support
        bottom = _side_bottom(W, prr, pcc) if look.camera is Camera.AGENT and not border and side_ok else None
        if (bottom is not None and cls is not None and float(cls.size[2]) < 0.05
                and top_z - bottom < 0.5 * float(cls.size[2])):
            bottom = None                           # a flat class (never `lying`) read at its rim with the recessed foot
        if (bottom is not None and cls is not None and support_z is not None and bottom - support_z > 0.015
                and top_z - support_z <= float(cls.size[2]) + 0.015 and top_z - bottom < float(cls.size[2]) - 0.015
                and not _lying_on(pts, look, top_z, float(support_z), cls)):
            # [dd] part side bottom, any known class: the edge would raise a new support (> 1.5 cm), a
            # whole object of the class standing on the support explains the measured top (the class-height
            # tolerance) and the mask is shorter than the class: a cap, lid or rim mask whose own lower body was read as
            # its support. The support decides (below) and no new support is prompted. A stack (bowl on a ramekin: top -
            # support > H + 0.015), a whole object on a thin support (height ~H) and an object lying on a support (a
            # toppled bottle on a box, _lying_on: the _finish lying test of the result) keep their side bottom
            logger.info("measure L%d %s: part side bottom %.4f dropped (top %.4f, support %.4f, class height %.4f)",
                        look.look_id, cls.key, bottom, top_z, float(support_z), float(cls.size[2]))
            if why is not None:
                why["part"] = round(float(bottom), 4)
            bottom = None
        side = bottom is not None                   # hidden (plate: 1.5 cm above the table): the class rule below decides
        if side and support_z is not None and bottom - support_z < 0.010:
            bottom = float(support_z)               # the edge sits on the support (the z > support + 0.005 cut hides 5 mm)
        ns = None
        if side and support_z is not None and bottom > support_z + 0.015:   # stands on something unregistered
            below = self._new_support(look, mask, prr, pcc)
            if below is not None and _iou(below[1], mask) >= 0.7:
                # [dd] SAM3 returns THIS mask under the edge: the mask continues below its kept points (the
                # gate, the robot or another mask's 1.5 cm exclusion cut its lowest rows), so that edge is no bottom.
                # The side bottom of the mask's own valid points above the support decides (a cut basket stands on the
                # table, a cut bowl on its ramekin, whose new support is prompted under that lower edge); none found:
                # the edge stays and no new support (the old IoU >= 0.5 rule)
                bottom, ns, note = self._uncut_bottom(look, mask, top_z, float(support_z), bottom)
                if why is not None:
                    why["uncut"] = note
            elif below is not None and _part_of_below(mask, below[1], top_z, bottom, float(support_z)):
                # class-free form: the mask SAM3 returns under the edge holds this mask: the edge is a part's
                # (cap, lid, rim) on its own object, no bottom; the object (below[1]) is no support (scan: its whole)
                side, bottom = False, None
                if why is not None:
                    why["whole_rc"] = below[0]
            elif below is not None and _iou(below[1], mask) < 0.5:
                ns = below[0]
        if bottom is None:
            if support_z is not None and (cls is None or top_z - support_z <= float(cls.size[2]) + 0.015):
                bottom = float(support_z)
            elif cls is not None:                   # support unknown, or below the class height: floating otherwise
                bottom = top_z - float(cls.size[2])
            else:
                bottom = float(np.percentile(pts[:, 2], 2))
        extra["support_z"] = round(float(support_z), 4) if support_z is not None else None
        extra["support_kind"] = kind
        extra["side_bottom"] = side
        if ns is not None:
            extra["new_support_rc"] = ns
        occ_by = ("border" if border else "footprint" if _occluded(look, po, cls, top_z)
                  else "front" if self._front_occluded(look, mask) else None)
        occ = occ_by is not None
        if why is not None:
            why["occ"] = occ_by if occ_by != "footprint" else f"footprint({self._occ_detail(look, po, cls, top_z)})"
        # a border-cut mask has no true far end to restore an excluded side from (_restore_cut)
        return self._finish(look, pts, top_z, bottom, cls, po, extra, support_z=support_z, cut_xy=None if border else cut,
                            occluded=occ, px=(prr, pcc), far_hidden=hidden)

    def _hand_hides(self, look: Look, mask: np.ndarray, pts: np.ndarray, top_z: float, cls: ClassPrior) -> bool:
        """[dd] The hand may hide part of the object from this camera (the agent look of a box released under the palm
        sees only its near half, the wrist look past the palm only the part on the camera's side): the grip site within
        _R_EEF of the visible top middle, and >= 10 view rays through the hand's pixels (robot points within _R_EEF of the
        eef, above the object's top, outside its mask, in a window of 1.5x the mask's size around it) meet the object's top
        plane within the class's long side of that middle."""
        e = np.asarray(look.eef_pos, dtype=np.float64)
        mid = 0.5 * (np.percentile(pts[:, :2], 2, axis=0) + np.percentile(pts[:, :2], 98, axis=0))
        if float(np.linalg.norm(e - np.r_[mid, top_z])) > _R_EEF:
            return False
        rows, cols = np.nonzero(mask)
        H, W = mask.shape
        pad = int(1.5 * max(rows.max() - rows.min(), cols.max() - cols.min())) + 4
        ra, rb, ca, cb = max(0, rows.min() - pad), min(H, rows.max() + pad + 1), max(0, cols.min() - pad), min(W, cols.max() + pad + 1)
        P = look.world[ra:rb, ca:cb][~mask[ra:rb, ca:cb]].astype(np.float64)
        with np.errstate(invalid="ignore"):
            P = P[np.isfinite(P).all(1) & (P[:, 2] > top_z + 0.005) & (((P - e) ** 2).sum(1) <= _R_EEF ** 2)]
        if len(P):
            P = P[self._robot_mask(look, P)]
        C = np.asarray(look.T_cam2world[:3, 3], dtype=np.float64)
        P = P[P[:, 2] < C[2] - 0.005]                    # (the wrist camera sits inside the hand's height range)
        if len(P) < 10 or C[2] <= top_z + 0.01:
            return False
        X = C + ((top_z - C[2]) / (P[:, 2] - C[2]))[:, None] * (P - C)   # P above the plane, the camera above P: t > 1
        return int((np.linalg.norm(X[:, :2] - mid, axis=1) <= max(float(cls.size[0]), float(cls.size[1]))).sum()) >= 10

    def _support_level(self, look: Look, mask: np.ndarray, rc, why: dict | None = None) -> float | None:
        """Flat level (geometry.flat_level, upper_frac 1) of the non-mask valid points within 3 cm outside the mask outline
        (a ring of 3 cm at the object's distance); None with < 50 such points. `why` (fate log): gets "n", the
        ring's valid point count."""
        rows, cols = np.nonzero(mask)
        p = look.world[int(rc[0]), int(rc[1])].astype(np.float64)
        d = float(np.linalg.norm(p - look.T_cam2world[:3, 3])) if np.isfinite(p).all() else 1.0
        r_px = max(2, int(math.ceil(0.03 * look.K[0, 0] / max(d, 0.05))))
        H, W = mask.shape
        ra, rb = max(0, rows.min() - r_px - 1), min(H, rows.max() + r_px + 2)
        ca, cb = max(0, cols.min() - r_px - 1), min(W, cols.max() + r_px + 2)
        sub = mask[ra:rb, ca:cb]
        ring = (ndimage.distance_transform_edt(~sub) <= r_px) & ~sub
        z = look.world[ra:rb, ca:cb][ring][:, 2].astype(np.float64)
        z = z[np.isfinite(z)]
        if why is not None:
            why["n"] = len(z)
        if len(z) < 50:
            return None
        return geometry.flat_level(z, upper_frac=1.0)

    def _flush_face(self, look: Look, mask: np.ndarray, rc, level_z: float | None, *, level_kind: str = "flat_level",
                    why: dict | None = None) -> tuple[np.ndarray, float, str] | None:
        """[dd] FLUSH-FACE rule: a point mask with fewer
        than 30 valid points above its own ring level s + 0.005 (s accepted as its support: not above the mask's
        z p10 + 0.01) lies IN a face, it is no object: a print (a letter on a pudding box top, one cookie of the lid
        picture), so the rule would keep no point. The face belongs to the object standing on the next support below
        it: base = `level_z` when it lies below s - 0.008 (its kind `level_kind`), else table_z ("table"); s must lie above
        base + 0.008. The 8-connected component of valid pixels above base + 0.008 at the prompt, robot points removed,
        replaces the mask when it holds >= 90% of the mask's pixels, does not touch the image border, its p2-p98 xy extent
        is <= _LARGE, its p95 z <= s + 0.01 (no taller neighbour fused) and <= 10% of its points below the face (z <
        s - 0.005) lie outside the face's 1 cm cells grown by one cell (_low_outside_face: an object's own side faces lie
        under its face; a lower neighbour or a plate under the box does not; an equal-height neighbour is
        given up in _scan_look, _fused). Returns (component, base, kind); None keeps the mask (today's path). Mask and
        asset geometry only (no tuned constant: 30 points, 5 mm and 8 mm are the measurement constants,
        _LARGE the scan's; 10% / one 1 cm cell a guard). `why` (fate log): gets "flush", the decision text,
        when the mask is flush."""
        W = look.world
        zm = W[mask][:, 2].astype(np.float64)
        zm = zm[np.isfinite(zm)]
        if len(zm) == 0:
            return None
        p10 = float(np.percentile(zm, 10))
        if int((zm > p10 + 0.015).sum()) >= 30:     # (s <= p10 + 0.01: these lie above s + 0.005) not flush, no ring needed
            return None
        s = self._support_level(look, mask, rc)
        if s is None or s > p10 + 0.01 or int((zm > s + 0.005).sum()) >= 30:
            return None                             # not flush: the rule measures it as today
        tz = self.table_z
        base, kind = ((float(level_z), level_kind) if level_z is not None and float(level_z) < s - 0.008
                      else (None if tz is None else float(tz), "table"))
        head = f"flush_face (ring level {s:.4f}, {int((zm > s + 0.005).sum())} pts above)"
        if base is None or not s > base + 0.008:
            if why is not None:
                why["flush"] = f"{head}: no support below the face ({kind} {base}), kept"
            return None
        comp = self._grown_component(look, rc, base + 0.008)
        if comp is None:
            if why is not None:
                why["flush"] = f"{head}: no depth component above {kind} {base:.4f} + 0.008 at the prompt, kept"
            return None
        frac = float((comp & mask).sum()) / max(1, int(mask.sum()))
        P = W[comp].astype(np.float64)
        P = P[np.isfinite(P).all(1)]
        ext = (np.percentile(P[:, :2], 98, axis=0) - np.percentile(P[:, :2], 2, axis=0)) if len(P) else np.zeros(2)
        top = float(np.percentile(P[:, 2], 95)) if len(P) else -np.inf
        desc = (f"component n_px {int(comp.sum())} holds {frac:.2f} of the mask, ext ({ext[0]:.3f},{ext[1]:.3f}),"
                f" top {top:.4f}, base {kind} {base:.4f}")
        bad = ("holds < 0.90 of the mask" if frac < 0.9 else "touches the image border" if _touches_border(comp)
               else f"extent > _LARGE {_LARGE}" if float(ext.max()) > _LARGE
               else "top above the face + 0.01 (a taller neighbour fused)" if top > s + 0.01 else None)
        if bad is None:                             # a lower or flat neighbour fused beside the face
            out = _low_outside_face(P, s)
            if out > 0.10:
                bad = f"a lower neighbour fused ({out:.2f} of the points below the face lie outside it)"
        if why is not None:
            used = ("" if level_z is None or kind != "table"
                    else f", the given level {float(level_z):.4f} is not below the face - 0.008: table")
            why["flush"] = f"{head}{used}: {desc}: " + ("grown" if bad is None else f"rejected, {bad}")
        if bad is not None:
            return None
        return comp, base, kind

    def _grown_component(self, look: Look, rc, z_min: float) -> np.ndarray | None:
        """_component_at(look.world, rc, z_min) minus the look's robot points, then again the 8-connected part at rc
        (or the nearest pixel within 5 px): the arm touching an object never joins it to another one."""
        comp = _component_at(look.world, rc, z_min)
        if comp is None:
            return None
        ii = np.nonzero(comp)
        rob = self._robot_mask(look, look.world[ii].astype(np.float64))
        if not rob.any():
            return comp
        comp[ii[0][rob], ii[1][rob]] = False
        ra, rb, ca, cb = ii[0].min(), ii[0].max() + 1, ii[1].min(), ii[1].max() + 1
        lab, _n = ndimage.label(comp[ra:rb, ca:cb], structure=np.ones((3, 3), dtype=int))
        r, c = int(rc[0]) - ra, int(rc[1]) - ca
        if not (0 <= r < rb - ra and 0 <= c < cb - ca and lab[r, c]):
            ys, xs = np.nonzero(lab[max(0, r - 5):r + 6, max(0, c - 5):c + 6])
            if not len(ys):
                return None
            k = int(np.argmin((ys + max(0, r - 5) - r) ** 2 + (xs + max(0, c - 5) - c) ** 2))
            r, c = int(ys[k] + max(0, r - 5)), int(xs[k] + max(0, c - 5))
        out = np.zeros_like(comp)
        out[ra:rb, ca:cb] = lab == lab[r, c]
        return out

    def _occ_detail(self, look: Look, po: np.ndarray, cls: ClassPrior | None, top_z: float) -> str:
        """Fate log text of a fired footprint occlusion (_occluded): the fraction of the footprint points above top + 0.03
        and the share of those that are robot points."""
        r = 0.5 * min(float(cls.size[0]), float(cls.size[1])) if cls is not None else 0.03
        w = look.world[::2, ::2]
        with np.errstate(invalid="ignore"):
            foot = np.isfinite(w).all(-1) & (np.hypot(w[..., 0] - po[0], w[..., 1] - po[1]) <= r)
            up = foot & (w[..., 2] > top_z + 0.03)
        n, nu = int(foot.sum()), int(up.sum())
        rob = int(self._robot_mask(look, w[up].astype(np.float64)).sum()) if nu else 0
        return f"{nu / max(n, 1):.2f}, robot {rob / max(nu, 1):.2f}"

    def _front_occluded(self, look: Look, mask: np.ndarray) -> bool:
        """Something in front of the object ('occluded'; e.g. the fingers in a wrist look): > 10% of the 3 px ring
        around the mask are robot points or lie > 0.05 m nearer the camera than the object's nearest point."""
        rows, cols = np.nonzero(mask)
        H, W = mask.shape
        ra, rb, ca, cb = max(0, rows.min() - 4), min(H, rows.max() + 5), max(0, cols.min() - 4), min(W, cols.max() + 5)
        sub = mask[ra:rb, ca:cb]
        ring = ndimage.binary_dilation(sub, iterations=3) & ~sub
        cam = look.T_cam2world[:3, 3]
        wm = look.world[ra:rb, ca:cb][sub].astype(np.float64)
        wr = look.world[ra:rb, ca:cb][ring].astype(np.float64)
        wm, wr = wm[np.isfinite(wm).all(1)], wr[np.isfinite(wr).all(1)]
        if not len(wm) or not len(wr):
            return False
        near = float(np.percentile(np.linalg.norm(wm - cam, axis=1), 5))
        front = (np.linalg.norm(wr - cam, axis=1) < near - 0.05) | self._robot_mask(look, wr)
        return float(front.mean()) > 0.10

    def _uncut_bottom(self, look: Look, mask: np.ndarray, top_z: float, support_z: float, edge: float
                      ) -> tuple[float, list[int] | None, str]:
        """The self case of the new-support prompt (the mask continues below its kept points): (bottom, new
        support rc or None, fate note) from the side bottom of ALL the mask's valid non-robot points above support + 0.005
        (snapped to the support within 0.010; a new support is prompted under that lower edge when it stays > 0.015 above
        the support and SAM3 returns a different mask there); no such edge: `edge` stays, no new support."""
        W = look.world
        rr, cc = np.nonzero(mask)
        P = W[rr, cc].astype(np.float64)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(P).all(1) & (P[:, 2] > support_z + 0.005)
        if ok.any():
            ok[ok] = ~self._robot_mask(look, P[ok])
        fb = _side_bottom(W, rr[ok], cc[ok]) if ok.any() else None
        if fb is None:
            return edge, None, f"uncut: no lower edge, side bottom {edge:.4f} kept"
        bottom = support_z if fb - support_z < 0.010 else fb
        ns = None
        if bottom > support_z + 0.015:
            below = self._new_support(look, mask, rr[ok], cc[ok])
            if (below is not None and _iou(below[1], mask) < 0.5
                    and not _part_of_below(mask, below[1], top_z, bottom, support_z)):
                ns = below[0]
        return bottom, ns, f"uncut: side bottom {edge:.4f} -> {bottom:.4f} from the whole mask"

    def _new_support(self, look: Look, mask: np.ndarray, rr, cc) -> tuple[list[int], np.ndarray] | None:
        """Point-prompt the pixel 4 px below the mask's lowest row -> ([row, col], that mask) or None (outside the
        image, nothing found). The caller decides: a different mask (IoU < 0.5) is a new support instance; one that holds
        this mask is its own object (_part_of_below)."""
        low = int(rr.max())
        c = int(round(float(np.mean(cc[rr == low]))))
        r = low + 4
        if r >= mask.shape[0]:
            return None
        m2 = self.point_mask(look, (r, c))
        return None if m2 is None else ([r, c], m2.mask)

    def _finish(self, look: Look, pts: np.ndarray, top_z: float, bottom: float, cls: ClassPrior | None, po: np.ndarray,
                extra: dict, *, support_z: float | None, sigma: float | None = None, occluded: bool | None = None,
                handles: bool = True, cut_xy: np.ndarray | None = None, held: bool = False, px=None,
                far_hidden: bool = False) -> Measurement:
        """Centre / extents / yaw, the origin rule, lying, measured handle keys and sigma (config.SIGMA). Origin =
        the measured BOTTOM CENTRE: (body centre xy, bottom z) for every object, held, lying and unknown ones included (no
        class origin offset). Body centre = the extents middle; for a handle shape (prior shape mug / pot / pan, or no
        prior and one clear protrusion) the centre of the body circle with the protrusion excluded (_body_circle). `px` =
        the (rows, cols) of `pts` in the look (unused; kept for the callers). `held` / `far_hidden` (the hand or a
        registered instance standing on it hides part of a standing object): centre / yaw / extents of the prior's
        circle or box (_held_frame), only with a measured size prior."""
        d = float(np.median(np.linalg.norm(pts - look.T_cam2world[:3, 3], axis=1)))
        cell = max(0.002, 1.6 * d / float(look.K[0, 0]))
        xy = _area_points(pts[:, :2], cell)         # area-uniform: faces seen at a grazing angle do not bias the extents
        if held and cls is not None:                # held: the prior circle / box
            yaw_pca, centre, ext = _held_frame(xy, cls, look.T_cam2world[:2, 3])
        else:
            yaw_pca = _pca_yaw(xy)
            centre, ext = geometry.extent_mid(xy, yaw_pca)
        centre = np.asarray(centre, dtype=np.float64)
        if cls is not None and cut_xy is not None and len(cut_xy):
            centre, ext = _restore_cut(xy, cut_xy, yaw_pca, cls, centre, ext)
        height = top_z - bottom
        lying = _lying(cls, height, float(ext[0]))
        if lying and ext[0] <= 0.8 * float(cls.size[2]):
            # a part mask of a toppled body (one section / the waist band of a lying pot) shows neither its length
            # nor its axis in the outline; the least-curved direction of its visible top does (_ridge_yaw)
            yaw_pca = _ridge_yaw(pts, cell, 0.5 * (top_z + bottom))
            centre, ext = geometry.extent_mid(xy, yaw_pca)
            centre = np.asarray(centre, dtype=np.float64)
            if cut_xy is not None and len(cut_xy):
                centre, ext = _restore_cut(xy, cut_xy, yaw_pca, cls, centre, ext)
        if far_hidden and cls is not None and not held and not lying:
            yaw_pca, centre, ext = _held_frame(xy, cls, look.T_cam2world[:2, 3])
            centre = np.asarray(centre, dtype=np.float64)
        xy_o = np.asarray(centre, dtype=np.float64)[:2]
        # a held object too (its caller passes handles=True): the in-hand origin follows the resting rule (body circle,
        # handle excluded), else a pan's in-hand origin is its box centre, 6-7 cm toward the handle from the body centre
        if handles and not lying:
            want = cls is not None and str(getattr(cls, "shape", "")) in HANDLE_SHAPES
            if want or cls is None:
                hk = _handle_keys(xy, centre, yaw_pca, cls, strict=not want)
                if hk:
                    extra.update(hk)
                    xy_o = np.asarray(hk["body_xy"], dtype=np.float64)
        origin = np.array([xy_o[0], xy_o[1], bottom], dtype=np.float64)
        occ = _occluded(look, po, cls, top_z) if occluded is None else occluded
        if sigma is None:
            sigma = _sigma(look, top_z)
        sigma = sigma * (config.SIGMA["occluded_x"] if occ else 1.0)
        # a symmetric class has no yaw standing upright; lying (a toppled can / wine bottle) it keeps the long-axis yaw
        # (lying rule, contracts: psi = meas.yaw)
        yaw = None if cls is not None and cls.symmetric_yaw and not lying else float(yaw_pca)
        return Measurement(origin, float(top_z), float(bottom), centre, yaw, (float(ext[0]), float(ext[1])), float(sigma),
                           float(sigma), int(len(pts)), look.look_id, lying, bool(occ), extra)

    def measure_held(self, look: Look, inst: Instance, cls: ClassPrior | None, *, pred_origin: np.ndarray,
                     exclude: list[np.ndarray] = ()) -> Measurement | None:
        """In-hand Measurement from an agent 1024 look with the hand holding: mask points within _held_radius xy of the eef
        (0.12 m, more for an object that reaches farther from the grip) that are not the robot (the finger
        model; looks without a hand pose: below eef_z - 0.01), minus `exclude`; < 200 px or < 30 points -> None. Input of registry.refresh_held. `pred_origin` = the predicted bottom centre; the
        object height = the size prior's (`cls` sized), else the instance's last measured height, else _UNKNOWN_H."""
        cls = sized(cls)
        po = np.asarray(pred_origin, dtype=np.float64).reshape(3)
        eef = np.asarray(look.eef_pos, dtype=np.float64)
        h = _held_height(inst, cls)
        centre = po + (0.0, 0.0, h / 2.0)           # predicted held centre
        bottom_pred = float(po[2])
        ex = _stack(exclude)
        name = cls.key if cls is not None else inst.cls
        r = _held_radius(inst, cls, po, eef)
        # the xy-nearest prompt first (unchanged); when its mask is not the whole held object, the pixel nearest in 3-D
        # to the predicted centre (a tall carton's side face at mid-height, not its cap / gable top next to the fingers)
        rc0 = self._held_pixel(look, centre, eef, bottom=bottom_pred, r=r)
        if rc0 is None:
            return None
        got, why = self._held_points(look, rc0, inst, h, eef, ex, r=r)
        if got is None and why is not None:
            rc1 = self._held_pixel(look, centre, eef, bottom=bottom_pred, nearest_3d=True, r=r)
            if rc1 is not None and tuple(rc1) != tuple(rc0):
                got, why1 = self._held_points(look, rc1, inst, h, eef, ex, r=r)
                why = f"{why}; 3-D prompt {_rc_s(rc1)}: {why1 or 'no mask'}"
            if got is None:
                logger.info("measure_held L%d #%d %s rc=%s: no whole in-hand mask (%s)", look.look_id, inst.id, name,
                            _rc_s(rc0), why)
        if got is None:
            return None
        pts, bottom = got
        top_z = bottom + h                          # the visible top is cut at the palm / fingers: the object height
        m = self._finish(look, pts, top_z, bottom, cls, po, {}, support_z=None, sigma=config.SIGMA["agent"],
                         occluded=False, handles=True, held=True)
        # log only: what the in-hand mask spans vs the pre-refresh prediction
        xy = lambda v: [round(float(x), 3) for x in np.asarray(v, dtype=np.float64).reshape(-1)[:2]]
        logger.info("measure_held L%d #%d %s r=%.3f n=%d xy %s..%s eef %s pred %s -> origin %s ext %s", look.look_id,
                    inst.id, name, r, len(pts), xy(np.nanmin(pts[:, :2], 0)), xy(np.nanmax(pts[:, :2], 0)), xy(eef),
                    xy(po), None if m is None else xy(m.origin), None if m is None else xy(m.extents))
        self._persist(look)
        return m

    def _held_points(self, look: Look, rc, inst: Instance, h: float, eef: np.ndarray, ex: np.ndarray | None,
                     r: float = HELD_R) -> tuple[tuple[np.ndarray, float] | None, str | None]:
        """((points, bottom), None) of the in-hand mask under prompt `rc`, or (None, why): < 200 px / < 30 points (why None,
        as before), or not the whole held object (class sizes): after dropping the support's points (more than
        _HELD_SUPPORT_GAP below the believed bottom eef_z - hang), a class taller than _HELD_WHOLE_MIN_H needs its bottom
        more than _HELD_BOTTOM_DROP below the grip site and a z span >= _HELD_SPAN_FRAC x its height; and any class a bottom
        within _HELD_HANG_JUMP of the believed hang."""
        m = self.point_mask(look, rc)
        if m is None or m.n_px < 200:
            return None, None
        rr, cc = np.nonzero(m.mask)
        mp = look.world[rr, cc].astype(np.float64)
        keep = self._held_candidates(look, mp, eef, r)
        if ex is not None and keep.any():
            keep[keep] &= ~_near(mp[keep], ex, _EXCL_R)
        h = float(h)
        hang_ref = float(inst.hang) if inst.hang is not None else h
        with np.errstate(invalid="ignore"):
            keep &= ~(mp[:, 2] < float(eef[2]) - hang_ref - _HELD_SUPPORT_GAP)   # the support under the held object
        if int(keep.sum()) < 30:
            return None, None
        pts = mp[keep]
        bottom = float(np.percentile(pts[:, 2], 2))
        if ex is not None and inst.hang is not None:   # touching another registered instance: keep the hang
            fin = np.isfinite(mp).all(1)
            low = mp[fin & (np.abs(mp[:, 2] - bottom) <= 0.01)]
            if len(low) and _near(low, ex, _EXCL_R).any():
                return (pts, float(eef[2] - inst.hang)), None
        drop = float(eef[2]) - bottom
        if h > _HELD_WHOLE_MIN_H:
            span = float(np.percentile(pts[:, 2], 98)) - bottom
            if drop <= _HELD_BOTTOM_DROP:
                return None, f"bottom {drop:.4f} below the grip site"
            if span < _HELD_SPAN_FRAC * h:
                return None, f"span {span:.4f} < {_HELD_SPAN_FRAC} x {h:.4f}"
        if inst.hang is not None and abs(drop - float(inst.hang)) > _HELD_HANG_JUMP:
            return None, f"hang {drop:.4f} vs {float(inst.hang):.4f}"
        return (pts, bottom), None

    def _held_candidates(self, look: Look, pts: np.ndarray, eef: np.ndarray, r: float = HELD_R) -> np.ndarray:
        """Bool over `pts` (..., 3): can be the held object = finite, within `r` (default 0.12 m) xy of the eef and not a
        robot point (the finger model); a look without a hand pose keeps the old finger cut z < eef_z - 0.01 instead."""
        p = np.asarray(pts, dtype=np.float64)
        known = self._hands.get(look.look_id) is not None
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(p).all(-1) & (np.hypot(p[..., 0] - eef[0], p[..., 1] - eef[1]) <= r)
            if not known:
                ok &= p[..., 2] < eef[2] - 0.01
        if known and ok.any():
            ok[ok] = ~self._robot_mask(look, p[ok])
        return ok

    def _held_pixel(self, look: Look, centre: np.ndarray, eef: np.ndarray, *, bottom: float | None = None,
                    nearest_3d: bool = False, r: float = HELD_R) -> tuple[int, int] | None:
        """The pixel nearest (xy; nearest_3d: in 3-D) to the predicted held centre among those that can be the held
        object (_held_candidates; not below the predicted `bottom` - 0.01: a support's pixel beside the object is no
        prompt), in a window of +- 0.06 m around its projection."""
        win = _window(look, centre, 0.06)
        if win is None:
            return None
        ra, ca, w = win
        ok = self._held_candidates(look, w, eef, r)
        with np.errstate(invalid="ignore"):
            if bottom is not None:
                ok &= w[..., 2] >= bottom - 0.01
            if nearest_3d:
                d = np.where(ok, np.linalg.norm(w - np.asarray(centre, dtype=np.float64)[:3], axis=-1), np.inf)
            else:
                d = np.where(ok, np.hypot(w[..., 0] - centre[0], w[..., 1] - centre[1]), np.inf)
        k = int(np.argmin(d))
        if not np.isfinite(d.flat[k]):
            return None
        rr, cc = np.unravel_index(k, d.shape)
        return int(ra + rr), int(ca + cc)

    # ------------------------------------------------------------------------------------------------------------ presence

    def presence(self, look: Look, inst: Instance) -> Tri:
        """Still at its last pose? Occupied fraction of a 2 cm grid over the last footprint: >= 0.5 TRUE, <= 0.15 FALSE,
        else UNKNOWN (also when < 3 usable cells remain)."""
        m = inst.meas
        if m is None:
            return Tri.UNKNOWN
        yaw = 0.0 if m.yaw is None else float(m.yaw)
        hu, hv = max(float(m.extents[0]), 0.02) / 2.0, max(float(m.extents[1]), 0.02) / 2.0
        # band base = the level the object rests on: extra["support_z"] is the 3 cm-ring level, which for an object wider
        # than its support (a bowl on a plate / ramekin / cookie box) is the table, while bottom_z sits on the support top
        sz = m.extra.get("support_z")
        top, sup = float(m.top_z), max(float(m.bottom_z), float(sz) if sz is not None else -np.inf)
        h = top - float(m.bottom_z)
        w = look.world.reshape(-1, 3)
        c, s = math.cos(yaw), math.sin(yaw)
        with np.errstate(invalid="ignore"):
            d = w[:, :2].astype(np.float64) - np.asarray(m.centre_xy, dtype=np.float64)[:2]
            u, v = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
            inside = np.isfinite(w).all(1) & (np.abs(u) <= hu) & (np.abs(v) <= hv)
        if not inside.any():
            return Tri.UNKNOWN
        z = w[inside, 2].astype(np.float64)
        nu, nv = max(1, int(math.ceil(2 * hu / 0.02))), max(1, int(math.ceil(2 * hv / 0.02)))   # 2 cm grid [dd]
        cell = (np.clip(((u[inside] + hu) / (2 * hu) * nu).astype(int), 0, nu - 1) * nv
                + np.clip(((v[inside] + hv) / (2 * hv) * nv).astype(int), 0, nv - 1))
        n_band = np.bincount(cell, weights=(z > sup + min(h / 2.0, 0.015)) & (z < top + 0.03), minlength=nu * nv)
        usable = np.bincount(cell, weights=z <= top + 0.03, minlength=nu * nv) > 0   # all points above: arm in front
        if int(usable.sum()) < 3:
            return Tri.UNKNOWN
        frac = float((n_band[usable] > 0).sum()) / float(usable.sum())
        return Tri.TRUE if frac >= 0.5 else Tri.FALSE if frac <= 0.15 else Tri.UNKNOWN

    # ------------------------------------------------------------------------------------------------------------ scan

    def scan(self) -> ScanResult:
        """(moves the arm): agent 1024 + 3 wrist 1024 looks, table_z / scene_top / safe_z, proposals -> masks ->
        class-agnostic measurements -> dedupe. Items sorted by agent_rc (= registry ID order); no crops."""
        home = np.array(self.robot.home_pos, dtype=np.float64)
        agent = self.look(Camera.AGENT, 1024, purpose="scan", persist=True)
        wrists = []
        for dx, dy in config.SCAN_OFFSETS:          # [api]
            tgt = home + (dx, dy, config.SCAN_DZ)
            self._counted(motion.travel, self.robot, tgt, holding=False, safe_z=float(tgt[2]))
            wrists.append(self.look(Camera.WRIST, 1024, purpose="scan", persist=True))
        self._counted(motion.travel, self.robot, home, holding=False, safe_z=float(home[2] + config.SCAN_DZ))   # back home
        looks = [agent] + wrists
        pl, exy = [], []                            # wrist points (every 2nd pixel), robot points removed
        for lk in wrists:
            p = lk.world[::2, ::2].reshape(-1, 3)
            p = p[np.isfinite(p).all(1)]
            pl.append(p[~self._robot_mask(lk, p)].astype(np.float64))
            exy.append(lk.eef_pos[:2])
        lv = scene_levels(pl, exy)
        if lv is None:                              # no usable wrist depth: the agent look's levels
            p = agent.world[::2, ::2].reshape(-1, 3)
            p = p[np.isfinite(p).all(1)]
            lv = scene_levels([p[~self._robot_mask(agent, p)].astype(np.float64)], [np.array([1e3, 1e3])])
        if lv is None:
            raise ValueError("scan: no table level in any scan look")
        self.table_z, self.scene_top = float(lv["table_z"]), float(lv["scene_top"])
        self.safe_z = min(max(self.scene_top + 0.08, self.table_z + 0.15), float(home[2]) + 0.12)
        # wrist proposals (two levels, min_h 0.008); their masks -> class-agnostic measurements -> groups
        # (step 5, one per object)
        props: list[tuple[Look, Proposal, float, tuple]] = []
        blobs: list[tuple[Look, str, Proposal, tuple]] = []   # every proposal blob with its fate log name (coverage summary)
        for lk in wrists:
            for k, (p, b, edge, px) in enumerate(self._proposals(lk, min_h=0.008, max_n=12, pixels=True,
                                                                 log=_look_tag(lk))):
                props.append((lk, p, b, px))
                blobs.append((lk, f"proposal#{k}", p, px))
                _log_proposal(lk, f"proposal#{k}", p, b, edge)
        groups: list[list[dict]] = []
        dets: list[dict] = []                       # every detection, in order (the fate log)
        for lk in wrists:
            for d in self._scan_look(lk, [((p.row, p.col), p.xyz, b if p.level == 2 else None, px) for l2, p, b, px in props
                                          if l2 is lk]):
                dets.append(d)
                _fate(d, _join(groups, d))
        # agent proposals (min_h 0.015): suppressed only by a surviving whole (not
        # border-cut) wrist DETECTION whose measured centre lies within 0.05 m (xy) or whose measured box (+ 1 cm) holds
        # the proposal's xyz (a whole wrist PROPOSAL alone would also drop the agent view of an
        # object no wrist mask measured; a border-cut wrist view never suppresses the agent's)
        wdets = [d for d in dets if not d["cut"]]   # whole wrist detections
        aprops = []
        for p, b, edge, px in self._proposals(agent, min_h=0.015, max_n=12, pixels=True, log=_look_tag(agent)):
            by = _suppressor(p, wdets)
            if by is None:
                aprops.append((p, b, edge, px))
                props.append((agent, p, b, px))
            else:
                blobs.append((agent, "suppressed", p, px))
                logger.info("scan fate %s proposal rc=%s n_px %d xyz=(%.3f,%.3f,%.3f) suppressed: wrist detection %s %s",
                            _look_tag(agent), _rc_s((p.row, p.col)), p.n_px, *p.xyz, by[0].get("name", "?"), by[1])
        # the agent look: every object at its projected top centre (side bottom, new supports, the planner image's mask),
        # plus its own proposals no wrist detection holds
        seeds, seeded = [], []
        for g in groups:
            m = _best(g)["meas"]
            rc = self.nearest_pixel(agent, np.r_[m.centre_xy, m.top_z], height=m.top_z - m.bottom_z)
            if rc is not None:
                seeds.append((rc, m.origin, None))
                seeded.append(g)
        for j, (p, b, edge, px) in enumerate(aprops):
            blobs.append((agent, f"proposal#{len(seeded) + j}", p, px))
            _log_proposal(agent, f"proposal#{len(seeded) + j}", p, b, edge)
        seeds += [((p.row, p.col), p.xyz, b if p.level == 2 else None, px) for l2, p, b, px in props if l2 is agent]
        for d in self._scan_look(agent, seeds, n_seeded=len(seeded)):
            dets.append(d)
            g = seeded[d["seed"]] if 0 <= d["seed"] < len(seeded) else None
            if g is not None and any(e["look"] is agent and _iou(e["mask"].mask, d["mask"].mask) > 0.7 for e in g):
                _fate(d, "skipped: its seed group already holds this agent mask (IoU > 0.7)")
                continue
            into, note = None, ""
            if g is not None and any(g is h for h in groups):
                ok, held = _seed_join_ok(d, g)
                if ok:
                    into = g
                else:
                    note = f" (seed group refused: not the same object, holds {held:.2f} of its best points)"
            _fate(d, _join(groups, d, into=into) + note)
        groups = _group_stages(groups)
        items = [self._scan_item(g, agent) for g in groups]
        pairs = list(zip(items, groups))
        if len(items) > _SCAN_MAX:                  # largest first; large blobs kept regardless of rank
            by = sorted(items, key=lambda it: -(it.meas.extents[0] * it.meas.extents[1]))
            keep = [it for it in by if it.large]
            items = keep + [it for it in by if not it.large][:max(0, _SCAN_MAX - len(keep))]
        items.sort(key=lambda it: it.agent_rc)
        pos = {id(it): i for i, it in enumerate(items)}
        for it, g in pairs:
            b = _best(g)
            for d in g:
                d["item"] = pos.get(id(it))
                _fate(d, (f"item {pos[id(it)]}" if id(it) in pos else "_SCAN_MAX cut") + (" (best)" if d is b else ""))
        for d in dets:
            logger.info("scan fate %s", " | ".join(d.get("fate", ())))
        _log_coverage(blobs, dets)
        logger.info("scan: %d proposals, %d detections -> %d groups -> %d items", len(props), len(dets), len(pairs),
                    len(items))
        return ScanResult(items, looks, agent, float(self.table_z), float(self.scene_top), float(self.safe_z), len(props))

    def _scan_look(self, lk: Look, seeds: list, *, n_seeded: int = 0) -> list[dict]:
        """Point masks at the seed pixels (rc, predicted xyz, level-2 level[, blob pixels]) of one scan look and their
        class-agnostic measurements, in two passes (every other mask of the look is excluded when a mask is
        measured, except this object's support). Pass 1 builds every mask of the look: the seed masks, the residual masks
        (the part of a proposal blob that no mask covers, prompted again by _residual_prompts: a plate touching the rack
        base forms one depth blob with it) and the new-support masks m2 that the side-bottom rule of their measurements
        points at (an unregistered support becomes a detection of its own; an m2 with IoU > 0.7 to a mask already
        listed marks that detection a support instead). Every point mask passes the flush-face rule right after
        point_mask (_face): a print on a face is replaced by the face's depth component (its support = the next support
        below) before the IoU dedupe, the residual prompts and the exclusion use it. Pass 2 measures every mask, m2
        included, with all other masks of the look excluded except this object's support (stands-on, the `keep`
        rule); pixels two masks share go to the smaller one. A mask whose exclusion set pass 2 leaves unchanged keeps its
        pass-1 measurement (the same inputs). So the body of a front object whose listed mask is only its cap (the body
        is reachable only as that cap's m2) now excludes its own foot pixels from the mask of an object behind it.
        Class-free form (_part_of_below in _measure_mask): when the mask under a raised side bottom holds >= 50%
        of the measured mask and that mask is less than half as tall as its top above its support, it is the part's
        WHOLE object: the part has no side bottom (bottom = support, no new support), the whole is listed (or the listed
        mask it duplicates is taken) as a detection that is no support, and the two masks never exclude each other.
        The first `n_seeded` seeds are the projected group seeds of scan() (fate log only). Prompts that end without a
        detection are logged here (INFO); at trace "full" every listed mask's bbox and run lengths too."""
        tag = _look_tag(lk)
        masks: list[tuple[int, np.ndarray, float | None, Mask]] = []
        kinds: list[str] = []                       # seeded / proposal / residual / new_support (fate log)
        grown: list[tuple[float, str] | None] = []  # a flush-face mask's (support, support kind)
        notes: list[str] = []                       # fate text of the mask: SAM3 score, blob share, flush face
        rpar: dict[int, int] = {}                   # residual mask -> its proposal's seed index
        mpar: dict[int, int] = {}                   # new-support mask -> its parent mask

        def lab(i: int) -> str:                     # fate log name of mask i
            if i in rpar:
                return f"residual<{'seeded' if rpar[i] < n_seeded else 'proposal'}#{rpar[i]}>"
            if i in mpar:
                return f"new_support<{lab(mpar[i])}"
            return f"{kinds[i]}#{masks[i][0]}" if masks[i][0] >= 0 else kinds[i]

        for k, (rc, xyz, lvl, *px) in enumerate(seeds):
            kind = "seeded" if k < n_seeded else "proposal"
            m = self.point_mask(lk, rc)
            g, note = None, ""
            if m is not None:
                m, g, note = self._face(lk, m, lvl, px[0] if px else None)
            # a grown mask and a listed SAM3 mask of ANOTHER object fused into it (>= 70% inside, without the
            # grown mask's prompt) are no duplicates: the grown mask gives that object up below
            dup = None if m is None else next(
                (j for j, (*_x, m2) in enumerate(masks) if _iou(m.mask, m2.mask) > 0.7
                 and not (g is not None and _fused(m, m2.mask, lk.world))
                 and not (grown[j] is not None and _fused(m2, m.mask, lk.world))),
                None)
            if m is None or dup is not None:
                logger.info("scan fate %s %s#%d rc=%s %s", tag, kind, k, _rc_s(rc), "not found" if m is None else
                            f"n_px {m.n_px}{note}: IoU > 0.7 with {lab(dup)}'s mask, retired")
                continue
            masks.append((k, np.asarray(xyz, dtype=np.float64), lvl, m))
            kinds.append(kind)
            grown.append(g)
            notes.append(note)
        for kp, xyz, lvl, m, g, note in self._residual_prompts(lk, seeds, [m for *_x, m in masks], tag=tag):
            rpar[len(masks)] = kp
            masks.append((-1, xyz, lvl, m))
            kinds.append("residual")
            grown.append(g)
            notes.append(note)
        for i in range(len(masks)):                 # a grown mask gives up the listed objects fused into it
            gi = masks[i][3]
            cut = [j for j in range(len(masks)) if grown[i] is not None and j != i and grown[j] is None
                   and _fused(gi, masks[j][3].mask, lk.world)]
            if cut:
                left = gi.mask & ~np.logical_or.reduce([masks[j][3].mask for j in cut])
                masks[i] = (*masks[i][:3], Mask(gi.look_id, left, gi.score, int(left.sum()), gi.prompt_rc))
                notes[i] += f" (gave up {', '.join(lab(j) for j in cut)})"
        n1 = len(masks)
        info = [self._mask_info(lk, m) for *_x, m in masks]
        ious: dict[tuple[int, int], float] = {}
        whole: dict[int, int] = {}                  # scan form: part mask -> its whole object's mask

        def iou(i: int, j: int) -> float:           # one IoU per pair of masks of the look
            key = (min(i, j), max(i, j))
            if key not in ious:
                ious[key] = _iou(masks[i][3].mask, masks[j][3].mask)
            return ious[key]

        def excluded(i: int) -> list[int]:
            # every other mask of the look is excluded except this object's support (the keep rule, "stands on")
            # and, for a part and its whole object, each other
            q, _top, bot, _box, _px = info[i]
            mine = {w for p, w in whole.items() if p == i} | {p for p, w in whole.items() if w == i}
            return [j for j in range(len(masks)) if j != i and j not in mine and len(info[j][0]) and iou(i, j) < 0.3
                    and not _stands_on(q, bot, info[j][1], info[j][3])]

        def measure(i: int, js: list[int], side_ok: bool = True) -> tuple[Measurement | None, np.ndarray | None, dict]:
            _k, po, lvl, m = masks[i]
            ex, by = [], []
            for j in js:
                qj, _t, _b, _bx, (rj, cj) = info[j]
                if masks[j][3].n_px >= m.n_px:      # pixels two masks share go to the smaller one (a mask that bled
                    qj = qj[~m.mask[rj, cj]]        # over a neighbour must not erase it)
                ex.append(qj[:: max(1, len(qj) // 2000)])
                by.append(j)
            keep = [n for n, e in enumerate(ex) if len(e)]
            exc = np.concatenate([ex[n] for n in keep]) if keep else None
            why: dict = {}
            g = grown[i]
            meas = self._measure_mask(lk, m.mask, m.prompt_rc, po, None, support_z=None if g is None else g[0],
                                      gate=_SCAN_GATE, exclude=exc, level_z=lvl, why=why,
                                      support_kind=None if g is None else g[1], side_ok=side_ok)
            if meas is not None and g is not None:
                meas.extra["grown"] = "flush_face"
            if why.get("excl"):                     # fate log: which masks took points (share of a 2000-point sample)
                q = info[i][0]
                q = q[:: max(1, len(q) // 2000)]
                hit = [(lab(by[n]), float(_near(q, ex[n], _EXCL_R).mean())) for n in keep] if len(q) else []
                why["by"] = ", ".join(f"{s} {f:.2f}" for s, f in hit if f > 0) or "-"
            return meas, exc, why

        def kept(meas: Measurement | None, kind: str) -> bool:
            # a residual sliver (the back face of a box hidden under a bowl) is no detection
            return meas is not None and not (kind == "residual" and min(meas.extents) < _RESIDUAL_MIN_W)

        # pass 1: the seed and residual masks measured against each other -> their new-support masks m2
        js1 = [excluded(i) for i in range(n1)]
        p1 = [measure(i, js1[i]) for i in range(n1)]
        kids: list[list[int]] = [[] for _ in range(n1)]
        supports = []
        for i in range(n1):
            meas, _exc, why1 = p1[i]
            if not kept(meas, kinds[i]):
                continue
            own = why1.get("whole_rc") is not None  # the mask under the part's edge is its whole object
            ns = why1["whole_rc"] if own else meas.extra.get("new_support_rc")
            if ns is None:
                continue
            m2 = self.point_mask(lk, (ns[0], ns[1]))
            g2, note = None, ""
            if m2 is not None:
                m2, g2, note = self._face(lk, m2, None, None)
            dup = None if m2 is None else next((j for j, (*_x, m3) in enumerate(masks) if _iou(m2.mask, m3.mask) > 0.7),
                                               None)
            if dup == i:                            # SAM3 returned the part's own mask: nothing new under it
                logger.info("scan fate %s new_support<%s rc=%s n_px %d: its own mask again, dropped", tag, lab(i),
                            _rc_s(ns), m2.n_px)
                continue
            if m2 is None or dup is not None:
                if dup is not None and own:
                    whole[i] = dup                  # the listed mask is this part's whole object: no support
                elif dup is not None:
                    supports.append(m2.mask)        # already a mask of this look: its detection is marked below
                logger.info("scan fate %s new_support<%s rc=%s %s", tag, lab(i), _rc_s(ns), "not found" if m2 is None
                            else f"n_px {m2.n_px}{note}: IoU > 0.7 with {lab(dup)}'s mask, "
                                 + ("its whole object" if own else "marked a support"))
                continue
            kids[i].append(len(masks))
            mpar[len(masks)] = i
            if own:
                whole[i] = len(masks)
            masks.append((-1, lk.world[ns[0], ns[1]].astype(np.float64), None, m2))
            kinds.append("new_support")
            grown.append(g2)
            notes.append(note)
            info.append(self._mask_info(lk, m2))
        if self.trace_level == "full":              # the masks themselves (bbox + row-major run lengths)
            for i, (*_x, m) in enumerate(masks):
                logger.info("scan mask %s %s rc=%s n_px %d %s", tag, lab(i), _rc_s(m.prompt_rc), m.n_px, _rle(m.mask))
        # pass 2: every mask with all other masks of the look excluded (m2 included); output order as before: each
        # detection followed by its new-support detections
        out = []
        for i in range(n1):
            for j in [i] + kids[i]:
                js = excluded(j) if len(masks) > n1 or whole else js1[j]
                part = j in whole
                again = j >= n1 or js != js1[j] or part
                meas, exc, why = measure(j, js, side_ok=not part) if again else p1[j]
                k, _po, _lvl, m = masks[j]
                who = lab(j) + (" (whole of its part)" if j in whole.values() else "")
                head = f"{tag} {who} rc={_rc_s(m.prompt_rc)} n_px {m.n_px}{notes[j]}"
                if not kept(meas, kinds[j]):
                    logger.info("scan fate %s %s", head, f"meas None: {why.get('none', '?')}" if meas is None else
                                f"residual sliver (width {min(meas.extents):.3f} < {_RESIDUAL_MIN_W}): no detection")
                    continue
                q = info[j][0]
                pts = q if exc is None or not len(q) else q[~_near(q, exc, _EXCL_R)]
                d = {"look": lk, "mask": m, "meas": meas, "points": pts, "cut": _touches_border(m.mask), "seed": k,
                     "name": f"{tag} {who} rc={_rc_s(m.prompt_rc)}",
                     "fate": [f"{head} {_meas_s(meas, why)}{' pass2' if j < n1 and again else ''}"
                              + (f" part of {lab(whole[j])}" if part else "")]}
                if j >= n1 and j not in whole.values():
                    d["support"] = True
                out.append(d)
        for d in out:
            if any(_iou(d["mask"].mask, sm) > 0.7 for sm in supports):
                d["support"] = True
        return out

    def _face(self, lk: Look, m: Mask, lvl: float | None, px) -> tuple[Mask, tuple[float, str] | None, str]:
        """Scan pass 1, right after point_mask: the flush-face rule (the grown component replaces the mask; its
        support and support kind are returned) and the mask's fate text: SAM3 score, the share of its proposal
        blob (`px` = rows, cols, down) the mask covers, the flush-face decision."""
        fw: dict = {}
        g = self._flush_face(lk, m.mask, m.prompt_rc, lvl, why=fw)
        note = f" s={m.score:.2f}"
        if px is not None:
            note += f" blob {float(m.mask[px[0], px[1]].mean()):.2f}"
        if fw:
            note += f" {fw['flush']}"
        if g is None:
            return m, None, note
        comp, base, kind = g
        if px is not None:
            note += f" (grown: blob {float(comp[px[0], px[1]].mean()):.2f})"
        return Mask(m.look_id, comp, m.score, int(comp.sum()), m.prompt_rc), (base, kind), note

    def _mask_info(self, lk: Look, m: Mask) -> tuple:
        """(points without robot points (<= 20k: exclusion, item points (<= 5000) and dedupe only), p95 z, p2 z,
        (p2, p98) xy box, (rows, cols) of the points) of one scan mask."""
        rr, cc = np.nonzero(m.mask)
        step = max(1, len(rr) // 20000)
        rr, cc = rr[::step], cc[::step]
        q = lk.world[rr, cc].astype(np.float64)
        ok = np.isfinite(q).all(1)
        if ok.any():
            ok[ok] = ~self._robot_mask(lk, q[ok])
        q, rr, cc = q[ok], rr[ok], cc[ok]
        return (q, float(np.percentile(q[:, 2], 95)) if len(q) else -np.inf,
                float(np.percentile(q[:, 2], 2)) if len(q) else np.inf,
                (np.percentile(q[:, :2], 2, axis=0), np.percentile(q[:, :2], 98, axis=0)) if len(q) else None,
                (rr, cc))

    def _residual_prompts(self, lk: Look, seeds: list, masks: list[Mask], *, tag: str = "") -> list[tuple]:
        """Seeds' blob pixels left uncovered by every mask of the look: a residual component holding >= _RESIDUAL_PX
        full-resolution pixels after a 3x3 opening (a mask's thin outline is no residual) is prompted at its pixel nearest
        its median, at most _RESIDUAL_MAX times per blob [dd]; each mask passes the flush-face rule (_face).
        Returns (its seed index, residual median xyz, the blob's level-2 level, mask, flush-face (support, kind) or None,
        fate text) entries; a prompt that finds nothing or an existing mask (IoU > 0.7) retires that component (logged at
        INFO with `tag`, the scan fate log)."""
        if not masks:
            return []
        covered = np.logical_or.reduce([m.mask for m in masks])
        out: list[tuple] = []
        for k, (rc0, _xyz, lvl, *px) in enumerate(seeds):
            if not px or px[0] is None:
                continue
            rows, cols, down = px[0]
            for _ in range(_RESIDUAL_MAX):
                pick = _residual_pixel(rows, cols, down, covered)
                if pick is None:
                    break
                rc, sel = pick
                m = self.point_mask(lk, rc)
                g, note = None, ""
                if m is not None:
                    m, g, note = self._face(lk, m, lvl, px[0])
                if m is None or any(_iou(m.mask, m2.mask) > 0.7 for m2 in masks + [e[3] for e in out]):
                    logger.info("scan fate %s residual of proposal#%d rc=%s %s, component retired", tag, k, _rc_s(rc),
                                "not found" if m is None else f"n_px {m.n_px}{note}: IoU > 0.7 with a listed mask")
                    covered = covered.copy()
                    covered[rows[sel], cols[sel]] = True
                    continue
                w = lk.world[rows[sel], cols[sel]].astype(np.float64)
                w = w[np.isfinite(w).all(1)]
                out.append((k, np.median(w, axis=0) if len(w) else lk.world[rc].astype(np.float64), lvl, m, g, note))
                covered = covered | m.mask
                covered[rows[sel], cols[sel]] = True   # never the same component twice
        return out

    def _scan_item(self, g: list[dict], agent: Look) -> ScanItem:
        """One ScanItem from the detections of one object: the whole, unoccluded, most top-down measurement, the agent
        look's side bottom, the masks of the agent look and the best look, the points of every look (<= SCAN_POINTS_MAX)."""
        best = _best(g)
        meas = best["meas"]
        if any(d.get("hidden_union") for d in g):   # fragments of one object under a cover: their union (_merge_hidden)
            meas = _union_meas(g, best)
        ag = [d for d in g if d["look"] is agent]
        # (re-check fix) an agent side bottom less than 1 cm under the best detection's top is the edge of a print or
        # part mask (_uncut_bottom kept its own edge), no bottom of this object: never copied (an item never floats at
        # its own top)
        side = [d["meas"] for d in ag if d["meas"].extra.get("side_bottom") and not d["cut"]
                and d["meas"].bottom_z <= meas.top_z - 0.01]
        if side and best["look"] is not agent:      # the side-measured bottom of the agent look beats a ring level
            meas.bottom_z = float(side[0].bottom_z)
            meas.origin = np.array([meas.origin[0], meas.origin[1], meas.bottom_z])
            meas.extra["side_bottom"] = True
        masks = {best["look"].look_id: best["mask"]}
        if ag:
            masks[agent.look_id] = max(ag, key=lambda d: d["mask"].n_px)["mask"]
        per_look: dict[int, np.ndarray] = {}
        for d in g:                                 # one point set per look: the largest
            lid = d["look"].look_id
            if lid not in per_look or len(d["points"]) > len(per_look[lid]):
                per_look[lid] = d["points"]
        pts = np.concatenate(list(per_look.values()))
        if len(pts) > config.SCAN_POINTS_MAX:       # uniform subsample
            pts = pts[np.linspace(0, len(pts) - 1, config.SCAN_POINTS_MAX).astype(int)]
        large = any(max(d["meas"].extents) > _LARGE or d["meas"].top_z - d["meas"].bottom_z > _LARGE for d in g)
        r, c, _ = geometry.project(np.r_[meas.centre_xy, meas.top_z], agent.K, agent.T_cam2world)
        rc = (int(round(float(r[0]))), int(round(float(c[0])))) if np.isfinite(r[0]) else (10 ** 6, 10 ** 6)
        return ScanItem(meas, bool(large), best["look"].look_id, masks, pts.astype(np.float32), rc)

    # ------------------------------------------------------------------------------------------------------------ images

    def crop(self, look: Look, mask: Mask | None, *, label: str) -> bytes:
        """224 px PNG crop of the look around `mask`, `label` (e.g. "#<id>") in the corner."""
        from PIL import Image, ImageDraw
        img = look.rgb
        H, W = img.shape[:2]
        win = img
        if mask is not None and np.asarray(mask.mask).any():
            rows, cols = np.nonzero(mask.mask)
            side = int(max(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1, 8) * 1.7)   # pad 0.35
            side = min(side, H, W)
            cy, cx = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
            r0, c0 = int(np.clip(cy - side // 2, 0, H - side)), int(np.clip(cx - side // 2, 0, W - side))
            win = img[r0:r0 + side, c0:c0 + side]   # shifted inside the image, never stretched
        im = Image.fromarray(np.ascontiguousarray(win)).resize((224, 224), Image.BILINEAR)
        _label(ImageDraw.Draw(im), (2, 2), label)
        return _png(im)

    def annotate_agent(self, look: Look, registry: "Registry", *, masks: dict[int, Mask] | None = None, size: int = 768) -> bytes:
        """Natural agent image resized to `size`: mask outlines (keyed by instance id), a "#<id>" label box at each projected
        top centre, and the legend "robot at top; image right = robot's left (+y); image bottom = toward camera (+x)"."""
        from PIL import Image, ImageDraw
        s = size / float(look.res)
        arr = np.asarray(Image.fromarray(np.ascontiguousarray(look.rgb)).resize((size, size), Image.BILINEAR)).copy()
        for iid, m in (masks or {}).items():
            mk = np.asarray(m.mask, dtype=bool)
            ys, xs = np.nonzero(mk & ~ndimage.binary_erosion(mk, iterations=max(1, int(round(1 / s)))))
            arr[np.clip((ys * s).astype(int), 0, size - 1), np.clip((xs * s).astype(int), 0, size - 1)] = _color(iid)
        im = Image.fromarray(arr)
        dr = ImageDraw.Draw(im)
        for inst in registry:
            top = _top_centre(inst)
            if top is None:
                continue
            r, c, dep = geometry.project(top, look.K, look.T_cam2world)
            if not (np.isfinite(r[0]) and dep[0] > 0):
                continue
            x, y = float(c[0]) * s, float(r[0]) * s
            if -20 <= x <= size + 20 and -20 <= y <= size + 20:
                _label(dr, (int(np.clip(x - 12, 0, size - 40)), int(np.clip(y - 16, 0, size - 18))), f"#{inst.id}")
        dr.rectangle([0, size - 18, min(size, int(dr.textlength(_LEGEND)) + 8), size], fill=(0, 0, 0))
        dr.text((4, size - 16), _LEGEND, fill=(255, 255, 255))
        return _png(im)

    # ------------------------------------------------------------------------------------------------------------ red

    def red_count(self, look: Look, burner_xy, plate_level: float, *, exclude: list[np.ndarray] = (),
                  radius: float | None = None) -> RedCount:
        """red_pixels on the burner disc (world xy within `radius` of `burner_xy`: the MEASURED burner radius + 1 cm, else
        the generic _RED_R; plate_level - 0.005 < z < plate_level + 0.012), minus pixels within 1.5 cm xy of `exclude`;
        `on` from the resolution-free fractions of config.RED."""
        w = look.world
        bx, by = float(burner_xy[0]), float(burner_xy[1])
        r = float(radius) + 0.01 if radius is not None and float(radius) > 0 else _RED_R
        with np.errstate(invalid="ignore"):
            region = (np.isfinite(w).all(-1) & (np.hypot(w[..., 0] - bx, w[..., 1] - by) <= r)
                      & (w[..., 2] > plate_level - 0.005) & (w[..., 2] < plate_level + 0.012))
        ex = _stack(exclude)
        if ex is not None and region.any():         # the xy of the registered movable instances near the burner
            ii = np.nonzero(region)
            near = cKDTree(ex[:, :2]).query(w[ii][:, :2].astype(np.float64), distance_upper_bound=_EXCL_R)[0] <= _EXCL_R
            region[ii[0][near], ii[1][near]] = False
        region_px = int(region.sum())
        red_px = int((region & red_pixels(look.rgb)).sum())
        R = config.RED
        visible = _disc_visible_frac(look, bx, by, plate_level, r, region_px)
        if region_px < R["min_region_px_1024"] * (look.res / 1024.0) ** 2:
            on = Tri.UNKNOWN
        elif red_px >= R["on_frac"] * region_px and red_px >= R["on_min_px"]:
            on = Tri.TRUE
        elif visible < R["min_visible_frac"]:      # most of the disc hidden (a pot on it, the arm): no red seen is no evidence
            on = Tri.UNKNOWN
        elif red_px <= R["off_frac"] * region_px:
            on = Tri.FALSE
        else:
            on = Tri.UNKNOWN
        return RedCount(region_px, red_px, int(look.res), on, visible=round(float(visible), 3))

    def text_mask(self, look: Look, text: str, *, roi: tuple[int, int, int, int] | None = None,
                  min_score: float = 0.3) -> Mask | None:
        """SAM3 TEXT-prompt mask (a part noun: "handle", "knob", "burner", ...) on the look's natural RGB; `roi` = (r0, r1,
        c0, c1): pixels outside it are greyed before the call and dropped from the mask (the part of THIS fixture). Not
        found / empty / RPC error after one retry -> None. Used by fixtures' part channels."""
        H, W = look.rgb.shape[:2]
        img = look.rgb
        keep = None
        if roi is not None:
            r0, r1, c0, c1 = (int(v) for v in roi)
            r0, r1, c0, c1 = max(0, r0), min(H, r1), max(0, c0), min(W, c1)
            if r1 <= r0 or c1 <= c0:
                return None
            keep = np.zeros((H, W), dtype=bool)
            keep[r0:r1, c0:c1] = True
            img = np.where(keep[..., None], look.rgb, np.uint8(127)).astype(np.uint8)
        res = None
        for attempt in range(2):
            self._stats["sam3_calls"] += 1
            try:
                res = self.sam3.segment(img, text_prompt=str(text), min_score=float(min_score))
                break
            except (ValueError, TypeError, KeyError):
                raise
            except Exception:  # noqa: BLE001  (RPC / transport failure: retry once, then no mask)
                self._stats["sam3_errors"] += 1
                if attempt == 0 and self.retry_s > 0:
                    time.sleep(self.retry_s)
        if res is None or not getattr(res, "found", False) or getattr(res, "mask", None) is None:
            return None
        m = np.asarray(res.mask, dtype=bool)
        if m.shape != (H, W):
            return None
        if keep is not None:
            m = m & keep
        if not m.any():
            return None
        rr, cc = np.nonzero(m)
        k = len(rr) // 2
        return Mask(look.look_id, m, float(res.score or 0.0), int(m.sum()), (int(rr[k]), int(cc[k])))

    def stats(self) -> dict:
        """Counters for result["perception"]: renders, render_wall_s, cache_hits, look_travel_steps, look_travel_wall_s
       ."""
        out = dict(self._stats)
        out["render_wall_s"] = round(out["render_wall_s"], 3)
        out["look_travel_wall_s"] = round(out["look_travel_wall_s"], 3)
        return out


# ---- module helpers (pure)

def _world_map(depth: np.ndarray, meta: dict) -> np.ndarray:
    """tools._world_from_depth as float32, NaN where non-finite, all-zero or outside WORKSPACE."""
    from robots.libero import tools
    w = tools._world_from_depth(np.asarray(depth, dtype=np.float64), meta)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(w).all(-1) & (np.abs(w).sum(-1) > 1e-6)
        for i, (lo, hi) in enumerate(config.WORKSPACE):
            ok &= (w[..., i] >= lo) & (w[..., i] <= hi)
    w = w.astype(np.float32)
    w[~ok] = np.nan
    return w


def _capsule(base, eef) -> np.ndarray:
    b = np.asarray(base, dtype=np.float64)
    return np.array([b, b + (0.0, 0.0, 0.333), np.asarray(eef, dtype=np.float64)])


def _window(look: Look, xyz: np.ndarray, r: float):
    """(row0, col0, world window) of +- r metres (at the point's depth) around the projection of `xyz`; None if behind the
    camera or outside the image."""
    rows, cols, dep = geometry.project(xyz, look.K, look.T_cam2world)
    if not np.isfinite(dep[0]) or dep[0] <= 1e-3 or not np.isfinite(rows[0]) or not np.isfinite(cols[0]):
        return None
    H, W = look.world.shape[:2]
    half = int(math.ceil(r * look.K[0, 0] / dep[0])) + 2
    r0, c0 = int(round(rows[0])), int(round(cols[0]))
    ra, rb, ca, cb = max(0, r0 - half), min(H, r0 + half + 1), max(0, c0 - half), min(W, c0 + half + 1)
    if ra >= rb or ca >= cb:
        return None
    return ra, ca, look.world[ra:rb, ca:cb].astype(np.float64)


def _nearest(look: Look, top_xyz, *, height: float, max_xy: float = 0.04, skip: list | None = None
             ) -> tuple[int, int] | None:
    """Perception.nearest_pixel (no Perception state: unbound stand-ins call it); `skip` (_inst_boxes of the exclude
    arrays): pixels inside another instance's box grown by _EXCL_R are no candidates (measure(): the inner floor of a
    bowl standing on a cookie box lies at the box's predicted top centre)."""
    t = np.asarray(top_xyz, dtype=np.float64).reshape(3)
    win = _window(look, t, max_xy)
    if win is None:
        return None
    ra, ca, w = win
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(w).all(-1) & (w[..., 2] >= t[2] - height - 0.01) & (w[..., 2] <= t[2] + 0.03)
    if skip and ok.any():
        ii = np.nonzero(ok)
        nb = _in_boxes(w[ii].astype(np.float64), skip, _EXCL_R)
        ok[ii[0][nb], ii[1][nb]] = False
    with np.errstate(invalid="ignore"):
        d = np.where(ok, np.hypot(w[..., 0] - t[0], w[..., 1] - t[1]), np.inf)
        # the object's own points first: a support pixel at the predicted xy (the window reaches 1 cm below the
        # predicted bottom) must not win over the object 1-2 cm beside it
        above = np.where(w[..., 2] > t[2] - height + 0.005, d, np.inf)
    for dd in (above, d):
        k = int(np.argmin(dd))
        if np.isfinite(dd.flat[k]) and dd.flat[k] <= max_xy:
            rr, cc = np.unravel_index(k, dd.shape)
            return int(ra + rr), int(ca + cc)
    return None


def _ori_err_deg(cur, rot) -> float:
    return float(np.degrees((rot * cur.inv()).magnitude()))


def _disc_visible_frac(look: Look, cx: float, cy: float, z: float, r: float, region_px: int) -> float:
    """region_px / the pixel area the whole disc (centre cx, cy, radius r, height z) would cover in this look: the shoelace
    area of its projected rim polygon, scaled by the share of disc points that project inside the image (camera model
    only). 1.0 when the projection is degenerate (the test then falls back to the count rules)."""
    t = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    rim = np.stack([cx + r * np.cos(t), cy + r * np.sin(t), np.full_like(t, z)], -1)
    rows, cols, d = geometry.project(rim, look.K, look.T_cam2world)
    if not (np.all(d > 0) and np.all(np.isfinite(rows)) and np.all(np.isfinite(cols))):
        return 1.0
    area = 0.5 * abs(float(np.dot(cols, np.roll(rows, 1)) - np.dot(rows, np.roll(cols, 1))))
    g = np.linspace(-r, r, 15)
    gx, gy = np.meshgrid(g, g)
    keep = np.hypot(gx, gy) <= r
    pts = np.stack([cx + gx[keep], cy + gy[keep], np.full(int(keep.sum()), z)], -1)
    pr, pc, pd = geometry.project(pts, look.K, look.T_cam2world)
    H, W = look.world.shape[:2]
    inside = float(np.mean((pd > 0) & (pr >= 0) & (pr < H) & (pc >= 0) & (pc < W)))
    expected = area * inside
    return 1.0 if expected < 1.0 else min(1.0, region_px / expected)


def _stack(exclude) -> np.ndarray | None:
    arrs = [np.asarray(a, dtype=np.float64).reshape(-1, 3) for a in (exclude or ()) if a is not None and np.size(a)]
    if not arrs:
        return None
    e = np.concatenate(arrs)
    e = e[np.isfinite(e).all(1)]
    return e if len(e) else None


def _near(pts: np.ndarray, ref: np.ndarray, r: float) -> np.ndarray:
    """Bool: points of `pts` within `r` (3-D) of any point of `ref`."""
    return cKDTree(ref).query(pts, distance_upper_bound=r)[0] <= r


def _look_tag(lk: Look) -> str:
    """Scan fate log name of a look: "L<look_id> agent|wrist"."""
    return f"L{lk.look_id} {'agent' if lk.camera is Camera.AGENT else 'wrist'}"


def _rc_s(rc) -> str:
    return f"({int(rc[0])},{int(rc[1])})"


def _meas_s(m: Measurement, why: dict) -> str:
    """Scan fate log text of a class-agnostic scan measurement and its `why` (_measure_mask)."""
    x = m.extra or {}
    ns = x.get("new_support_rc")
    return (f"o=({m.origin[0]:.3f},{m.origin[1]:.3f},{m.origin[2]:.3f}) ext=({m.extents[0]:.3f},{m.extents[1]:.3f})"
            f" h={m.top_z - m.bottom_z:.3f} occ={why.get('occ') or '-'} excl={why.get('excl', 0)}"
            f"{' (by ' + why['by'] + ')' if why.get('by') else ''}"
            f" sup={x.get('support_kind')}{' side' if x.get('side_bottom') else ''}"
            f"{' ns=' + _rc_s(ns) if ns is not None else ''}{' fallback' if x.get('fallback') else ''}"
            f"{' grown=' + x['grown'] if x.get('grown') else ''}")


def _fate(d: dict, text: str) -> None:
    """Append one step to a scan detection's fate (logged by scan() as one line per detection; no rule reads it)."""
    d.setdefault("fate", []).append(text)


def _group_stages(groups: list[list[dict]]) -> list[list[dict]]:
    """after the dedupe: _drop_partial -> _merge_large -> _merge_hidden, unchanged; each detection of a
    dropped or absorbed group gets that step in its fate (the scan fate log)."""
    out = groups
    for fn, text in ((_drop_partial, "_drop_partial: dropped"), (_merge_large, "_merge_large: merged into another group"),
                     (_merge_hidden, "_merge_hidden: union of fragments under a cover")):
        new = fn(out)
        for g in out:
            if not any(g is h for h in new):
                for d in g:
                    _fate(d, text)
        out = new
    return out


def _join(groups: list[list[dict]], d: dict, into: list[dict] | None = None) -> str:
    """Scan dedupe: the same object if the 3-D origins lie within 0.04 m and the heights within 0.02 m ([dd]); two
    `large` detections (a fixture: its height depends on the view, knob end seen or not) also if their centres lie within
    0.03 m and >= 30% of the smaller point set lies within 1 cm of the other's. Between two PARTIAL detections (border-cut
    or occluded) also if half of the smaller point set lies within 1 cm of the other's (partial views of a cabinet differ
    by > 4 cm). Two masks of ONE look are one object only when the smaller lies >= 50% inside the other (a part mask): a
    bowl on the burner and the stove seen without its knob end share an origin, yet are two masks of the wrist look. A
    group never takes a detection, and two groups never merge, when they hold different masks of one look (_clash). A
    detection that hits several groups merges them, except two groups that each hold a whole (uncut, unoccluded)
    detection: those are two objects (a SAM3 mask that merged two touching objects in one look must not fuse them).
    Returns what happened, for the scan fate log."""
    hit, clashed = [], 0
    for g in groups:
        if any(_same(d, e) for e in g):
            if _clash([d], g):
                clashed += 1                        # the same object by the rules, but another mask of one look
            else:
                hit.append(g)
    seeded = into is not None and not _clash([d], into)
    if seeded:                                      # the group the detection was seeded from
        hit = [into] + [g for g in hit if g is not into]
    note = (f" (clash with {clashed} group(s))" if clashed else "") + (" (seed group clash)" if into is not None
                                                                       and not seeded else "")
    if not hit:
        groups.append([d])
        return "new group" + note
    whole = any(not _partial(e) for e in hit[0])
    merged = apart = 0
    for g in hit[1:]:
        if (whole and any(not _partial(e) for e in g)) or _clash(hit[0], g):
            apart += 1
            continue                                # two whole objects / two masks of one look: d stays with hit[0]
        hit[0].extend(g)
        groups[:] = [h for h in groups if h is not g]   # by identity: == would compare the ndarray dataclasses
        whole = whole or any(not _partial(e) for e in g)
        merged += 1
    hit[0].append(d)
    return (("join seed group" if seeded else "join") + (f" +merged {merged} group(s)" if merged else "")
            + (f" ({apart} matching group(s) kept apart)" if apart else "") + note)


def _same(d: dict, e: dict) -> bool:
    """The [dd] dedupe test of _join: one object (same look: the smaller mask >= 50% inside the other; else 3-D
    origins within 0.04 m and heights within 0.02 m; two `large` ones with centres within 0.03 m and >= 30% point overlap;
    two partial ones with >= 50% point overlap)."""
    if e["look"] is d["look"]:
        return _inside(d, e) >= 0.5
    m, n = d["meas"], e["meas"]
    if (float(np.linalg.norm(m.origin - n.origin)) <= 0.04
            and abs((m.top_z - m.bottom_z) - (n.top_z - n.bottom_z)) <= 0.02):
        return True
    if (_large([d]) and _large([e]) and float(np.linalg.norm(m.centre_xy - n.centre_xy)) <= 0.03
            and _overlap(d, e) >= 0.3):
        return True                                 # one fixture: its height depends on the view (knob, side bottom)
    return _partial(d) and _partial(e) and _overlap(d, e) >= 0.5


def _fused(g: Mask, other: np.ndarray, W: np.ndarray) -> bool:
    """ the SAM3 mask `other` of look world map `W` is ANOTHER object fused into the flush-face grown mask `g`:
    >= 70% of it lies inside g, it does not hold g's prompt pixel, and the rest of g (g without `other`) lies mostly
    (>= 50% of its points) outside other's footprint (min-area rectangle of its points + 1 cm): an equal-height box
    touching the printed one. The printed object's own body mask without its prints (the rest = the prints, inside its
    footprint) is the same object."""
    n = int(other.sum())
    r, c = int(g.prompt_rc[0]), int(g.prompt_rc[1])
    if n == 0 or float((other & g.mask).sum()) < 0.7 * n or bool(other[r, c]):
        return False
    q = W[other].astype(np.float64)
    q = q[np.isfinite(q).all(1)]
    rest = W[g.mask & ~other].astype(np.float64)
    rest = rest[np.isfinite(rest).all(1)]
    if len(q) < 3 or not len(rest):
        return False
    q, rest = q[:: max(1, len(q) // 2000)], rest[:: max(1, len(rest) // 2000)]
    ctr, yaw, (l1, l2) = geometry.min_area_rect(q[:, :2])
    d = rest[:, :2] - np.asarray(ctr, dtype=np.float64)
    u, v = d @ (math.cos(yaw), math.sin(yaw)), d @ (-math.sin(yaw), math.cos(yaw))
    return float(((np.abs(u) <= l1 / 2 + 0.01) & (np.abs(v) <= l2 / 2 + 0.01)).mean()) < 0.5


def _low_outside_face(P: np.ndarray, s: float) -> float:
    """Share of a grown component's points below its face (z < s - 0.005) whose 1 cm xy cell is not within one cell of a
    face cell (|z - s| <= 0.005): an object's own side faces stand under the rim of its face; a fused lower
    neighbour (a butter beside the pudding) or the plate under a box spreads beyond it. 0 without face or low points."""
    face = P[np.abs(P[:, 2] - s) <= 0.005, :2]
    low = P[P[:, 2] < s - 0.005, :2]
    if not len(face) or not len(low):
        return 0.0
    fi, li = np.floor(face / 0.01).astype(np.int64), np.floor(low / 0.01).astype(np.int64)
    lo = np.minimum(fi.min(0), li.min(0)) - 1
    g = np.zeros(tuple(np.maximum(fi.max(0), li.max(0)) - lo + 2), dtype=bool)
    g[tuple((fi - lo).T)] = True
    g = ndimage.binary_dilation(g, structure=np.ones((3, 3), dtype=bool))
    return float((~g[tuple((li - lo).T)]).mean())


def _lying(cls: ClassPrior | None, height: float, long_ext: float) -> bool:
    """lying test of _finish [dd]: a class at least 5 cm tall measured lower than 0.6 x its height, whose mask is
    either long (p2-p98 long extent > 0.8 x the class height: the whole toppled body) or as high as a side the class can
    rest on (between its smaller and larger footprint side, +- the 0.015 class-height tolerance). SAM3
    often masks one section of a toppled body (a chamber or the waist band of a lying moka pot); that part is as high as
    the lying body but short."""
    if cls is None:
        return False
    H = float(cls.size[2])
    if H < 0.05 or height >= 0.6 * H:
        return False
    a, b = float(cls.size[0]), float(cls.size[1])
    return long_ext > 0.8 * H or min(a, b) - 0.015 <= height <= max(a, b) + 0.015


def _ridge_yaw(pts: np.ndarray, cell: float, z_mid: float) -> float:
    """Axis heading (mod pi, into (-pi/2, pi/2]) of a body lying on its side from its visible top [dd]: the
    height map (highest point per `cell` xy cell, the _area_points grid; the raw points under 30 cells) above `z_mid`
    (the upper half of the lying body, where its top is one surface over xy; all cells if fewer than 6 lie there) fitted
    with z = c + b.p + p'Qp; the axis = the eigenvector of Q nearest zero curvature (a lying cylinder, bottle or pot is
    straight along its axis and curved across it)."""
    ij = np.floor(pts[:, :2] / cell).astype(np.int64)
    u, inv = np.unique(ij, axis=0, return_inverse=True)
    if len(u) < 30:
        q = pts
    else:
        z = np.full(len(u), -np.inf)
        np.maximum.at(z, inv.ravel(), pts[:, 2])
        q = np.column_stack([(u + 0.5) * cell, z])
    up = q[q[:, 2] >= z_mid]
    q = up if len(up) >= 6 else q
    p = q[:, :2] - q[:, :2].mean(0)
    A = np.column_stack([np.ones(len(q)), p, p[:, 0] ** 2, p[:, 0] * p[:, 1], p[:, 1] ** 2])
    c = np.linalg.lstsq(A, q[:, 2], rcond=None)[0]
    _w, v = np.linalg.eigh(np.array([[c[3], c[4] / 2.0], [c[4] / 2.0, c[5]]]))
    return geometry.wrap(2.0 * math.atan2(v[1, 1], v[0, 1])) / 2.0


def _lying_on(pts: np.ndarray, look: Look, top_z: float, support_z: float, cls: ClassPrior) -> bool:
    """Exemption of the part rule: the _finish lying test on the measurement the part rule would produce (bottom =
    the support): top - support < 0.6 x the class height and the long p2-p98 extent > 0.8 x it (a toppled bottle on a
    box). The support-based height, not the side-bottom height: a mug's rim fragment with its handle
    is short and long by itself, yet the whole mug standing on the support is no lying object."""
    H = float(cls.size[2])
    if H < 0.05 or top_z - support_z >= 0.6 * H:
        return False
    d = float(np.median(np.linalg.norm(pts - look.T_cam2world[:3, 3], axis=1)))
    xy = _area_points(pts[:, :2], max(0.002, 1.6 * d / float(look.K[0, 0])))
    _c, ext = geometry.extent_mid(xy, _pca_yaw(xy))
    return float(ext[0]) > 0.8 * H


def _part_of_below(mask: np.ndarray, below: np.ndarray, top_z: float, bottom: float, support_z: float) -> bool:
    """Class-free form [dd]: the mask SAM3 returns under a raised side bottom
    (`below`) is the measured mask's own whole object, not its support, when it holds >= 50% of the mask's pixels (the
    _join part rule: a support below an object never contains the object's mask) and the mask is less than half as tall
    as its top above the support (LEAD 146's 0.5: a cap, lid or rim; a whole object merged with its support by SAM3, a
    bowl on a ramekin, is half its stack or more and stays a stack)."""
    n = int(mask.sum())
    return n > 0 and float((mask & below).sum()) >= 0.5 * n and top_z - bottom < 0.5 * (top_z - support_z)


def _seed_join_ok(d: dict, g: list[dict]) -> tuple[bool, float]:
    """[dd] The agent detection `d` prompted at the projected top centre of group `g` joins g (into=g, past
    _join's tests) only when it is that object by the dedupe rule (_same with a member) or its measured box (+ 1 cm,
    not above its top + 2 cm: a part standing up to 2 cm proud, _part_on_top) holds >= 50% of g's best points: a mask
    of an object in front of a hidden one (or a neighbour under the projected centre) is not forced into the group
   . Returns (joins, held fraction)."""
    held = _in_box(_sub(_best(g), 2000), d["meas"], 0.01, dz=0.02)
    return any(_same(d, e) for e in g) or held >= 0.5, held


def _suppressor(p: Proposal, wdets: list[dict]) -> tuple[dict, str] | None:
    """The wrist detection that suppresses the agent proposal `p`: the nearest whose
    measured centre lies within 0.05 m (xy), else one whose measured xy box (+ 0.01 m) holds p's xyz (not above its top
    + 0.01); None: p is prompted."""
    xyz = np.asarray(p.xyz, dtype=np.float64).reshape(1, 3)
    near = [(float(np.hypot(*(np.asarray(d["meas"].centre_xy) - xyz[0, :2]))), d) for d in wdets]
    near = [(dist, d) for dist, d in near if dist <= 0.05]
    if near:
        dist, d = min(near, key=lambda t: t[0])
        return d, f"{dist:.3f} m away"
    for d in wdets:
        if _in_box(xyz, d["meas"], 0.01) > 0:
            return d, "holds its xyz in its box"
    return None


def _log_proposal(lk: Look, name: str, p: Proposal, base: float, edge: bool) -> None:
    """Scan fate log: one proposal blob as it is prompted."""
    (x0, x1), (y0, y1) = p.xy_range
    logger.info("scan proposal %s %s rc=%s xyz=(%.3f,%.3f,%.3f) n_px %d ext=(%.3f,%.3f) level %d base %.4f%s",
                _look_tag(lk), name, _rc_s((p.row, p.col)), *p.xyz, p.n_px, x1 - x0, y1 - y0, p.level, base,
                " border" if edge else "")


def _log_coverage(blobs: list[tuple], dets: list[dict]) -> None:
    """End-of-scan summary: per proposal blob, the share of its pixels covered by the masks of the look's
    detections and by those of each item (a blob no item covers is an object the scan lost)."""
    for lk, name, p, px in blobs:
        if px is None:
            continue
        rows, cols, _down = px
        own = [d for d in dets if d["look"] is lk]
        cov = np.zeros(len(rows), dtype=bool)
        per: dict = {}
        for d in own:
            hit = d["mask"].mask[rows, cols]
            cov |= hit
            if hit.any() and d.get("item") is not None:
                per[d["item"]] = per.get(d["item"], np.zeros(len(rows), dtype=bool)) | hit
        items = ", ".join(f"item {i} {float(h.mean()):.2f}" for i, h in sorted(per.items())) or "no item"
        logger.info("scan blob %s %s rc=%s n_px %d: %.2f covered by detections (%s)", _look_tag(lk), name,
                    _rc_s((p.row, p.col)), p.n_px, float(cov.mean()) if len(cov) else 0.0, items)


def _rle(m: np.ndarray) -> str:
    """bbox (r0, c0, r1, c1) and the row-major run lengths of the mask inside it, starting with a 0-run."""
    rr, cc = np.nonzero(m)
    if not len(rr):
        return "empty"
    r0, r1, c0, c1 = int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1
    f = m[r0:r1, c0:c1].ravel().astype(np.int8)
    runs = np.diff(np.r_[0, np.flatnonzero(np.diff(f)) + 1, f.size])
    if f[0]:
        runs = np.r_[0, runs]
    return f"bbox=({r0},{c0},{r1},{c1}) rle0={','.join(str(int(v)) for v in runs)}"


def _inside(a: dict, b: dict) -> float:
    """Fraction of the smaller of two masks (same look) that lies inside the other."""
    ma, mb = a["mask"].mask, b["mask"].mask
    n = min(int(ma.sum()), int(mb.sum()))
    return float((ma & mb).sum()) / n if n else 0.0


def _clash(g: list[dict], h: list[dict]) -> bool:
    """Two detection lists hold different masks of one look (neither >= 50% inside the other): two objects."""
    return any(a["look"] is b["look"] and a is not b and _inside(a, b) < 0.5 for a in g for b in h)


def _partial(d: dict) -> bool:
    return bool(d["cut"] or d["meas"].occluded)


def _sub(d: dict, n: int) -> np.ndarray:
    k = f"sub{n}"
    if k not in d:
        d[k] = d["points"][:: max(1, len(d["points"]) // n)]
    return d[k]


def _drop_partial(groups: list[list[dict]]) -> list[list[dict]]:
    """A group seen only cut by the border or occluded whose points lie >= 70% inside the measured xy box (+ 1 cm) of
    another group with a larger footprint, and not above its top, is a fragment of that object or of something hidden
    under it (registered by the side-bottom rule, which is never dropped): dropped [dd]. When the two groups hold
    different masks of one look (_clash: another object) only if 70% of its points lie 2 cm below that top too (inside
    the fixture, e.g. a bowl in an open drawer); a plate standing on the burner is kept."""
    keep = []
    for g in groups:
        pts = np.concatenate([_sub(d, 2000) for d in g])
        if (_only_partial(g) and len(pts)
                and any(h is not g and _area_of(h) > _area_of(g)
                        and _in_box(pts, _best(h)["meas"], 0.01, dz=-0.02 if _clash(g, h) else 0.01) >= 0.7
                        for h in groups)):
            continue
        keep.append(g)
    return keep


def _merge_large(groups: list[list[dict]]) -> list[list[dict]]:
    """Two groups of one fixture seen in different parts (a wrist look without the stove's knob end, a cabinet side from
    the agent look; origins > 4 cm apart, little point overlap): both `large`, at least one seen only partially, no clash,
    and >= 70% of one group's points inside the other's measured xy box (+ 2 cm) and not above its top (+ 1 cm) -> one
    group [dd]."""
    out = list(groups)
    merged = True
    while merged:
        merged = False
        for i, g in enumerate(out):
            for h in out[i + 1:]:
                if (not (_large(g) and _large(h)) or not (all(map(_partial, g)) or all(map(_partial, h)))
                        or _clash(g, h)):
                    continue
                pg, ph = (np.concatenate([_sub(d, 2000) for d in x]) for x in (g, h))
                if max(_in_box(pg, _best(h)["meas"], 0.02), _in_box(ph, _best(g)["meas"], 0.02)) >= 0.7:
                    g.extend(h)
                    out = [x for x in out if x is not h]
                    merged = True
                    break
            if merged:
                break
    return out


def _merge_hidden(groups: list[list[dict]]) -> list[list[dict]]:
    """Fragments of one object hidden under a cover (a bowl standing on a
    cookie box leaves its back face to one wrist look and its front face to the agent look, two groups 6.6 cm apart): two
    or more groups, none `large`, whose tops lie within 2.5 cm below to 1 cm above the lowest points (p2 z) of one cover
    group (the cover stands on them; its measured bottom may be the ring level, the table), >= 70% of each one's points
    inside the cover's measured xy box (+ 1 cm), and no two of them holding different masks of one look (_clash) -> one
    group whose item measures the union of their points (_union_meas) [dd]. Two objects never stand together under one
    bowl in the 80 layouts."""
    out = list(groups)
    for c in list(out):
        if not any(c is x for x in out) or _large(c):
            continue
        cm = _best(c)["meas"]
        low = float(np.percentile(np.concatenate([_sub(d, 2000) for d in c])[:, 2], 2))
        frag = [g for g in out if g is not c and not _large(g)
                and low - 0.025 <= _best(g)["meas"].top_z <= low + 0.01
                and _in_box(np.concatenate([_sub(d, 2000) for d in g]), cm, 0.01) >= 0.7]
        if len(frag) < 2 or any(_clash(a, b) for i, a in enumerate(frag) for b in frag[i + 1:]):
            continue
        merged = [d for g in frag for d in g]
        for d in merged:
            d["hidden_union"] = True
        out = [x for x in out if not any(x is g for g in frag)] + [merged]
    return out


def _union_meas(g: list[dict], best: dict) -> Measurement:
    """Class-agnostic Measurement of the union of a merged fragment group (_merge_hidden): one point set per look (the
    largest), area-uniform xy, the p2-p98 extent middle at the principal axis; top = the highest member top, bottom = the
    lowest member bottom, origin = (centre, bottom); occluded; best's look, sigma and extra."""
    per_look: dict[int, np.ndarray] = {}
    for d in g:
        lid = d["look"].look_id
        if lid not in per_look or len(d["points"]) > len(per_look[lid]):
            per_look[lid] = d["points"]
    P = np.concatenate(list(per_look.values())).astype(np.float64)
    xy = _area_points(P[:, :2], 0.003)
    yaw = _pca_yaw(xy)
    centre, ext = geometry.extent_mid(xy, yaw)
    bm = best["meas"]
    top, bottom = max(d["meas"].top_z for d in g), min(d["meas"].bottom_z for d in g)
    return Measurement(np.array([centre[0], centre[1], bottom], dtype=np.float64), float(top), float(bottom),
                       np.asarray(centre, dtype=np.float64), float(yaw), (float(ext[0]), float(ext[1])),
                       float(max(d["meas"].sigma_xy for d in g)), float(max(d["meas"].sigma_z for d in g)), int(len(P)),
                       bm.look_id, False, True, dict(bm.extra))


def _only_partial(g: list[dict]) -> bool:
    """Every detection of the group cut by the border or occluded, none a registered support."""
    return not any((not d["cut"] and not d["meas"].occluded) or d.get("support") for d in g)


def _large(g: list[dict]) -> bool:
    """The `large` rule of _scan_item: > _LARGE extent or tall in any detection."""
    return any(max(d["meas"].extents) > _LARGE or d["meas"].top_z - d["meas"].bottom_z > _LARGE for d in g)


def _area_of(g: list[dict]) -> float:
    m = _best(g)["meas"]
    return m.extents[0] * m.extents[1]


def _in_box(pts: np.ndarray, m: Measurement, pad: float, dz: float = 0.01) -> float:
    """Fraction of `pts` inside the measured xy box of `m` (+ pad) and not above its top + dz."""
    if not len(pts):
        return 0.0
    y = 0.0 if m.yaw is None else float(m.yaw)
    d = pts[:, :2] - m.centre_xy
    u, v = d @ (math.cos(y), math.sin(y)), d @ (-math.sin(y), math.cos(y))
    return float(((np.abs(u) <= m.extents[0] / 2 + pad) & (np.abs(v) <= m.extents[1] / 2 + pad)
                  & (pts[:, 2] <= m.top_z + dz)).mean())


def _best(g: list[dict]) -> dict:
    """The detection a scan item keeps: whole (not cut by the border) and unoccluded first, then a top-down wrist look
    (the one whose eef is nearest above the object), then the agent look. Among partial views: those showing >= 50% of
    the group's largest footprint first (an uncut sliver between the wrist fingers must not beat a border-cut view of
    almost the whole object), then uncut, unoccluded, the largest footprint. A whole detection
    that is a PART standing on another whole detection of the group (_part_on_top: the moka lid knob over the agent mask
    of the whole pot) ranks after every whole non-part, before the wrist / agent preference."""
    amax = max(d["meas"].extents[0] * d["meas"].extents[1] for d in g)
    whole = [d for d in g if not (d["cut"] or d["meas"].occluded)]
    parts = {id(d) for d in whole if any(b is not d and _part_on_top(d, b) for b in whole)} if len(whole) > 1 else set()

    def key(d):
        m, wrist = d["meas"], d["look"].camera is Camera.WRIST
        if d["cut"] or m.occluded:                  # only partial views: the most complete footprint
            a = m.extents[0] * m.extents[1]
            return (True, a < 0.5 * amax, d["cut"], m.occluded, -a, 0.0)
        return (False, id(d) in parts, False, not wrist,
                float(np.linalg.norm(d["look"].eef_pos[:2] - m.centre_xy)) if wrist else -m.n_points, 0.0)
    return min(g, key=key)


def _part_on_top(d: dict, b: dict) -> bool:
    """[dd] Whole detection d is a part standing on the larger whole detection b: d's footprint < 50% of b's,
    >= 70% of d's points inside b's measured xy box (+ 1 cm) and not above its top + 2 cm (the scan's 2 cm top
    tolerance [dd]: a lid knob standing proud of its pot body), d's support a flat level
    above b's bottom + 0.02 inside b's height (d stands ON b: a box hidden under a bowl is not the bowl's part) and d's
    top within 0.02 m of b's top, and b's own top outside d's measured box + 1 cm (p95 z of b's points there) within 0.02 m of
    d's top too (a pot's rim around its lid knob; not a cabinet top 5 cm under the bowl that a merged
    cabinet + bowl agent mask holds). The existing 50% / 70% / 1 cm / 2 cm constants of the scan rules."""
    md, mb = d["meas"], b["meas"]
    if not md.extents[0] * md.extents[1] < 0.5 * (mb.extents[0] * mb.extents[1]):
        return False
    sz = md.extra.get("support_z")
    if md.extra.get("support_kind") != "flat_level" or sz is None or not mb.bottom_z + 0.02 < float(sz) <= mb.top_z:
        return False
    if abs(md.top_z - mb.top_z) > 0.02 or _in_box(_sub(d, 2000), mb, 0.01, dz=0.02) < 0.7:
        return False
    q = _sub(b, 2000)
    y = 0.0 if md.yaw is None else float(md.yaw)
    u = (q[:, :2] - md.centre_xy) @ np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]])
    rest = q[(np.abs(u[:, 0]) > md.extents[0] / 2 + 0.01) | (np.abs(u[:, 1]) > md.extents[1] / 2 + 0.01)]
    return len(rest) > 0 and abs(float(np.percentile(rest[:, 2], 95)) - md.top_z) <= 0.02


def _overlap(a: dict, b: dict) -> float:
    """Fraction of the smaller detection's points (400 sampled) within 1 cm of the other's."""
    if not len(a["points"]) or not len(b["points"]):
        return 0.0
    small, big = (a, b) if len(a["points"]) <= len(b["points"]) else (b, a)
    return float(_near(_sub(small, 400), _sub(big, 20000), 0.01).mean())


def _stands_on(q: np.ndarray, bot: float, sup_top: float, sup_box) -> bool:
    """Scan form of the "stands on" test for the points `q` (bottom `bot`) of one mask on another mask (top
    `sup_top`, xy box `sup_box`): the support's top within 0.02 m of the bottom and the xy box of the object's points
    above that top (+ 0.01) overlapping the support's box by >= 50% of the smaller. The object's own part above the
    support decides, so a mask that bled into a low neighbour does not make that neighbour its support."""
    if sup_box is None or abs(sup_top - bot) > 0.02:
        return False
    up = q[q[:, 2] > sup_top + 0.01]
    if len(up) < 10:
        return False
    return _box_overlap((np.percentile(up[:, :2], 2, axis=0), np.percentile(up[:, :2], 98, axis=0)), sup_box) >= 0.5


def _box_overlap(a, b) -> float:
    """Overlap of two axis-aligned xy boxes ((lo, hi) pairs) as a fraction of the smaller box's area."""
    if a is None or b is None:
        return 0.0
    wh = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
    small = min(float(np.prod(np.maximum(a[1] - a[0], 1e-4))), float(np.prod(np.maximum(b[1] - b[0], 1e-4))))
    return float(np.prod(np.maximum(wh, 0.0))) / small


def _touches_border(m: np.ndarray) -> bool:
    return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else 0.0


def _area(xy: np.ndarray, cell: float = 0.01) -> float:
    """Footprint area (m^2) of xy points as occupied cells of a 1 cm grid."""
    if not len(xy):
        return 0.0
    return float(len(np.unique(np.floor(xy / cell).astype(np.int64), axis=0))) * cell * cell


def _inst_boxes(exclude) -> list[tuple]:
    """Per `exclude` array (one registered instance's footprint_points): (centre, yaw, half sides, z low, z high) of
    the min-area rectangle of its xy and its z range."""
    out = []
    for a in exclude or ():
        e = np.asarray(a, dtype=np.float64).reshape(-1, 3) if a is not None else np.zeros((0, 3))
        e = e[np.isfinite(e).all(1)]
        if len(e) < 3:
            continue
        c, yaw, (l1, l2) = geometry.min_area_rect(e[:, :2])
        out.append((np.asarray(c, dtype=np.float64), float(yaw), 0.5 * l1, 0.5 * l2, float(e[:, 2].min()), float(e[:, 2].max())))
    return out


def _in_boxes(pts: np.ndarray, boxes: list[tuple], pad: float) -> np.ndarray:
    """Bool: points inside any of the _inst_boxes grown by `pad` (xy and z)."""
    out = np.zeros(len(pts), dtype=bool)
    for c, yaw, hu, hv, z0, z1 in boxes:
        d = pts[:, :2] - c
        u, v = d @ (math.cos(yaw), math.sin(yaw)), d @ (-math.sin(yaw), math.cos(yaw))
        out |= ((np.abs(u) <= hu + pad) & (np.abs(v) <= hv + pad) & (pts[:, 2] >= z0 - pad) & (pts[:, 2] <= z1 + pad))
    return out


def _covered(po: np.ndarray, top_z: float, exclude: np.ndarray | None, cls: ClassPrior) -> bool:
    """A registered instance lies over the object [dd]: >= 50% of the 1 cm cells within half the class's short side of
    the predicted origin hold an `exclude` point above the measured top + 5 mm (a bowl standing on a cookie box hides
    the box's top and, from each camera, its far part; a neighbour beside the object covers no such cell)."""
    if exclude is None or not len(exclude):
        return False
    r = 0.5 * min(float(cls.size[0]), float(cls.size[1]))
    e = exclude[(exclude[:, 2] > top_z + 0.005) & (np.hypot(exclude[:, 0] - po[0], exclude[:, 1] - po[1]) <= r)]
    if not len(e):
        return False
    g = np.arange(-r + 0.005, r, 0.01)
    gx, gy = np.meshgrid(g, g)
    inside = np.hypot(gx, gy) <= r
    cells = set(map(tuple, np.floor((np.c_[gx[inside], gy[inside]]) / 0.01).astype(int)))
    hit = set(map(tuple, np.floor((e[:, :2] - np.asarray(po[:2])) / 0.01).astype(int)))
    return len(cells & hit) >= 0.5 * len(cells)


def _restore_cut(xy: np.ndarray, cut_xy: np.ndarray, yaw: float, cls: ClassPrior, centre, ext):
    """An object touching an excluded neighbour loses its points within 1.5 cm of the neighbour's: on each principal
    axis whose measured p2-p98 extent is short of the full one and whose removed points lie beyond ONE end only (>= 50%
    beyond it, <= 5% beyond the other; a round object's cut lens also lies inside the kept range), that end is moved
    toward the full extent from the other end, never past the farthest removed point (their p98: a hidden part is never
    invented). Full = the other axis's extent for round classes, else 0.96 x the class side the fragment can show on that
    axis: the long side only where its extent already exceeds the short side (a sliver's extent order says nothing about
    the class yaw). Cut points on both sides of an axis: nothing restored on it."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    lo = [float(np.percentile(xy @ a, 2)) for a in (u, v)]
    hi = [float(np.percentile(xy @ a, 98)) for a in (u, v)]
    if cls.symmetric_yaw:
        full = [max(ext)] * 2
    else:
        big, small = 0.96 * max(cls.size[0], cls.size[1]), 0.96 * min(cls.size[0], cls.size[1])
        full = [big if hi[k] - lo[k] > small + 0.003 else small for k in range(2)]
    for k, a in enumerate((u, v)):
        c = cut_xy @ a
        if hi[k] - lo[k] >= full[k] - 0.003 or not len(c):
            continue
        up, down = float((c > hi[k]).mean()), float((c < lo[k]).mean())
        if up >= 0.5 and down <= 0.05:
            hi[k] = max(hi[k], min(lo[k] + full[k], float(np.percentile(c, 98))))
        elif down >= 0.5 and up <= 0.05:
            lo[k] = min(lo[k], max(hi[k] - full[k], float(np.percentile(c, 2))))
    centre = (lo[0] + hi[0]) / 2 * u + (lo[1] + hi[1]) / 2 * v
    return centre, (hi[0] - lo[0], hi[1] - lo[1])


def _area_points(xy: np.ndarray, cell: float = 0.002) -> np.ndarray:
    """Centres of the occupied `cell` grid cells of xy points (area-uniform; the raw points if fewer than 30 cells)."""
    u = np.unique(np.floor(xy / cell).astype(np.int64), axis=0)
    return (u + 0.5) * cell if len(u) >= 30 else xy


def _held_frame(xy: np.ndarray, cls: ClassPrior, cam_xy) -> tuple[float, np.ndarray, tuple[float, float]]:
    """(yaw, centre, extents) of the xy points of a held object (measure_held) or of one whose far part the hand or a cover
    hides (measure, `far_hidden`), the camera at `cam_xy` [dd]. Round classes
    (`symmetric_yaw`): the extent middle, replaced by the centre of the class circle through the outline (_round_centre,
    with the top behind the palm only the camera-side arc of the wall is seen, its extent middle sits ~r/2 toward the
    camera). Other classes: the class box at the yaw of _box_yaw (an L of two side faces tied the min-area rectangle
    between the box axes and the diagonal); the class sides go on the two axes so that no
    extent exceeds its side (+ 5 mm) and an axis across the view (|cos| to the camera < 0.3, both its ends seen) shows its
    whole side (+- 8 mm); else the longer side on the longer extent. Centre = the p2-p98 extent middle; an axis shorter
    than its side by > 5 mm that points at the camera (|cos| >= 0.3) was seen without its far part (the palm hides the far
    half of a low box's top): the box is extended away from the camera from the seen edge."""
    if cls.symmetric_yaw:
        yaw = _pca_yaw(xy)
        centre, ext = geometry.extent_mid(xy, yaw)
        r = 0.25 * (float(cls.size[0]) + float(cls.size[1]))
        c = _round_centre(xy, r)
        if c is not None and float(np.linalg.norm(c - centre)) <= r:
            centre = c
        return yaw, np.asarray(centre, dtype=np.float64), ext
    yaw = _box_yaw(xy, cls)
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    lo = [float(np.percentile(xy @ a, 2)) for a in (u, v)]
    hi = [float(np.percentile(xy @ a, 98)) for a in (u, v)]
    ext = [hi[k] - lo[k] for k in range(2)]
    mid = [(lo[k] + hi[k]) / 2.0 for k in range(2)]
    to_cam = np.asarray(cam_xy, dtype=np.float64)[:2] - (mid[0] * u + mid[1] * v)
    n = float(np.linalg.norm(to_cam))
    cos = [float(to_cam @ a) / n if n > 1e-9 else 0.0 for a in (u, v)]
    big, small = max(float(cls.size[0]), float(cls.size[1])), min(float(cls.size[0]), float(cls.size[1]))

    def misfit(sides) -> float:
        return sum(max(ext[k] - sides[k] - 0.005, 0.0) + (max(sides[k] - ext[k] - 0.008, 0.0) if abs(cos[k]) < 0.3 else 0.0)
                   for k in range(2))
    fa, fb = misfit((big, small)), misfit((small, big))
    sides = (big, small) if fa < fb or (fa == fb and ext[0] >= ext[1]) else (small, big)
    for k in range(2):
        if ext[k] < sides[k] - 0.005 and abs(cos[k]) >= 0.3:
            mid[k] = lo[k] + sides[k] / 2.0 if cos[k] < 0 else hi[k] - sides[k] / 2.0
    if sides[0] < sides[1]:                         # yaw = the long side's heading (min_area_rect's convention)
        yaw, ext = yaw + math.pi / 2, ext[::-1]
    return geometry.wrap(2.0 * yaw) / 2.0, mid[0] * u + mid[1] * v, (ext[0], ext[1])


def _box_yaw(xy: np.ndarray, cls: ClassPrior) -> float:
    """Yaw in [0, pi/2) of a held object's box frame from its visible xy points: over 0.5 deg steps, the p2-p98 extents at
    each yaw; cost = the extents' excess over the class footprint (+ 5 mm, the better side assignment: a diagonal of an L
    or of a top face exceeds it) + the mean distance of the points to the nearest edge of their own p2-p98 box (side faces
    lie on its edges at the box yaw only). The extents tie between the box axes and the diagonal (the L's hull is a right
    triangle), the class footprint does not."""
    a = np.radians(np.arange(0.0, 90.0, 0.5))
    pu = xy @ np.stack([np.cos(a), np.sin(a)])      # (n, angles)
    pv = xy @ np.stack([-np.sin(a), np.cos(a)])
    lu, hu = np.percentile(pu, 2, axis=0), np.percentile(pu, 98, axis=0)
    lv, hv = np.percentile(pv, 2, axis=0), np.percentile(pv, 98, axis=0)
    eu, ev = hu - lu, hv - lv
    s0, s1 = float(cls.size[0]), float(cls.size[1])
    ex_a = np.maximum(eu - s0 - 0.005, 0.0) + np.maximum(ev - s1 - 0.005, 0.0)   # body x along yaw
    ex_b = np.maximum(eu - s1 - 0.005, 0.0) + np.maximum(ev - s0 - 0.005, 0.0)
    near = np.minimum(np.minimum(np.abs(pu - lu), np.abs(hu - pu)), np.minimum(np.abs(pv - lv), np.abs(hv - pv)))
    cost = np.minimum(ex_a, ex_b) + near.mean(0)
    return float(a[int(np.argmin(cost))])


def _round_centre(xy: np.ndarray, r: float) -> np.ndarray | None:
    """Centre of the circle of radius `r` through the outline of the xy points (3 mm grid, 3x3 closing, holes
    filled): the radius-fixed vote (_circle_vote without its free-radius refit, which slides along a short arc), then a
    radius-fixed least-squares refit on the outline cells within 6 mm of the voted circle. A full disc (top seen) and the
    camera-side arc of the wall (top behind the palm) give the same centre. None if no circle wins the vote."""
    cell = 0.003
    ij = np.floor(xy / cell).astype(np.int64)
    i0 = ij.min(0) - 3
    g = np.zeros(tuple(ij.max(0) - i0 + 4), dtype=bool)
    g[tuple((ij - i0).T)] = True
    g = ndimage.binary_fill_holes(ndimage.binary_closing(g, structure=np.ones((3, 3), dtype=bool)))
    e = (np.argwhere(g & ~ndimage.binary_erosion(g)) + i0 + 0.5) * cell
    c = _circle_vote(e, r, refit=False)
    if c is None:
        return None
    for _ in range(2):                              # inliers of the current circle, then the refit
        on = e[np.abs(np.linalg.norm(e - c, axis=1) - r) <= 0.006]
        if len(on) < 8:
            break
        c = _fixed_circle(on, r, c)
    return np.asarray(c, dtype=np.float64)


def _fixed_circle(e: np.ndarray, r: float, c0) -> np.ndarray:
    """Gauss-Newton centre of the circle of the fixed radius `r` closest (least squares of |p - c| - r) to the points `e`,
    from `c0`."""
    c = np.asarray(c0, dtype=np.float64).copy()
    for _ in range(20):
        d = e - c
        n = np.linalg.norm(d, axis=1)
        ok = n > 1e-9
        if ok.sum() < 3:
            break
        step = np.linalg.lstsq(-d[ok] / n[ok, None], -(n[ok] - r), rcond=None)[0]
        c += step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return c


def _pca_yaw(xy: np.ndarray) -> float:
    """Heading of the principal axis of xy points, mod pi into (-pi/2, pi/2]."""
    d = xy - xy.mean(0)
    _ev, v = np.linalg.eigh(d.T @ d / max(len(d), 1))
    a = v[:, -1]
    return geometry.wrap(2.0 * math.atan2(a[1], a[0])) / 2.0


def _components(ys, xs, sel, min_px: int) -> list[np.ndarray]:
    """Index arrays (into ys / xs) of the 8-connected components of the selected pixels, >= min_px each."""
    idx = np.flatnonzero(sel)
    if len(idx) < min_px:
        return []
    y, x = ys[idx], xs[idx]
    y0, x0 = y.min(), x.min()
    g = np.zeros((y.max() - y0 + 1, x.max() - x0 + 1), dtype=bool)
    g[y - y0, x - x0] = True
    lab, n = ndimage.label(g, structure=np.ones((3, 3), dtype=int))
    li = lab[y - y0, x - x0]
    return [idx[li == k] for k in range(1, n + 1) if int((li == k).sum()) >= min_px]


def _residual_pixel(rows: np.ndarray, cols: np.ndarray, down: int, covered: np.ndarray):
    """(pixel, selection) of the largest uncovered component of a blob's pixels (rows, cols on the `down` grid) that keeps
    >= _RESIDUAL_PX full-resolution pixels after a 3x3 opening; the pixel = its member nearest its median. None if none."""
    left = ~covered[rows, cols]
    if int(left.sum()) * down * down < _RESIDUAL_PX:
        return None
    gy, gx = rows // down, cols // down
    y0, x0 = int(gy.min()), int(gx.min())
    g = np.zeros((int(gy.max()) - y0 + 1, int(gx.max()) - x0 + 1), dtype=bool)
    g[gy[left] - y0, gx[left] - x0] = True
    core = ndimage.binary_opening(g, structure=np.ones((3, 3), dtype=bool))
    lab, n = ndimage.label(core, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return None
    sizes = ndimage.sum(core, lab, range(1, n + 1))
    k = int(np.argmax(sizes))
    if float(sizes[k]) * down * down < _RESIDUAL_PX:
        return None
    sel = np.flatnonzero(left & (lab[gy - y0, gx - x0] == k + 1))
    my, mx = float(np.median(rows[sel])), float(np.median(cols[sel]))
    j = sel[int(np.argmin((rows[sel] - my) ** 2 + (cols[sel] - mx) ** 2))]
    return (int(rows[j]), int(cols[j])), sel


def _split_levels(z: np.ndarray, down: int) -> tuple[float, float, float] | None:
    """two-level rule: two flat levels (5 mm bins, >= 150 full-resolution points each) > 0.015 apart -> (threshold at
    the gap, lower level z, upper level z); else None."""
    if len(z) * down * down < 300:
        return None
    lo = float(z.min())
    b = np.floor((z - lo) / 0.005).astype(int)
    cnt = np.bincount(b) * down * down
    n = len(cnt)
    pad = np.r_[np.zeros(3), cnt, np.zeros(3)]

    def flat(i: int) -> bool:                       # a spike: a vertical face spreads evenly over the bins, a level does not
        k = i + 3
        return (cnt[i] >= 150 and cnt[i] >= pad[k - 1] and cnt[i] >= pad[k + 1]
                and cnt[i] >= 2.0 * max(pad[k - 3:k - 1].mean(), pad[k + 2:k + 4].mean()))
    peaks = [i for i in range(n) if flat(i)]
    if len(peaks) < 2:
        return None
    peaks.sort(key=lambda i: -cnt[i])
    far = [i for i in peaks[1:] if abs(i - peaks[0]) * 0.005 > 0.015]
    if not far:
        return None
    i, j = sorted((peaks[0], far[0]))
    gap = i + 1 + int(np.argmin(cnt[i + 1:j]))
    return lo + (gap + 0.5) * 0.005, float(np.median(z[np.abs(b - i) <= 1])), float(np.median(z[np.abs(b - j) <= 1]))


def _component_at(W: np.ndarray, rc, z_min: float) -> np.ndarray | None:
    """8-connected component of valid pixels above z_min that contains rc (or the nearest such pixel within 5 px)."""
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(W).all(-1) & (W[..., 2] > z_min)
    r, c = int(rc[0]), int(rc[1])
    if not ok[r, c]:
        ra, ca = max(0, r - 5), max(0, c - 5)
        ys, xs = np.nonzero(ok[ra:r + 6, ca:c + 6])
        if not len(ys):
            return None
        k = int(np.argmin((ys + ra - r) ** 2 + (xs + ca - c) ** 2))
        r, c = int(ys[k] + ra), int(xs[k] + ca)
    lab, _n = ndimage.label(ok, structure=np.ones((3, 3), dtype=int))
    return lab == lab[r, c]


def _side_bottom(W: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> float | None:
    """side bottom in an agent look: per mask column the lowest mask pixel (the visible bottom edge); where the pixel 2
    rows below it is a valid surface not above that edge (+ 1 cm), p2 of the edge z. None if fewer than half of the
    columns show such an edge. "Touching another mask" is decided by that z test: another object's pixels below the edge
    are an occluder in front when they are higher than the edge, and a support (a ramekin under a bowl) when they are not."""
    H = W.shape[0]
    order = np.lexsort((-rr, cc))
    cols, first = np.unique(cc[order], return_index=True)
    low = rr[order][first]
    probe = low + 2
    inside = probe < H
    if inside.sum() < max(3, 0.5 * len(cols)):
        return None
    ez = W[low, cols, 2].astype(np.float64)
    pz = np.full(len(cols), np.nan)
    pz[inside] = W[probe[inside], cols[inside], 2]
    with np.errstate(invalid="ignore"):
        good = inside & np.isfinite(ez) & np.isfinite(pz) & (pz <= ez + 0.01)
    if good.sum() < max(3, 0.5 * len(cols)):
        return None
    return float(np.percentile(ez[good], 2))


HANDLE_SHAPES = ("mug", "pot", "pan")   # prior shapes whose objects carry a handle: the body circle + measured protrusion
_PROTRUDE = 0.01            # [dd] a point farther than the body radius + this from the body centre is outside the body
_PROTRUDE_MIN = 15          # [dd] area-uniform points of the largest protrusion component (a mug handle: ~75 at 2 mm)
_PROTRUDE_ONE = 0.8         # [dd] no prior (strict): the largest component holds this share of all protrusion points (a
#                             box's corners or an elongated box's two ends spread over >= 2 components)
_BODY_RMS = 0.006           # [dd] no prior (strict): the body outline's circle residual (RMS) at most this (a round body)
_STRICT_R = 0.02            # [dd] no prior (strict): body radius at least this (a 4 cm wide box strip is no round body)
_STRICT_W = 0.7             # [dd] no prior (strict): protrusion width across its axis (p5-p95) at most this x the radius (a
#                             handle is narrow next to its body; a box end beyond a circle fitted inside it is not)
_STRICT_SHARE = 0.35        # [dd] no prior (strict): protrusion at most this share of the object's points


def _held_radius(inst: Instance, cls, pred_origin: np.ndarray, eef: np.ndarray) -> float:
    """Xy radius around the eef that holds the whole held object: HELD_R (0.12 m), or the grip's distance from the
    predicted origin + half the object's longest extent (size prior, else its last measured extents) when that is farther.
    A pan gripped at its handle root reaches 0.27 m: a 0.12 m crop kept the handle only and the in-hand origin moved
    12-14 cm along it."""
    ext = None
    if cls is not None and getattr(cls, "size", None) is not None:
        ext = float(cls.size[0])
    elif inst.meas is not None and inst.meas.extents is not None:
        ext = float(max(inst.meas.extents[0], inst.meas.extents[1]))
    if ext is None:
        return HELD_R
    grip = float(np.hypot(float(eef[0]) - float(pred_origin[0]), float(eef[1]) - float(pred_origin[1])))
    return max(HELD_R, grip + ext / 2.0)


def _held_height(inst: Instance, cls) -> float:
    """Object height for measure_held: the measured size prior's, else the instance's last measured height (top_z -
    bottom_z, > 1 cm), else _UNKNOWN_H."""
    if cls is not None:
        return float(cls.size[2])
    m = inst.meas
    if m is not None and math.isfinite(float(m.top_z) - float(m.bottom_z)) and float(m.top_z) - float(m.bottom_z) > 0.01:
        return float(m.top_z) - float(m.bottom_z)
    return _UNKNOWN_H


def _body_circle(xy: np.ndarray, r_prior: float | None = None) -> tuple[np.ndarray, float, float] | None:
    """(centre, radius, rms) of the round BODY of an object outline with a thin protrusion (handle, spout) removed: 5 mm
    occupancy grid closed with a kernel sized by the point spacing, holes filled (an agent look sees the rim ring, not the
    floor), opened with a 2 cm disc (a handle narrower than 4 cm disappears), largest component, circle fit to its
    outline refitted twice without the bulge the opening leaves at the handle root. `r_prior` (half the short side of a
    MEASURED size prior): a radius more than 0.02 from it is rejected and a circle of that radius voted on the filled
    outline is tried (_circle_vote). None when nothing round is found."""
    if len(xy) < 20:
        return None
    try:
        cell = 0.005
        sp = float(np.percentile(cKDTree(xy).query(xy, k=2)[0][:, 1], 98))
        kc = 2 * int(math.ceil(float(np.clip(2.0 * sp, 0.006, 0.015)) / cell)) + 1
        ij = np.floor(xy / cell).astype(np.int64)
        pad = 6 + kc                                # padded: closing / erosion at the array edge would shave the body
        i0 = ij.min(0) - pad
        g = np.zeros(tuple(ij.max(0) - i0 + pad + 1), dtype=bool)
        g[tuple((ij - i0).T)] = True
        g = ndimage.binary_fill_holes(ndimage.binary_closing(g, structure=np.ones((kc, kc), dtype=bool)))
        outline = (np.argwhere(g & ~ndimage.binary_erosion(g)) + i0 + 0.5) * cell
        yy, xx = np.mgrid[-4:5, -4:5]
        body = ndimage.binary_opening(g, structure=(yy ** 2 + xx ** 2) <= 16)
        lab, n = ndimage.label(body)
        if n == 0:
            return None
        body = lab == 1 + int(np.argmax(ndimage.sum(body, lab, range(1, n + 1))))
        e = (np.argwhere(body & ~ndimage.binary_erosion(body)) + i0 + 0.5) * cell
        if len(e) < 8:
            return None
        c, r = geometry.circle_fit(e)
        for _ in range(2):                          # the opening leaves a bulge at the handle root: refit without it
            dd = np.abs(np.linalg.norm(e - c, axis=1) - r)
            keep = dd <= max(0.004, float(np.percentile(dd, 50)) * 2.0)
            if keep.sum() < 8 or keep.all():
                break
            c, r = geometry.circle_fit(e[keep])
        rms = float(np.sqrt(np.mean((np.linalg.norm(e - c, axis=1) - r) ** 2)))
        if r_prior is None or abs(float(r) - r_prior) <= 0.02:
            return np.asarray(c, dtype=np.float64), float(r), rms
        c2 = _circle_vote(outline, float(r_prior))  # the prior radius fixed: the centre most outline points agree on
        if c2 is not None:
            return np.asarray(c2, dtype=np.float64), float(r_prior), rms
    except (ValueError, np.linalg.LinAlgError):
        pass
    return None


def _handle_keys(xy: np.ndarray, centre, yaw_pca: float, cls, *, strict: bool) -> dict:
    """MEASURED handle keys of Measurement.extra (no class axis / demo yaw): the body circle (_body_circle), the
    protrusion = the area-uniform points farther than radius + _PROTRUDE from its centre, its largest 8-connected (5 mm)
    component with >= _PROTRUDE_MIN points -> handle_axis = unit(component centroid - body centre), handle_xy = the
    centre + the p98 reach along it, body_xy = the circle centre, handle_px = the component's point count, handle_from
    "protrusion". No such protrusion (a handle shape seen from its handle-less side, a handle hidden behind the body):
    "principal_axis" = the principal axis signed toward the end farther from the point mean (the body's mass sits on the
    other side), body_xy = the extents middle. `strict` (no size prior: any object): only a round body (outline RMS <=
    _BODY_RMS, radius >= _STRICT_R) with ONE dominant, narrow (<= _STRICT_W x radius), minor (<= _STRICT_SHARE of the
    points) protrusion component, never the principal-axis fallback; else {}."""
    xy = np.asarray(xy, dtype=np.float64)
    r_prior = 0.5 * min(float(cls.size[0]), float(cls.size[1])) if cls is not None else None
    bc = _body_circle(xy, r_prior)
    if bc is not None:
        c, r, rms = bc
        far = np.linalg.norm(xy - c, axis=1) > r + _PROTRUDE
        if int(far.sum()) >= _PROTRUDE_MIN and (not strict or rms <= _BODY_RMS):
            q = xy[far]
            ij = np.floor(q / 0.005).astype(np.int64)
            i0 = ij.min(0)
            g = np.zeros(tuple(ij.max(0) - i0 + 1), dtype=bool)
            g[tuple((ij - i0).T)] = True
            lab, n = ndimage.label(g, structure=np.ones((3, 3), dtype=int))
            comp = lab[tuple((ij - i0).T)]
            counts = np.bincount(comp, minlength=n + 1)
            counts[0] = 0
            k = int(np.argmax(counts))
            sel = q[comp == k]
            ok = len(sel) >= _PROTRUDE_MIN
            if ok and strict:
                ok = len(sel) >= _PROTRUDE_ONE * len(q) and r >= _STRICT_R and len(sel) <= _STRICT_SHARE * len(xy)
            v = sel.mean(0) - c
            nv = float(np.linalg.norm(v))
            if ok and strict and nv > 1e-6:
                across = (sel - c) @ np.array([-v[1], v[0]]) / nv
                ok = float(np.percentile(across, 95) - np.percentile(across, 5)) <= _STRICT_W * r
            if ok:
                if nv > 1e-6:
                    a = v / nv
                    hxy = c + a * float(np.percentile((sel - c) @ a, 98))
                    return {"handle_xy": [round(float(hxy[0]), 4), round(float(hxy[1]), 4)],
                            "body_xy": [round(float(c[0]), 4), round(float(c[1]), 4)],
                            "handle_axis": [round(float(a[0]), 4), round(float(a[1]), 4)],
                            "handle_px": int(len(sel)), "handle_from": "protrusion"}
    if strict:
        return {}
    a = np.array([math.cos(yaw_pca), math.sin(yaw_pca)])
    p = (xy - xy.mean(0)) @ a
    if float(np.percentile(p, 98)) < float(-np.percentile(p, 2)):
        a = -a
    c = np.asarray(centre, dtype=np.float64)[:2] if bc is None else bc[0]
    hxy = c + a * float(np.percentile((xy - c) @ a, 98))
    return {"handle_xy": [round(float(hxy[0]), 4), round(float(hxy[1]), 4)],
            "body_xy": [round(float(c[0]), 4), round(float(c[1]), 4)],
            "handle_axis": [round(float(a[0]), 4), round(float(a[1]), 4)], "handle_px": 0, "handle_from": "principal_axis"}


def _circle_vote(e: np.ndarray, r: float, *, refit: bool = True) -> np.ndarray | None:
    """Centre of a circle of radius `r` through the most outline points `e` (votes on a 5 mm grid from 72 directions per
    point; 3x3-smoothed). None with < 20 outline points or when the winner holds < 25% of them within 6 mm. `refit`: the
    free-radius circle_fit of those points replaces the voted centre when its radius is within 0.02 of `r`."""
    if len(e) < 20:
        return None
    a = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    cand = (e[:, None, :] + r * np.stack([np.cos(a), np.sin(a)], -1)[None]).reshape(-1, 2)
    cell = 0.005
    ij = np.floor(cand / cell).astype(np.int64)
    i0 = ij.min(0)
    acc = np.zeros(tuple(ij.max(0) - i0 + 1), dtype=np.float64)
    np.add.at(acc, tuple((ij - i0).T), 1.0)
    acc = ndimage.uniform_filter(acc, size=3)
    k = np.unravel_index(int(np.argmax(acc)), acc.shape)
    c = (np.asarray(k) + i0 + 0.5) * cell
    on = np.abs(np.linalg.norm(e - c, axis=1) - r) <= 0.006
    if on.sum() < max(8, 0.25 * len(e)):
        return None
    if not refit:
        return c
    try:
        c2, r2 = geometry.circle_fit(e[on])
    except ValueError:
        return c
    return np.asarray(c2, dtype=np.float64) if abs(float(r2) - r) <= 0.02 else c


def _occluded(look: Look, po: np.ndarray, cls: ClassPrior | None, top_z: float) -> bool:
    """> 20% of the predicted footprint shows points above top + 0.03 (arm or another object in front)."""
    r = 0.5 * min(float(cls.size[0]), float(cls.size[1])) if cls is not None else 0.03
    w = look.world[::2, ::2]                        # fractions only: every 2nd pixel
    with np.errstate(invalid="ignore"):
        foot = np.isfinite(w).all(-1) & (np.hypot(w[..., 0] - po[0], w[..., 1] - po[1]) <= r)
        n = int(foot.sum())
        return n > 0 and float((foot & (w[..., 2] > top_z + 0.03)).sum()) / n > 0.20


def _sigma(look: Look, top_z: float) -> float:
    """config.SIGMA by view: wrist top-down (scaled by distance / wrist_ref_m beyond it), agent 1024, cheap 256 (agent 512:
    their mean)."""
    S = config.SIGMA
    if look.camera is Camera.WRIST and not look.cheap:
        return S["wrist"] * max(1.0, (float(look.T_cam2world[2, 3]) - top_z) / S["wrist_ref_m"])
    if look.cheap or look.res <= 256:
        return S["cheap"]
    return S["agent"] if look.res >= 1024 else 0.5 * (S["agent"] + S["cheap"])


def _top_centre(inst: Instance) -> np.ndarray | None:
    m = inst.meas
    if m is not None:
        return np.array([m.centre_xy[0], m.centre_xy[1], m.top_z], dtype=np.float64)
    po = None if inst.pred_origin is None else np.asarray(inst.pred_origin, dtype=np.float64)
    if po is None or not np.isfinite(po).all():
        return None
    ci = sized(class_prior(inst.cls))           # pred_origin is the bottom centre; the top = it + the measured height
    return po + (0.0, 0.0, float(ci.size[2]) if ci is not None else 0.0)


_PALETTE = ((255, 64, 64), (64, 160, 255), (255, 210, 0), (80, 220, 120), (220, 90, 255), (255, 140, 30), (0, 230, 230),
            (255, 105, 180))


def _color(iid: int) -> tuple:
    return _PALETTE[int(iid) % len(_PALETTE)]


def _label(dr, xy, text: str) -> None:
    x, y = xy
    dr.rectangle([x, y, x + int(dr.textlength(text)) + 6, y + 15], fill=(255, 255, 255), outline=(0, 0, 0))
    dr.text((x + 3, y + 1), text, fill=(0, 0, 0))


def _png(im) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


# ---- pure array functions

def _ws_xy(w: np.ndarray) -> np.ndarray:
    ws = config.WORKSPACE
    with np.errstate(invalid="ignore"):
        return (w[..., 0] >= ws[0][0]) & (w[..., 0] <= ws[0][1]) & (w[..., 1] >= ws[1][0]) & (w[..., 1] <= ws[1][1])


def depth_blobs(world: np.ndarray, table_z: float, eef_xy, *, min_h=0.015, exclude_r=0.10, down=4, min_px=12) -> list[dict]:
    """Depth blobs: [{row, col, n_px, xyz, xy_range}] largest first (basis of `proposals` level 1)."""
    w = np.asarray(world)[::down, ::down, :3].astype(np.float64)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(w).all(2) & (np.abs(w).sum(2) > 1e-6)
        tall = valid & _ws_xy(w) & (w[..., 2] > table_z + min_h) & (w[..., 2] < table_z + 0.40)
        far = np.linalg.norm(w[..., :2] - np.asarray(eef_xy, dtype=np.float64)[None, None, :2], axis=2) > exclude_r
    lab, n = ndimage.label(tall & far)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) < min_px:
            continue
        cy, cx = float(np.median(ys)), float(np.median(xs))
        bp = w[ys, xs]
        xyz = np.median(bp, axis=0)
        xy_range = [[round(float(np.percentile(bp[:, 0], 2)), 4), round(float(np.percentile(bp[:, 0], 98)), 4)],
                    [round(float(np.percentile(bp[:, 1], 2)), 4), round(float(np.percentile(bp[:, 1], 98)), 4)]]
        out.append({"row": int(cy * down), "col": int(cx * down), "n_px": int(len(ys) * down * down),
                    "xyz": [round(float(v), 4) for v in xyz], "xy_range": xy_range})
    return sorted(out, key=lambda b: -b["n_px"])


def blob_pose(world: np.ndarray, rgb: np.ndarray, table_z: float, eef_xyz, near_xyz, *, radius=0.07, min_h=0.015, down=2,
              dark_handle: bool = False) -> dict | None:
    """Blob pose (principal-axis line signed toward the dark handle unless
    < 400 handle px, 25 deg agreement rule): the Measurement.extra handle keys plus centroid / axis / extent_mid / top_z."""
    # the frozen `dark_handle` flag shadows the module function dark_handle here: reach it through the module globals
    w = np.asarray(world)[::down, ::down, :3].astype(np.float64)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(w).all(2) & (np.abs(w).sum(2) > 1e-6)
        tall = valid & _ws_xy(w) & (w[..., 2] > table_z + min_h) & (w[..., 2] < table_z + 0.40)
        # v2.15b: looking straight down, the end effector is right above the object, so an xy exclusion removes the object
        # itself; the fingers are told apart by HEIGHT instead (they hang < 8 cm below the end-effector frame)
        below_fingers = w[..., 2] < float(eef_xyz[2]) - 0.08
    lab, n = ndimage.label(tall & below_fingers)
    near = np.asarray(near_xyz, dtype=np.float64)
    best = None
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) < 40:
            continue
        pts = w[ys, xs]
        c = np.median(pts, axis=0)
        d = float(np.linalg.norm(c[:2] - near[:2]))
        if d <= radius and (best is None or d < best[0]):
            best = (d, pts, c, i)
    if best is None:
        return None
    d, pts, c, bi = best
    xy = pts[:, :2] - c[:2]
    cov = np.cov(xy.T)
    ev, v = np.linalg.eigh(cov)
    axis = v[:, int(np.argmax(ev))]
    proj = xy @ axis
    plus, minus = float(np.percentile(proj, 98)), float(-np.percentile(proj, 2))
    if minus > plus:
        axis = -axis
        plus, minus = minus, plus
    lo2, hi2 = np.percentile(pts[:, :2], 2, axis=0), np.percentile(pts[:, :2], 98, axis=0)
    out = {"centroid": [round(float(x), 4) for x in c], "axis": [round(float(axis[0]), 4), round(float(axis[1]), 4)],
           "extent_mid": [round(float(v), 4) for v in (lo2 + hi2) / 2],   # closer to a mug's centre than the median
           "extent_plus": round(plus, 4), "extent_minus": round(minus, 4), "score": None, "n": int(len(pts)),
           "prompt": "depth blob", "dist_to_loc": round(d, 3), "top_z": round(float(np.percentile(pts[:, 2], 95)), 4)}
    if dark_handle:
        img = np.asarray(rgb)
        H, W = np.asarray(world).shape[:2]
        if img.shape[:2] != (H, W):                 # nearest resize to the world map (as PIL NEAREST)
            img = img[(np.arange(H) * img.shape[0] // H)[:, None], (np.arange(W) * img.shape[1] // W)[None, :]]
        ys, xs = np.where(lab == bi)
        out.update(globals()["dark_handle"](img[::down, ::down][ys, xs], pts) or {})
        if out.get("handle_axis"):
            # the principal axis gives the handle LINE reliably, the dark pixels give its SIDE. Use the line, signed
            # toward the dark handle, unless the two agree within 25 deg. The dark side counts only with >= 400 handle
            # pixels (fewer are a spout or shading); otherwise the side is the blob's longer end (the extents rule),
            # i.e. the principal axis as it is.
            da = np.array(out["handle_axis"], dtype=float)
            pa = np.array(out["axis"], dtype=float)
            if int(out.get("handle_px") or 0) < 400:
                out["handle_axis_dark"] = out["handle_axis"]
                out["handle_axis"] = [round(float(pa[0]), 4), round(float(pa[1]), 4)]
            else:
                if float(da @ pa) < 0:
                    pa = -pa
                if float(np.degrees(np.arccos(np.clip(da @ pa, -1.0, 1.0)))) > 25.0:
                    out["handle_axis_dark"] = out["handle_axis"]
                    out["handle_axis"] = [round(float(pa[0]), 4), round(float(pa[1]), 4)]
    return out


def dark_handle(rgb_px: np.ndarray, pts: np.ndarray) -> dict | None:
    """The dark handle on the blob's pixels: max RGB < 60, > 0.03 m from the light body, below top - 0.02; >= 15 px."""
    rgb = np.asarray(rgb_px).reshape(-1, 3).astype(np.int32)
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    top = float(np.percentile(pts[:, 2], 95))
    dark = rgb.max(1) < 60
    light = ~dark
    if light.sum() < 40:
        return None
    body = np.median(pts[light][:, :2], axis=0)
    rb = np.linalg.norm(pts[:, :2] - body, axis=1)
    handle = dark & (rb > 0.03) & (pts[:, 2] < top - 0.02)
    if handle.sum() < 15:
        return {"handle_px": int(handle.sum())}
    h = np.median(pts[handle][:, :2], axis=0)
    v = h - body
    n = float(np.linalg.norm(v))
    if n < 0.02:
        return {"handle_px": int(handle.sum())}
    return {"handle_xy": [round(float(h[0]), 4), round(float(h[1]), 4)],
            "body_xy": [round(float(body[0]), 4), round(float(body[1]), 4)],
            "handle_axis": [round(float(v[0] / n), 4), round(float(v[1] / n), 4)], "handle_dist": round(n, 4),
            "handle_px": int(handle.sum())}


def scene_levels(points_list: list[np.ndarray], eef_xys: list) -> dict | None:
    """The scene from the wrist scans; table_z is refined by the median rule (mode of 1 cm bins -> median of that bin
    and its two neighbours, + TABLE_Z_BIAS) and scene_top = p99 of the points 1-40 cm above it."""
    ws = config.WORKSPACE
    allpts = []
    for pts, eef_xy in zip(points_list, eef_xys):
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        with np.errstate(invalid="ignore"):
            pts = pts[np.isfinite(pts).all(1) & (np.abs(pts).sum(1) > 1e-6)]
            pts = pts[(pts[:, 0] >= ws[0][0]) & (pts[:, 0] <= ws[0][1]) & (pts[:, 1] >= ws[1][0]) & (pts[:, 1] <= ws[1][1])
                      & (pts[:, 2] >= ws[2][0]) & (pts[:, 2] <= ws[2][1])]
        # the fingers right under the end effector are cut out by exclude_r = 0.12
        allpts.append(pts[np.linalg.norm(pts[:, :2] - np.asarray(eef_xy, dtype=np.float64)[None, :2], axis=1) > 0.12])
    if not allpts:
        return None
    pts = np.concatenate(allpts)
    if len(pts) < 500:
        return None
    edges = np.arange(ws[2][0], ws[2][1] + 0.01, 0.01)
    hist, _ = np.histogram(pts[:, 2], bins=edges)
    i = int(np.argmax(hist))
    sel = (pts[:, 2] >= edges[max(i - 1, 0)]) & (pts[:, 2] < edges[min(i + 2, len(edges) - 1)])   # median refinement
    table_z = float(np.median(pts[sel, 2])) + config.TABLE_Z_BIAS
    above = pts[(pts[:, 2] > table_z + 0.01) & (pts[:, 2] < table_z + 0.40)]
    top = float(np.percentile(above[:, 2], 99)) if len(above) >= 50 else table_z
    return {"table_z": round(table_z, 4), "scene_top": round(top, 4), "n_points": int(len(pts)),
            "n_above_table": int(len(above)), "views": len(points_list)}


def red_pixels(rgb: np.ndarray) -> np.ndarray:
    """The red colour rule R > 140 and R - max(G, B) > 70: (H, W) bool."""
    im = rgb.astype(np.int32)
    return (im[..., 0] > 140) & (im[..., 0] - np.maximum(im[..., 1], im[..., 2]) > 70)
