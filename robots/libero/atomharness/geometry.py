"""Pure math: frames, rotations, the LIBERO predicate replicas, fits, the Panda FK and robot
masking. No state, no simulator; formulas are unit-tested against [pred] (T-geo).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from robots.libero.atomharness.config import ON_OBJECT_R
from robots.libero.atomharness.schema import Tri

if TYPE_CHECKING:
    from robots.libero.atomharness.schema import Measurement

TILT_VERTICAL = math.radians(10.0)   # below this tilt the approach azimuth is noise: vertical approach ([con])
_EZ = np.array([0.0, 0.0, 1.0])
# Franka Panda modified DH (Craig)
_DH_A = (0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088)
_DH_D = (0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0)
_DH_ALPHA = (0.0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2)
_FLANGE_D = 0.107
_LEVELS = ("top", "middle", "bottom")


def wrap(a: float) -> float:
    """Angle wrapped to (-pi, pi]."""
    return a - 2.0 * math.pi * math.ceil((a - math.pi) / (2.0 * math.pi))


def rotz(yaw: float) -> np.ndarray:
    """3x3 rotation about world z by `yaw`."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(R: np.ndarray) -> float:
    """Heading of a rotation matrix: atan2(R[1,0], R[0,0])."""
    return float(math.atan2(R[1, 0], R[0, 0]))


def tilt_of(R: np.ndarray) -> float:
    """Tilt of the approach axis from straight down: arccos(-R[2,2])."""
    return float(np.arccos(np.clip(-R[2, 2], -1.0, 1.0)))


def quat_wxyz_to_R(q) -> np.ndarray:
    """3x3 rotation of a MuJoCo `wxyz` quaternion (site quats are wxyz); normalized first."""
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if q.shape != (4,) or n < 1e-12:
        raise ValueError(f"not a quaternion: {q!r}")
    w, x, y, z = q / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_from_tilt_yaw_az(tilt: float, yaw: float, az: float | None) -> Rotation:
    """Wrist rotation from tilt / yaw / approach azimuth: approach axis z = (sin t cos az, sin t sin az, -cos t) (az
    ignored, t = 0 when t < 10 deg); x = the unit vector normal to z whose horizontal heading is `yaw`, i.e. normalize(cos t h +
    (h.z) e_z) with h = (cos yaw, sin yaw, 0), so that yaw_of / tilt_of give back yaw / t (the simpler
    normalize(h - (h.z) z) is off by up to 47 deg for the tilted contracts); y = z x x, R = [x y z]. t >= 10 deg without
    an azimuth raises ValueError (every tilted contract has one)."""
    t = float(tilt) if tilt >= TILT_VERTICAL else 0.0
    if t > 0.0 and az is None:
        raise ValueError(f"tilt {math.degrees(t):.1f} deg needs an approach azimuth")
    a = float(az) if t > 0.0 else 0.0
    st, ct = math.sin(t), math.cos(t)
    z = np.array([st * math.cos(a), st * math.sin(a), -ct])
    h = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    x = ct * h + float(h @ z) * _EZ
    if np.linalg.norm(x) < 1e-9 or ct <= 0.0:   # horizontal approach axis: heading of x undefined, project h instead
        x = h - float(h @ z) * z
        if np.linalg.norm(x) < 1e-9:
            x = np.cross(z, _EZ)
    x = x / np.linalg.norm(x)
    return Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z]))


def fixture_axes(front_xy) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixture frame axes (f, l = z x f, up) from the horizontal `front` vector."""
    fx, fy = (float(v) for v in np.asarray(front_xy, dtype=np.float64)[:2])
    n = math.hypot(fx, fy)
    if n < 1e-9:
        raise ValueError(f"front has no horizontal direction: {front_xy!r}")
    fx, fy = fx / n, fy / n
    return np.array([fx, fy, 0.0]), np.array([-fy, fx, 0.0]), _EZ.copy()


def to_fixture(p, ref, front_xy) -> np.ndarray:
    """World point(s) (..., 3) -> fixture frame (along, lateral, up) of `d = p - ref`."""
    B = np.stack(fixture_axes(front_xy))
    return (np.asarray(p, dtype=np.float64) - np.asarray(ref, dtype=np.float64)) @ B.T


def from_fixture(alu, ref, front_xy) -> np.ndarray:
    """Fixture frame (along, lateral, up) (..., 3) -> world point(s); inverse of `to_fixture`."""
    B = np.stack(fixture_axes(front_xy))
    return np.asarray(ref, dtype=np.float64) + np.asarray(alu, dtype=np.float64) @ B


def site_world_R(parent_yaw: float, site_quat_wxyz) -> np.ndarray:
    """World rotation of a fixture site: rotz(parent_yaw) @ quat_wxyz_to_R(site_quat)."""
    return rotz(parent_yaw) @ quat_wxyz_to_R(site_quat_wxyz)


def libero_in_box(pos, centre, R_site, half) -> tuple[bool, np.ndarray]:
    """Replica of LIBERO SiteObject.in_box: ext = |R_site @ half|, lb = c - ext (lb.z -= 0.01), ub = c + ext, strict inside on
    all axes; returns (inside, per-axis margin min(pos - lb, ub - pos)) [pred]."""
    c = np.asarray(centre, dtype=np.float64)
    ext = np.abs(np.asarray(R_site, dtype=np.float64) @ np.asarray(half, dtype=np.float64))
    lb, ub = c - ext, c + ext
    lb[2] -= 0.01
    p = np.asarray(pos, dtype=np.float64)
    return bool(np.all(p > lb) and np.all(p < ub)), np.minimum(p - lb, ub - p)


def libero_under(pos, centre, R_site, half, below=-0.005, above=0.10) -> tuple[bool, np.ndarray, np.ndarray]:
    """Replica of LIBERO SiteObject.under / TargetZone: q = R_site @ (pos - c), inside iff |q.x| < hx, |q.y| < hy and
    hz + below < q.z < hz + above [pred]; returns (inside, q, per-axis margins)."""
    h = np.asarray(half, dtype=np.float64)
    q = np.asarray(R_site, dtype=np.float64) @ (np.asarray(pos, dtype=np.float64) - np.asarray(centre, dtype=np.float64))
    lo, hi = h[2] + below, h[2] + above
    inside = bool(abs(q[0]) < h[0] and abs(q[1]) < h[1] and lo < q[2] < hi)
    return inside, q, np.array([h[0] - abs(q[0]), h[1] - abs(q[1]), min(q[2] - lo, hi - q[2])])


def on_object(pos_a, pos_b, r=ON_OBJECT_R) -> tuple[bool, float]:
    """LIBERO check_ontop without contact: pos_b.z <= pos_a.z and ||pos_a.xy - pos_b.xy|| < r [pred]; returns (inside,
    margin r - d)."""
    a, b = np.asarray(pos_a, dtype=np.float64), np.asarray(pos_b, dtype=np.float64)
    d = float(np.linalg.norm(a[:2] - b[:2]))
    return bool(b[2] <= a[2] and d < r), float(r) - d


def margin_tri(margin: float, tol: float) -> Tri:
    """TRUE if margin >= tol; FALSE if margin <= -tol; else UNKNOWN."""
    return Tri.TRUE if margin >= tol else Tri.FALSE if margin <= -tol else Tri.UNKNOWN


def project(points_w, K, T_cam2world) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World points (N, 3) or (3,) -> float (rows, cols, depth), each (N,), in the natural image of a camera (K,
    T_cam2world): the exact inverse of `tools._world_from_depth` (depth = camera-frame z; <= 0 means behind the camera)."""
    P = np.asarray(points_w, dtype=np.float64)
    if P.ndim == 0 or P.shape[-1] != 3:   # reshape(-1, 3) alone would regroup e.g. (3k, 2) xy rows silently
        raise ValueError(f"need world points (..., 3), got shape {P.shape}")
    P = P.reshape(-1, 3)
    T = np.linalg.inv(np.asarray(T_cam2world, dtype=np.float64))
    pc = P @ T[:3, :3].T + T[:3, 3]
    uvw = pc @ np.asarray(K, dtype=np.float64).T
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return uvw[:, 1] / z, uvw[:, 0] / z, z


def _finite_xy(xy) -> np.ndarray:
    """(N, 2) finite xy of 2-D points (..., 2) or world points (..., 3), which give their x, y; any other last axis ->
    ValueError (a bare reshape(-1, 2) would read an (N, 3) array as 1.5 N meaningless pairs)."""
    P = np.asarray(xy, dtype=np.float64)
    if P.size == 0:
        return np.empty((0, 2))
    if P.ndim == 0 or P.shape[-1] not in (2, 3):
        raise ValueError(f"need xy (..., 2) or world (..., 3) points, got shape {P.shape}")
    P = P.reshape(-1, P.shape[-1])[:, :2]
    return P[np.isfinite(P).all(axis=1)]


def _hull(P: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise, no collinear points) of 2-D points: Akl-Toussaint filter, then Andrew's monotone chain."""
    P = np.unique(P, axis=0)
    if len(P) <= 2:
        return P
    ext = P[np.unique([f(k) for k in (P[:, 0], P[:, 1], P.sum(1), P[:, 0] - P[:, 1]) for f in (np.argmin, np.argmax)])]
    if len(ext) >= 3:   # drop the points strictly inside the polygon of the 8 extreme points
        c = ext.mean(0)
        poly = ext[np.argsort(np.arctan2(ext[:, 1] - c[1], ext[:, 0] - c[0]))]
        e = np.roll(poly, -1, axis=0) - poly
        cr = e[:, 0][None] * (P[:, 1][:, None] - poly[:, 1][None]) - e[:, 1][None] * (P[:, 0][:, None] - poly[:, 0][None])
        P = P[~np.all(cr > 1e-12, axis=1)]
    pts = [tuple(p) for p in P]   # still x-then-y sorted

    def chain(seq):
        h: list[tuple[float, float]] = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0.0:
                h.pop()
            h.append(p)
        return h

    lower, upper = chain(pts), chain(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def min_area_rect(xy: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Minimum-area rectangle of 2-D points (rotating calipers over the hull edges): centre, yaw of the long side in
    (-pi/2, pi/2], side lengths (L1 >= L2). Non-finite points are ignored; no points -> ValueError."""
    P = _finite_xy(xy)
    if len(P) == 0:
        raise ValueError("min_area_rect of no points")
    H = _hull(P)
    if len(H) == 1:
        return H[0].copy(), 0.0, (0.0, 0.0)
    e = np.roll(H, -1, axis=0) - H
    ang = np.unique(np.mod(np.arctan2(e[:, 1], e[:, 0]), math.pi / 2))
    U = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    V = np.stack([-np.sin(ang), np.cos(ang)], axis=1)
    pu, pv = H @ U.T, H @ V.T   # (hull points, angles)
    lu, lv = pu.max(0) - pu.min(0), pv.max(0) - pv.min(0)
    k = int(np.argmin(lu * lv))
    mu, mv = (pu[:, k].max() + pu[:, k].min()) / 2, (pv[:, k].max() + pv[:, k].min()) / 2
    centre = mu * U[k] + mv * V[k]
    yaw = ang[k] if lu[k] >= lv[k] else ang[k] + math.pi / 2
    yaw = wrap(2.0 * yaw) / 2.0   # mod pi into (-pi/2, pi/2]
    return centre, float(yaw), (float(max(lu[k], lv[k])), float(min(lu[k], lv[k])))


def circle_fit(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic least-squares (Kasa) circle: (centre, radius); fewer than 3 finite points -> ValueError."""
    P = _finite_xy(xy)
    if len(P) < 3:
        raise ValueError(f"circle_fit needs >= 3 points, got {len(P)}")
    m = P.mean(0)
    Q = P - m   # centred: no cancellation at world coordinates ~1 m
    A = np.column_stack([Q, np.ones(len(Q))])
    (a, b, c), *_ = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)
    ctr = np.array([a / 2.0, b / 2.0])
    return ctr + m, float(math.sqrt(max(c + float(ctr @ ctr), 0.0)))


def extent_mid(xy, yaw) -> tuple[np.ndarray, tuple[float, float]]:
    """Middle of the p2-p98 extents of `xy` in the frame at `yaw` (None -> 0), and those extents (along yaw, across)."""
    P = _finite_xy(xy)
    if len(P) == 0:
        raise ValueError("extent_mid of no points")
    y = 0.0 if yaw is None else float(yaw)
    u, v = np.array([math.cos(y), math.sin(y)]), np.array([-math.sin(y), math.cos(y)])
    (u0, u1), (v0, v1) = np.percentile(P @ u, [2, 98]), np.percentile(P @ v, [2, 98])
    return (u0 + u1) / 2 * u + (v0 + v1) / 2 * v, (float(u1 - u0), float(v1 - v0))


def flat_level(z: np.ndarray, *, upper_frac: float = 0.30, bin_m: float = 0.005) -> float | None:
    """Dominant flat level: mode of `bin_m` z bins among the points in the upper `upper_frac` of the z range, refined to the
    median of that bin and its two neighbours (objects standing on a surface never set its height). None without finite z;
    a tie goes to the lowest bin."""
    z = np.asarray(z, dtype=np.float64).ravel()
    z = z[np.isfinite(z)]
    if z.size == 0:
        return None
    lo, hi = float(z.min()), float(z.max())
    z = z[z >= hi - upper_frac * (hi - lo)]
    b = np.floor(z / bin_m).astype(np.int64)
    vals, counts = np.unique(b, return_counts=True)
    m = vals[int(np.argmax(counts))]
    return float(np.median(z[np.abs(b - m) <= 1]))


def level_of(part: str) -> str:
    """Level word of a drawer part ("top_drawer" -> "top"); used only inside assets / joint-name lookups. Any other
    part -> ValueError."""
    lv, _, rest = part.partition("_")
    if rest != "drawer" or lv not in _LEVELS:
        raise ValueError(f"not a drawer part: {part!r}")
    return lv


def _mdh(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array([[ct, -st, 0.0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0.0, 0.0, 0.0, 1.0]])


def _panda_frames(q7: np.ndarray, base: np.ndarray) -> list[np.ndarray]:
    """World 4x4 frames of the Franka Panda modified-DH chain from robot0_joint_pos: base, frames 1-7, flange; the base is
    translated only (base = home_pos - ROBOT_HOME_IN_BASE)."""
    q = np.asarray(q7, dtype=np.float64).ravel()
    if q.size < 7:
        raise ValueError(f"need 7 joint positions, got {q.size}")
    T = np.eye(4)
    T[:3, 3] = np.asarray(base, dtype=np.float64)
    frames = [T]
    for a, d, al, th in zip(_DH_A, _DH_D, _DH_ALPHA, q[:7]):
        T = T @ _mdh(a, d, al, float(th))
        frames.append(T)
    frames.append(T @ _mdh(0.0, _FLANGE_D, 0.0, 0.0))
    return frames


def panda_link_points(q7: np.ndarray, base: np.ndarray) -> np.ndarray:
    """(9, 3) world link-frame origins + flange of the Franka Panda chain. Rows: base, frames 1-7, flange (tool axis = flange
    - row 7)."""
    return np.array([T[:3, 3] for T in _panda_frames(q7, base)])


def panda_flange(q7: np.ndarray, base: np.ndarray) -> np.ndarray:
    """World 4x4 pose of the Panda flange at joint angles `q7` (the eef site is rigid on it)."""
    return _panda_frames(q7, base)[-1]


def robot_mask_points(points_w, link_pts, eef, *, r_link: float = 0.07, r_eef: float = 0.10) -> np.ndarray:
    """Bool mask of robot points: within `r_link` of the polyline through `link_pts`, or within `r_eef` of the eef. Any
    (..., 3) input (a look's world map included); non-finite points are False; the mask has the input's leading shape."""
    P = np.asarray(points_w)
    shape = P.shape[:-1]
    P = P.reshape(-1, 3)
    L = np.asarray(link_pts, dtype=np.float64).reshape(-1, 3)
    e = np.asarray(eef, dtype=np.float64)
    r = max(r_link, r_eef)
    lo, hi = np.minimum(L.min(0), e) - r, np.maximum(L.max(0), e) + r
    with np.errstate(invalid="ignore"):
        idx = np.flatnonzero(np.all((P >= lo) & (P <= hi), axis=1))   # NaN compares False
    Q = P[idx].astype(np.float64)
    hit = ((Q - e) ** 2).sum(1) <= r_eef ** 2
    segs = list(zip(L[:-1], L[1:])) or [(L[0], L[0])]
    for a, b in segs:
        ab = b - a
        den = float(ab @ ab)
        t = np.zeros(len(Q)) if den < 1e-12 else np.clip((Q - a) @ ab / den, 0.0, 1.0)
        hit |= ((Q - a - t[:, None] * ab) ** 2).sum(1) <= r_link ** 2
    out = np.zeros(len(P), dtype=bool)
    out[idx] = hit
    return out.reshape(shape)


def _axis(h: float, step: float) -> np.ndarray:
    """Grid on [-h, h] with spacing <= step, both ends included (one point when h = 0)."""
    n = int(math.ceil(2.0 * h / step - 1e-9)) + 1 if h > 0.0 else 1
    return np.linspace(-h, h, n) if n > 1 else np.zeros(1)


def _faces(hu: float, hv: float, z0: float, z1: float, step: float) -> np.ndarray:
    """Body-frame (u, v, z) points of the top face and the four side faces; each point once."""
    U, Vv = _axis(hu, step), _axis(hv, step)
    zs = ((z0 + z1) / 2 + _axis((z1 - z0) / 2, step))[:-1]   # the top row belongs to the top face
    out = [np.stack(np.meshgrid(U, Vv, [z1], indexing="ij"), -1).reshape(-1, 3)]
    for v in sorted({-hv, hv}):   # long sides incl. the corners
        out.append(np.stack(np.meshgrid(U, [v], zs, indexing="ij"), -1).reshape(-1, 3))
    for u in sorted({-hu, hu}):   # short sides without the corners
        out.append(np.stack(np.meshgrid([u], Vv[1:-1], zs, indexing="ij"), -1).reshape(-1, 3))
    return np.concatenate(out)


def footprint_points(meas: Measurement, *, step: float = 0.01, max_n: int = 2000) -> np.ndarray:
    """(N, 3) float32 world points on the top and four side faces of the measured box of `meas` on a `step` grid (step doubled
    until N <= max_n); the only shape of an `exclude` array. Box: centre_xy, long axis at yaw (None -> 0), half sizes
    extents / 2, z from bottom_z to top_z."""
    hu, hv = (abs(float(x)) / 2.0 for x in meas.extents)
    z0, z1 = sorted((float(meas.bottom_z), float(meas.top_z)))
    s = float(step)
    pts = _faces(hu, hv, z0, z1, s)
    while len(pts) > max_n and s < 4.0 * max(hu, hv, z1 - z0, 1e-3):
        s *= 2.0
        pts = _faces(hu, hv, z0, z1, s)
    if len(pts) > max_n:   # max_n below the 8-point minimum grid: uniform subsample
        pts = pts[np.linspace(0, len(pts) - 1, max(int(max_n), 0)).astype(int)]
    y = 0.0 if meas.yaw is None else float(meas.yaw)
    c, sn = math.cos(y), math.sin(y)
    cx, cy = (float(v) for v in np.asarray(meas.centre_xy, dtype=np.float64)[:2])
    world = np.column_stack([cx + c * pts[:, 0] - sn * pts[:, 1], cy + sn * pts[:, 0] + c * pts[:, 1], pts[:, 2]])
    return world.astype(np.float32)


# Panda with the hand pointing down [robot]: the shoulder lies 0.333 m above the base, the wrist centre 0.21 m above the grip site and
# 0.088 m further out; upper arm + forearm = 0.70 m (0.316 + 0.384), the distance at which the elbow is straight
_SHOULDER_Z, _WRIST_Z, _WRIST_OUT = 0.333, 0.21, 0.088


def arm_stretch(eef, base) -> float:
    """Shoulder to wrist-centre distance (m) of a hand-down pose at `eef`; 0.70 = the elbow straight, where the arm cannot move
    radially any more (a stretched planar arm is singular: OSC stalls 20-30 cm short of any target)."""
    e, b = np.asarray(eef, dtype=np.float64).reshape(-1), np.asarray(base, dtype=np.float64).reshape(-1)
    r = float(np.linalg.norm(e[:2] - b[:2])) - _WRIST_OUT
    return math.hypot(r, float(e[2]) + _WRIST_Z - float(b[2]) - _SHOULDER_Z)


def z_at_stretch(xy, base, stretch: float) -> float:
    """The highest hand-down eef z over `xy` with arm_stretch <= `stretch`; beyond that radius at any height: the z that levels
    the wrist with the shoulder (the longest horizontal reach)."""
    b = np.asarray(base, dtype=np.float64).reshape(-1)
    r = float(np.linalg.norm(np.asarray(xy, dtype=np.float64).reshape(-1)[:2] - b[:2])) - _WRIST_OUT
    return float(b[2]) + _SHOULDER_Z - _WRIST_Z + math.sqrt(max(0.0, float(stretch) ** 2 - r * r))
