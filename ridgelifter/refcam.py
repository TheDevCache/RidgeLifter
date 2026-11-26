"""References and cameras: register a picture to the map and solve the camera it was taken from.

World coordinates here are the document's: x east, y NORTH, z UP, metres (z = height above sea level, like the heightmap).
Two models:
  * homography  >= 4 point pairs: image pixels -> the ground plane (world x, y). Exact for a top-down picture, approximate for
                an oblique one (heights lean).
  * pinhole     >= 6 pairs, 3D (x, y, height): a full camera (position, orientation, field of view) with square pixels and the
                principal point at the picture centre: a DLT start, refined by robust least squares on the reprojection error.
The pinhole camera is what makes an oblique concept image usable: the picture can be draped onto the terrain (the warp), the 3D
view can be rendered from the same camera and blended over the picture, and picture points can be turned into map points by
casting rays onto the terrain.
Image coordinates are pixels, x right, y DOWN, the pixel centre of the top-left pixel at (0, 0).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.linalg import rq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ridgelifter.refcam_types import Camera, RefError, Terrain  # noqa: F401  (moved there to keep this file short; re-exported)
from ridgelifter.refcam_image import _raster_wh, edge_strength, render_from_camera, rgb_to_lab  # noqa: F401  (moved there to keep this file short; re-exported)


# ---------------------------------------------------------------------------
# Terrain sampling
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Homography
# ---------------------------------------------------------------------------


def _norm2(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = math.sqrt(2.0) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return T, (np.c_[pts, np.ones(len(pts))] @ T.T)[:, :2]


def dlt_h(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homography H with dst ~ H @ src (both N x 2, N >= 4), Hartley-normalised."""
    Ts, s = _norm2(src)
    Td, d = _norm2(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(rows))
    H = np.linalg.inv(Td) @ vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _collinear(pts: np.ndarray) -> bool:
    c = pts - pts.mean(axis=0)
    s = np.linalg.svd(c, compute_uv=False)
    return bool(s[1] < 1e-3 * max(s[0], 1e-12))


def _any_three_collinear(pts: np.ndarray) -> bool:
    n = len(pts)
    scale = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 1e-9) ** 2
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, b, c = pts[i], pts[j], pts[k]
                if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2 / scale < 1e-4:
                    return True
    return False


def solve_homography(img: np.ndarray, world_xy: np.ndarray, W: int, H: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(H_img_to_world, inlier mask). RANSAC when there are more than 4 pairs."""
    n = len(img)
    if n < 4:
        raise RefError(f"a homography needs at least 4 pairs, got {n}")
    thr = 0.02 * max(W, H)

    def errs(Hm: np.ndarray) -> np.ndarray:
        back = apply_h(np.linalg.inv(Hm), world_xy)
        return np.hypot(*(back - img).T)

    if n == 4:
        if _any_three_collinear(img) or _any_three_collinear(world_xy):
            raise RefError("the 4 points are (nearly) collinear in the picture or on the map: pick points that spread out")
        return dlt_h(img, world_xy), np.ones(4, dtype=bool)
    if n < 8:
        # too few pairs to tell an outlier from a model that does not fit (a perspective photo of hills is not exactly a homography):
        # keep them all and let the errors show
        if _collinear(img) or _collinear(world_xy):
            raise RefError("the points are (nearly) collinear in the picture or on the map: pick points that spread out")
        return dlt_h(img, world_xy), np.ones(n, dtype=bool)
    import random

    rng = random.Random(seed)
    best, best_in = None, None
    for _ in range(300):
        idx = rng.sample(range(n), 4)
        if _any_three_collinear(img[idx]) or _any_three_collinear(world_xy[idx]):
            continue
        try:
            Hm = dlt_h(img[idx], world_xy[idx])
            m = errs(Hm) < thr
        except np.linalg.LinAlgError:
            continue
        if best_in is None or m.sum() > best_in.sum():
            best, best_in = Hm, m
    if best_in is None or best_in.sum() < 4:
        raise RefError("no consistent solution: fewer than 4 pairs agree with each other (look for a mismatched pair)")
    return dlt_h(img[best_in], world_xy[best_in]), best_in


# ---------------------------------------------------------------------------
# Pinhole camera
# ---------------------------------------------------------------------------


def _dlt_P(img: np.ndarray, X: np.ndarray) -> np.ndarray:
    T2, i2 = _norm2(img)
    c = X.mean(axis=0)
    d = np.sqrt(((X - c) ** 2).sum(axis=1)).mean()
    s = math.sqrt(3.0) / max(d, 1e-12)
    T3 = np.eye(4)
    T3[:3, :3] *= s
    T3[:3, 3] = -s * c
    Xn = (np.c_[X, np.ones(len(X))] @ T3.T)[:, :3]
    rows = []
    for (x, y, z), (u, v) in zip(Xn, i2):
        rows.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        rows.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    _, _, vt = np.linalg.svd(np.array(rows))
    return np.linalg.inv(T2) @ vt[-1].reshape(3, 4) @ T3


def _init_from_dlt(img: np.ndarray, X: np.ndarray, W: int, H: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Starting guesses (rotvec, C, f) from the DLT projection matrix, plus a few focal alternatives."""
    P = _dlt_P(img, X)
    M, p4 = P[:, :3], P[:, 3]
    if np.linalg.det(M) < 0:
        M, p4 = -M, -p4
    K, Q = rq(M)
    D = np.diag(np.sign(np.diag(K)))
    K, Q = K @ D, D @ Q
    if np.linalg.det(Q) < 0:
        Q = -Q
    K = K / K[2, 2]
    C = -np.linalg.solve(M, p4)
    f0 = float(np.clip((abs(K[0, 0]) + abs(K[1, 1])) / 2.0, 0.2 * max(W, H), 30.0 * max(W, H)))
    rv = Rotation.from_matrix(Q).as_rotvec()
    starts = [(rv, C, f0)]
    for m in (0.6, 1.0, 1.8):
        starts.append((rv, C, m * max(W, H)))
    return starts


def _pose_from_plane(Hm: np.ndarray, f: float, cx: float, cy: float, z0: float) -> tuple[np.ndarray, np.ndarray] | None:
    """(rotvec, C) of the camera that sees the plane z = z0 through the homography Hm (plane xy -> picture), for focal length f."""
    Kinv = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1.0]])
    a1, a2, a3 = Kinv @ Hm[:, 0], Kinv @ Hm[:, 1], Kinv @ Hm[:, 2]
    lam = 0.5 * (np.linalg.norm(a1) + np.linalg.norm(a2))
    if lam < 1e-12:
        return None
    r1, r2, t = a1 / lam, a2 / lam, a3 / lam
    if t[2] < 0:  # the plane must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    Rm = np.c_[r1, r2, r3]
    U, _, Vt = np.linalg.svd(Rm)
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        return None
    C = -Rm.T @ t + np.array([0.0, 0.0, z0])
    return Rotation.from_matrix(Rm).as_rotvec(), C


def _init_from_plane(img: np.ndarray, X: np.ndarray, W: int, H: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Starting guesses for (nearly) flat scenes: the homography of the mean-height plane gives the pose for any focal length, and the
    one focal length at which its first two columns are orthonormal (Zhang) is the best guess."""
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    z0 = float(X[:, 2].mean())
    Hm = dlt_h(X[:, :2], img)  # plane xy -> picture
    h1, h2 = Hm[:, 0], Hm[:, 1]
    u1, u2 = h1[:2] - np.array([cx, cy]) * h1[2], h2[:2] - np.array([cx, cy]) * h2[2]
    fs = []
    for num, den in ((-(u1 @ u2), h1[2] * h2[2]), (-(u1 @ u1 - u2 @ u2), h1[2] ** 2 - h2[2] ** 2)):
        if abs(den) > 1e-12 and num / den > 0:
            fs.append(math.sqrt(num / den))
    m = max(W, H)
    cands = [float(np.clip(f, 0.2 * m, 30 * m)) for f in fs] + [0.6 * m, 1.0 * m, 1.8 * m, 3.0 * m]
    out = []
    for f in cands:
        pose = _pose_from_plane(Hm, f, cx, cy, z0)
        if pose is not None:
            out.append((pose[0], pose[1], f))
    return out


def _refine(img: np.ndarray, X: np.ndarray, W: int, H: int, start: tuple[np.ndarray, np.ndarray, float]) -> tuple[Camera, float]:
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    scale = max(np.ptp(X[:, 0]), np.ptp(X[:, 1]), 1.0)
    rv0, C0, f0 = start

    def unpack(th):
        return th[:3], th[3:6] * scale, math.exp(th[6])

    def resid(th):
        rv, C, f = unpack(th)
        Rm = Rotation.from_rotvec(rv).as_matrix()
        Xc = (X - C) @ Rm.T
        z = Xc[:, 2]
        # a point behind the camera gets a large, smooth penalty instead of a wrapped-around projection
        zs = np.where(z < 1e-6 * scale, 1e-6 * scale, z)
        uv = np.c_[f * Xc[:, 0] / zs + cx, f * Xc[:, 1] / zs + cy]
        r = (uv - img).ravel()
        behind = np.repeat(z < 1e-6 * scale, 2)
        r[behind] += 1e3
        return r

    th0 = np.r_[rv0, np.asarray(C0) / scale, math.log(max(f0, 1.0))]
    sol = least_squares(resid, th0, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=400)
    rv, C, f = unpack(sol.x)
    cam = Camera(C, Rotation.from_rotvec(rv).as_matrix(), f, W, H)
    uv, z = cam.project(X)
    err = np.hypot(*(uv - img).T)
    cost = float(np.sqrt((err**2).mean())) + (1e6 if (z <= 0).any() else 0.0)
    return cam, cost


def solve_pinhole(img: np.ndarray, X: np.ndarray, W: int, H: int) -> Camera:
    n = len(img)
    if n < 6:
        raise RefError(f"a full camera needs at least 6 pairs with heights, got {n}")
    best: tuple[Camera, float] | None = None
    planar = coplanar(X)
    starts: list = []
    try:
        starts += _init_from_plane(img, X, W, H)
    except np.linalg.LinAlgError:
        pass
    if not planar:
        try:
            starts += _init_from_dlt(img, X, W, H)
        except np.linalg.LinAlgError as e:
            if not starts:
                raise RefError("the point set is degenerate for a camera solve") from e
    if not starts:
        raise RefError("the point set is degenerate for a camera solve")
    for st in starts:
        try:
            cam, cost = _refine(img, X, W, H, st)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or cost < best[1]:
            best = (cam, cost)
    if best is None or best[1] > 1e5:
        raise RefError("no camera fits these pairs: check for a swapped or mismatched pair, and that the heights are right")
    if planar and best[0].pitch_deg() > 78.0:
        raise RefError("the picture looks (nearly) straight down on a flat area, so it has no perspective to fix a camera from: the top-down mapping (homography) is the right model for it")
    return best[0]


def coplanar(X: np.ndarray) -> bool:
    c = X - X.mean(axis=0)
    s = np.linalg.svd(c, compute_uv=False)
    return bool(s[2] < 0.02 * max(s[1], 1e-12) or s[2] < 1.0)


# ---------------------------------------------------------------------------
# The solve: pairs -> a stored, explainable result
# ---------------------------------------------------------------------------


def _reproj_errors(model: str, img: np.ndarray, world3: np.ndarray, Hm: np.ndarray | None, cam: Camera | None) -> np.ndarray:
    if model == "homography":
        back = apply_h(np.linalg.inv(Hm), world3[:, :2])
        return np.hypot(*(back - img).T)
    uv, z = cam.project(world3)
    e = np.hypot(*(uv - img).T)
    e[z <= 0] = 1e6
    return e


def solve(pairs: list[dict], W: int, H: int, terrain: Terrain | None, model: str = "auto", extent_m: float | None = None) -> dict:
    """Solve a reference from its pairs. Returns the result dict stored in the layer (JSON-safe):
    model, why, per-pair errors (pixels and metres), inliers, the homography or the camera, hints."""
    use = [p for p in pairs if p.get("enabled", True)]
    n = len(use)
    hints: list[str] = []
    if n < 4:
        raise RefError(f"need at least 4 pairs of points (picture point + map point), have {n}")
    img = np.array([p["img"] for p in use], dtype=np.float64)
    wxy = np.array([p["map"] for p in use], dtype=np.float64)
    z = np.zeros(n)
    z_src = []
    for i, p in enumerate(use):
        if p.get("height_m") is not None:
            z[i] = float(p["height_m"])
            z_src.append("given")
        elif terrain is not None:
            z[i] = float(terrain.z(wxy[i, 0], wxy[i, 1]))
            z_src.append("terrain")
        else:
            z_src.append("zero")
    world3 = np.c_[wxy, z]
    given = sum(1 for s in z_src if s == "given")
    inl = np.ones(n, dtype=bool)
    out: dict = {"n_pairs": n, "pair_ids": [p["id"] for p in use], "height_source": z_src, "image": [W, H]}

    results: dict[str, dict] = {}
    # homography
    if model in ("auto", "homography"):
        try:
            Hm, hin = solve_homography(img, wxy, W, H)
            e = _reproj_errors("homography", img, world3, Hm, None)
            results["homography"] = {"H": Hm, "inl": hin, "err": e}
        except RefError as e:
            if model == "homography":
                raise
            hints.append(f"homography: {e}")
    # pinhole
    if model in ("auto", "pinhole"):
        if n < 6:
            if model == "pinhole":
                raise RefError(f"a full camera needs at least 6 pairs with heights, have {n}")
        else:
            if coplanar(world3):
                hints.append("the pairs' points are nearly all at one height, so the focal length and distance come only from the picture's perspective: give a few pairs real heights (a summit, a cliff top) to make the camera trustworthy")
            pin_in = np.ones(n, dtype=bool)
            thr = max(4.0, 0.015 * max(W, H))
            cam = None
            for _ in range(max(0, n - 6) + 1):
                idx = np.nonzero(pin_in)[0]
                try:
                    cam = solve_pinhole(img[idx], world3[idx], W, H)
                except RefError as e:
                    if model == "pinhole":
                        raise
                    hints.append(f"pinhole: {e}")
                    cam = None
                    break
                err = _reproj_errors("pinhole", img, world3, None, cam)
                worst = int(np.argmax(np.where(pin_in, err, -1)))
                if err[worst] > thr and pin_in.sum() > 6 and n >= 8:
                    pin_in[worst] = False
                    continue
                break
            if cam is not None:
                results["pinhole"] = {"cam": cam, "inl": pin_in, "err": _reproj_errors("pinhole", img, world3, None, cam)}
    if not results:
        raise RefError("no model could be solved: " + ("; ".join(hints) or "not enough pairs"))
    # choose
    if model == "auto":
        if "pinhole" in results and "homography" in results:
            ep = float(results["pinhole"]["err"][results["pinhole"]["inl"]].mean())
            eh = float(results["homography"]["err"][results["homography"]["inl"]].mean())
            choice = "pinhole" if ep <= eh * 1.1 + 0.5 else "homography"
            why = f"pinhole mean error {ep:.2f} px vs homography {eh:.2f} px"
        else:
            choice = next(iter(results))
            why = "only the " + choice + " model could be solved" + (f" ({hints[0]})" if hints else "")
    else:
        choice, why = model, f"{model} requested"
    r = results[choice]
    err, inl = r["err"], r["inl"]
    out.update({"model": choice, "why": why, "pair_errors_px": [round(float(v), 3) for v in err], "inliers": [bool(v) for v in inl]})
    ei = err[inl]
    out["mean_error_px"] = round(float(ei.mean()), 3)
    out["max_error_px"] = round(float(ei.max()), 3)
    out["rms_error_px"] = round(float(math.sqrt((ei**2).mean())), 3)
    out["error_percent_of_image"] = round(float(ei.mean()) / math.hypot(W, H) * 100, 3)
    if choice == "homography":
        Hm = r["H"]
        out["H_img_to_world"] = [[float(v) for v in row] for row in Hm]
        back = apply_h(Hm, img)
        out["pair_errors_m"] = [round(float(v), 2) for v in np.hypot(*(back - wxy).T)]
        out["camera"] = None
        if given >= 3:
            hints.append("homography used: the heights you gave are ignored (it models a flat map plane); with at least 6 pairs that include real heights a full camera can be solved")
    else:
        cam = r["cam"]
        out["camera"] = cam.to_dict()
        out["H_img_to_world"] = None
        # metres on the ground: reproject the picture point onto the pair's own height plane
        rays = cam.rays(img)
        d = []
        for i in range(n):
            if abs(rays[i, 2]) < 1e-9:
                d.append(None)
                continue
            t = (world3[i, 2] - cam.C[2]) / rays[i, 2]
            hit = cam.C + rays[i] * t if t > 0 else None
            d.append(None if hit is None else round(float(np.hypot(hit[0] - wxy[i, 0], hit[1] - wxy[i, 1])), 2))
        out["pair_errors_m"] = d
    for i, ok in enumerate(inl):
        if not ok:
            hints.append(f"pair {i + 1} was left out as an outlier ({err[i]:.1f} px): check it")
    if choice == "pinhole":
        fov = out["camera"]["fov_v_deg"]
        if fov < 5 or fov > 120:
            hints.append(f"the solved vertical field of view is {fov:.1f} degrees, which looks implausible: check the heights and the pairs")
        if out["mean_error_px"] > 0.01 * max(W, H):
            hints.append(f"the mean error is {out['mean_error_px']:.1f} px, more than 1 % of the picture: some pairs probably disagree")
    if choice == "homography" and n == 4:
        hints.append("with exactly 4 pairs the fit is exact, so its error cannot reveal a wrong pair: add a few more")
    if n < (8 if choice == "pinhole" else 6):
        hints.append(f"only {n} pairs: add a few more spread over the picture to make the solve trustworthy")
    out["hints"] = hints
    return out


# ---------------------------------------------------------------------------
# Picture <-> map
# ---------------------------------------------------------------------------


def _homography_of(solve_: dict) -> np.ndarray | None:
    h = solve_.get("H_img_to_world")
    return None if h is None else np.array(h, dtype=np.float64)


def img_to_world(solve_: dict, pts_img: np.ndarray, terrain: Terrain | None, heights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Picture pixels (N x 2) -> world (N x 3). Homography: the ground plane (z from the terrain). Pinhole: the ray meets the
    terrain (or the plane z = height when a height is given for the point). Returns (points, ok mask); a missed point is NaN."""
    pts_img = np.asarray(pts_img, dtype=np.float64).reshape(-1, 2)
    n = len(pts_img)
    out = np.full((n, 3), np.nan)
    ok = np.zeros(n, dtype=bool)
    Hm = _homography_of(solve_)
    if Hm is not None:
        xy = apply_h(Hm, pts_img)
        z = np.full(n, 0.0)
        if terrain is not None:
            z = terrain.z(xy[:, 0], xy[:, 1])
        if heights is not None:
            z = np.where(np.isnan(heights), z, heights)
        out[:] = np.c_[xy, z]
        ok[:] = terrain.inside(xy[:, 0], xy[:, 1]) if terrain is not None else True
        return out, ok
    if not solve_.get("camera"):
        raise RefError("this reference is not solved yet: add pairs and run solve_camera")
    cam = Camera.from_dict(solve_["camera"])
    rays = cam.rays(pts_img)
    for i in range(n):
        d = rays[i]
        h = None if heights is None or np.isnan(heights[i]) else float(heights[i])
        if h is not None:
            if abs(d[2]) < 1e-9:
                continue
            t = (h - cam.C[2]) / d[2]
            if t <= 0:
                continue
            p = cam.C + d * t
            out[i], ok[i] = p, True
            continue
        if terrain is None:
            raise RefError("a terrain is needed to place picture points without a height")
        hit = _ray_terrain(cam.C, d, terrain)
        if hit is not None:
            out[i], ok[i] = hit, True
    return out, ok


def why_missed(solve_: dict, pt_img, terrain: Terrain | None, height: float | None = None) -> str:
    """Why a picture point does not land on the map (for an error that names it): outside the picture, above the horizon, or off the terrain."""
    u, v = float(pt_img[0]), float(pt_img[1])
    cam_d = solve_.get("camera")
    if cam_d:
        cam = Camera.from_dict(cam_d)
        if not (0 <= u <= cam.W and 0 <= v <= cam.H):
            return f"is outside the picture ({cam.W} x {cam.H} px), the solved camera's valid area"
        d = cam.rays(np.array([[u, v]]))[0]
        if d[2] >= 0 and height is None:
            return "is above the horizon: its ray points up, so it never meets the ground"
        return "has a ray that misses the terrain (it passes beyond the edge of the map)"
    return "lands outside the map when the picture is laid onto the ground"


def img_to_world_strict(solve_: dict, pts_img, terrain: Terrain | None, heights: np.ndarray | None = None, what: str = "point") -> np.ndarray:
    """Like img_to_world but every point must land: a point that cannot raises a RefError naming it (its number and picture position) and the reason,
    so nothing is dropped without a word. Returns N x 3."""
    pts = np.asarray(pts_img, dtype=np.float64).reshape(-1, 2)
    out, ok = img_to_world(solve_, pts, terrain, heights)
    if not ok.all():
        i = int(np.argmin(ok))
        h = None if heights is None or np.isnan(heights[i]) else float(heights[i])
        more = int((~ok).sum()) - 1
        raise RefError(f"{what} {i + 1} (picture px [{pts[i, 0]:.0f}, {pts[i, 1]:.0f}]) {why_missed(solve_, pts[i], terrain, h)}" + (f" ({more} more point(s) also miss)" if more > 0 else ""))
    return out


def _ray_terrain(C: np.ndarray, d: np.ndarray, terrain: Terrain) -> np.ndarray | None:
    step = terrain.mpp
    tmax = terrain.extent * 4.0
    ts = np.arange(step, tmax, step)
    P = C[None, :] + ts[:, None] * d[None, :]
    inside = terrain.inside(P[:, 0], P[:, 1])
    g = terrain.z(P[:, 0], P[:, 1])
    above = P[:, 2] - g
    valid = inside
    # the first sample inside the map where the ray is below the ground, with the previous one above
    below = (above <= 0) & valid
    if not below.any():
        return None
    k = int(np.argmax(below))
    if k == 0:
        t = ts[0]
    else:
        a0, a1 = above[k - 1], above[k]
        f = a0 / (a0 - a1) if a0 != a1 else 1.0
        t = ts[k - 1] + f * (ts[k] - ts[k - 1])
    p = C + d * t
    return np.array([p[0], p[1], float(terrain.z(p[0], p[1]))])


def world_to_img(solve_: dict, pts_world: np.ndarray, terrain: Terrain | None) -> tuple[np.ndarray, np.ndarray]:
    """World points (N x 2 or N x 3) -> picture pixels and a mask of the ones in front of the camera."""
    pts_world = np.asarray(pts_world, dtype=np.float64)
    Hm = _homography_of(solve_)
    if Hm is not None:
        uv = apply_h(np.linalg.inv(Hm), pts_world[:, :2])
        return uv, np.ones(len(uv), dtype=bool)
    cam = Camera.from_dict(solve_["camera"])
    if pts_world.shape[1] == 2:
        z = terrain.z(pts_world[:, 0], pts_world[:, 1]) if terrain is not None else np.zeros(len(pts_world))
        pts_world = np.c_[pts_world, z]
    uv, depth = cam.project(pts_world)
    return uv, depth > 0


def warp_to_map(solve_: dict, image: np.ndarray, terrain: Terrain, region: tuple[float, float, float, float] | None, size: int) -> tuple[np.ndarray, list[float]]:
    """The picture draped onto the map as RGBA (alpha 0 where the picture does not cover). Pinhole: every map cell takes the picture
    colour where its terrain point projects (so a hill lands where it is, not where its flat footprint is); homography: the plane map.
    Cells hidden behind a nearer hill are NOT removed (documented). region [x0,y0,x1,y1] in metres, default the whole map."""
    ext = terrain.extent
    x0, y0, x1, y1 = region or (0.0, 0.0, ext, ext)
    x0, x1 = sorted((float(np.clip(x0, 0, ext)), float(np.clip(x1, 0, ext))))
    y0, y1 = sorted((float(np.clip(y0, 0, ext)), float(np.clip(y1, 0, ext))))
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise RefError("the region is too small")
    size = int(min(max(size, 64), 2000))
    s = size / max(x1 - x0, y1 - y0)
    ow, oh = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
    xs = x0 + (np.arange(ow) + 0.5) / s
    ys = y1 - (np.arange(oh) + 0.5) / s
    X, Y = np.meshgrid(xs, ys)
    pts = np.c_[X.ravel(), Y.ravel()]
    uv, front = world_to_img(solve_, pts, terrain)
    Hh, Ww = image.shape[:2]
    u, v = uv[:, 0], uv[:, 1]
    inside = front & (u >= -0.5) & (u <= Ww - 0.5) & (v >= -0.5) & (v <= Hh - 0.5)
    out = np.zeros((oh * ow, 4), dtype=np.uint8)
    if inside.any():
        uu, vv = u[inside], v[inside]
        for c in range(3):
            out[inside, c] = np.clip(ndimage.map_coordinates(image[..., c].astype(np.float32), [vv, uu], order=1, mode="nearest"), 0, 255).astype(np.uint8)
        out[inside, 3] = 255
    return out.reshape(oh, ow, 4), [x0, y0, x1, y1]


# ---------------------------------------------------------------------------
# Rendering the terrain from the solved camera
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Assist: segmentation, edges, measuring
# ---------------------------------------------------------------------------


