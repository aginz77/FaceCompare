"""Average face of the Real Images set.

Pipeline
  1. YuNet 5-point landmarks -> generalized Procrustes -> similarity (rigid) alignment.
  2. LBF 68-point landmarks fitted on the rigidly aligned face (cross-checked against YuNet;
     faces where the two disagree fall back to rigid alignment only).
  3. Piecewise-affine (Delaunay) warp of every face onto the mean 68-point shape.
  4. Brightness normalisation: LAB L-channel mean/std inside the face ellipse matched to the
     dataset median.
  5. SIFT refinement: RootSIFT keypoints of each warped face are matched (ratio test + spatial
     gate) against a reference set in the canonical frame (the current average + the exemplar
     faces most similar to it), a RANSAC similarity is fitted, and the correction is kept only
     if it is small and raises the normalised cross-correlation (NCC) with the average.
  6. Mean of all aligned, normalised faces.

Usage: .venv/bin/python average_face.py
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

SRC = "dataset/human-faces-dataset/versions/1/Human Faces Dataset/Real Images"
YUNET = "models/yunet.onnx"
LBF = "models/lbfmodel.yaml"
OUT = "output"
SCALE = 2.0            # canonical canvas = SCALE x source size
SIFT_ROUNDS = 2
N_EXEMPLARS = 24
LBF_MAX_ERR = 0.25     # max LBF-vs-YuNet disagreement, in inter-ocular distances
WORKERS = max(1, (os.cpu_count() or 4) - 2)

cv2.setNumThreads(1)
I23 = np.array([[1.0, 0, 0], [0, 1, 0]])


# ---------------------------------------------------------------- geometry
def umeyama(src, dst):
    """Least-squares similarity (2x3) mapping src -> dst."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(d.T @ s / len(src))
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / s.var(0).sum()
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = mu_d - scale * R @ mu_s
    return M


def compose(A, B):
    """Return A∘B (apply B first, then A) for 2x3 affines."""
    A3, B3 = np.vstack([A, [0, 0, 1]]), np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2]


def apply(M, pts):
    return pts @ M[:, :2].T + M[:, 2]


def five_from_68(p):
    """YuNet-style 5 points (eye centres, nose tip, mouth corners) from 68 landmarks."""
    return np.array([p[36:42].mean(0), p[42:48].mean(0), p[30], p[48], p[54]])


def face_mask(canon5, shape):
    """Ellipse over the face, derived from the canonical 5 landmarks."""
    eyes = canon5[:2].mean(0)
    mouth = canon5[3:].mean(0)
    iod = np.linalg.norm(canon5[0] - canon5[1])
    centre = eyes + 0.45 * (mouth - eyes)
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, tuple(int(round(v)) for v in centre),
                (int(1.15 * iod), int(1.6 * iod)), 0, 0, 360, 255, -1)
    return m


def border_points(size):
    w, h = size[0] - 1, size[1] - 1
    return np.array([[0, 0], [w / 2, 0], [w, 0], [w, h / 2], [w, h], [w / 2, h], [0, h], [0, h / 2]],
                    np.float64)


def build_mesh(dst_pts, size):
    """Delaunay mesh on dst_pts -> (triangles, per-pixel triangle id, per-pixel barycentrics)."""
    sub = cv2.Subdiv2D((-1, -1, size[0] + 2, size[1] + 2))
    for p in dst_pts:
        sub.insert((float(p[0]), float(p[1])))
    tris = []
    for t in sub.getTriangleList().reshape(-1, 3, 2):
        d = np.linalg.norm(t[:, None] - dst_pts[None], axis=2)
        if d.min(1).max() < 1e-2:
            tris.append(d.argmin(1))
    tris = np.array(tris)
    tri_id = np.zeros((size[1], size[0]), np.int32)
    for i, t in enumerate(tris):
        cv2.fillConvexPoly(tri_id, np.round(dst_pts[t]).astype(np.int32), i)
    ys, xs = np.mgrid[0:size[1], 0:size[0]].astype(np.float64)
    v = dst_pts[tris[tri_id]]                                    # H,W,3,2
    a, b, c = v[..., 0, :], v[..., 1, :], v[..., 2, :]
    den = (b[..., 1] - c[..., 1]) * (a[..., 0] - c[..., 0]) + (c[..., 0] - b[..., 0]) * (a[..., 1] - c[..., 1])
    l1 = ((b[..., 1] - c[..., 1]) * (xs - c[..., 0]) + (c[..., 0] - b[..., 0]) * (ys - c[..., 1])) / den
    l2 = ((c[..., 1] - a[..., 1]) * (xs - c[..., 0]) + (a[..., 0] - c[..., 0]) * (ys - c[..., 1])) / den
    bary = np.stack([l1, l2, 1 - l1 - l2], -1)
    return tris, tri_id, bary


# ---------------------------------------------------------------- photometry
def l_stats(bgr, mask):
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
    v = L[mask > 0].astype(np.float32)
    return float(v.mean()), float(v.std())


def normalise_brightness(bgr, mask, target):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    v = lab[..., 0][mask > 0]
    gain = np.clip(target[1] / max(v.std(), 1e-3), 0.5, 2.5)
    lab[..., 0] = (lab[..., 0] - v.mean()) * gain + target[0]
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def ncc(a, b, mask):
    """Zero-mean normalised cross-correlation inside mask."""
    a = a[mask > 0].astype(np.float32)
    b = b[mask > 0].astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------- stage 1: 5-point landmarks
_det = None
_lbf = None


def detect(path):
    global _det
    img = cv2.imread(path)
    if img is None:
        return None
    if _det is None:
        _det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.6, 0.3, 50)
    h, w = img.shape[:2]
    # work at a long side of 436 / 654 / 218 px (= 2x / 3x / 1x for the dataset's 178x218 images)
    for long_side, thr in ((436, 0.6), (654, 0.3), (218, 0.3)):
        up = long_side / max(h, w)
        dw, dh = int(round(w * up)), int(round(h * up))
        big = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_CUBIC if up > 1 else cv2.INTER_AREA)
        _det.setInputSize((dw, dh))
        _det.setScoreThreshold(thr)
        _, faces = _det.detect(big)
        if faces is not None and len(faces):
            # prefer large, central, confident faces
            c = np.array([dw / 2, dh / 2])
            f = min(faces, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - c) - f[2] - 50 * f[14])
            return (f[4:14].reshape(5, 2) / up).astype(np.float64)
    return None


# ---------------------------------------------------------------- stage 2: 68-point landmarks
def fit68(args):
    """Fit LBF landmarks on the rigidly aligned face. Returns (lm68 | None, err, (Lmean, Lstd))."""
    global _lbf
    path, M0, lm5, canon5, size = args
    if _lbf is None:
        _lbf = cv2.face.createFacemarkLBF()
        _lbf.loadModel(LBF)
    img = cv2.warpAffine(cv2.imread(path), M0, size, flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT_101)
    stats = l_stats(img, face_mask(canon5, (size[1], size[0])))
    iod = np.linalg.norm(canon5[0] - canon5[1])
    eyes, mouth = canon5[:2].mean(0), canon5[3:].mean(0)
    c, s = eyes + 0.43 * (mouth - eyes), 3.0 * iod
    ok, l = _lbf.fit(img, np.array([[c[0] - s / 2, c[1] - s / 2, s, s]], np.int32))
    if not ok:
        return None, np.inf, stats
    lm = np.array(l[0], np.float64).reshape(68, 2)
    err = np.linalg.norm(five_from_68(lm) - apply(M0, lm5), axis=1).max() / iod
    return lm, float(err), stats


# ---------------------------------------------------------------- stage 3: warp + SIFT refinement
_G = {}


def _init_render(canon5, size, target, tris, tri_id, bary, border, ref_kp, ref_desc, template):
    iod = float(np.linalg.norm(canon5[0] - canon5[1]))
    _G.update(canon5=canon5, size=size, target=target, tris=tris, tri_id=tri_id, bary=bary,
              border=border, ref_kp=ref_kp, ref_desc=ref_desc, template=template, iod=iod,
              mask=face_mask(canon5, (size[1], size[0])),
              sift=cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=12),
              clahe=cv2.createCLAHE(2.0, (8, 8)), bf=cv2.BFMatcher(cv2.NORM_L2))


def sift_features(g, mask, sift, clahe):
    kp, desc = sift.detectAndCompute(clahe.apply(g), mask)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    desc = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-7))  # RootSIFT
    return np.float32([k.pt for k in kp]), desc


def sampling_map(M, lm68):
    """For every canonical pixel, where to sample in the ORIGINAL image (single interpolation)."""
    G = _G
    src = np.vstack([lm68, G["border"]])                         # positions in the rigid frame
    rigid = (G["bary"][..., None] * src[G["tris"][G["tri_id"]]]).sum(2)   # H,W,2
    Minv = cv2.invertAffineTransform(M)
    return (rigid @ Minv[:, :2].T + Minv[:, 2]).astype(np.float32)


def sample(img, smap, D):
    G = _G
    if D is not None:
        smap = cv2.warpAffine(smap, D, G["size"], flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    out = cv2.remap(img, smap, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return normalise_brightness(out, G["mask"], G["target"])


def render(args):
    """Warp one face; if a SIFT reference is loaded, try to refine the residual similarity D.
    Returns (image, D, status, n_inliers, ncc_before, ncc_after)."""
    path, M, lm68, D0 = args
    G = _G
    img = cv2.imread(path)
    smap = sampling_map(M, lm68)
    base = sample(img, smap, D0)
    if G["ref_desc"] is None:
        return base, D0, "no_sift", 0, 0.0, 0.0
    n0 = ncc(gray(base), G["template"], G["mask"])

    pts, desc = sift_features(gray(base), G["mask"], G["sift"], G["clahe"])
    if len(pts) < 4:
        return base, D0, "few_kp", 0, n0, n0
    # ratio test + spatial gate: after landmark alignment a true match must be nearby
    src, dst = [], []
    for m in G["bf"].knnMatch(desc, G["ref_desc"], k=8):
        p = pts[m[0].queryIdx]
        near = [x for x in m if np.linalg.norm(G["ref_kp"][x.trainIdx] - p) < 0.25 * G["iod"]]
        if not near:
            continue
        far = [x for x in m if x not in near]
        if far and near[0].distance > 0.9 * far[0].distance:
            continue
        src.append(p)
        dst.append(G["ref_kp"][near[0].trainIdx])
    if len(src) < 6:
        return base, D0, "few_matches", len(src), n0, n0
    D, inl = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst), method=cv2.RANSAC,
                                         ransacReprojThreshold=0.05 * G["iod"], maxIters=2000)
    n_in = int(inl.sum()) if inl is not None else 0
    if D is None or n_in < 6:
        return base, D0, "ransac_fail", n_in, n0, n0
    s = np.hypot(D[0, 0], D[1, 0])
    rot = abs(np.degrees(np.arctan2(D[1, 0], D[0, 0])))
    shift = np.linalg.norm(apply(D, G["canon5"]) - G["canon5"], axis=1).max()
    if not (0.93 < s < 1.07) or rot > 6 or shift > 0.15 * G["iod"]:
        return base, D0, "too_large", n_in, n0, n0
    D1 = compose(D, D0 if D0 is not None else I23)
    cand = sample(img, smap, D1)
    n1 = ncc(gray(cand), G["template"], G["mask"])
    if n1 <= n0:
        return base, D0, "ncc_worse", n_in, n0, n1
    return cand, D1, "refined", n_in, n0, n1


def build_reference(stack, idx, template, mask):
    """SIFT keypoints of the template + the exemplar faces most NCC-similar to it."""
    sift = cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=12)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    kps, descs = [], []
    for g in [template] + [gray(stack[i]) for i in idx]:
        k, d = sift_features(g, mask, sift, clahe)
        kps.append(k)
        descs.append(d)
    return np.vstack(kps), np.vstack(descs)


def sharpness(g, mask):
    return float(cv2.Laplacian(g, cv2.CV_64F)[mask > 0].var())


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(SRC, "*.jpg")))
    print(f"{len(paths)} real images, {WORKERS} workers")
    h, w = cv2.imread(paths[0]).shape[:2]
    size = (int(w * SCALE), int(h * SCALE))
    n = None

    # ---- 1. five-point landmarks + rigid alignment
    with Pool(WORKERS) as pool:
        lm5 = pool.map(detect, paths, chunksize=32)
    missed = [p for p, l in zip(paths, lm5) if l is None]
    paths = [p for p, l in zip(paths, lm5) if l is not None]
    lm5 = np.array([l for l in lm5 if l is not None])
    n = len(paths)
    print(f"faces found: {n}, no face: {len(missed)}")
    canon5 = lm5.mean(0)
    for _ in range(5):
        new = np.array([apply(umeyama(l, canon5), l) for l in lm5]).mean(0)
        new = apply(umeyama(new, lm5.mean(0)), new)   # keep the dataset's own framing
        if np.abs(new - canon5).max() < 1e-4:
            break
        canon5 = new
    canon5 = canon5 * SCALE
    mask = face_mask(canon5, (size[1], size[0]))
    Ms = [umeyama(l, canon5) for l in lm5]

    # ---- 2. 68-point landmarks in the rigid frame
    with Pool(WORKERS) as pool:
        fits = pool.map(fit68, [(p, M, l, canon5, size) for p, M, l in zip(paths, Ms, lm5)],
                        chunksize=16)
    good = np.array([f[0] is not None and f[1] < LBF_MAX_ERR for f in fits])
    target = tuple(np.median(np.array([f[2] for f in fits]), 0))
    Lm = np.array([f[2][0] for f in fits])
    print(f"68-pt landmarks accepted: {good.sum()}, rigid-only fallback: {(~good).sum()}")
    print(f"brightness target L mean/std = {target[0]:.1f}/{target[1]:.1f} "
          f"(per-image L mean ranged {Lm.min():.0f}-{Lm.max():.0f})")
    canon68 = np.mean([f[0] for f, g in zip(fits, good) if g], 0)
    canon68 = (canon68 + (canon68 * [-1, 1] + [2 * canon68[:, 0].mean(), 0])[MIRROR]) / 2
    lm68 = [f[0] if g else canon68 for f, g in zip(fits, good)]

    border = border_points(size)
    tris, tri_id, bary = build_mesh(np.vstack([canon68, border]), size)

    stack = np.lib.format.open_memmap(os.path.join(OUT, "aligned_faces.npy"), "w+", np.uint8,
                                      (n, size[1], size[0], 3))
    report = {"n_source": n + len(missed), "n_used": n, "no_face": missed,
              "n_68pt_warp": int(good.sum()), "n_rigid_only": int((~good).sum()), "stages": []}
    means = {}

    raw = np.zeros((size[1], size[0], 3))
    for p in paths:
        raw += cv2.resize(cv2.imread(p), size, interpolation=cv2.INTER_CUBIC)
    means["raw"] = raw / n

    def run(name, shapes, Ds, ref_kp=None, ref_desc=None, template=None):
        init = (canon5, size, target, tris, tri_id, bary, border, ref_kp, ref_desc, template)
        with Pool(WORKERS, _init_render, init) as pool:
            res = pool.map(render, list(zip(paths, Ms, shapes, Ds)), chunksize=16)
        acc = np.zeros((size[1], size[0], 3))
        for i, r in enumerate(res):
            stack[i] = r[0]
            acc += r[0]
        means[name] = acc / n
        tmpl = gray(np.clip(means[name], 0, 255).astype(np.uint8))
        nccs = np.array([ncc(gray(stack[i]), tmpl, mask) for i in range(n)])
        status = {}
        for r in res:
            status[r[2]] = status.get(r[2], 0) + 1
        info = {"stage": name, "status": status, "mean_ncc_to_average": float(nccs.mean()),
                "average_sharpness": sharpness(tmpl, mask)}
        gains = [r[5] - r[4] for r in res if r[2] == "refined"]
        if gains:
            info["median_inliers"] = float(np.median([r[3] for r in res if r[2] == "refined"]))
            info["mean_ncc_gain_of_refined"] = float(np.mean(gains))
        report["stages"].append(info)
        print(json.dumps(info))
        return [r[1] for r in res], tmpl, nccs

    # ---- 3/4. rigid baseline, then piecewise-affine warp (both brightness-normalised)
    Ds = [None] * n
    run("rigid", [canon68] * n, Ds)
    _, template, nccs = run("warp", lm68, Ds)

    # ---- 5. SIFT refinement, gated by NCC
    for rnd in range(1, SIFT_ROUNDS + 1):
        ref_kp, ref_desc = build_reference(stack, np.argsort(-nccs)[:N_EXEMPLARS], template, mask)
        print(f"  reference set: {len(ref_kp)} SIFT keypoints")
        Ds, template, nccs = run(f"sift{rnd}", lm68, Ds, ref_kp, ref_desc, template)

    # ---- 6. outputs
    last = f"sift{SIFT_ROUNDS}"
    cv2.imwrite(os.path.join(OUT, "average_face.png"), np.clip(means[last], 0, 255).astype(np.uint8))
    panels = []
    for key, label in (("raw", "no alignment"), ("rigid", "rigid + brightness"),
                       ("warp", "68-pt warp"), (last, "+ SIFT refinement")):
        p = np.clip(means[key], 0, 255).astype(np.uint8).copy()
        cv2.putText(p, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(p, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(p)
    cv2.imwrite(os.path.join(OUT, "comparison.png"), np.hstack(panels))
    ref_kp, ref_desc = build_reference(stack, np.argsort(-nccs)[:N_EXEMPLARS], template, mask)
    np.savez(os.path.join(OUT, "model.npz"), canon5=canon5, canon68=canon68, size=np.array(size),
             target=np.array(target), ref_kp=ref_kp, ref_desc=ref_desc, template=template,
             dataset_ncc=nccs)
    report["raw_average_sharpness"] = sharpness(gray(np.clip(means["raw"], 0, 255).astype(np.uint8)), mask)
    report["per_image_ncc"] = dict(zip(map(os.path.basename, paths), map(float, nccs)))
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    stack.flush()
    print("raw sharpness", report["raw_average_sharpness"])
    print("wrote", os.path.join(OUT, "average_face.png"))


# left/right mirror indices of the 68-point scheme, used to symmetrise the mean shape
MIRROR = np.array(
    list(range(16, -1, -1)) + list(range(26, 16, -1)) + [27, 28, 29, 30] + [35, 34, 33, 32, 31]
    + [45, 44, 43, 42, 47, 46] + [39, 38, 37, 36, 41, 40]
    + [54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55] + [64, 63, 62, 61, 60, 67, 66, 65])


if __name__ == "__main__":
    sys.exit(main())
