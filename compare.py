"""Score how closely each face in a folder matches the dataset's average face.

Every input goes through the same pipeline as the dataset faces (YuNet -> rigid alignment ->
68-point piecewise warp -> brightness normalisation -> NCC-gated SIFT refinement), then is
compared with the average face by normalised cross-correlation inside the face ellipse.

The comparison region is the face outline itself (jawline up to the brows, from the mean
68-point shape, slightly eroded) so background, clothing and hair cannot leak into the score.

score = max(0, NCC), so 0 = no resemblance (or anti-correlated), 1 = identical to the average.

Usage: .venv/bin/python compare.py [folder_or_image ...]      (default: inputs/)
"""
import csv
import os
import sys

import cv2
import numpy as np

import average_face as af

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect(args):
    files = []
    for a in args:
        if os.path.isdir(a):
            files += sorted(os.path.join(r, f) for r, _, fs in os.walk(a) for f in fs
                            if os.path.splitext(f)[1].lower() in EXTS)
        else:
            files.append(a)
    return files


def outline_mask(canon68, size):
    """Face-only region: jawline (points 0-16) closed along the brows (26..17), eroded a little."""
    poly = np.vstack([canon68[0:17], canon68[26:16:-1]])
    m = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
    iod = np.linalg.norm(canon68[36:42].mean(0) - canon68[42:48].mean(0))
    k = 2 * int(round(0.06 * iod)) + 1
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def dataset_scores(template, mask):
    """NCC of every aligned dataset face inside the outline mask (cached)."""
    cache = os.path.join(af.OUT, "dataset_ncc_outline.npy")
    if os.path.exists(cache):
        return np.load(cache)
    stack = np.load(os.path.join(af.OUT, "aligned_faces.npy"), mmap_mode="r")
    v = np.array([af.ncc(af.gray(np.asarray(f)), template, mask) for f in stack])
    np.save(cache, v)
    return v


def main():
    files = collect(sys.argv[1:] or ["inputs"])
    if not files:
        sys.exit("no images found (put them in inputs/ or pass paths)")
    m = np.load(os.path.join(af.OUT, "model.npz"))
    canon5, canon68, size = m["canon5"], m["canon68"], tuple(int(v) for v in m["size"])
    template = m["template"]
    border = af.border_points(size)
    tris, tri_id, bary = af.build_mesh(np.vstack([canon68, border]), size)
    af._init_render(canon5, size, tuple(m["target"]), tris, tri_id, bary, border,
                    m["ref_kp"], m["ref_desc"], template)
    mask = outline_mask(canon68, size)
    dataset_ncc = np.sort(dataset_scores(template, mask))
    out_dir = os.path.join(af.OUT, "inputs_aligned")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for f in files:
        lm5 = af.detect(f)
        if lm5 is None:
            rows.append([f, "", "", "", "no face found / unreadable"])
            continue
        M = af.umeyama(lm5, canon5)
        lm68, err, _ = af.fit68((f, M, lm5, canon5, size))
        dense = lm68 is not None and err < af.LBF_MAX_ERR
        img, _, status, _, _, _ = af.render((f, M, lm68 if dense else canon68, None))
        ncc = af.ncc(af.gray(img), template, mask)
        pct = 100.0 * np.searchsorted(dataset_ncc, ncc) / len(dataset_ncc)
        note = ("68-pt warp" if dense else "rigid only (landmarks unreliable)") + \
               (", SIFT refined" if status == "refined" else "")
        rows.append([f, f"{max(0.0, ncc):.4f}", f"{ncc:.4f}", f"{pct:.1f}", note])
        cv2.imwrite(os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0] + ".png"), img)

    header = ["file", "score_0_1", "raw_ncc", "percentile_vs_dataset", "alignment"]
    with open(os.path.join(af.OUT, "scores.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([header] + rows)
    w = max(len(os.path.basename(r[0])) for r in rows)
    print(f"{'file':<{w}}  score  pctile  alignment")
    for r in sorted(rows, key=lambda r: -float(r[1] or -1)):
        print(f"{os.path.basename(r[0]):<{w}}  {r[1] or '  -   ':>6} {r[3] or '-':>6}  {r[4]}")
    print(f"\ndataset faces for reference: median {np.median(dataset_ncc):.3f}, "
          f"5th-95th pct {np.percentile(dataset_ncc, 5):.3f}-{np.percentile(dataset_ncc, 95):.3f}")
    print("wrote", os.path.join(af.OUT, "scores.csv"), "and aligned crops in", out_dir)


if __name__ == "__main__":
    main()
