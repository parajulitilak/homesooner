"""Stolen-photo check: the view of a photo that is compared with the registry (mirrored in web/clip.js).

Flat borders are trimmed first (letterboxing, a text banner, a screenshot's status and app bars), then the photo is
prepared like src/clip_prep.py, except that a photo under 224 px is enlarged bilinearly instead of by nearest neighbour.
The embedding is CLIP with mirror TTA, L2-normalised. Notebook section 14 validates it and picks the threshold.
Integer trimming logic and float64 arithmetic in the same order as the JavaScript, so both give the same tensor.
"""
import numpy as np
from clip_prep import prep_rgb as clip_prep, MEAN, STD, T

# --- core start (copied into the notebook) ---
DUP = dict(tol=6, frac=0.7, cap=0.6, minrun=0.03, gap=0.5)   # same constants as web/clip.js (DUP_TRIM)


def flat_lines(a):
    """a: L x N x 3 uint8. A line is flat when at least `frac` of its pixels are within `tol` (every channel) of the
    line's lower-median colour."""
    N = a.shape[1]; k = (N - 1) // 2; med = np.partition(a, k, axis=1)[:, k, :].astype(np.int16)
    return (np.abs(a.astype(np.int16) - med[:, None, :]).max(2) <= DUP['tol']).sum(1) >= DUP['frac'] * N


def edge_cut(f, n):
    """Lines to cut from one edge: the longest run from the edge, at most cap*n, that ends on a flat line and is at
    least `gap` flat lines; cut only if it is at least minrun*n long."""
    best = cnt = 0
    for k in range(1, int(DUP['cap'] * n) + 1):
        cnt += bool(f[k - 1])
        if f[k - 1] and cnt >= DUP['gap'] * k: best = k
    return best if best >= DUP['minrun'] * n else 0


def trim_box(a):
    """Rows first; columns are then judged on the rows that are left (a screenshot's bars would otherwise make every
    column of a tall screenshot look flat)."""
    H, W, _ = a.shape; r = flat_lines(a); t, b = edge_cut(r, H), edge_cut(r[::-1], H)
    if H - t - b < 16: return (0, H, 0, W)
    c = flat_lines(a[t:H - b].transpose(1, 0, 2)); l, rr = edge_cut(c, W), edge_cut(c[::-1], W)
    return (0, H, 0, W) if W - l - rr < 16 else (t, H - b, l, W - rr)


def dup_view(a): y0, y1, x0, x1 = trim_box(a); return a[y0:y1, x0:x1]


def dup_prep(a):
    """CLIP input for the check: the trimmed photo, prepared like clip_prep, except that a photo smaller than 224 px
    is enlarged bilinearly instead of by nearest neighbour (blocky pixels made shrunk copies look like other photos)."""
    v = dup_view(a); H, W, _ = v.shape; s = min(W, H)
    if s >= T: return clip_prep(v)
    x0 = (W - s) // 2; y0 = (H - s) // 2; sq = v[y0:y0 + s, x0:x0 + s].astype(np.float64)
    u = np.clip((np.arange(T) + 0.5) * s / T - 0.5, 0, s - 1); i0 = np.floor(u).astype(int); i1 = np.minimum(i0 + 1, s - 1); w = u - i0
    rows = sq[i0] * (1 - w)[:, None, None] + sq[i1] * w[:, None, None]
    out = rows[:, i0] * (1 - w)[None, :, None] + rows[:, i1] * w[None, :, None]
    return ((out / 255.0 - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)
# --- core end ---
