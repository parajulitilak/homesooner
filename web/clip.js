// Mirrors src/clip_prep.py exactly: centre square crop -> integer box filter to 224
// (nearest-neighbour if smaller) -> /255 -> CLIP mean/std, CHW float32.
const T = 224, MEAN = [0.48145466, 0.4578275, 0.40821073], STD = [0.26862954, 0.26130258, 0.27577711];
export function clipPrep(rgba, W, H) {
  const s = Math.min(W, H), x0 = Math.floor((W - s) / 2), y0 = Math.floor((H - s) / 2);
  const out = new Float64Array(T * T * 3);
  if (s >= T) {
    const cnt = new Float64Array(T * T);
    for (let y = 0; y < s; y++) {
      const by = Math.floor((y * T) / s);
      for (let x = 0; x < s; x++) {
        const o = by * T + Math.floor((x * T) / s), i = ((y + y0) * W + (x + x0)) * 4;
        out[o * 3] += rgba[i]; out[o * 3 + 1] += rgba[i + 1]; out[o * 3 + 2] += rgba[i + 2]; cnt[o]++;
      }
    }
    for (let o = 0; o < T * T; o++) for (let c = 0; c < 3; c++) out[o * 3 + c] /= cnt[o];
  } else {
    for (let oy = 0; oy < T; oy++) for (let ox = 0; ox < T; ox++) {
      const sy = Math.floor((oy * s) / T), sx = Math.floor((ox * s) / T), i = ((sy + y0) * W + (sx + x0)) * 4, o = oy * T + ox;
      out[o * 3] = rgba[i]; out[o * 3 + 1] = rgba[i + 1]; out[o * 3 + 2] = rgba[i + 2];
    }
  }
  const chw = new Float32Array(3 * T * T);
  for (let o = 0; o < T * T; o++) for (let c = 0; c < 3; c++) chw[c * T * T + o] = ((out[o * 3 + c] / 255) - MEAN[c]) / STD[c];
  return chw;
}
// Mirror test-time augmentation: the prepared CHW tensor flipped left-right (the notebook's x[:, :, :, ::-1]).
export function mirrorCHW(x) {
  const out = new Float32Array(x.length);
  for (let r = 0; r < 3 * T; r++) { const o = r * T; for (let c = 0; c < T; c++) out[o + c] = x[o + T - 1 - c]; }
  return out;
}
// Sum of the two unit-length embeddings (photo and mirror); photoScore normalises it again, as the notebook does.
export function ttaEmbed(e0, e1) {
  let a = 0, b = 0; for (let i = 0; i < e0.length; i++) { a += e0[i] * e0[i]; b += e1[i] * e1[i]; }
  a = Math.sqrt(a); b = Math.sqrt(b);
  return Float64Array.from(e0, (v, i) => v / a + e1[i] / b);
}
// Photo score = ridge over the L2-normalised CLIP image embedding.
export function photoScore(emb, ridge) {
  let n = 0; for (const v of emb) n += v * v; n = Math.sqrt(n);
  let s = ridge.intercept; for (let i = 0; i < emb.length; i++) s += (emb[i] / n) * ridge.coef[i];
  return s;
}
// Pet-photo gate (src/pet_gate.py): zero-shot probabilities that the image shows a dog or a cat, from the
// image embedding and shipped text embeddings. gate.embeds rows: dog prompts, cat prompts, then everything else.
export function petProbs(emb, gate) {
  let n = 0; for (const v of emb) n += v * v; n = Math.sqrt(n);
  const z = gate.embeds.map((t) => { let d = 0; for (let i = 0; i < t.length; i++) d += emb[i] * t[i]; return (gate.scale * d) / n; });
  const m = Math.max(...z); let sum = 0, dog = 0, cat = 0;
  z.forEach((v, i) => { const e = Math.exp(v - m); sum += e; if (i < gate.n_dog) dog += e; else if (i < gate.n_dog + gate.n_cat) cat += e; });
  return { dog: dog / sum, cat: cat / sum, pet: (dog + cat) / sum };
}

// ---------- stolen-photo check (notebook section 14) ----------
// Before the check, flat borders are trimmed: letterboxing, a text banner, a screenshot's status and app bars. A line
// (row or column) is flat when at least `frac` of its pixels are within `tol` (every channel) of the line's lower-median
// colour. From each edge, the cut is the longest run (at most cap x the side) that ends on a flat line and is at least
// `gap` flat lines; it is kept only if it is at least minrun x the side. Integer logic, identical to the notebook.
export const DUP_TRIM = { tol: 6, frac: 0.7, cap: 0.6, minrun: 0.03, gap: 0.5 };
// Line l: a row (pixels lo..hi-1 of it) or a column (rows lo..hi-1 of it).
function flatLine(rgba, W, rows, l, lo, hi, P, hist) {
  const N = hi - lo, k = (N - 1) >> 1;
  hist.fill(0);
  for (let n = lo; n < hi; n++) { const i = (rows ? l * W + n : n * W + l) * 4; hist[rgba[i]]++; hist[256 + rgba[i + 1]]++; hist[512 + rgba[i + 2]]++; }
  const med = [0, 0, 0];
  for (let c = 0; c < 3; c++) { let cum = 0, v = 0; for (; v < 256; v++) { cum += hist[c * 256 + v]; if (cum > k) break; } med[c] = v; }
  let near = 0;
  for (let n = lo; n < hi; n++) {
    const i = (rows ? l * W + n : n * W + l) * 4;
    if (Math.abs(rgba[i] - med[0]) <= P.tol && Math.abs(rgba[i + 1] - med[1]) <= P.tol && Math.abs(rgba[i + 2] - med[2]) <= P.tol) near++;
  }
  return near >= P.frac * N ? 1 : 0;
}
// Lines are tested lazily from the edge, and the scan stops once no later line could end a long-enough flat run
// (same result as testing every line, as the notebook does).
function edgeCut(rgba, W, n, rows, lo, hi, fromEnd, P, hist) {
  const K = Math.floor(P.cap * n); let best = 0, cnt = 0;
  for (let k = 1; k <= K; k++) {
    if ((k - 1 - cnt) / (1 - P.gap) > K) break;
    const f = flatLine(rgba, W, rows, fromEnd ? n - k : k - 1, lo, hi, P, hist); cnt += f;
    if (f && cnt >= P.gap * k) best = k;
  }
  return best >= P.minrun * n ? best : 0;
}
// The part of the photo the check looks at: { x0, y0, w, h }. Rows first; columns are then judged on the rows that
// are left (a screenshot's bars would otherwise make every column of a tall screenshot look flat).
export function dupBox(rgba, W, H, P = DUP_TRIM) {
  const hist = new Uint32Array(768), whole = { x0: 0, y0: 0, w: W, h: H };
  const t = edgeCut(rgba, W, H, true, 0, W, false, P, hist), b = edgeCut(rgba, W, H, true, 0, W, true, P, hist);
  if (H - t - b < 16) return whole;
  const l = edgeCut(rgba, W, W, false, t, H - b, false, P, hist), rr = edgeCut(rgba, W, W, false, t, H - b, true, P, hist);
  return W - l - rr < 16 ? whole : { x0: l, y0: t, w: W - l - rr, h: H - t - b };
}
// CLIP input for the check: the trimmed photo, prepared like clipPrep, except that a photo under 224 px is enlarged
// bilinearly (nearest neighbour made shrunk copies look like other photos). Returns null when that is exactly the
// clipPrep input of the whole photo, so the photo-score embedding can be reused.
export function dupPrep(rgba, W, H, box = dupBox(rgba, W, H)) {
  const { x0, y0, w, h } = box, s = Math.min(w, h);
  if (w === W && h === H && s >= T) return null;
  const sub = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) sub.set(rgba.subarray(((y + y0) * W + x0) * 4, ((y + y0) * W + x0 + w) * 4), y * w * 4);
  if (s >= T) return clipPrep(sub, w, h);
  const ox = Math.floor((w - s) / 2), oy = Math.floor((h - s) / 2), i0 = new Int32Array(T), i1 = new Int32Array(T), wt = new Float64Array(T);
  for (let o = 0; o < T; o++) { const u = Math.min(Math.max(((o + 0.5) * s) / T - 0.5, 0), s - 1); i0[o] = Math.floor(u); i1[o] = Math.min(i0[o] + 1, s - 1); wt[o] = u - i0[o]; }
  const rows = new Float64Array(T * s * 3);   // enlarge down the columns first, then along the rows (as the notebook)
  for (let oy2 = 0; oy2 < T; oy2++) for (let x = 0; x < s; x++) for (let c = 0; c < 3; c++) {
    const p0 = sub[((i0[oy2] + oy) * w + x + ox) * 4 + c], p1 = sub[((i1[oy2] + oy) * w + x + ox) * 4 + c];
    rows[(oy2 * s + x) * 3 + c] = p0 * (1 - wt[oy2]) + p1 * wt[oy2];
  }
  const chw = new Float32Array(3 * T * T);
  for (let oy2 = 0; oy2 < T; oy2++) for (let ox2 = 0; ox2 < T; ox2++) for (let c = 0; c < 3; c++) {
    const v = rows[(oy2 * s + i0[ox2]) * 3 + c] * (1 - wt[ox2]) + rows[(oy2 * s + i1[ox2]) * 3 + c] * wt[ox2];
    chw[c * T * T + oy2 * T + ox2] = ((v / 255) - MEAN[c]) / STD[c];
  }
  return chw;
}
export function unit(e) { let n = 0; for (const v of e) n += v * v; n = Math.sqrt(n); return Float32Array.from(e, (v) => v / n); }
export function cosine(a, b) { let d = 0; for (let i = 0; i < a.length; i++) d += a[i] * b[i]; return d; }   // both unit length
