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
