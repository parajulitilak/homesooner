// Mirrors src/features.py (text_feats, build) and src/image_stats.py exactly.
// Parity is tested by test/parity_text.mjs (node) and test/parity_image (Chromium).
const KW = {
  kw_vacc: /vaccin/, kw_deworm: /deworm/, kw_steril: /spay|neuter|steril/,
  kw_friendly: /friendly|gentle|loving|affection|sweet/, kw_playful: /playful|active|energetic/,
  kw_trained: /toilet|litter|potty|trained/, kw_urgent: /urgent|asap|please|help/,
  kw_contact: /call|whatsapp|contact|sms|pm me|\bwa\b/, kw_family: /kid|child|family/,
  kw_health: /sick|injur|blind|disab|skin|wound|lame/, kw_stray: /stray|abandon|rescued|found/,
};
// Python str.split(): split on whitespace runs, drop empties.
const pyWords = (s) => s.split(/\s+/u).filter(Boolean).length;
export function textFeats(desc, name) {
  const d = typeof desc === 'string' ? desc : '';
  const n = typeof name === 'string' ? name : '';
  const cps = [...d];                       // code points, like Python len()
  const dl = d.toLowerCase(), f = {};
  f.desc_len = cps.length;
  f.desc_words = pyWords(d);
  f.desc_sent = (d.match(/[.!?]+/g) || []).length;
  f.desc_excl = cps.filter((c) => c === '!').length;
  const letters = cps.filter((c) => /\p{L}/u.test(c));
  f.desc_upper = letters.length ? letters.filter((c) => /\p{Lu}/u.test(c)).length / letters.length : 0;
  f.desc_nonascii = cps.length ? cps.filter((c) => c.codePointAt(0) > 127).length / cps.length : 0;
  f.desc_digits = cps.filter((c) => /\p{Nd}/u.test(c)).length;
  for (const [k, re] of Object.entries(KW)) f[k] = re.test(dl) ? 1 : 0;
  const nl = n.toLowerCase().trim();
  f.name_len = [...n].length;
  f.name_missing = (nl === '' || nl.includes('no name') || ['unnamed', 'none', 'nil'].includes(nl)) ? 1 : 0;
  f.name_has_digit = [...n].some((c) => /\p{Nd}/u.test(c)) ? 1 : 0;
  return f;
}
const S = 128, NORM = 400;
// Integer-exact box downsample; identical binning to src/image_stats.py box_resize().
function boxDown(get, W, H, T) {
  const M = Math.max(W, H);
  const tw = Math.max(1, Math.floor((W * T * 2 + M) / (2 * M)));
  const th = Math.max(1, Math.floor((H * T * 2 + M) / (2 * M)));
  const sum = new Float64Array(tw * th * 3), cnt = new Float64Array(tw * th);
  for (let y = 0; y < H; y++) {
    const by = Math.floor((y * th) / H);
    for (let x = 0; x < W; x++) {
      const o = by * tw + Math.floor((x * tw) / W), i = y * W + x;
      sum[o * 3] += get(i, 0); sum[o * 3 + 1] += get(i, 1); sum[o * 3 + 2] += get(i, 2); cnt[o]++;
    }
  }
  for (let o = 0; o < tw * th; o++) for (let c = 0; c < 3; c++) sum[o * 3 + c] /= cnt[o];
  return { rgb: sum, w: tw, h: th };
}
// rgba: Uint8ClampedArray from getImageData at the image's NATURAL size.
export function imageStats(rgba, W, H) {
  let cur = { rgb: null, w: W, h: H }, get = (i, c) => rgba[i * 4 + c];
  if (Math.max(W, H) > NORM) { cur = boxDown(get, W, H, NORM); const a = cur.rgb; get = (i, c) => a[i * 3 + c]; }
  const { rgb: sum, w: tw, h: th } = boxDown(get, cur.w, cur.h, S);
  const N = tw * th, Y = new Float64Array(N), RG = new Float64Array(N), YB = new Float64Array(N);
  for (let o = 0; o < N; o++) {
    const r = sum[o * 3], g = sum[o * 3 + 1], b = sum[o * 3 + 2];
    Y[o] = 0.299 * r + 0.587 * g + 0.114 * b; RG[o] = Math.abs(r - g); YB[o] = Math.abs(0.5 * (r + g) - b);
  }
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const std = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length); };
  const colorful = Math.sqrt(std(RG) ** 2 + std(YB) ** 2) + 0.3 * Math.sqrt(mean(RG) ** 2 + mean(YB) ** 2);
  let lapSum = 0, lapN = 0;
  if (Math.min(tw, th) > 2) {
    for (let y = 1; y < th - 1; y++) for (let x = 1; x < tw - 1; x++) {
      const o = y * tw + x;
      lapSum += Math.abs(4 * Y[o] - Y[o - tw] - Y[o + tw] - Y[o - 1] - Y[o + 1]); lapN++;
    }
  }
  const y0 = Math.floor(th / 4), y1 = Math.max(y0 + 1, Math.floor((3 * th) / 4));
  const x0 = Math.floor(tw / 4), x1 = Math.max(x0 + 1, Math.floor((3 * tw) / 4));
  let cs = 0, cn = 0;
  for (let y = y0; y < Math.min(y1, th); y++) for (let x = x0; x < Math.min(x1, tw); x++) { cs += Y[y * tw + x]; cn++; }
  const ym = mean(Y);
  return {
    img_aspect: W / H, img_luma: ym, img_contrast: std(Y), img_colorful: colorful,
    img_sharp: lapN ? lapSum / lapN : 0, img_dark: Y.filter((v) => v < 40).length / N,
    img_bright: Y.filter((v) => v > 215).length / N, img_center_gain: (cn ? cs / cn : 0) - ym,
  };
}
