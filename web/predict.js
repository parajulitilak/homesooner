// Inference engine: photo -> (stats, CLIP q4 -> ridge) + listing -> LightGBM ONNX -> calibrated outcome.
import { textFeats, imageStats } from './features.js';
import { clipPrep, photoScore, petProbs, mirrorCHW, ttaEmbed } from './clip.js';
const ort = globalThis.ort;
const CLIP_URL_DEFAULT = 'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_q4.onnx';
let meta, ridge, adoption, clip, gate;
export async function loadCore(base = './model/') {
  ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href; ort.env.wasm.numThreads = 1;
  [meta, ridge] = await Promise.all([fetch(base + 'adoption_meta.json').then((r) => r.json()), fetch(base + 'photo_ridge.json').then((r) => r.json())]);
  adoption = await ort.InferenceSession.create(base + 'adoption.onnx', { executionProviders: ['wasm'] });
  return meta;
}
// Accepts a URL or the model bytes (the app downloads with progress and caches them itself).
export async function loadClip(src = CLIP_URL_DEFAULT) {
  if (!clip) clip = await ort.InferenceSession.create(src, { executionProviders: ['wasm'] });
  return clip;
}
export const clipReady = () => !!clip;
// Optional pet-photo gate: text embeddings used to tell pet photos from documents, blanks and other images.
export async function loadGate(base = './model/') {
  if (!gate) gate = await fetch(base + 'pet_gate.json').then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); });
  return gate;
}
export const getGate = () => gate || null;
export async function decode(blob) {
  const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const c = new OffscreenCanvas(bmp.width, bmp.height), ctx = c.getContext('2d'); ctx.drawImage(bmp, 0, 0);
  return { bmp, rgba: ctx.getImageData(0, 0, bmp.width, bmp.height).data, W: bmp.width, H: bmp.height };
}
// Per-photo features; CLIP score is NaN until the CLIP model is loaded (model handles missing values).
export async function photoFeatures(blob) {
  const { bmp, rgba, W, H } = await decode(blob);
  const stats = imageStats(rgba, W, H);
  let clipRidge = NaN, pet = null;   // pet: { dog, cat, pet } probabilities once CLIP and the gate are loaded
  if (clip) {
    // With mirror TTA (meta.clip_tta) the photo and its mirror image run as one batch of two.
    const x = clipPrep(rgba, W, H), tta = !!meta?.clip_tta, n = tta ? 2 : 1;
    let buf = x; if (tta) { buf = new Float32Array(2 * x.length); buf.set(x); buf.set(mirrorCHW(x), x.length); }
    const out = await clip.run({ pixel_values: new ort.Tensor('float32', buf, [n, 3, 224, 224]) });
    const all = out.image_embeds.data, d = all.length / n, e0 = all.subarray(0, d);
    clipRidge = photoScore(tta ? ttaEmbed(e0, all.subarray(d)) : e0, ridge);
    if (gate) pet = petProbs(e0, gate);   // the pet-photo gate was measured on the photo as uploaded
  }
  return { bmp, stats, clipRidge, pet };
}
const TAB = ['Type', 'Age', 'Breed1', 'Breed2', 'Gender', 'Color1', 'Color2', 'Color3', 'MaturitySize', 'FurLength',
  'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'Quantity', 'Fee', 'State', 'VideoAmt', 'PhotoAmt'];
// listing: the TAB fields + Name + Description; cover: photoFeatures() result or null (no photo).
export function vector(listing, cover) {
  const f = {};
  for (const k of TAB) f[k] = Number(listing[k]);
  Object.assign(f, textFeats(listing.Description, listing.Name));
  f.fee_free = Number(listing.Fee) === 0 ? 1 : 0; f.age_years = Number(listing.Age) / 12;
  // Optional "How many pets have you listed this year?": 1 = just this one, 2 = 2-5, 3 = 6-50, 4 = more than 50.
  // Blank or anything else -> NaN, the "not answered" path the model was trained with.
  const rs = Number(listing.RescuerSize); f.rescuer_size = [1, 2, 3, 4].includes(rs) ? rs : NaN;
  if (cover) { Object.assign(f, cover.stats); f.clip_ridge = cover.clipRidge; }
  return Float32Array.from(meta.features, (k) => (k in f ? f[k] : NaN));
}
export async function score(vectors) {
  const n = vectors.length, d = meta.features.length, buf = new Float32Array(n * d);
  vectors.forEach((v, i) => buf.set(v, i * d));
  const out = await adoption.run({ input: new ort.Tensor('float32', buf, [n, d]) });
  return Array.from(out[adoption.outputNames[0]].data);
}
// Lower score = faster adoption. Strength: share of training listings this one beats (0-100).
export function strength(s) {
  const q = meta.oof_quantiles; let k = 0; while (k < q.length && q[k] < s) k++;
  return Math.max(0, Math.min(100, 100 - k + 1));
}
export function outcome(s) {
  const e = meta.calibration.edges; let b = 0; while (b < e.length && s > e[b]) b++;
  const p = meta.calibration.probs[b];
  return { band: b, p7: p[0] + p[1], p30: p[0] + p[1] + p[2], p90: p[0] + p[1] + p[2] + p[3], pNot100: p[4],
           // lower bound on expected days in care: class midpoints, with ">100 days" counted as 100
           minDays: p[0] * 0 + p[1] * 4 + p[2] * 19 + p[3] * 60 + p[4] * 100 };
}
export const getMeta = () => meta;
