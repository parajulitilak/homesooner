import * as P from './predict.js';
import { COST_WARN, COST_MAX, VET_MAX, MAX_DAYS, RAISED_MAX, RAISED_X, money, careGoal, checkLink, parseListingId, campaignUrl, decodeCampaign, riskyText, RISKY_MSG } from './campaign-state.js';
export { campaignUrl, decodeCampaign };
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const params = new URLSearchParams(location.search);

// CLIP image encoder (4-bit ONNX, pinned revision). Downloaded once, on the first photo, from Hugging Face;
// if that fails, the same file is fetched from this site (model/clip/). Bytes are checked before caching.
const HF_CLIP = 'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_q4.onnx';
const LOCAL_CLIP = './model/clip/vision_model_q4.onnx';
const CLIP_SOURCES = params.get('clip') === 'local' ? [LOCAL_CLIP] : [HF_CLIP, LOCAL_CLIP];
const CLIP_SIZE = 63642858, CLIP_SHA256 = '0769eb1d2f6f68927bbfa6e5330df4c4c3c112f89cd43eae28baafa9e6bd34b4';
const MODEL_CACHE = 'homesooner-models-v1';

const MAX_PHOTOS = 10, TARGET_PHOTOS = 5, TARGET_WORDS = 90;
// Training-set constants (14,993 listings). Medians of the photo features over listings that have a photo, and
// the median out-of-fold CLIP photo score: the "Add photos" what-if for a listing with no photo uses a typical
// photo instead of leaving the photo features empty.
const TYPICAL_PHOTO = { img_aspect: 1, img_luma: 120.287, img_contrast: 55.989, img_colorful: 26.093, img_sharp: 21.059,
  img_dark: 0.0904, img_bright: 0.0433, img_center_gain: -5.183, clip_ridge: 2.4949 };
// 99th percentiles: a longer description is scored as if it were this long, so pasted padding earns nothing.
const DESC_CAP = { desc_len: 1810, desc_words: 330, desc_sent: 24 };
// Form limits: [min, max, whole numbers only, message].
const LIMITS = {
  Age: [0, 240, true, 'Enter the age in whole months, from 0 to 240 (20 years).'],
  Quantity: [1, 20, true, 'Enter how many pets are in this listing, from 1 to 20.'],
  Fee: [0, 3000, false, 'Enter an adoption fee from RM 0 to RM 3,000 (0 means free).'],
  VideoAmt: [0, 10, true, 'Enter the number of videos, from 0 to 10.'],
};
// Fund safeguards.
const BLANK_CONTRAST = 8;     // luma standard deviation below this (0-255 scale): a blank or single-colour image
const BIG_ASK = 20000;        // a goal above this (RM) gets an extra warning
const FUND_MIN_PNOT = 0.30;   // the other fund limits (daily cost, vet bill, days) live in campaign-state.js

const S = { photos: [], coverPh: null, labels: null, meta: null, idx: null, ready: false, valid: true, last: null,
  clip: 'idle', clipOptIn: false, clipCached: false, clipError: '', pending: 0, fundOpened: false,
  prominent: true, ownHost: null, touched: new Set(), card: null };

// ---------- setup ----------
async function init() {
  S.labels = await fetch('./data/labels.json').then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); });
  fillSelects();
  S.meta = await P.loadCore('./model/');
  S.idx = Object.fromEntries(S.meta.features.map((k, i) => [k, i]));
  S.ready = true; $('#loading').hidden = true; $('#score').hidden = false;
  scheduleUpdate();
  S.clipCached = await clipIsCached();
  if (S.clip === 'idle' && liteMode() && !S.clipCached) S.clip = 'waiting';
  renderClipStatus();
}
function opt(v, t) { const o = document.createElement('option'); o.value = v; o.textContent = t; return o; }
function fillSelects() {
  const st = $('#state'); S.labels.states.forEach((s) => st.append(opt(s.id, s.name)));
  st.value = String(S.labels.states.find((s) => s.name === 'Selangor')?.id ?? S.labels.states[0].id);
  $$('select.color').forEach((sel) => { if (sel.classList.contains('opt')) sel.append(opt(0, 'None'));
    S.labels.colors.forEach((c) => sel.append(opt(c.id, c.name))); });
  fillBreeds();
}
function fillBreeds() {
  const type = formType(), list = S.labels.breeds[type];
  for (const [sel, optional] of [[$('#breed1'), false], [$('#breed2'), true]]) {
    sel.replaceChildren(); if (optional) sel.append(opt(0, 'None'));
    const common = document.createElement('optgroup'); common.label = 'Most common';
    list.slice(0, 8).forEach((b) => common.append(opt(b.id, b.name)));
    const all = document.createElement('optgroup'); all.label = 'All breeds';
    [...list].sort((a, b) => a.name.localeCompare(b.name)).forEach((b) => all.append(opt(b.id, b.name)));
    sel.append(common, all);
  }
  $('#breed1').value = String(list[0].id);
}
const formType = () => Number(new FormData($('#form')).get('Type'));

// ---------- CLIP model: lazy, one download with progress, cached, same-origin fallback ----------
// Data Saver or a 2G/3G connection: photos get the simple checks only until the user asks for the full model.
function liteMode() { const c = navigator.connection; return !!c && (c.saveData === true || ['slow-2g', '2g', '3g'].includes(c.effectiveType)); }
async function openCache() { try { return 'caches' in self ? await caches.open(MODEL_CACHE) : null; } catch { return null; } }
async function clipIsCached() { const c = await openCache(); return !!(c && await c.match(HF_CLIP).catch(() => null)); }
function renderClipStatus(text) {
  const el = $('#clipStatus');
  if (text) { el.textContent = text; return; }
  const msg = {
    idle: S.clipCached ? 'Photo analysis is saved on this device and starts when you add a photo.'
      : 'Photo analysis (a 64 MB download, once) starts when you add your first photo.',
    waiting: 'Data Saver is on, so photos get quick checks only. ',
    loading: 'Preparing photo analysis…',
    ready: '✓ Photo analysis ready. It is saved on this device, so it won’t download again.',
    failed: `Photo analysis unavailable (${S.clipError}). Scores use your details and simple photo checks. `,
  }[S.clip];
  el.textContent = msg;
  if (S.clip === 'waiting' || S.clip === 'failed') {
    const b = document.createElement('button'); b.type = 'button'; b.id = 'clipGo';
    b.textContent = S.clip === 'waiting' ? 'Load full photo analysis (64 MB, once)' : 'Try again';
    b.onclick = () => ensureClip(true); el.append(b);
  }
}
function ensureClip(userAsked = false) {
  if (S.clip === 'loading' || S.clip === 'ready') return;
  if (userAsked) S.clipOptIn = true;
  if (!S.clipOptIn && !S.clipCached && liteMode()) { S.clip = 'waiting'; renderClipStatus(); return; }
  startClip();
}
async function download(src) {
  const r = await fetch(src); if (!r.ok) throw new Error(`HTTP ${r.status}`);
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(), parts = []; let got = 0, shown = -1;
  for (;;) {
    const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length;
    const mb = Math.round(got / 1e6);
    if (mb !== shown) { shown = mb; renderClipStatus(`Downloading photo analysis (once): ${mb} / ${Math.round(CLIP_SIZE / 1e6)} MB`); }
  }
  const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}
async function bytesOk(buf) {
  if (buf.length !== CLIP_SIZE) return false;
  if (!self.crypto?.subtle) return true;
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
  return Array.from(h, (b) => b.toString(16).padStart(2, '0')).join('') === CLIP_SHA256;
}
async function clipBytes(useCache = true) {
  const cache = await openCache();
  if (cache && useCache) { const hit = await cache.match(HF_CLIP).catch(() => null); if (hit) return { buf: new Uint8Array(await hit.arrayBuffer()), cached: true }; }
  let err = new Error('no source');
  for (const [i, src] of CLIP_SOURCES.entries()) {
    try {
      if (i > 0) renderClipStatus('The main download failed. Trying this site’s own copy…');
      const buf = await download(src);
      if (!(await bytesOk(buf))) throw new Error('the downloaded file failed its check');
      if (cache) await cache.put(HF_CLIP, new Response(buf)).catch(() => {});
      return { buf, cached: false };
    } catch (e) { err = e; }
  }
  throw err;
}
async function startClip() {
  S.clip = 'loading'; renderClipStatus(); refreshBusy();
  try {
    let got = await clipBytes();
    renderClipStatus('Starting photo analysis…');
    await P.loadGate().catch(() => {});                // optional: without it photos are scored but not screened
    try { await P.loadClip(got.buf); } catch (e) {
      if (!got.cached) throw e;                       // a bad cached copy: drop it and download again
      (await openCache())?.delete(HF_CLIP); got = await clipBytes(false); await P.loadClip(got.buf);
    }
    S.clip = 'ready'; S.clipCached = true;
  } catch (e) { S.clip = 'failed'; S.clipError = e.message || String(e); }
  renderClipStatus();
  if (S.clip === 'ready') S.photos.forEach(queuePhoto);  // re-score photos analysed before the model was ready
  refreshBusy(); scheduleUpdate();
}

// ---------- photos: every analysis goes through one queue, so CLIP never runs twice at once ----------
const isImage = (f) => (f.type || '').startsWith('image/') || /\.(jpe?g|png|webp|gif|avif|bmp|heic|heif)$/i.test(f.name || '');
function setPhotoMsgs(msgs) { $('#photoMsgs').replaceChildren(...msgs.map((m) => { const li = document.createElement('li'); li.textContent = m; return li; })); }
function addPhotoMsg(m) { const li = document.createElement('li'); li.textContent = m; $('#photoMsgs').append(li); }
function addFiles(list) {
  const files = [...(list || [])], imgs = files.filter(isImage), msgs = [];
  files.filter((f) => !isImage(f)).forEach((f) => msgs.push(`“${f.name}” isn’t a photo, so it was skipped.`));
  const take = imgs.slice(0, Math.max(0, MAX_PHOTOS - S.photos.length)), over = imgs.length - take.length;
  if (over > 0) msgs.push(`A listing holds up to ${MAX_PHOTOS} photos, so ${over} ${over === 1 ? 'photo was' : 'photos were'} not added.`);
  setPhotoMsgs(msgs);
  if (!take.length) return;
  const added = take.map((file) => ({ file, name: file.name || 'photo', url: URL.createObjectURL(file), feats: null }));
  S.photos.push(...added); clearCard();
  if (!S.photos.includes(S.coverPh)) S.coverPh = S.photos[0];
  renderThumbs(); ensureClip();
  added.forEach(queuePhoto);
  scheduleUpdate();
}
let photoChain = Promise.resolve();
function queuePhoto(ph) {
  S.pending++; refreshBusy();
  photoChain = photoChain.then(async () => {
    try { await analysePhoto(ph); } catch (e) { console.error(e); }
    finally { S.pending--; refreshBusy(); scheduleUpdate(); }
  });
}
async function analysePhoto(ph) {
  if (!S.photos.includes(ph)) return;                                        // removed while waiting
  if (ph.feats && (Number.isFinite(ph.feats.clipRidge) || !P.clipReady())) return;  // nothing new to compute
  let f;
  try { f = await P.photoFeatures(ph.file); } catch (e) {
    const unreadable = await P.decode(ph.file).then((d) => { d.bmp.close?.(); return false; }, () => true);
    if (unreadable) photoFailed(ph); else console.error(e);
    return;
  }
  // not a pet photo: blank images by a pixel check (works in lite mode), everything else by the CLIP gate
  const gate = P.getGate(), blank = f.stats.img_contrast < BLANK_CONTRAST;
  if (blank || (f.pet && gate && f.pet.pet < gate.threshold)) {
    f.bmp.close?.(); if (!S.photos.includes(ph)) return;
    removePhoto(ph);
    addPhotoMsg(blank ? `“${ph.name}” looks blank or is a single colour, so it was not added.` : `“${ph.name}” doesn’t look like a photo of a dog or cat, so it was not added. Listings do best with clear photos of the pet itself.`);
    return;
  }
  f.bmp = await cardBitmap(f.bmp);
  if (!S.photos.includes(ph)) { f.bmp.close?.(); return; }
  ph.feats?.bmp?.close?.(); ph.feats = f; ph.el?.classList.remove('busy');
}
// Keep only a card-sized copy of each photo (a 12 MP phone photo is ~48 MB as a bitmap).
async function cardBitmap(bmp) {
  const s = 1600 / Math.max(bmp.width, bmp.height);
  if (s >= 1) return bmp;
  try { const small = await createImageBitmap(bmp, { resizeWidth: Math.round(bmp.width * s), resizeHeight: Math.round(bmp.height * s), resizeQuality: 'high' }); bmp.close(); return small; } catch { return bmp; }
}
function photoFailed(ph) {
  removePhoto(ph);
  const heic = /\.hei[cf]$/i.test(ph.name) || /hei[cf]/i.test(ph.file.type || '');
  addPhotoMsg(`Couldn’t read “${ph.name}”. ${heic ? 'HEIC photos need converting: export it as JPEG' : 'Please save it as JPEG or PNG'} and add it again.`);
}
function removePhoto(ph) {
  const i = S.photos.indexOf(ph); if (i < 0) return;
  URL.revokeObjectURL(ph.url); ph.feats?.bmp?.close?.(); S.photos.splice(i, 1); clearCard();
  if (S.coverPh === ph) S.coverPh = S.photos[0] || null;
  renderThumbs(); scheduleUpdate();
}
function setCover(ph, viaKeyboard, fromRank = false) { S.coverPh = ph; clearCard(); S.focusRank = viaKeyboard && fromRank ? ph : null; renderThumbs(viaKeyboard && !fromRank ? ph : null); scheduleUpdate(); }
const onActivate = (el, fn) => { el.onclick = () => fn(false); el.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fn(true); } }; };
function renderThumbs(focusPh = null) {
  const box = $('#thumbs'); box.replaceChildren();
  S.photos.forEach((ph, i) => {
    const cover = ph === S.coverPh, d = document.createElement('div');
    d.className = 'thumb' + (cover ? ' cover' : '') + (ph.feats ? '' : ' busy');
    d.innerHTML = `<img tabindex="0" role="button">${cover ? '<span class="tag">Cover</span>' : ''}<button type="button" class="rm" title="Remove"><span aria-hidden="true">×</span></button>`;
    const img = d.querySelector('img'); img.src = ph.url; img.alt = `Photo ${i + 1}`;
    img.setAttribute('aria-pressed', String(cover)); img.setAttribute('aria-label', cover ? `Photo ${i + 1}, the cover` : `Use photo ${i + 1} as the cover`);
    onActivate(img, (kb) => setCover(ph, kb));
    const rm = d.querySelector('.rm'); rm.setAttribute('aria-label', `Remove photo ${i + 1}`);
    rm.onclick = () => { const next = S.photos[i + 1] || S.photos[i - 1]; removePhoto(ph); next?.el?.querySelector('img')?.focus(); };
    ph.el = d; box.append(d);
    if (ph === focusPh) img.focus();
  });
}
$('#photos').onchange = (e) => { addFiles(e.target.files); e.target.value = ''; };
const drop = $('#drop');
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => addFiles(e.dataTransfer.files));

// ---------- updates: debounced, never two at once ----------
let timer = null, updating = null, again = false;
function scheduleUpdate() {
  clearTimeout(timer); timer = null;
  if (updating) { again = true; return updating; }
  updating = (async () => {
    try { do { again = false; await update(); } while (again); } catch (e) { console.error(e); } finally { updating = null; refreshBusy(); }
  })();
  refreshBusy(); return updating;
}
function debounce(ms) { clearTimeout(timer); timer = setTimeout(() => { timer = null; scheduleUpdate(); }, ms); refreshBusy(); }
// <html data-busy="1"> while photos, the model or the score are still being worked on.
function refreshBusy() {
  const busy = S.pending > 0 || S.clip === 'loading' || !!updating || !!timer;
  document.documentElement.dataset.busy = busy ? '1' : '0';
  $('#thumbs').setAttribute('aria-busy', String(S.pending > 0));
  const pend = $('#photoPending');
  pend.hidden = !S.photos.length || !(S.clip === 'loading' || S.pending > 0);
  pend.textContent = S.clip === 'loading' ? 'Photo analysis is still loading — the score will update when it’s ready.'
    : `Analysing photos (${S.pending} left)…`;
}
$('#form').addEventListener('input', (e) => { if (e.target.name === 'Type') fillBreeds(); clearCard(); debounce(150); });
$('#form').addEventListener('change', () => debounce(50));

// ---------- prediction + counterfactual fixes ----------
// Reads the form; returns null (and marks the fields) when a number is missing or out of range.
function listing() {
  const fd = new FormData($('#form')), L = Object.fromEntries(fd.entries());
  L.Color3 = 0; L.PhotoAmt = S.photos.length;
  let ok = true;
  for (const [k, [lo, hi, whole, msg]] of Object.entries(LIMITS)) {
    const el = $(`#form [name=${k}]`), raw = String(L[k] ?? '').trim(), x = Number(raw);
    const required = el.required, bad = el.validity.badInput || (raw === '' ? required : !Number.isFinite(x) || x < lo || x > hi || (whole && !Number.isInteger(x)));
    el.setAttribute('aria-invalid', String(bad)); const err = $(`#err-${k}`); err.hidden = !bad; err.textContent = bad ? msg : '';
    if (bad) ok = false; else if (raw === '') L[k] = '0';
  }
  return ok ? L : null;
}
const pct = (x) => `${Math.round(x * 100)}%`;
const segmenter = self.Intl?.Segmenter ? new Intl.Segmenter(undefined, { granularity: 'word' }) : null;
function countWords(t) {   // real words for the hint, including Chinese, Japanese and Thai text without spaces
  if (!segmenter || t.length > 20000) return t.split(/\s+/u).filter(Boolean).length;
  let n = 0; for (const s of segmenter.segment(t)) if (s.isWordLike) n++; return n;
}
function withPhoto(v, feats) {   // same as P.vector(L, feats) without recomputing the text features
  const u = Float32Array.from(v), I = S.idx;
  if (feats) { for (const [k, x] of Object.entries(feats.stats)) u[I[k]] = x; u[I.clip_ridge] = feats.clipRidge; }
  return u;
}
// A photo that clearly shows the other species than the listing says (only when one is 10 times likelier).
function renderSpeciesNote(type, have) {
  const gate = P.getGate(), r = gate?.species_ratio || 10, odd = [];
  have.forEach((ph) => { const p = ph.feats.pet; if (!p) return; const looks = p.dog > r * p.cat ? 1 : p.cat > r * p.dog ? 2 : 0; if (looks && looks !== type) odd.push(S.photos.indexOf(ph) + 1); });
  const el = $('#speciesNote'); el.hidden = !odd.length;
  if (odd.length) el.textContent = `Photo${odd.length > 1 ? 's' : ''} ${odd.join(', ')} look${odd.length > 1 ? '' : 's'} like a ${type === 1 ? 'cat' : 'dog'}, but this listing says ${type === 1 ? 'Dog' : 'Cat'}. Check “Animal” below, or the photos.`;
}
async function update() {
  if (!S.ready) return;
  const L = listing();
  S.valid = !!L; $('#formError').hidden = S.valid; $('#score').classList.toggle('stale', !S.valid);
  if (!L) { $('#fixCard').hidden = true; $('#coverCard').hidden = true; $('#miniScore').classList.add('stale'); renderFund(); return; }
  const I = S.idx, have = S.photos.filter((p) => p.feats);
  const coverPh = S.coverPh?.feats ? S.coverPh : have[0];
  const v0 = P.vector(L, coverPh ? coverPh.feats : null);
  const longDesc = v0[I.desc_len] > DESC_CAP.desc_len || v0[I.desc_words] > DESC_CAP.desc_words;
  for (const [k, cap] of Object.entries(DESC_CAP)) v0[I[k]] = Math.min(v0[I[k]], cap);
  const desc = String(L.Description || ''), empty = !desc.trim(), words = countWords(desc);
  $('#descHint').textContent = `${words.toLocaleString()} word${words === 1 ? '' : 's'}` + (longDesc ? ' · plenty: beyond about 330 words, extra length no longer changes the score' : '');

  // candidate fixes, each a modified copy of the feature vector
  const fixes = [], mod = (fn) => { const v = Float32Array.from(v0); fn(v); return v; };
  if (S.photos.length < TARGET_PHOTOS) {
    const n = TARGET_PHOTOS - S.photos.length;
    // no analysed photo yet: imagine typical photos (with a CLIP score only if this device will compute one)
    const fill = coverPh ? [] : Object.entries(TYPICAL_PHOTO).filter(([k]) => k !== 'clip_ridge' || !['waiting', 'failed'].includes(S.clip));
    fixes.push({ key: 'photos', always: S.photos.length === 0, title: `Add ${n}${S.photos.length ? ' more' : ''} photo${n > 1 ? 's' : ''}`,
      why: 'Show their face, full body, and personality — playing, resting, with people.',
      apply: (v) => { v[I.PhotoAmt] = TARGET_PHOTOS; for (const [k, x] of fill) v[I[k]] = x; } });
  }
  if (words < TARGET_WORDS) fixes.push({ key: 'desc', always: empty, title: `Write a ${empty ? '' : 'fuller '}description (about ${TARGET_WORDS} words)`, why: 'Personality, daily habits, health, and the kind of home that would suit them.',
    apply: (v) => { v[I.desc_words] = Math.max(v[I.desc_words], TARGET_WORDS); v[I.desc_len] = Math.max(v[I.desc_len], TARGET_WORDS * 5.4); v[I.desc_sent] = Math.max(v[I.desc_sent], 6); } });
  const facts = [['Vaccinated', 'kw_vacc', 'vaccinated'], ['Dewormed', 'kw_deworm', 'dewormed'], ['Sterilized', 'kw_steril', 'spayed/neutered']]
    .filter(([f, kw]) => L[f] === '1' && v0[I[kw]] === 0);
  if (facts.length) fixes.push({ key: 'facts', title: `Say in the description that they’re ${facts.map((f) => f[2]).join(' and ')}`, why: 'You already ticked it above — adopters searching the text look for it.', apply: (v) => facts.forEach(([, kw]) => { v[I[kw]] = 1; }) });
  if (v0[I.name_missing] === 1) fixes.push({ key: 'name', title: 'Give them a name', why: '“No name” listings read as less personal.', apply: (v) => { v[I.name_missing] = 0; v[I.name_len] = 6; } });

  // score: current, each photo as cover, each fix
  const coverVecs = have.length > 1 ? have.map((ph) => withPhoto(v0, ph.feats)) : [];
  const fixVecs = fixes.map((f) => mod(f.apply));
  const scores = await P.score([v0, ...coverVecs, ...fixVecs]);
  const s0 = scores[0], coverS = scores.slice(1, 1 + coverVecs.length), fixS = scores.slice(1 + coverVecs.length);
  let bestCover = -1;
  if (coverS.length) { const b = coverS.indexOf(Math.min(...coverS)); if (have[b] !== coverPh && P.strength(coverS[b]) - P.strength(s0) >= 1) bestCover = b; }

  // render score
  const st = P.strength(s0), out = P.outcome(s0);
  $('#strength').textContent = st; $('#strengthPct').textContent = `${st}%`; $('#meterFill').style.width = `${st}%`;
  $('#miniStrength').textContent = st; $('#miniNot').textContent = pct(out.pNot100); $('#miniScore').classList.remove('stale');
  renderSpeciesNote(Number(L.Type), have);
  $('#p30').textContent = pct(out.p30); $('#pNot').textContent = pct(out.pNot100);

  // render fixes; "doing all of these" combines only the fixes that are shown
  const rows = fixes.map((f, i) => ({ ...f, gain: P.strength(fixS[i]) - st }));
  if (bestCover >= 0) rows.push({ key: 'cover', title: `Use photo ${S.photos.indexOf(have[bestCover]) + 1} as the cover`, why: 'Compared with this pet’s other photos — see below.', gain: P.strength(coverS[bestCover]) - st, base: coverVecs[bestCover] });
  const shown = rows.filter((r) => r.gain >= 1 || r.always).sort((a, b) => b.gain - a.gain);
  let stAll = st;
  if (shown.length > 1) {
    const v = Float32Array.from(shown.find((r) => r.base)?.base || v0); shown.forEach((r) => r.apply?.(v));
    stAll = P.strength((await P.score([v]))[0]);
  }
  $('#fixCard').hidden = !shown.length;
  $('#fixes').replaceChildren(...shown.map((r) => { const li = document.createElement('li'); li.innerHTML = '<span class="gain"></span><span class="what"><b></b><span></span></span>';
    li.querySelector('.gain').textContent = r.gain >= 1 ? `+${r.gain}` : 'Tip'; li.querySelector('b').textContent = r.title; li.querySelector('.what span').textContent = r.why; return li; }));
  $('#allFixes').textContent = shown.length > 1 && stAll > st ? `Doing all of these: strength ${st} → ${stAll}.` : '';

  // render cover ranking (same pet's photos only: age and breed held constant)
  $('#coverCard').hidden = coverS.length < 2 || !P.clipReady();
  if (coverS.length > 1) {
    const order = coverS.map((s, i) => [s, i]).sort((a, b) => a[0] - b[0]); let refocus = null;
    $('#coverRank').replaceChildren(...order.map(([s, i], r) => { const f = document.createElement('figure'); if (r === 0) f.className = 'best';
      const n = S.photos.indexOf(have[i]) + 1; f.tabIndex = 0; f.setAttribute('role', 'button'); f.title = 'Use as cover';
      f.setAttribute('aria-label', `Use photo ${n} as the cover (${r === 0 ? 'best cover, ' : ''}strength ${P.strength(s)})`);
      f.innerHTML = '<img alt=""><figcaption></figcaption>'; f.querySelector('img').src = have[i].url;
      f.querySelector('figcaption').textContent = `${r === 0 ? 'Best cover' : `#${r + 1}`} · ${P.strength(s)}`;
      onActivate(f, (kb) => setCover(have[i], kb, true)); if (have[i] === S.focusRank) refocus = f; return f; }));
    if (refocus) { S.focusRank = null; refocus.focus(); }
  }
  S.last = { L, s0, out };
  renderFund();
}

// ---------- long-stay fund and its safeguards ----------
const pronoun = (g) => ({ 1: ['He', 'him'], 2: ['She', 'her'] }[g] || ['They', 'them']);
const petName = (L) => (L.Name || '').trim().slice(0, 80) || (Number(L.Type) === 1 ? 'this rescue dog' : 'this rescue cat');
const safeDecode = (s) => { try { return decodeURI(s); } catch { return s; } };
// The donation-link and listing-ID rules (checkLink, parseListingId) are in campaign-state.js, shared with the campaign page.
function showMsg(sel, text, kind) { const el = $(sel); el.hidden = !text; el.textContent = text || ''; el.className = `msg ${kind || ''}`; }

// Everything the card needs, with each safeguard applied.
function fundState() {
  const last = S.valid ? S.last : null, f = { last, problems: [] };
  const costEl = $('#dailyCost'), costRaw = costEl.value.trim(), cost = Number(costRaw);
  f.cost = cost;
  if (costRaw === '' || costEl.validity.badInput || !Number.isFinite(cost)) f.costErr = `Enter your daily care cost per pet, from RM 1 to RM ${COST_MAX}.`;
  else if (cost < 1) f.costErr = 'The daily care cost must be at least RM 1.';
  else if (cost > COST_MAX) f.costErr = `RM ${COST_MAX} a day per pet is the most a HomeSooner card allows. Put a one-off vet bill in its own line below instead.`;
  else if (cost > COST_WARN) f.costWarn = `That is high for daily care (over RM ${COST_WARN} a day per pet). Donors may ask why, so use your real figure and put one-off vet costs in the vet bill line.`;
  const vetEl = $('#vetBill'), vetRaw = vetEl.value.trim(); f.vet = vetRaw === '' ? 0 : Number(vetRaw); f.vetNote = $('#vetNote').value.trim().slice(0, 60);
  if (vetEl.validity.badInput || (vetRaw !== '' && (!Number.isFinite(f.vet) || f.vet < 0))) f.vetErr = 'Enter the vet bill in RM, or leave it empty.';
  else if (f.vet > VET_MAX) f.vetErr = `A one-off vet bill can be at most ${money(VET_MAX)} on a card.`;
  else if (f.vet > 0 && f.vetNote.length < 3) f.vetErr = 'Say what the vet bill is for. It is printed on the card.';
  else if (f.vet > 0 && riskyText(f.vetNote)) f.vetErr = `The vet bill note ${RISKY_MSG[riskyText(f.vetNote)]}. Say only what the treatment is; the donation link has its own box.`;
  // the pet's name is printed on the card and in the share text, so it can't carry a second way to pay
  const nameRisk = last ? riskyText((last.L.Name || '').trim()) : '';
  if (nameRisk) f.nameErr = `The pet’s name ${RISKY_MSG[nameRisk]}. Change the name above; the donation link has its own box.`;
  f.vet = f.vetErr ? 0 : Math.round(f.vet);
  const raisedEl = $('#raisedSoFar'), raisedRaw = raisedEl.value.trim(); f.raised = raisedRaw === '' ? 0 : Number(raisedRaw);
  if (raisedEl.validity.badInput || !Number.isFinite(f.raised) || f.raised < 0 || f.raised > RAISED_MAX) { f.raisedErr = `Enter what has been raised so far, from RM 0 to ${money(RAISED_MAX)}, or leave it empty.`; f.raised = 0; }
  f.raised = Math.round(f.raised * 100) / 100;
  f.id = parseListingId($('#listingId').value);
  f.link = checkLink($('#donateLink').value);
  f.confirmed = f.link.level !== 'unknown' || S.ownHost === f.link.host;
  f.qty = last ? Math.max(1, Number(last.L.Quantity) || 1) : 1;
  f.days = last ? Math.min(MAX_DAYS, Math.max(1, Math.round(last.out.minDays))) : 0;
  f.care = last && !f.costErr ? careGoal(f.days, cost, f.qty) : 0;
  f.total = f.care + f.vet;
  if (!f.raisedErr && f.total > 0 && f.raised > RAISED_X * f.total) { f.raisedErr = `“Raised so far” can be at most ${RAISED_X} times the goal (${money(RAISED_X * f.total)}).`; f.raised = 0; }
  if (f.total > BIG_ASK) f.bigAsk = `This is a large ask (${money(f.total)}). Donors will check it against the listing, so make sure the number of pets, the daily cost and the vet bill are your real figures.`;
  if (!last) f.problems.push('fix the pet details above');
  if (f.nameErr) f.problems.push('change the pet’s name');
  if (f.costErr) f.problems.push('fix the daily cost');
  if (f.vetErr) f.problems.push('fix the vet bill');
  if (f.raisedErr) f.problems.push('fix the amount raised so far');
  if (!f.id.ok) f.problems.push(f.id.empty ? 'enter the PetFinder.my listing ID' : 'fix the listing ID');
  if (!f.link.ok) f.problems.push(f.link.level === 'empty' ? 'add your donation link or DuitNow ID' : 'fix the donation link');
  else if (!f.confirmed) f.problems.push('confirm the donation page is yours');
  f.ready = !f.problems.length && f.total > 0;
  return f;
}
function renderFund() {
  const f = fundState(), { last } = f;
  if (last) S.prominent = S.fundOpened || last.out.pNot100 >= FUND_MIN_PNOT;
  $('#fundQuiet').hidden = S.prominent; $('#fundBody').hidden = !S.prominent; $('#fundCard').classList.toggle('quiet', !S.prominent);
  $('#fundOpen').setAttribute('aria-expanded', String(S.prominent));
  if (last) $('#quietPct').textContent = pct(last.out.pNot100);
  showMsg('#costMsg', f.costErr || f.costWarn, f.costErr ? 'error' : 'warn'); $('#dailyCost').setAttribute('aria-invalid', String(!!f.costErr));
  showMsg('#nameMsg', f.nameErr, 'error'); showMsg('#askMsg', last && !f.costErr ? f.bigAsk : '', 'warn');
  showMsg('#vetMsg', f.vetErr, 'error'); $('#vetBill').setAttribute('aria-invalid', String(!!f.vetErr));
  showMsg('#raisedMsg', f.raisedErr, 'error'); $('#raisedSoFar').setAttribute('aria-invalid', String(!!f.raisedErr));
  const idShow = !f.id.ok && (!f.id.empty || S.touched.has('listingId'));
  showMsg('#idMsg', idShow ? (f.id.msg || 'Enter the listing ID so donors can check this pet on PetFinder.my.') : '', 'error'); $('#listingId').setAttribute('aria-invalid', String(idShow));
  const linkShow = f.link.level !== 'empty' || S.touched.has('donateLink');
  showMsg('#linkMsg', linkShow ? (f.link.msg || 'Add your donation link, “DuitNow” and your ID, or a +60 phone number.') : '', f.link.ok ? (f.link.level === 'unknown' ? 'warn' : 'ok') : 'error');
  $('#donateLink').setAttribute('aria-invalid', String(linkShow && !f.link.ok));
  $('#ownPageRow').hidden = f.link.level !== 'unknown'; $('#ownPage').checked = f.link.level === 'unknown' && f.confirmed;
  const g = $('#goal'); g.replaceChildren();
  if (last && !f.costErr) {
    const b = (t) => { const e = document.createElement('b'); e.textContent = t; return e; };
    const care = `${f.days} days × ${money(f.cost)} a day${f.qty > 1 ? ` × ${f.qty} pets` : ''}`;
    g.append('Expected time in care: ', b(`at least ~${f.days} days`), ' → suggested goal ', b(money(f.total)));
    g.append(f.vet ? ` (care ${money(f.care)}: ${care}; plus a one-off vet bill of ${money(f.vet)})` : ` (${care})`);
  } else g.textContent = '–';
  $('#fundMsg').textContent = f.ready ? '' : f.problems.length ? `To create the card: ${f.problems.join('; ')}.` : '';
  $('#makeCard').disabled = $('#copyText').disabled = $('#makeThanks').disabled = !f.ready;
  return f;
}
for (const id of ['dailyCost', 'vetBill', 'vetNote', 'listingId', 'donateLink', 'raisedSoFar']) {
  $(`#${id}`).addEventListener('input', () => { S.fundOpened = true; clearCard(); renderFund(); });  // once used, the fund stays open
  $(`#${id}`).addEventListener('blur', () => { S.touched.add(id); renderFund(); });
}
// A card made from earlier inputs is taken down as soon as anything it shows changes.
function clearCard() {
  if (!S.card) return;
  S.card = null;
  for (const id of ['cardPreview', 'cardDownload', 'campaignLink', 'shareCard']) $(`#${id}`).hidden = true;
  $('#cardPreview').removeAttribute('src'); $('#cardDownload').removeAttribute('href'); $('#campaignLink').removeAttribute('href');
  $('#cardStale').hidden = false; $('#copyText').textContent = 'Copy share text';
}
$('#ownPage').onchange = (e) => { if (!e.target.checked) clearCard(); S.ownHost = e.target.checked ? checkLink($('#donateLink').value).host : null; renderFund(); };
$('#fundOpen').onclick = () => { S.fundOpened = true; renderFund(); $('#dailyCost').focus(); };

// ---------- campaign page link (QR code) ----------
// The state and its encoding are in campaign-state.js; the campaign page reads it back with the same rules.
function cardState(f, adopted = false) {
  const L = f.last.L, st = { name: (L.Name || '').trim().slice(0, 40), species: Number(L.Type) === 1 ? 'dog' : 'cat', days: f.days, goal: f.total,
    dailyCost: f.cost, link: f.link.value, listingId: f.id.id, raised: f.raised, created: new Date().toISOString().slice(0, 10) };
  if (f.qty > 1) st.qty = f.qty;
  if (f.vet) { st.vet = f.vet; st.vetNote = f.vetNote; }
  if (adopted) st.adopted = 1;   // the campaign page then shows a thank-you and no way to give
  return st;
}

// ---------- share text and card ----------
const SHARE = {
  en: { pet: ['this rescue dog', 'this rescue cat'],
    ask: (v) => `Meet ${v.name}! ${v.He} ${v.He === 'They' ? 'are' : 'is'} waiting for a loving home and may need care for ${v.days}+ days. Help us cover ${v.goal} for food and vet care${v.vet ? ` (including a ${v.vet} vet bill: ${v.vetNote})` : ''}.${v.raised ? ` ${v.raised} has been raised so far.` : ''} Donate: ${v.give}. Check ${v.him} on PetFinder.my: listing ID ${v.id}. Campaign page: ${v.url}`,
    thanks: (v) => `${v.Name} ${v.He === 'They' ? 'have' : 'has'} been adopted! Thank you to everyone who shared and gave.${v.raised ? ` ${v.raised} was raised for food and vet care.` : ''} This campaign is now closed, so please don’t send more money. PetFinder.my listing ID ${v.id}. ${v.url}` },
  ms: { pet: ['anjing yang diselamatkan ini', 'kucing yang diselamatkan ini'],
    ask: (v) => `Kenali ${v.name}! ${v.He === 'They' ? 'Mereka' : 'Dia'} sedang menunggu rumah yang penyayang dan mungkin memerlukan penjagaan selama ${v.days}+ hari. Bantu kami menampung ${v.goal} untuk makanan dan rawatan veterinar${v.vet ? ` (termasuk bil veterinar ${v.vet}: ${v.vetNote})` : ''}.${v.raised ? ` Setakat ini ${v.raised} telah dikumpul.` : ''} Derma terus: ${v.give}. Semak di PetFinder.my: ID ${v.id}. Halaman kempen: ${v.url}`,
    thanks: (v) => `${v.Name} sudah mendapat rumah baharu! Terima kasih kepada semua yang berkongsi dan menderma.${v.raised ? ` ${v.raised} telah dikumpul untuk makanan dan rawatan veterinar.` : ''} Kempen ini sudah ditutup, jadi mohon jangan hantar wang lagi. ID PetFinder.my: ${v.id}. ${v.url}` },
  zh: { pet: ['这只获救的狗狗', '这只获救的猫咪'],
    ask: (v) => `来认识${v.name}！${v.He === 'They' ? '它们' : '它'}正在等待一个温暖的家，可能需要 ${v.days} 天以上的照顾。请帮我们筹集 ${v.goal} 的食物和兽医费用${v.vet ? `（包括兽医账单 ${v.vet}：${v.vetNote}）` : ''}。${v.raised ? `目前已筹得 ${v.raised}。` : ''}直接捐款：${v.give}。请在 PetFinder.my 核对：编号 ${v.id}。筹款页面：${v.url}`,
    thanks: (v) => `${v.Name}已经被领养了！感谢每一位转发和捐款的朋友。${v.raised ? `共筹得 ${v.raised}，用于食物和兽医费用。` : ''}本次筹款已结束，请不要再汇款。PetFinder.my 编号：${v.id}。${v.url}` },
};
const upFirst = (t) => t.charAt(0).toUpperCase() + t.slice(1);
function shareText(f, url, lang = 'en', adopted = false) {
  const { L } = f.last, [He, him] = pronoun(L.Gender), T = SHARE[lang] || SHARE.en;
  const name = (L.Name || '').trim().slice(0, 80) || T.pet[Number(L.Type) === 1 ? 0 : 1];
  const give = f.link.level === 'duitnow' || f.link.level === 'phone' ? f.link.big : f.link.value;
  return T[adopted ? 'thanks' : 'ask']({ name, Name: upFirst(name), He, him, days: f.days, goal: money(f.total), vet: f.vet ? money(f.vet) : '', vetNote: f.vetNote,
    raised: f.raised > 0 ? money(f.raised) : '', give, id: f.id.id, url });
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch { /* blocked or unsupported: fall back below */ }
  const ta = $('#shareFallback'); ta.value = text; ta.hidden = false; ta.focus(); ta.select();
  try { return document.execCommand('copy'); } catch { return false; }
}
async function flush() { if (timer) { clearTimeout(timer); timer = null; } await scheduleUpdate(); }  // apply edits still waiting on the debounce
$('#copyText').onclick = async () => {
  await flush(); const f = renderFund(); if (!f.ready) return;
  const adopted = S.card?.adopted === true;   // after a thank-you card, the text to copy is the thank-you
  const ok = await copyText(shareText(f, campaignUrl(cardState(f, adopted)), $('#shareLang').value, adopted));
  $('#copyText').textContent = ok ? 'Copied ✓' : 'Select the text below and copy it';
  setTimeout(() => { $('#copyText').textContent = S.card?.adopted ? 'Copy thank-you text' : 'Copy share text'; }, ok ? 1500 : 4000);
};
// Word wrap for the canvas; long words (links) are broken by character. Adds "…" past maxLines.
function wrap(x, text, maxW, maxLines) {
  const lines = []; let line = '';
  const fits = (t) => x.measureText(t).width <= maxW;
  for (let w of String(text).split(/\s+/).filter(Boolean)) {
    const t = line ? `${line} ${w}` : w;
    if (fits(t)) { line = t; continue; }
    if (line) lines.push(line);
    while (!fits(w)) {
      let lo = 1, hi = w.length; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (fits(w.slice(0, m))) lo = m; else hi = m - 1; }
      const cut = Math.max(...['.', '-', '/', '?', '&', '='].map((ch) => w.lastIndexOf(ch, lo - 1)));   // prefer breaking after punctuation
      if (cut >= lo / 2) lo = cut + 1;
      lines.push(w.slice(0, lo)); w = w.slice(lo);
    }
    line = w;
  }
  if (line) lines.push(line);
  if (lines.length > maxLines) { lines.length = maxLines; let l = lines[maxLines - 1]; while (l && !fits(`${l}…`)) l = l.slice(0, -1); lines[maxLines - 1] = `${l}…`; }
  return lines;
}
async function makeCard(adopted) {
  await flush(); const f = renderFund(); if (!f.ready) return;
  const { default: qrcode } = await import('./vendor/qrcode-generator.mjs');
  const { L } = f.last, state = cardState(f, adopted), url = campaignUrl(state), name = petName(L);
  const c = $('#cardCanvas'), x = c.getContext('2d'), W = 1080, H = 1350, M = 60, Q = 330, colW = W - 2 * M - Q - 40;
  // text blocks for the left column: [text, weight, size, min size, colour, max lines, gap after, lines to shrink to, progress bar 0-1]
  let blocks;
  if (adopted) {   // close-out card: thanks, the total, and a clear "closed"
    blocks = [[`${upFirst(name)} ${f.qty > 1 || Number(L.Gender) === 3 ? 'have' : 'has'} been adopted!`, 'bold', 64, 40, '#22302f', 2, 8], ['Thank you to everyone who shared and gave', '', 30, 26, '#6b7a78', 2, 18]];
    if (f.raised > 0) blocks.push([`${money(f.raised)} raised`, 'bold', 56, 36, '#2e7d4f', 1, 4], ['for food and vet care during the wait', '', 26, 22, '#22302f', 2, 22]);
    blocks.push(['This campaign is closed', 'bold', 38, 28, '#22302f', 1, 2], ['Please don’t send more money.', '', 26, 22, '#22302f', 2, 18],
      [`PetFinder.my listing ID ${f.id.id}`, 'bold', 28, 22, '#22302f', 2, 0]);
  } else {
    blocks = [[`Meet ${name}`, 'bold', 70, 44, '#22302f', 2, 8], [`Waiting for a home · may need ${f.days}+ days of care`, '', 30, 26, '#6b7a78', 2, 18],
      [`Help cover ${money(f.total)}`, 'bold', 56, 36, '#1f6f6b', 1, 4],
      [f.vet ? `Food & care ${money(f.care)} + one-off vet bill ${money(f.vet)}: ${f.vetNote}` : `Food & vet care for ${f.days} days`, '', 26, 22, '#22302f', 3, 22]];
    if (f.raised > 0) { blocks[3][6] = 12; blocks.push([`${money(f.raised)} of ${money(f.total)} raised so far`, 'bold', 28, 22, '#2e7d4f', 1, 22, 1, Math.min(1, f.raised / f.total)]); }
    if (f.link.level === 'rail' || f.link.level === 'unknown') {
      blocks.push(['Donate directly at', '', 26, 22, '#6b7a78', 1, 2], [f.link.site.toUpperCase(), 'bold', 46, 30, '#22302f', 2, 2, 1]);
      if (f.link.rest) blocks.push([`${f.link.site}${safeDecode(f.link.rest)}`.slice(0, 160), '', 24, 20, '#22302f', 2, 18]); else blocks[blocks.length - 1][6] = 18;
    } else blocks.push(['Donate directly by', '', 26, 22, '#6b7a78', 1, 2], [f.link.big, 'bold', 42, 28, '#22302f', 2, 18]);
    blocks.push([`Check this pet on PetFinder.my: ID ${f.id.id}`, 'bold', 28, 22, '#22302f', 2, 0]);
  }
  const BAR = 30;   // room for the progress bar under its line
  const laid = blocks.map(([t, wt, size, min, color, max, gap, target = max, bar = null]) => {
    let s = size, lines;
    for (;;) { x.font = `${wt} ${s}px system-ui`; lines = wrap(x, t, colW, 99); if (lines.length <= target || s <= min) break; s -= 2; }
    x.font = `${wt} ${s}px system-ui`; return { lines: wrap(x, t, colW, max), font: x.font, color, lh: Math.round(s * 1.22), gap, bar };
  });
  const textH = laid.reduce((h, b) => h + b.lines.length * b.lh + b.gap + (b.bar === null ? 0 : BAR), 0);
  const PH = Math.max(440, Math.min(760, H - 80 - 40 - Math.max(textH, Q + 40)));
  x.fillStyle = '#fbf7f1'; x.fillRect(0, 0, W, H);
  const cover = S.coverPh?.feats ? S.coverPh : S.photos.find((p) => p.feats);   // the cover the rescuer chose
  if (cover) { const b = cover.feats.bmp, sc = Math.max(W / b.width, PH / b.height), w = b.width * sc, h = b.height * sc; x.save(); x.beginPath(); x.rect(0, 0, W, PH); x.clip(); x.drawImage(b, (W - w) / 2, (PH - h) / 2, w, h); x.restore(); }
  else { x.fillStyle = '#1f6f6b'; x.fillRect(0, 0, W, PH); x.font = '220px system-ui'; x.textAlign = 'center'; x.fillText('🐾', W / 2, PH / 2 + 80); x.textAlign = 'left'; }
  let y = PH + 40;
  for (const b of laid) {
    x.font = b.font; x.fillStyle = b.color; for (const l of b.lines) { y += b.lh; x.fillText(l, M, y - Math.round(b.lh * 0.22)); }
    if (b.bar !== null) {   // progress bar: track, then the raised share
      const pill = (w, colour) => { x.fillStyle = colour; x.beginPath(); if (x.roundRect) x.roundRect(M, y + 6, w, 16, 8); else x.rect(M, y + 6, w, 16); x.fill(); };
      pill(colW, '#e7e0d6'); if (b.bar > 0) pill(Math.max(16, colW * b.bar), '#2e7d4f');
      y += BAR;
    }
    y += b.gap;
  }
  // QR code to the campaign page
  let qr;   // error correction M, or L when that keeps each module at least 4 px (long links)
  for (const ecc of ['M', 'L']) { qr = qrcode(0, ecc); qr.addData(url); qr.make(); if (Math.floor(Q / (qr.getModuleCount() + 4)) >= 4) break; }
  const n = qr.getModuleCount(), cell = Math.max(2, Math.floor(Q / (n + 4))), qs = cell * (n + 4), qx = W - M - qs, qy = PH + 40;
  x.fillStyle = '#fff'; x.fillRect(qx, qy, qs, qs); x.fillStyle = '#000';
  for (let r = 0; r < n; r++) for (let k = 0; k < n; k++) if (qr.isDark(r, k)) x.fillRect(qx + (k + 2) * cell, qy + (r + 2) * cell, cell, cell);
  x.fillStyle = '#6b7a78'; x.font = '22px system-ui'; x.textAlign = 'center'; x.fillText('Scan for the campaign page', qx + qs / 2, qy + qs + 30); x.textAlign = 'left';
  x.fillStyle = '#6b7a78'; x.font = '24px system-ui';
  x.fillText(wrap(x, adopted ? 'HomeSooner never handles donations. This campaign no longer accepts gifts.' : 'HomeSooner never handles donations. Check the listing ID before you give.', W - 2 * M, 1)[0], M, H - 40);
  const png = c.toDataURL('image/png'), img = $('#cardPreview');
  img.src = png; img.hidden = false; img.dataset.campaignUrl = url; img.dataset.kind = adopted ? 'thanks' : f.raised > 0 ? 'progress' : 'ask';
  img.alt = adopted ? `Thank-you card: ${name} adopted.${f.raised > 0 ? ` ${money(f.raised)} raised.` : ''} This campaign is closed. PetFinder.my listing ID ${f.id.id}. QR code to the campaign page.`
    : `Campaign card: Meet ${name}. Help cover ${money(f.total)}.${f.raised > 0 ? ` ${money(f.raised)} raised so far.` : ''} Donate: ${f.link.site || f.link.big}. PetFinder.my listing ID ${f.id.id}. QR code to the campaign page.`;
  const fileName = `homesooner-${name.replace(/\W+/g, '-').replace(/^-|-$/g, '').toLowerCase() || 'card'}${adopted ? '-adopted' : ''}.png`;
  const a = $('#cardDownload'); a.href = png; a.download = fileName; a.hidden = false;
  const cl = $('#campaignLink'); cl.href = url; cl.hidden = false; $('#cardStale').hidden = true;
  // keep the card as a file for the phone's share sheet (WhatsApp, Facebook, …), where the browser offers one
  const blob = await new Promise((res) => c.toBlob(res, 'image/png'));
  const file = blob && typeof File === 'function' ? new File([blob], fileName, { type: 'image/png' }) : null;
  S.card = { adopted, file, url, title: adopted ? `${upFirst(name)}: adopted, thank you` : `Help ${name}` };
  let canShare = false; try { canShare = !!file && !!navigator.canShare && navigator.canShare({ files: [file] }); } catch { /* not supported */ }
  $('#shareCard').hidden = !canShare;
  $('#copyText').textContent = adopted ? 'Copy thank-you text' : 'Copy share text';
}
$('#makeCard').onclick = () => makeCard(false);
$('#makeThanks').onclick = () => makeCard(true);
$('#shareCard').onclick = async () => {
  const f = renderFund(), card = S.card; if (!card?.file || !f.ready) return;
  const text = shareText(f, card.url, $('#shareLang').value, card.adopted);
  try { await navigator.share({ files: [card.file], title: card.title, text }); }
  catch (e) { if (e?.name !== 'AbortError') { await copyText(text); $('#fundMsg').textContent = 'Sharing isn’t available here. The share text was copied instead: download the card and post both.'; } }
};
init().catch((e) => { $('#loading').textContent = `Could not load the model: ${e.message}`; });
