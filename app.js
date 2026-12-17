import * as P from './predict.js';
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const params = new URLSearchParams(location.search);
const CLIP_URL = params.get('clip') === 'local' ? './model/clip/vision_model_q4.onnx'
  : 'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_q4.onnx';
const MAX_PHOTOS = 10, TARGET_PHOTOS = 5, TARGET_WORDS = 90;
const S = { photos: [], cover: 0, labels: null, meta: null, idx: null, ready: false, last: null };

// ---------- setup ----------
async function init() {
  S.labels = await fetch('./data/labels.json').then((r) => r.json());
  fillSelects();
  S.meta = await P.loadCore('./model/');
  S.idx = Object.fromEntries(S.meta.features.map((k, i) => [k, i]));
  S.ready = true; $('#loading').hidden = true; $('#score').hidden = false;
  update();
  loadClip();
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

// ---------- CLIP model: download once with progress, cache, then re-score photos ----------
async function fetchModel(url, onProgress) {
  const cache = 'caches' in self ? await caches.open('homesooner-models-v1') : null;
  const hit = cache && await cache.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const r = await fetch(url); if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const total = Number(r.headers.get('content-length')) || 0, reader = r.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onProgress(got, total); }
  const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  if (cache) await cache.put(url, new Response(buf));
  return buf;
}
async function loadClip() {
  const el = $('#clipStatus');
  if (navigator.connection?.saveData) { el.innerHTML = 'Data saver is on. <button id="clipGo">Load photo analysis (64 MB, once)</button>'; $('#clipGo').onclick = () => { navigator.connection.saveData = false; startClip(); }; return; }
  startClip();
}
async function startClip() {
  const el = $('#clipStatus');
  try {
    el.textContent = 'Preparing photo analysis…';
    const bytes = await fetchModel(CLIP_URL, (g, t) => { el.textContent = `Downloading photo analysis (once): ${Math.round(g / 1e6)}${t ? ` / ${Math.round(t / 1e6)}` : ''} MB`; });
    el.textContent = 'Starting photo analysis…';
    await P.loadClip(bytes);
    el.textContent = '✓ Photo analysis ready — it works offline from now on.';
    for (const ph of S.photos) ph.feats = await P.photoFeatures(ph.file);
    update();
  } catch (e) { el.textContent = `Photo analysis unavailable (${e.message}). Scores use your details and simple photo checks.`; }
}

// ---------- photos ----------
async function addFiles(files) {
  for (const file of [...files].filter((f) => f.type.startsWith('image/')).slice(0, MAX_PHOTOS - S.photos.length)) {
    const ph = { file, url: URL.createObjectURL(file), feats: null }; S.photos.push(ph); renderThumbs();
    ph.feats = await P.photoFeatures(file); update();
  }
}
function renderThumbs() {
  const box = $('#thumbs'); box.replaceChildren();
  S.photos.forEach((ph, i) => {
    const d = document.createElement('div'); d.className = 'thumb' + (i === S.cover ? ' cover' : '');
    d.innerHTML = `<img src="${ph.url}" alt="Photo ${i + 1}">${i === S.cover ? '<span class="tag">Cover</span>' : ''}<button title="Remove" aria-label="Remove photo ${i + 1}">×</button>`;
    d.querySelector('img').onclick = () => { S.cover = i; renderThumbs(); update(); };
    d.querySelector('button').onclick = () => { URL.revokeObjectURL(ph.url); S.photos.splice(i, 1); S.cover = Math.min(S.cover, Math.max(0, S.photos.length - 1)); renderThumbs(); update(); };
    box.append(d);
  });
}
$('#photos').onchange = (e) => { addFiles(e.target.files); e.target.value = ''; };
const drop = $('#drop');
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => addFiles(e.dataTransfer.files));

// ---------- prediction + counterfactual fixes ----------
function listing() {
  const fd = new FormData($('#form')), L = Object.fromEntries(fd.entries());
  for (const k of ['Color3']) L[k] = 0;
  L.PhotoAmt = S.photos.length; return L;
}
const pct = (x) => `${Math.round(x * 100)}%`;
let timer; $('#form').addEventListener('input', (e) => { if (e.target.name === 'Type') fillBreeds(); clearTimeout(timer); timer = setTimeout(update, 150); });
$('#form').addEventListener('change', () => { clearTimeout(timer); timer = setTimeout(update, 50); });

async function update() {
  if (!S.ready) return;
  const L = listing(), I = S.idx, have = S.photos.filter((p) => p.feats);
  const coverPh = S.photos[S.cover]?.feats ? S.photos[S.cover] : have[0];
  const v0 = P.vector(L, coverPh ? coverPh.feats : null);
  const words = String(L.Description || '').split(/\s+/u).filter(Boolean).length;
  $('#descHint').textContent = `${words} word${words === 1 ? '' : 's'}`;

  // candidate fixes, each a modified copy of the feature vector
  const fixes = [], mod = (fn) => { const v = Float32Array.from(v0); fn(v); return v; };
  if (S.photos.length < TARGET_PHOTOS) {
    const n = TARGET_PHOTOS - S.photos.length;
    fixes.push({ key: 'photos', title: `Add ${n} more photo${n > 1 ? 's' : ''}`, why: 'Show their face, full body, and personality — playing, resting, with people.', apply: (v) => { v[I.PhotoAmt] = TARGET_PHOTOS; } });
  }
  if (words < TARGET_WORDS) fixes.push({ key: 'desc', title: `Write a fuller description (about ${TARGET_WORDS} words)`, why: 'Personality, daily habits, health, and the kind of home that would suit them.',
    apply: (v) => { v[I.desc_words] = Math.max(v[I.desc_words], TARGET_WORDS); v[I.desc_len] = Math.max(v[I.desc_len], TARGET_WORDS * 5.4); v[I.desc_sent] = Math.max(v[I.desc_sent], 6); } });
  const facts = [['Vaccinated', 'kw_vacc', 'vaccinated'], ['Dewormed', 'kw_deworm', 'dewormed'], ['Sterilized', 'kw_steril', 'spayed/neutered']]
    .filter(([f, kw]) => L[f] === '1' && v0[I[kw]] === 0);
  if (facts.length) fixes.push({ key: 'facts', title: `Say in the description that they’re ${facts.map((f) => f[2]).join(' and ')}`, why: 'You already ticked it above — adopters searching the text look for it.', apply: (v) => facts.forEach(([, kw]) => { v[I[kw]] = 1; }) });
  if (v0[I.name_missing] === 1) fixes.push({ key: 'name', title: 'Give them a name', why: '“No name” listings read as less personal.', apply: (v) => { v[I.name_missing] = 0; v[I.name_len] = 6; } });

  // score: current, each photo as cover, each fix, all fixes together
  const coverVecs = have.length > 1 ? have.map((ph) => P.vector(L, ph.feats)) : [];
  const fixVecs = fixes.map((f) => mod(f.apply));
  const scores = await P.score([v0, ...coverVecs, ...fixVecs]);
  const s0 = scores[0], coverS = scores.slice(1, 1 + coverVecs.length), fixS = scores.slice(1 + coverVecs.length);
  let bestCover = -1;
  if (coverS.length) { const b = coverS.indexOf(Math.min(...coverS)); if (have[b] !== coverPh && P.strength(coverS[b]) - P.strength(s0) >= 1) bestCover = b; }
  const allVec = Float32Array.from(bestCover >= 0 ? coverVecs[bestCover] : v0); fixes.forEach((f) => f.apply(allVec));
  const [sAll] = await P.score([allVec]);

  // render score
  const st = P.strength(s0), out = P.outcome(s0);
  $('#strength').textContent = st; $('#strengthPct').textContent = `${st}%`; $('#meterFill').style.width = `${st}%`;
  $('#p30').textContent = pct(out.p30); $('#pNot').textContent = pct(out.pNot100);
  $('#photoPending').hidden = !(S.photos.length && !P.clipReady());

  // render fixes
  const rows = fixes.map((f, i) => ({ ...f, gain: P.strength(fixS[i]) - st }));
  if (bestCover >= 0) rows.push({ title: `Use photo ${S.photos.indexOf(have[bestCover]) + 1} as the cover`, why: 'Compared with this pet’s other photos — see below.', gain: P.strength(coverS[bestCover]) - st });
  const shown = rows.filter((r) => r.gain >= 1).sort((a, b) => b.gain - a.gain);
  $('#fixCard').hidden = !shown.length;
  $('#fixes').replaceChildren(...shown.map((r) => { const li = document.createElement('li'); li.innerHTML = `<span class="gain">+${r.gain}</span><span class="what"><b></b><span></span></span>`; li.querySelector('b').textContent = r.title; li.querySelector('.what span').textContent = r.why; return li; }));
  const stAll = P.strength(sAll);
  $('#allFixes').textContent = shown.length > 1 && stAll > st ? `Doing all of these: strength ${st} → ${stAll}.` : '';

  // render cover ranking (same pet's photos only: age and breed held constant)
  $('#coverCard').hidden = coverS.length < 2 || !P.clipReady();
  if (coverS.length > 1) {
    const order = coverS.map((s, i) => [s, i]).sort((a, b) => a[0] - b[0]);
    $('#coverRank').replaceChildren(...order.map(([s, i], r) => { const f = document.createElement('figure'); if (r === 0) f.className = 'best';
      f.title = 'Use as cover'; f.onclick = () => { S.cover = S.photos.indexOf(have[i]); renderThumbs(); update(); };
      f.innerHTML = `<img src="${have[i].url}" alt=""><figcaption>${r === 0 ? 'Best cover' : `#${r + 1}`} · ${P.strength(s)}</figcaption>`; return f; }));
  }
  const bestPh = coverS.length > 1 ? have[coverS.indexOf(Math.min(...coverS))] : coverPh;
  S.last = { L, s0, out, coverPh, bestPh };
  renderFund();
}

// ---------- long-stay fund ----------
const pronoun = (g) => ({ 1: ['He', 'him'], 2: ['She', 'her'] }[g] || ['They', 'them']);
function renderFund() {
  if (!S.last) return;
  const { out } = S.last, cost = Math.max(0, Number($('#dailyCost').value) || 0), days = Math.max(1, Math.round(out.minDays));
  const goal = Math.round((days * cost) / 10) * 10;
  S.last.days = days; S.last.goal = goal;
  $('#goal').innerHTML = `Expected time in care: <b>at least ~${days} days</b> → suggested goal <b>RM ${goal.toLocaleString()}</b>`;
  $('#makeCard').disabled = $('#copyText').disabled = !(goal > 0);
}
$('#dailyCost').oninput = renderFund;
function shareText() {
  const { L, days, goal } = S.last, name = (L.Name || '').trim() || (formType() === 1 ? 'this dog' : 'this cat');
  const [He] = pronoun(L.Gender), link = $('#donateLink').value.trim();
  return `Meet ${name}! ${He} ${He === 'They' ? 'are' : 'is'} waiting for a loving home and may need care for ${days}+ days. Help us cover RM ${goal.toLocaleString()} for food and vet care${link ? `: ${link}` : '. Message us to help.'}`;
}
$('#copyText').onclick = async () => { await navigator.clipboard.writeText(shareText()); $('#copyText').textContent = 'Copied ✓'; setTimeout(() => { $('#copyText').textContent = 'Copy share text'; }, 1500); };
$('#makeCard').onclick = async () => {
  if (timer) { clearTimeout(timer); timer = null; await update(); }  // apply edits still waiting on the input debounce
  const { L, days, goal, bestPh: coverPh } = S.last, c = $('#cardCanvas'), x = c.getContext('2d'), W = 1080, H = 1350, PH = 820;
  x.fillStyle = '#fbf7f1'; x.fillRect(0, 0, W, H);
  if (coverPh) { const b = coverPh.feats.bmp, sc = Math.max(W / b.width, PH / b.height), w = b.width * sc, h = b.height * sc; x.save(); x.beginPath(); x.rect(0, 0, W, PH); x.clip(); x.drawImage(b, (W - w) / 2, (PH - h) / 2, w, h); x.restore(); }
  else { x.fillStyle = '#1f6f6b'; x.fillRect(0, 0, W, PH); x.font = '220px system-ui'; x.textAlign = 'center'; x.fillText('🐾', W / 2, PH / 2 + 80); x.textAlign = 'left'; }
  const name = (L.Name || '').trim() || (formType() === 1 ? 'this rescue dog' : 'this rescue cat'), link = $('#donateLink').value.trim();
  const fit = (text, weight, size, color, y) => { let s = size; do { x.font = `${weight} ${s}px system-ui`; s -= 2; } while (x.measureText(text).width > W - 140 && s > 20);
    x.fillStyle = color; x.fillText(text, 70, y); };
  fit(`Meet ${name}`, 'bold', 78, '#22302f', PH + 115);
  fit(`Waiting for a home · may need ${days}+ days of care`, '', 40, '#6b7a78', PH + 180);
  fit(`Help cover RM ${goal.toLocaleString()} for food & vet care`, 'bold', 54, '#1f6f6b', PH + 270);
  fit(link ? `Donate: ${link.replace(/^https?:\/\//, '')}` : 'Message us to help', '', 38, '#22302f', PH + 350);
  x.fillStyle = '#6b7a78'; x.font = '28px system-ui'; x.fillText('Made with HomeSooner · free for rescuers', 70, H - 50);
  const url = c.toDataURL('image/png'); $('#cardPreview').src = url; $('#cardPreview').hidden = false;
  const a = $('#cardDownload'); a.href = url; a.download = `homesooner-${name.replace(/\W+/g, '-').toLowerCase()}.png`; a.hidden = false;
};
init().catch((e) => { $('#loading').textContent = `Could not load the model: ${e.message}`; });
