// Sponsor pool (sponsor.html). A synthetic roster of rescue pets is scored on this device with the shipped model,
// a sponsor's budget is split by need (with a floor and a cap) and compared with an equal split, and a SIMULATED
// checkout ends in a receipt. No network requests except this site's own model files; no money moves.
import * as P from './predict.js';
import { money } from './campaign-state.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const rm = (sen) => `RM ${(sen / 100).toLocaleString('en-MY', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const pct = (x) => `${Math.round(x * 100)}%`;

export const BUDGET_MIN = 100, BUDGET_MAX = 1000000;   // RM
export const FLOOR = 0.25, CAP = 3;                    // shares of an equal split
const PROCESS_MS = 1200;
// Fee per payment in sen, the published prices quoted on the page (same as the campaign page).
const RAILS = { fpx: { fee: 'FPX via toyyibPay: RM 1.00 per payment', fixed: 100, via: 'FPX online banking' },
  duitnow: { fee: 'DuitNow transfer: free for consumers', fixed: 0, via: 'DuitNow (test banking app)' } };
// Typical training photo features (medians over listings with a photo; the same constants as the listing coach),
// used for made-up pets that "have" photos, since they have no real ones. Replaced by the model's metadata if present.
const TYPICAL_PHOTO = { img_aspect: 1, img_luma: 120.287, img_contrast: 55.989, img_colorful: 26.093, img_sharp: 21.059,
  img_dark: 0.0904, img_bright: 0.0433, img_center_gain: -5.183, clip_ridge: 2.4949 };

// ---------- the made-up roster ----------
// [name, type 1 dog / 2 cat, age months, breed, gender, colour1, colour2, size, fur, vacc, deworm, steril, health,
//  quantity, fee, state, photos, rescuer size (1-4), daily cost per pet RM, description]
const KL = 41401, SEL = 41326, PG = 41327, JH = 41336, PK = 41330, MK = 41324, NS = 41332, SB = 41345;
const ROSTER_ROWS = [
  ['Momo', 2, 3, 266, 2, 1, 7, 2, 1, 1, 1, 2, 1, 1, 0, SEL, 5, 2, 7, 'Momo is a playful kitten who loves feather toys and naps in the sun. Litter trained, vaccinated and dewormed. Good with children and other cats.'],
  ['Oyen', 2, 14, 266, 1, 3, 0, 2, 1, 1, 1, 1, 1, 1, 0, KL, 3, 3, 7, 'Oyen is a calm ginger boy, neutered and vaccinated. He likes quiet homes.'],
  ['Tompok', 2, 60, 266, 1, 1, 7, 2, 1, 2, 2, 2, 1, 1, 0, PK, 1, 1, 8, 'Found near a food court. Needs a home.'],
  ['Comel', 2, 2, 265, 2, 6, 0, 2, 2, 2, 1, 2, 1, 3, 0, SEL, 4, 2, 6, 'Three sweet kittens from one litter, rescued from a drain after heavy rain. Dewormed, eating well, very affectionate and curious.'],
  ['Putih', 2, 96, 264, 2, 7, 0, 2, 3, 1, 1, 1, 2, 1, 0, PG, 2, 1, 9, 'Putih is an older long-haired lady with a healed leg injury. Gentle and quiet, she likes to sit on laps.'],
  ['Kiki', 2, 8, 299, 2, 2, 1, 2, 1, 1, 1, 1, 1, 1, 50, JH, 6, 4, 7, 'Kiki is a friendly tabby, spayed, vaccinated and dewormed. Litter trained and loves people. Adoption fee covers her vet care so far.'],
  ['Hitam', 2, 36, 266, 1, 1, 0, 2, 1, 3, 3, 3, 1, 1, 0, MK, 0, 1, 8, ''],
  ['Mimi', 2, 4, 292, 2, 5, 2, 1, 1, 1, 1, 2, 1, 1, 0, KL, 5, 2, 7, 'Mimi is a tiny Siamese mix with blue eyes. Very playful and talkative, loves to chase string. Vaccinated and dewormed.'],
  ['Ginger', 2, 24, 266, 1, 3, 7, 2, 1, 2, 1, 1, 3, 1, 0, SB, 2, 1, 12, 'Ginger was hit by a car and is recovering after surgery. He is brave and gentle and will need a calm home with an indoor space.'],
  ['Lulu', 2, 12, 265, 2, 6, 7, 2, 2, 1, 1, 1, 1, 2, 0, NS, 3, 3, 7, 'Lulu and her sister are a bonded pair. Spayed and vaccinated, they would love to go to a home together.'],
  ['Nala', 2, 48, 285, 2, 5, 0, 2, 3, 1, 1, 1, 1, 1, 200, SEL, 4, 4, 10, 'Nala is a Persian lady who needs regular grooming. Spayed and vaccinated. She is shy at first and then very loving.'],
  ['Bubu', 2, 1, 266, 3, 2, 1, 2, 1, 2, 2, 2, 1, 4, 0, PK, 2, 1, 6, 'Four kittens found in a box. Need homes.'],
  ['Bobby', 1, 4, 307, 1, 2, 7, 2, 1, 1, 1, 2, 1, 1, 0, SEL, 5, 2, 9, 'Bobby is a happy puppy rescued from a construction site. Vaccinated and dewormed, learning to walk on a lead, great with kids.'],
  ['Lucky', 1, 30, 307, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 0, KL, 3, 3, 10, 'Lucky is a calm, neutered boy who walks well on a lead and is good with other dogs.'],
  ['Rocky', 1, 72, 307, 1, 2, 0, 3, 1, 2, 2, 2, 1, 1, 0, JH, 1, 1, 12, 'Big boy. Guard dog. Needs space.'],
  ['Coco', 1, 2, 307, 2, 2, 5, 2, 1, 2, 1, 2, 1, 2, 0, PG, 3, 2, 8, 'Two puppies, a brother and sister, found by the roadside. Dewormed and eating well. Playful and friendly.'],
  ['Snowy', 1, 18, 213, 2, 7, 0, 1, 2, 1, 1, 1, 1, 1, 150, KL, 6, 4, 10, 'Snowy is a small Spitz girl, spayed and vaccinated. She is affectionate, house trained and loves short walks and cuddles.'],
  ['Tiger', 1, 120, 307, 1, 3, 1, 3, 1, 1, 1, 1, 2, 1, 0, SB, 1, 1, 14, 'Tiger is a senior dog with arthritis. He is gentle and sleeps most of the day. Needs a quiet home.'],
  ['Milo', 1, 10, 307, 1, 2, 7, 2, 1, 1, 1, 2, 1, 1, 0, MK, 4, 2, 9, 'Milo is a cheerful young dog who loves fetch. Vaccinated and dewormed, friendly with people and children.'],
  ['Bella', 1, 40, 141, 2, 3, 0, 3, 1, 1, 1, 1, 1, 1, 300, SEL, 5, 4, 12, 'Bella is a Labrador mix, spayed and vaccinated. She is gentle, house trained and loves swimming and long walks.'],
  ['Max', 1, 54, 307, 1, 1, 0, 3, 1, 3, 3, 3, 3, 1, 0, NS, 0, 1, 15, 'Rescued after a road accident.'],
  ['Daisy', 1, 6, 307, 2, 5, 7, 2, 1, 1, 1, 2, 1, 1, 0, PK, 2, 2, 8, 'Daisy is a shy puppy who warms up quickly. Vaccinated and dewormed.'],
  ['Sumo', 1, 84, 307, 1, 2, 1, 3, 2, 2, 2, 1, 1, 1, 0, JH, 1, 1, 13, 'Sumo was abandoned when his family moved. He is loyal and protective.'],
  ['Leo', 1, 3, 307, 1, 1, 3, 2, 1, 2, 1, 2, 1, 3, 0, KL, 4, 3, 8, 'Three puppies, two boys and a girl, rescued from a drain. Dewormed, playful and healthy. Looking for loving families.'],
];
const ROSTER = ROSTER_ROWS.map(([Name, Type, Age, Breed1, Gender, Color1, Color2, MaturitySize, FurLength, Vaccinated, Dewormed, Sterilized, Health,
  Quantity, Fee, State, PhotoAmt, RescuerSize, cost, Description], id) => ({ id: `P${String(id + 1).padStart(2, '0')}`,
  listing: { Name, Type, Age, Breed1, Breed2: 0, Gender, Color1, Color2, Color3: 0, MaturitySize, FurLength, Vaccinated, Dewormed, Sterilized, Health,
    Quantity, Fee, State, VideoAmt: 0, PhotoAmt, RescuerSize, Description }, costPerPet: cost }));

// ---------- the split ----------
// Need split: every listing gets a floor, the rest goes by weight, nobody gets more than the cap (water-filling),
// then whole sen by largest remainder so the parts add up to the budget exactly.
export function needSplit(budgetSen, weights, floor = FLOOR, cap = CAP) {
  const n = weights.length, eq = budgetSen / n, lo = floor * eq, hi = cap * eq, capped = new Array(n).fill(false);
  let a = [];
  for (let guard = 0; guard <= n; guard++) {
    const free = weights.map((_, i) => i).filter((i) => !capped[i]), k = n - free.length;
    const rest = budgetSen - k * hi - free.length * lo, W = free.reduce((s, i) => s + weights[i], 0);
    a = weights.map((w, i) => (capped[i] ? hi : lo + (W > 0 ? (rest * w) / W : rest / free.length)));
    const over = free.filter((i) => a[i] > hi + 1e-9);
    if (!over.length) break;
    over.forEach((i) => { capped[i] = true; });
  }
  return toSen(a, budgetSen);
}
export const equalSplit = (budgetSen, n) => toSen(new Array(n).fill(budgetSen / n), budgetSen);
function toSen(a, total) {
  const base = a.map(Math.floor); let left = total - base.reduce((s, v) => s + v, 0);
  const order = a.map((v, i) => [v - Math.floor(v), i]).sort((x, y) => y[0] - x[0] || x[1] - y[1]);
  for (const [, i] of order) { if (left <= 0) break; base[i]++; left--; }
  return base;
}
// Expected share of the money that reaches pets still waiting at 100 days: each sen weighted by that pet's chance.
export const longStayShare = (alloc, pets) => alloc.reduce((s, a, i) => s + a * pets[i].pNot100, 0) / alloc.reduce((s, a) => s + a, 0);

export function parseBudget(raw) {
  const r = String(raw ?? '').trim().replace(/^RM\s*/i, '');
  if (r === '') return { ok: false, msg: `Enter a budget from ${money(BUDGET_MIN)} to ${money(BUDGET_MAX)}.` };
  // commas only as thousands separators (5,000 or 1,250.50); "4,99" or "1,0,0,0" are refused, not guessed
  if (!/^\d{1,3}(,\d{3})+(\.\d{1,2})?$|^\d+(\.\d{1,2})?$/.test(r)) return { ok: false, msg: 'Enter the budget as a number of ringgit, for example 5000, 5,000 or 2500.50.' };
  const t = r.replace(/,/g, '');
  const sen = Math.round(Number(t) * 100);
  if (sen < BUDGET_MIN * 100) return { ok: false, msg: `The smallest pool in this demo is ${money(BUDGET_MIN)}.` };
  if (sen > BUDGET_MAX * 100) return { ok: false, msg: `This demo stops at ${money(BUDGET_MAX)}.` };
  return { ok: true, sen };
}

// ---------- scoring ----------
let pets = [], plan = null, method = 'fpx', busy = false, showAll = false, payToken = 0;
const SHORT_LIST = 8;   // the roster opens with the largest shares; the rest are one tap away
async function scoreRoster() {
  const meta = await P.loadCore('./model/');
  const typical = { ...TYPICAL_PHOTO, ...(meta.typical_photo && typeof meta.typical_photo === 'object' ? meta.typical_photo : {}) };
  const { clip_ridge: clipRidge, ...stats } = typical;
  const vecs = ROSTER.map((r) => P.vector(r.listing, r.listing.PhotoAmt > 0 ? { stats, clipRidge } : null));
  const scores = await P.score(vecs);
  return ROSTER.map((r, i) => { const o = P.outcome(scores[i]), q = r.listing.Quantity;
    const days = Math.min(100, Math.max(1, Math.round(o.minDays))), daily = r.costPerPet * q;
    return { ...r, score: scores[i], pNot100: o.pNot100, days, daily, weight: o.pNot100 * daily * days }; });
}

// ---------- rendering ----------
const SVGNS = 'http://www.w3.org/2000/svg';
const COAT = { 1: '#3b3b3b', 2: '#8a5a3b', 3: '#d9a441', 4: '#e8cf6a', 5: '#efe0c2', 6: '#9aa0a6', 7: '#f4f1ea' };
function el(tag, attrs, parent) { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); parent?.append(e); return e; }
// A simple drawn face: pointed ears for a cat, floppy ears for a dog, coloured by the listing's main colour.
function avatar(p) {
  const L = p.listing, fur = COAT[L.Color1] || '#bbb', spot = COAT[L.Color2] || fur, ink = L.Color1 === 1 ? '#f4f1ea' : '#22302f';
  const s = el('svg', { viewBox: '0 0 64 64', width: 56, height: 56, 'aria-hidden': 'true', class: 'avatar' });
  el('circle', { cx: 32, cy: 32, r: 31, fill: '#e3f1ef' }, s);
  if (L.Type === 2) { el('path', { d: 'M14 26 L18 8 L28 20 Z', fill: fur, stroke: '#22302f', 'stroke-width': 1.2 }, s); el('path', { d: 'M50 26 L46 8 L36 20 Z', fill: spot, stroke: '#22302f', 'stroke-width': 1.2 }, s); }
  el('ellipse', { cx: 32, cy: 36, rx: 18, ry: 16, fill: fur, stroke: '#22302f', 'stroke-width': 1.2 }, s);
  if (L.Type === 1) { el('ellipse', { cx: 14, cy: 32, rx: 6, ry: 11, fill: spot, stroke: '#22302f', 'stroke-width': 1.2 }, s); el('ellipse', { cx: 50, cy: 32, rx: 6, ry: 11, fill: spot, stroke: '#22302f', 'stroke-width': 1.2 }, s); }
  el('circle', { cx: 25, cy: 33, r: 2.4, fill: ink }, s); el('circle', { cx: 39, cy: 33, r: 2.4, fill: ink }, s);
  el('ellipse', { cx: 32, cy: 41, rx: 3, ry: 2.2, fill: L.Type === 1 ? ink : '#d98b8b' }, s);
  if (L.Quantity > 1) { const b = el('g', {}, s); el('circle', { cx: 52, cy: 52, r: 10, fill: '#1f6f6b' }, b); const t = el('text', { x: 52, y: 56, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: '#fff' }, b); t.textContent = `×${L.Quantity}`; }
  return s;
}
function describe(p) {
  const L = p.listing, kind = L.Type === 1 ? 'dog' : 'cat', age = L.Age < 12 ? `${L.Age} month${L.Age === 1 ? '' : 's'}` : `${Math.round(L.Age / 12)} year${Math.round(L.Age / 12) === 1 ? '' : 's'}`;
  return L.Quantity > 1 ? `${L.Quantity} ${kind}s, ${age}` : `${kind}, ${age}`;
}
function render() {
  const b = parseBudget($('#budget').value);
  $('#budgetMsg').hidden = b.ok; $('#budgetMsg').textContent = b.ok ? '' : b.msg; $('#budgetMsg').className = `msg ${b.ok ? '' : 'error'}`;
  $('#budget').setAttribute('aria-invalid', String(!b.ok));
  if (!b.ok || !pets.length) { $('#compare').classList.add('stale'); $('#rosterCard').classList.toggle('stale', !b.ok); enableGive(false); return; }
  const need = needSplit(b.sen, pets.map((p) => p.weight)), equal = equalSplit(b.sen, pets.length);
  plan = { sen: b.sen, need, equal, needShare: longStayShare(need, pets), equalShare: longStayShare(equal, pets) };
  $('#compare').classList.remove('stale'); $('#rosterCard').classList.remove('stale');
  $('#needShare').textContent = pct(plan.needShare); $('#equalShare').textContent = pct(plan.equalShare);
  $('#needRange').textContent = `${rm(Math.min(...need))} to ${rm(Math.max(...need))} per listing`;
  $('#equalRange').textContent = `${rm(equal[0])} per listing`;
  const view = $('input[name=view]:checked').value, alloc = view === 'need' ? need : equal;
  const order = pets.map((_, i) => i).sort((x, y) => alloc[y] - alloc[x] || pets[y].weight - pets[x].weight);
  const shown = showAll ? order : order.slice(0, SHORT_LIST);
  $('#showAll').textContent = showAll ? `Show the top ${SHORT_LIST} only` : `Show all ${order.length} listings`; $('#showAll').setAttribute('aria-expanded', String(showAll));
  $('#roster').replaceChildren(...shown.map((i) => {
    const p = pets[i], li = document.createElement('li'); li.className = 'pet'; li.dataset.id = p.id;
    li.append(avatar(p));
    const info = document.createElement('div'); info.className = 'pet-info';
    const h = document.createElement('p'); h.className = 'pet-name'; h.textContent = `${p.listing.Name} `; const sm = document.createElement('small'); sm.textContent = describe(p); h.append(sm);
    const facts = document.createElement('p'); facts.className = 'pet-facts small';
    facts.textContent = `${pct(p.pNot100)} chance still waiting at 100 days · at least ~${p.days} days in care · ${money(p.daily)} a day${p.listing.Quantity > 1 ? ` for ${p.listing.Quantity}` : ''}`;
    info.append(h, facts);
    const amt = document.createElement('p'); amt.className = 'pet-amt'; amt.textContent = rm(alloc[i]);
    const other = document.createElement('small'); other.textContent = view === 'need' ? `equal: ${rm(equal[i])}` : `by need: ${rm(need[i])}`; amt.append(other);
    li.append(info, amt); return li;
  }));
  const csv = ['listing,name,species,quantity,chance_waiting_100_days,expected_days_lower_bound,daily_cost_rm,need_split_rm,equal_split_rm',
    ...pets.map((p, i) => [p.id, p.listing.Name, p.listing.Type === 1 ? 'dog' : 'cat', p.listing.Quantity, p.pNot100.toFixed(3), p.days, p.daily, (need[i] / 100).toFixed(2), (equal[i] / 100).toFixed(2)].join(','))].join('\n');
  $('#csvLink').href = `data:text/csv;charset=utf-8,${encodeURIComponent(`# SYNTHETIC pets, HomeSooner sponsor pool demo. Budget RM ${(b.sen / 100).toFixed(2)}.\n${csv}\n`)}`;
  enableGive(true); updateCheckout();
}
function enableGive(on) {
  $('#simOpen').disabled = !on;
  if (!on && !$('#checkout').hidden) closeCheckout();
}

// ---------- simulated checkout (the campaign page's pattern and wording) ----------
function closeCheckout() {
  payToken++; busy = false;   // a test payment still "processing" is abandoned, so no stale receipt appears later
  $('#checkout').hidden = true; $('#processing').hidden = true; $('#result').hidden = true;
  $('#simOpen').hidden = false; $('#simOpen').setAttribute('aria-expanded', 'false');
}
function openCheckout() {
  if (!plan || !parseBudget($('#budget').value).ok) { $('#budget').focus(); return; }
  $('#result').hidden = true; $('#checkout').hidden = false; $('#simOpen').hidden = true; $('#simOpen').setAttribute('aria-expanded', 'true');
  $('#hpField').value = ''; selectTab(method, false); updateCheckout(); $(`#tab-${method}`).focus();
}
function selectTab(name, focus = true) {
  method = name;
  for (const k of Object.keys(RAILS)) {
    const on = k === name, tab = $(`#tab-${k}`);
    tab.setAttribute('aria-selected', String(on)); tab.tabIndex = on ? 0 : -1; $(`#panel-${k}`).hidden = !on;
    if (on && focus) tab.focus();
  }
  updateCheckout();
}
const feeFor = (sen) => Math.min(sen, RAILS[method].fixed);
function updateCheckout() {
  if (!plan || $('#checkout').hidden) return;
  const fee = feeFor(plan.sen);
  $('#coGift').textContent = rm(plan.sen);
  $('#feeLine').textContent = `Fee (${RAILS[method].fee}): ${rm(fee)}. The pool would receive ${rm(plan.sen - fee)}.`;
  $('#payBtn').textContent = `Pay ${rm(plan.sen)} (SIMULATED)`; $('#payBtn').disabled = busy;
}
function newRef() {
  const a = new Uint8Array(8); crypto.getRandomValues(a);
  return `SIM-${Array.from(a, (x) => '23456789ABCDEFGHJKLMNPQRSTUVWXYZ'[x % 32]).join('')}`;
}
async function pay(e) {
  e.preventDefault();
  if (busy || !plan) return;
  const outcome = method === 'fpx' ? $('#fpxBank').value : $('input[name=duitnowOutcome]:checked').value;
  const p = plan, paidWith = method, trapped = $('#hpField').value !== '';
  const token = ++payToken;
  busy = true; $('#checkout').hidden = true; $('#processing').hidden = false;
  await new Promise((res) => setTimeout(res, PROCESS_MS));
  if (token !== payToken) return;                  // the checkout was closed meanwhile
  if (plan !== p) { closeCheckout(); return; }      // the budget changed meanwhile: no receipt for the old amount
  busy = false; $('#processing').hidden = true;
  if (trapped) return showResult('no', 'Test payment blocked', 'A hidden field that people never see was filled in, which is what simple bots do, so this payment was dropped before it reached a bank.',
    'SIMULATED. A real gateway adds bot checks like this hidden trap field.');
  if (outcome !== 'approve') return showResult('no', 'Test payment declined', `${paidWith === 'fpx' ? 'Test Bank B answered “not enough funds”.' : 'The test banking app declined the payment.'} Nothing was charged.`,
    'SIMULATED. A real gateway would let you try again or pick another method.');
  // The fee comes off the pool, and the pool is split by the same rule.
  const fee = feeFor(p.sen), net = p.sen - fee, alloc = needSplit(net, pets.map((x) => x.weight)), share = longStayShare(alloc, pets);
  const top = pets.map((x, i) => [alloc[i], x]).sort((a, b) => b[0] - a[0]);
  const rows = [['Reference', newRef()], ['Date', new Date().toLocaleString('en-MY', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })],
    ['Paid with', RAILS[paidWith].via], ['Sponsorship', rm(p.sen)], ['Payment fee', `− ${rm(fee)}`], [`Fee basis: ${RAILS[paidWith].fee}`], ['Split across the pets', rm(net), 'total'],
    ...top.slice(0, 3).map(([a, x]) => [`${x.listing.Name} (${pct(x.pNot100)} still waiting at 100 days)`, rm(a)]),
    [`… and ${top.length - 3} more listings, smallest ${rm(top.at(-1)[0])}`]];
  const head = $('#receiptHead'); head.hidden = false;
  head.textContent = `${pct(share)} of your RM goes to pets predicted to wait 100+ days (split equally: ${pct(longStayShare(equalSplit(net, pets.length), pets))}).`;
  showResult('ok', 'Test payment approved', `If this were real, ${rm(net)} would be split across ${pets.length} made-up listings by need, and every listing gets at least ${rm(Math.min(...alloc))}.`,
    'SIMULATED receipt: no money moved and nothing was sent anywhere. “Predicted to wait 100+ days” is the model’s calibrated chance, not a promise about any one pet.', rows);
}
function showResult(kind, title, msg, note, rows) {
  const box = $('#result'), dl = $('#receipt');
  if (!rows) $('#receiptHead').hidden = true;
  box.className = `result ${kind}`; box.hidden = false; $('#resultTitle').textContent = title; $('#resultMsg').textContent = msg; $('#resultNote').textContent = note;
  dl.hidden = !rows; dl.replaceChildren();
  for (const [k, v, cls] of rows || []) {
    const dt = document.createElement('dt'); dt.textContent = k;
    if (v === undefined) { dt.className = 'wide'; dl.append(dt); continue; }
    const dd = document.createElement('dd'); dd.textContent = v; if (cls) { dt.className = cls; dd.className = cls; } dl.append(dt, dd);
  }
  $('#resultTitle').focus();
}

// ---------- wiring ----------
$('#budgetForm').addEventListener('submit', (e) => { e.preventDefault(); render(); });
$('#budget').addEventListener('input', () => { if (!$('#checkout').hidden || !$('#result').hidden || !$('#processing').hidden) closeCheckout(); render(); });
$$('input[name=view]').forEach((r) => r.addEventListener('change', render));
$('#showAll').onclick = () => { showAll = !showAll; render(); };
$('#simOpen').onclick = openCheckout;
$('#simCancel').onclick = () => { closeCheckout(); $('#simOpen').focus(); };
$('#resultClose').onclick = () => { closeCheckout(); $('#simOpen').focus(); };
$('#again').onclick = openCheckout;
$('#checkout').addEventListener('submit', pay);
$$('[role=tab]').forEach((t) => {
  t.onclick = () => selectTab(t.id.slice(4));
  t.onkeydown = (e) => { const keys = Object.keys(RAILS), i = keys.indexOf(method);
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); selectTab(keys[(i + (e.key === 'ArrowRight' ? 1 : keys.length - 1)) % keys.length]); } };
});

scoreRoster().then((p) => {
  pets = p; $('#loading').hidden = true; $('#compare').hidden = false; $('#shareHow').hidden = false; $('#rosterCard').hidden = false; $('#giveCard').hidden = false;
  render(); document.documentElement.dataset.ready = '1';
}).catch((e) => { $('#loading').textContent = `Could not load the model: ${e.message}`; document.documentElement.dataset.ready = 'error'; });
