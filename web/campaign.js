// Campaign page. Reads one pet's campaign from the address (the part after "#"), shows the goal and the
// rescuer's own donation link, and runs a SIMULATED checkout. The page makes no network requests: the state is
// checked on the device, and test donations are kept in this browser's localStorage only.
import { readCampaign, writeCampaign, encodeCampaign, money, RAISED_MAX, RAISED_X } from './campaign-state.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const rm = (sen) => `RM ${(sen / 100).toLocaleString('en-MY', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const upFirst = (t) => t.charAt(0).toUpperCase() + t.slice(1);

// ---------- simulated gateway: rules and fees ----------
// Each rule is labelled on the page as what a real gateway would do. Amounts are whole sen.
const SIM = { MIN_SEN: 100, MAX_SEN: 100000, TIP_SEN: 200, DECLINES: 3, WINDOW_MS: 60000, PROCESS_MS: 1200, KEEP: 50 };
// Fee per payment: [thousandths of the amount, fixed sen]. The same published prices as src/funds_model.py.
const RAILS = {
  duitnow: { name: 'DuitNow QR', fee: 'DuitNow transfer: free for consumers', milli: 0, fixed: 0 },
  fpx: { name: 'FPX online banking', fee: 'FPX via toyyibPay: RM 1.00 per payment', milli: 0, fixed: 100 },
  card: { name: 'Card', fee: 'card, priced as PayPal Malaysia: 3.90% + RM 2.00', milli: 39, fixed: 200 },
};
const TEST_CARDS = { '4242424242424242': 'approve', '4000000000000002': 'decline' };
// The percentage is rounded half up. The fixed part is charged once and falls on the gift to the rescuer, so
// adding RM 2 for PetFinder.my never costs the rescuer more. A fee cannot exceed the gift it is taken from.
export function fees(method, giftSen, tipSen = 0) {
  const r = RAILS[method], part = (sen) => Math.floor((sen * r.milli + 500) / 1000);
  const fee = Math.min(giftSen, part(giftSen) + r.fixed), tipFee = Math.min(tipSen, part(tipSen));
  return { fee, net: giftSen - fee, tipFee, tipNet: tipSen - tipFee, total: giftSen + tipSen };
}

// ---------- storage: this device only, and never trusted ----------
const mem = {};
const store = {
  get(k) { try { const v = localStorage.getItem(k); return v === null ? mem[k] : JSON.parse(v); } catch { return mem[k]; } },
  set(k, v) { mem[k] = v; try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* storage blocked: this visit only */ } },
};
const DECLINES_KEY = 'hs-sim-v1:declines';
function simGifts() {   // test donations for this campaign; anything malformed is dropped
  const v = store.get(C.key);
  return Array.isArray(v) ? v.filter((g) => g && Number.isInteger(g.gift) && g.gift >= SIM.MIN_SEN && g.gift <= SIM.MAX_SEN
    && typeof g.ref === 'string' && Object.hasOwn(RAILS, g.method) && Number.isFinite(g.at)).slice(-SIM.KEEP) : [];
}
function declineState(now = Date.now()) {
  const v = store.get(DECLINES_KEY) || {};
  const at = Array.isArray(v.at) ? v.at.filter((t) => Number.isFinite(t) && t <= now && now - t < SIM.WINDOW_MS) : [];
  const until = Number.isFinite(v.until) && v.until > now && v.until - now <= SIM.WINDOW_MS ? v.until : 0;
  return { at, until };
}
const pausedFor = (now = Date.now()) => Math.max(0, declineState(now).until - now);
function recordDecline() {   // the third decline inside the window pauses checkout for the length of the window
  const now = Date.now(), d = declineState(now);
  d.at.push(now);
  if (d.at.length >= SIM.DECLINES) { d.until = now + SIM.WINDOW_MS; d.at = []; }
  store.set(DECLINES_KEY, d);
  return d.until > now;
}

// ---------- the campaign ----------
let C = null;            // { state, link, key } for the campaign on screen
let method = 'duitnow', busy = false, pauseTick = null, notice = '';
const fmtDate = (iso) => new Date(`${iso}T00:00:00Z`).toLocaleDateString('en-MY', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const fmtTime = (ms) => new Date(ms).toLocaleString('en-MY', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
function words(s) {
  const many = s.qty > 1, kind = many ? `${s.qty} rescue ${s.species}s` : `rescue ${s.species}`;
  const short = s.name || (many ? `these ${kind}` : `this ${kind}`);
  return { many, kind, short, Short: upFirst(short) };
}

function render() {
  const r = readCampaign(location.hash);
  clearInterval(pauseTick); pauseTick = null; busy = false;
  $('#errorView').hidden = r.ok; $('#campaignView').hidden = !r.ok;
  if (!r.ok) {
    C = null;
    $('#errorTitle').textContent = r.code === 'empty' ? 'No campaign to show yet' : 'This campaign link can’t be shown';
    $('#errorMsg').textContent = r.msg; document.title = 'HomeSooner campaign page';
    return;
  }
  const s = r.state, w = words(s);
  C = { state: s, link: r.link, key: `hs-sim-v1:${s.listingId}:${s.created}:${s.goal}` };
  document.title = `${s.adopted ? `${w.Short}: adopted` : `Help ${w.short}`} · HomeSooner campaign`;
  $('#demoFlag').hidden = !s.demo;
  $('#closedFlag').hidden = !s.adopted; $('#closedFlag').textContent = 'Adopted. This campaign is closed.';
  $('#speciesIcon').textContent = s.species === 'dog' ? '🐶' : '🐱';
  $('#petTitle').textContent = s.adopted ? `${w.Short} ${w.many && !s.name ? 'have' : 'has'} been adopted. Thank you!` : `Help care for ${w.short}`;
  const intro = s.name ? (w.many ? `${s.name} is a listing of ${w.kind} waiting for homes.` : `${s.name} is a ${w.kind} waiting for a home.`)
    : (w.many ? `These ${w.kind} are waiting for homes.` : `This ${w.kind} is waiting for a home.`);
  $('#petLead').textContent = s.adopted ? 'Thank you to everyone who shared and gave. Please don’t send more money for this campaign.'
    : `${intro} Similar listings have stayed in care for at least ${s.days} days, so the rescuer is asking for help with food and vet care.`;
  const lines = [`${s.days} days × ${money(s.dailyCost)} a day${w.many ? ` × ${s.qty} pets` : ''} = ${money(s.goal - s.vet)} for food and routine care`];
  if (s.vet) lines.push(`One-off vet bill: ${money(s.vet)}${s.vetNote ? ` (${s.vetNote})` : ''}`);
  $('#goalLines').replaceChildren(...lines.map((t) => { const li = document.createElement('li'); li.textContent = t; return li; }));
  $('#giveCard').hidden = s.adopted;
  $('#listingId').textContent = s.listingId;
  renderPresets(); renderGive(); closeCheckout(); renderProgress(); renderShare();
  $('#upRaised').value = s.raised ? String(s.raised) : ''; $('#upAdopted').checked = s.adopted; showMsg('#upMsg', '');
  showMsg('#shareMsg', notice, 'ok'); notice = '';
}

function renderProgress() {
  const s = C.state, gifts = simGifts(), simSen = gifts.reduce((a, g) => a + g.gift, 0), realSen = Math.round(s.raised * 100), goalSen = Math.round(s.goal * 100);
  const total = realSen + simSen, realPct = Math.min(100, (realSen / goalSen) * 100), simPct = Math.min(100 - realPct, (simSen / goalSen) * 100);
  $('#barReal').style.width = `${realPct}%`; $('#barSim').style.width = `${simPct}%`;
  $('#raisedNow').textContent = money(total / 100); $('#goalAmt').textContent = money(s.goal); $('#goalReached').hidden = total < goalSen;
  const bar = $('#bar'); bar.setAttribute('aria-valuemax', String(s.goal)); bar.setAttribute('aria-valuenow', String(Math.min(total, goalSen) / 100));
  bar.setAttribute('aria-valuetext', `${money(total / 100)} of ${money(s.goal)}`);
  const parts = [realSen ? `${money(s.raised)} reported by the rescuer on ${fmtDate(s.created)} (not verified)` : `Nothing reported by the rescuer yet (${fmtDate(s.created)})`];
  if (simSen) parts.push(`${rm(simSen)} from test donations on this device only (SIMULATED, no money moved)`);
  $('#raisedSplit').textContent = `${parts.join(' · ')}.`;
  $('#simLog').hidden = !gifts.length;
  $('#simList').replaceChildren(...gifts.slice().reverse().map((g) => { const li = document.createElement('li');
    li.textContent = `${rm(g.gift)} · ${RAILS[g.method].name} · ${g.ref.slice(0, 16)} · ${fmtTime(g.at)}`; return li; }));
}

// Presets tied to the rescuer's own daily cost: one day, one week, one month of care.
function renderPresets() {
  const s = C.state;
  let unit = s.dailyCost * s.qty, of = (t) => (s.qty > 1 ? `${t} of care for all ${s.qty} pets` : `${t} of ${s.name || `this ${s.species}`}’s care`);
  if (unit * 100 > SIM.MAX_SEN) { unit = s.dailyCost; of = (t) => `${t} of care for one pet`; }
  const list = [[1, 'one day'], [7, 'one week'], [30, 'one month']].map(([n, t]) => ({ sen: Math.round(unit * n * 100), text: of(t) }))
    .filter((p) => p.sen >= SIM.MIN_SEN && p.sen <= SIM.MAX_SEN);
  $('#presetList').replaceChildren(...list.map((p, i) => {
    const l = document.createElement('label'), inp = document.createElement('input'), b = document.createElement('b'), sp = document.createElement('span');
    inp.type = 'radio'; inp.name = 'preset'; inp.value = String(p.sen); inp.checked = i === 0;
    b.textContent = money(p.sen / 100); sp.textContent = `= ${p.text}`; l.append(inp, b, sp); return l;
  }));
  $('#amount').value = ''; showMsg('#amountMsg', '');
}
function amount() {
  const raw = $('#amount').value.trim().replace(/^rm\s*/i, '').replace(/,/g, '');
  if (raw === '') { const p = $('input[name=preset]:checked'); return p ? { ok: true, sen: Number(p.value) } : { ok: false, msg: 'Choose an amount above, or type one.' }; }
  if (!/^\d{1,7}(\.\d{1,2})?$/.test(raw)) return { ok: false, msg: 'Type the amount in ringgit, like 25 or 25.50.' };
  const sen = Math.round(Number(raw) * 100);
  if (sen < SIM.MIN_SEN || sen > SIM.MAX_SEN) return { ok: false, msg: 'Test donations run from RM 1 to RM 1,000. A real gateway also limits each payment.' };
  return { ok: true, sen };
}
function showMsg(sel, text, kind = 'error') { const el = $(sel); el.hidden = !text; el.textContent = text || ''; el.className = `msg ${kind}`; }
function checkAmount() { const a = amount(); showMsg('#amountMsg', a.ok ? '' : a.msg); $('#amount').setAttribute('aria-invalid', String(!a.ok && $('#amount').value.trim() !== '')); return a; }

// The real way to give: the rescuer's own link, shown only because it passed the same checks as in the app.
function renderGive() {
  const { state: s, link } = C, web = link.level === 'rail' || link.level === 'unknown', direct = link.level === 'duitnow' || link.level === 'phone';
  $('#giveWeb').hidden = !web; $('#giveDirect').hidden = !direct; $('#noLink').hidden = web || direct;
  if (web) {
    const unknown = link.level === 'unknown';
    $('#giveHost').textContent = link.site.toUpperCase(); $('#giveAddr').textContent = link.value;
    $('#unknownNote').hidden = !unknown; $('#trustRow').hidden = !unknown; $('#trustBox').checked = false;
    $('#trustText').textContent = `I have checked listing ID ${s.listingId} on PetFinder.my and I trust ${link.site}.`;
    enableGive(!unknown);
  } else enableGive(false);
  if (direct) {
    $('#directLabel').textContent = link.level === 'duitnow' ? 'Pay the rescuer with this DuitNow ID' : 'Pay the rescuer by DuitNow to this phone number';
    $('#directId').textContent = link.level === 'duitnow' ? link.value.replace(/^DuitNow\s+/, '') : link.value;
  }
}
function enableGive(on) {
  const a = $('#giveLink');
  if (on) { a.href = C.link.value; a.removeAttribute('aria-disabled'); } else { a.removeAttribute('href'); a.setAttribute('aria-disabled', 'true'); }
}

// ---------- simulated checkout ----------
function closeCheckout() {
  $('#checkout').hidden = true; $('#processing').hidden = true; $('#result').hidden = true;
  $('#simOpen').hidden = false; $('#simOpen').setAttribute('aria-expanded', 'false');
}
function openCheckout() {
  if (!checkAmount().ok) { $('#amount').focus(); return; }
  $('#result').hidden = true; $('#checkout').hidden = false; $('#simOpen').hidden = true; $('#simOpen').setAttribute('aria-expanded', 'true');
  $('#hpField').value = ''; showMsg('#cardMsg', '');
  selectTab(method, false); updateCheckout(); watchPause();
  $(`#tab-${method}`).focus();
}
function selectTab(name, focus = true) {
  method = name;
  for (const k of Object.keys(RAILS)) {
    const on = k === name, tab = $(`#tab-${k}`);
    tab.setAttribute('aria-selected', String(on)); tab.tabIndex = on ? 0 : -1; $(`#panel-${k}`).hidden = !on;
    if (on && focus) tab.focus();
  }
  if (name === 'duitnow') drawSimQr();
  updateCheckout();
}
function updateCheckout() {
  if (!C || $('#checkout').hidden) return;
  const a = amount(), tip = $('#tip').checked ? SIM.TIP_SEN : 0, left = pausedFor();
  $('#coGift').textContent = a.ok ? rm(a.sen) : '–';
  if (a.ok) {
    const f = fees(method, a.sen, tip);
    $('#feeLine').textContent = `Fee (${RAILS[method].fee}): ${rm(f.fee + f.tipFee)}. The rescuer would receive ${rm(f.net)}${tip ? ` and PetFinder.my ${rm(f.tipNet)}` : ''}.`
      + (f.net === 0 ? ' With this method the fixed fee uses up a gift this small.' : '');
    $('#payBtn').textContent = `Pay ${rm(f.total)} (SIMULATED)`;
  } else { $('#feeLine').textContent = ''; $('#payBtn').textContent = 'Pay (SIMULATED)'; }
  $('#payBtn').disabled = busy || left > 0;
  $('#pauseMsg').hidden = left <= 0;   // the alert text is set once; only the countdown changes each second
  if (left > 0) {
    const text = 'Checkout is paused: three test payments were declined within a minute. A real gateway pauses like this to stop thieves testing stolen cards.';
    if ($('#pauseText').textContent !== text) $('#pauseText').textContent = text;
    $('#pauseLeft').textContent = `Try again in ${Math.ceil(left / 1000)} s.`;
  } else $('#pauseText').textContent = '';
}
function watchPause() {   // counts the pause down, then lets checkout continue
  clearInterval(pauseTick); pauseTick = null;
  if (pausedFor() <= 0) return;
  pauseTick = setInterval(() => { if (pausedFor() <= 0) { clearInterval(pauseTick); pauseTick = null; } updateCheckout(); }, 1000);
}
const luhn = (d) => { let sum = 0; for (let i = 0; i < d.length; i++) { let n = Number(d[d.length - 1 - i]); if (i % 2) { n *= 2; if (n > 9) n -= 9; } sum += n; } return sum % 10 === 0; };
const cardDigits = () => $('#cardNumber').value.replace(/[\s-]/g, '');
// What the chosen test method answers: { ok, result: 'approve' | 'decline', via, reason } or { ok: false, msg }.
function testOutcome() {
  if (method === 'duitnow') {
    const v = $('input[name=duitnowOutcome]:checked').value;
    return { ok: true, result: v, via: 'DuitNow QR (test banking app)', reason: 'The test banking app declined the payment.' };
  }
  if (method === 'fpx') {
    const v = $('#fpxBank').value, bank = { approve: 'A', funds: 'B', timeout: 'C' }[v];
    return { ok: true, result: v === 'approve' ? 'approve' : 'decline', via: `FPX online banking (Test Bank ${bank})`,
      reason: v === 'funds' ? 'Test Bank B answered “not enough funds”.' : 'Test Bank C did not answer in time.' };
  }
  const d = cardDigits(), exp = $('#cardExpiry').value.trim().match(/^(0[1-9]|1[0-2])\s*\/\s*(\d\d)$/), now = new Date();
  if (!Object.hasOwn(TEST_CARDS, d)) return { ok: false, msg: 'Use one of the two test cards above. This demo never accepts a real card number.' };
  if (!exp || 2000 + Number(exp[2]) < now.getFullYear() || (2000 + Number(exp[2]) === now.getFullYear() && Number(exp[1]) < now.getMonth() + 1)) return { ok: false, msg: 'Enter any future expiry date as MM/YY, for example 12/30.' };
  if (!/^\d{3,4}$/.test($('#cardCvc').value.trim())) return { ok: false, msg: 'Enter any 3 digits as the security code.' };
  return { ok: true, result: TEST_CARDS[d], via: `Card (test card ending ${d.slice(-4)})`, reason: `The test card ending ${d.slice(-4)} was declined by its bank.` };
}
function newRef() {
  const a = new Uint8Array(8);
  if (self.crypto?.getRandomValues) crypto.getRandomValues(a); else a.forEach((_, i) => { a[i] = Math.floor(Math.random() * 256); });
  return `SIM-${Array.from(a, (b) => '23456789ABCDEFGHJKLMNPQRSTUVWXYZ'[b % 32]).join('')}`;
}
async function pay(e) {
  e.preventDefault();
  if (busy || !C) return;
  if (pausedFor() > 0) { updateCheckout(); return; }
  const a = checkAmount(); if (!a.ok) { $('#amount').focus(); return; }
  const out = testOutcome(); showMsg('#cardMsg', out.ok ? '' : out.msg); if (!out.ok) return;
  const campaign = C, tip = $('#tip').checked ? SIM.TIP_SEN : 0, trapped = $('#hpField').value !== '', paidWith = method;
  busy = true; $('#checkout').hidden = true; $('#processing').hidden = false;
  await new Promise((res) => setTimeout(res, SIM.PROCESS_MS));
  if (C !== campaign) return;           // the address changed while the test payment was "processing"
  busy = false; $('#processing').hidden = true;
  if (trapped) return showResult('no', 'Test payment blocked', 'A hidden field that people never see was filled in, which is what simple bots do, so this payment was dropped before it reached a bank.',
    'SIMULATED. A real gateway adds bot checks like this hidden trap field.');
  if (out.result !== 'approve') {
    const paused = recordDecline();
    return showResult('no', 'Test payment declined', `${out.reason} Nothing was charged.`,
      paused ? 'SIMULATED. That was the third decline within a minute, so checkout is now paused for 60 seconds. A real gateway does this to stop thieves testing stolen cards.'
        : 'SIMULATED. A real gateway would let you try again or pick another method.');
  }
  const f = fees(paidWith, a.sen, tip), gift = { ref: newRef(), at: Date.now(), method: paidWith, gift: a.sen, tip, fee: f.fee, net: f.net };
  store.set(C.key, [...simGifts(), gift].slice(-SIM.KEEP));
  renderProgress();
  const rows = [['Reference', gift.ref], ['Date', fmtTime(gift.at)], ['Paid with', out.via], ['Gift to the rescuer', rm(a.sen)], ['Payment fee', `− ${rm(f.fee)}`],
    [`Fee basis: ${RAILS[paidWith].fee}`], ['Rescuer would receive', rm(f.net), 'total']];
  if (tip) rows.push(['Gift to PetFinder.my', rm(tip)], ['Fee on that gift', `− ${rm(f.tipFee)}`], ['PetFinder.my would receive', rm(f.tipNet), 'total']);
  rows.push(['Charged to you', rm(f.total), 'total']);
  showResult('ok', 'Test payment approved', `If this were real, the rescuer would receive ${rm(f.net)} for ${words(C.state).short}.`,
    'SIMULATED receipt: no money moved and nothing was sent anywhere. The progress bar counts this test gift on this device only.'
    + (C.link.ok ? ' To really help, use the rescuer’s link above.' : ''), rows);
}
function showResult(kind, title, msg, note, rows) {
  const box = $('#result'), dl = $('#receipt');
  box.className = `result ${kind}`; box.hidden = false; $('#resultTitle').textContent = title; $('#resultMsg').textContent = msg; $('#resultNote').textContent = note;
  dl.hidden = !rows; dl.replaceChildren();
  for (const [k, v, cls] of rows || []) {
    const dt = document.createElement('dt'); dt.textContent = k;
    if (v === undefined) { dt.className = 'wide'; dl.append(dt); continue; }
    const dd = document.createElement('dd'); dd.textContent = v; if (cls) { dt.className = cls; dd.className = cls; } dl.append(dt, dd);
  }
  $('#resultTitle').focus();
}
// A dummy QR code with a stamp across it. It is not a DuitNow code and no banking app can pay it.
async function drawSimQr() {
  const c = $('#simQr'), x = c.getContext('2d'), W = c.width;
  x.fillStyle = '#fff'; x.fillRect(0, 0, W, W);
  try {
    const { default: qrcode } = await import('./vendor/qrcode-generator.mjs');
    const qr = qrcode(0, 'M'); qr.addData('SIMULATED - HomeSooner demo - not a DuitNow QR code - cannot be paid'); qr.make();
    const n = qr.getModuleCount(), cell = Math.floor(W / (n + 4)), off = Math.floor((W - cell * n) / 2);
    x.fillStyle = '#000';
    for (let r = 0; r < n; r++) for (let k = 0; k < n; k++) if (qr.isDark(r, k)) x.fillRect(off + k * cell, off + r * cell, cell, cell);
  } catch { /* the stamp below still says what this is */ }
  x.save(); x.translate(W / 2, W / 2); x.rotate(-0.3); x.fillStyle = '#3d2c00'; x.fillRect(-W, -22, 2 * W, 44);
  x.fillStyle = '#fff'; x.font = 'bold 22px system-ui, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText('SIMULATED', 0, 1); x.restore();
}

// ---------- sharing ----------
const SHARE = {
  en: { sp: { dog: 'dog', cat: 'cat' },
    ask: (v) => `${v.name ? `Help ${v.name} (${v.n > 1 ? `${v.n} rescue ${v.sp}s` : `a rescue ${v.sp}`})` : `Help ${v.n > 1 ? `these ${v.n} rescue ${v.sp}s` : `this rescue ${v.sp}`}`} waiting for a home. Goal: ${v.goal} for ${v.days} days of care. Check listing ID ${v.id} on PetFinder.my before you give.`,
    done: (v) => `${v.name || (v.n > 1 ? `These ${v.n} rescue ${v.sp}s` : `This rescue ${v.sp}`)} ${v.n > 1 ? 'have' : 'has'} been adopted. Thank you! This campaign is closed.` },
  ms: { sp: { dog: 'anjing', cat: 'kucing' },
    ask: (v) => `${v.name ? `Bantu ${v.name} (${v.n > 1 ? `${v.n} ekor ` : ''}${v.sp} yang diselamatkan) yang` : `Bantu ${v.n > 1 ? `${v.n} ekor ` : ''}${v.sp} yang diselamatkan ini, yang`} sedang menunggu rumah baharu. Sasaran: ${v.goal} untuk ${v.days} hari penjagaan. Semak ID ${v.id} di PetFinder.my sebelum menderma.`,
    done: (v) => `${v.name || `${upFirst(v.sp)} yang diselamatkan ini`} sudah mendapat rumah baharu. Terima kasih! Kempen ini sudah ditutup.` },
  zh: { sp: { dog: '狗狗', cat: '猫咪' },
    ask: (v) => `${v.name ? `请帮帮${v.name}（${v.n > 1 ? `${v.n} 只` : '一只'}正在等待新家的获救${v.sp}）` : `请帮帮这${v.n > 1 ? ` ${v.n} ` : ''}只正在等待新家的获救${v.sp}`}。目标：${v.goal}，用于 ${v.days} 天的照顾。捐款前请在 PetFinder.my 核对编号 ${v.id}。`,
    done: (v) => `${v.name || `这只获救的${v.sp}`}已经被领养了，谢谢大家！本次筹款已结束。` },
};
function shareMessage() {
  const s = C.state, T = SHARE[$('#shareLang').value] || SHARE.en;
  return T[s.adopted ? 'done' : 'ask']({ name: s.name, n: s.qty, sp: T.sp[s.species], goal: money(s.goal), days: s.days, id: s.listingId });
}
function renderShare() { $('#sharePreview').value = `${shareMessage()} ${location.href}`; }
async function copy(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch { /* blocked or unsupported: try the old way */ }
  const ta = document.createElement('textarea'); ta.value = text; ta.setAttribute('readonly', ''); ta.className = 'hp'; document.body.append(ta); ta.select();
  let ok = false; try { ok = document.execCommand('copy'); } catch { ok = false; }
  ta.remove(); return ok;
}
async function copyButton(btn, text) {
  const label = btn.dataset.label || (btn.dataset.label = btn.textContent), ok = await copy(text);
  btn.textContent = ok ? 'Copied ✓' : 'Copy it by hand'; setTimeout(() => { btn.textContent = label; }, 1800);
}

// ---------- events ----------
$('#presetList').addEventListener('change', () => { $('#amount').value = ''; checkAmount(); updateCheckout(); });
$('#amount').addEventListener('input', () => { if ($('#amount').value.trim() !== '') $$('input[name=preset]').forEach((p) => { p.checked = false; }); checkAmount(); updateCheckout(); });
$('#trustBox').addEventListener('change', (e) => enableGive(e.target.checked));
$('#copyId').onclick = (e) => copyButton(e.currentTarget, C.state.listingId);
$('#copyDirect').onclick = (e) => copyButton(e.currentTarget, $('#directId').textContent);
$('#simOpen').onclick = openCheckout;
$('#simCancel').onclick = () => { closeCheckout(); $('#simOpen').focus(); };
$('#resultClose').onclick = () => { closeCheckout(); $('#simOpen').focus(); };
$('#again').onclick = openCheckout;
$('#checkout').addEventListener('submit', pay);
$('#tip').addEventListener('change', updateCheckout);
const TABS = Object.keys(RAILS);
for (const k of TABS) {
  $(`#tab-${k}`).onclick = () => selectTab(k);
  $(`#tab-${k}`).onkeydown = (e) => {
    const i = TABS.indexOf(k), to = { ArrowRight: (i + 1) % TABS.length, ArrowLeft: (i + TABS.length - 1) % TABS.length, Home: 0, End: TABS.length - 1 }[e.key];
    if (to !== undefined) { e.preventDefault(); selectTab(TABS[to]); }
  };
}
$('#fillOk').onclick = () => { $('#cardNumber').value = '4242 4242 4242 4242'; $('#cardExpiry').value = '12/30'; $('#cardCvc').value = '123'; showMsg('#cardMsg', ''); };
$('#fillNo').onclick = () => { $('#cardNumber').value = '4000 0000 0000 0002'; $('#cardExpiry').value = '12/30'; $('#cardCvc').value = '123'; showMsg('#cardMsg', ''); };
$('#cardNumber').addEventListener('input', () => {   // anything that could be a real card is wiped at once
  const d = cardDigits();
  if (/^\d{13,19}$/.test(d) && luhn(d) && !Object.hasOwn(TEST_CARDS, d)) { $('#cardNumber').value = ''; showMsg('#cardMsg', 'That could be a real card number, so it was cleared. Use one of the two test cards above.'); }
});
$('#simReset').onclick = () => { store.set(C.key, []); renderProgress(); $('#simOpen').focus(); };
$('#shareLang').addEventListener('change', renderShare);
$('#shareBtn').onclick = async () => {
  const text = shareMessage(), url = location.href;
  if (navigator.share) {
    try { await navigator.share({ title: document.title, text, url }); return; } catch (e) { if (e?.name === 'AbortError') return; }
  }
  const ok = await copy(`${text} ${url}`);
  showMsg('#shareMsg', ok ? 'The message and link were copied. Paste them into WhatsApp, Facebook or Instagram.' : 'Select the message above and copy it.', 'ok');
};
$('#copyLink').onclick = (e) => copyButton(e.currentTarget, `${shareMessage()} ${location.href}`);
$('#upApply').onclick = () => {
  const raw = $('#upRaised').value.trim().replace(/^rm\s*/i, '').replace(/,/g, '');
  if (raw !== '' && !/^\d{1,7}(\.\d{1,2})?$/.test(raw)) return showMsg('#upMsg', 'Type the amount raised in ringgit, like 240 or 240.50.');
  const raised = raw === '' ? 0 : Number(raw);
  const cap = Math.min(RAISED_MAX, RAISED_X * C.state.goal);
  if (raised > cap) return showMsg('#upMsg', `The amount raised can be at most ${money(cap)} (${RAISED_X} times the goal).`);
  const next = encodeCampaign(writeCampaign({ ...C.state, raised, adopted: $('#upAdopted').checked }));
  if (`#${next}` === location.hash) return showMsg('#upMsg', 'Nothing changed, so the link is the same.', 'ok');
  notice = 'The link was updated. Share the new link so donors see the change.';
  location.hash = next;   // re-renders through the hashchange event
};
const exampleHash = () => encodeCampaign({ name: 'Momo', species: 'cat', days: 68, goal: 680, dailyCost: 10, link: '', listingId: 'DEMO-0001', raised: 240,
  created: new Date().toISOString().slice(0, 10), demo: 1 });
$('#showExample').onclick = () => { location.hash = exampleHash(); };
// "campaign.html#example" (the main page's link) opens the example directly
if (location.hash === '#example') history.replaceState(null, '', `#${exampleHash()}`);
window.addEventListener('hashchange', render);
render();
document.documentElement.dataset.ready = '1';
