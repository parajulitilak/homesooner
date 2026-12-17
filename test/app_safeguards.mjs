// Edge cases and abuse cases for the app: fund safeguards, link checks, photo handling, validation, lazy CLIP.
// Serve web/ (with a copy of the CLIP file at model/clip/vision_model_q4.onnx) and run:
//   HS_URL=http://127.0.0.1:8810/homesooner/ node test/app_safeguards.mjs
// Optional: JSQR=<path to jsQR.js from the npm package jsqr> also decodes the QR code on the card.
import { createRequire } from 'module'; const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const BASE = process.env.HS_URL || 'http://127.0.0.1:8810/homesooner/';
const HF = /huggingface\.co\/Xenova\/clip-vit-base-patch32/;
const browser = await chromium.launch(process.env.HTTPS_PROXY ? { proxy: { server: process.env.HTTPS_PROXY, bypass: '127.0.0.1,localhost' } } : {});
const results = [];
const ok = (cond, msg) => { if (!cond) throw new Error(msg); };
async function test(name, fn) {
  if (process.env.HS_ONLY && !new RegExp(process.env.HS_ONLY, 'i').test(name)) return;   // optional: run matching tests only
  const t0 = Date.now();
  try { await fn(); results.push(['PASS', name, `${((Date.now() - t0) / 1000).toFixed(1)} s`]); }
  catch (e) { results.push(['FAIL', name, e.message.split('\n')[0]]); }
  console.log(results.at(-1).join(' | '));
}
const idle = (p, timeout = 240000) => p.waitForFunction(() => document.documentElement.dataset.busy === '0', null, { timeout });
// The drawn test "photos" are not pets, so most tests switch the pet-photo gate off by serving one that accepts
// everything; the gate's own test passes gate: true and gets the real model/pet_gate.json.
const OPEN_GATE = JSON.stringify({ scale: 100, threshold: 0, species_ratio: 1e9, n_dog: 1, n_cat: 1, prompts: [], embeds: [new Array(512).fill(0), new Array(512).fill(0)] });
async function open({ local = true, init = null, route = null, ignore = null, gate = false, viewport = { width: 1280, height: 900 }, query = '' } = {}) {
  const ctx = await browser.newContext({ viewport }), page = await ctx.newPage(), errors = [], requests = [];
  if (!gate) await page.route(/model\/pet_gate\.json/, (r) => r.fulfill({ contentType: 'application/json', body: OPEN_GATE }));
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error' && !(ignore && ignore.test(m.text()))) errors.push(`console: ${m.text()}${m.location()?.url ? ` (${m.location().url})` : ''}`); });
  page.on('request', (r) => requests.push(r.url()));
  if (init) await page.addInitScript(init);
  if (route) await route(page);
  await page.goto(BASE + (local ? `?clip=local${query}` : query.replace(/^&/, '?')));
  await page.waitForSelector('#score:not([hidden])'); await idle(page);
  return { ctx, page, errors, requests };
}
// Synthetic JPEG "photos" drawn in the browser: a coloured background and a few soft shapes.
async function photos(page, specs) {
  const b64 = await page.evaluate(async (specs) => {
    const out = [];
    for (const s of specs) {
      const c = new OffscreenCanvas(s.w || 640, s.h || 480), x = c.getContext('2d');
      let seed = s.seed || 1; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
      x.fillStyle = s.bg; x.fillRect(0, 0, c.width, c.height);
      for (let i = 0; i < 6; i++) { x.fillStyle = `hsla(${Math.floor(rnd() * 360)},60%,${30 + rnd() * 50}%,.85)`; x.beginPath();
        x.ellipse(c.width * (0.25 + rnd() * 0.5), c.height * (0.25 + rnd() * 0.5), 30 + rnd() * 120, 30 + rnd() * 90, rnd() * 3, 0, 7); x.fill(); }
      const buf = new Uint8Array(await (await c.convertToBlob({ type: 'image/jpeg', quality: 0.9 })).arrayBuffer());
      let bin = ''; for (const v of buf) bin += String.fromCharCode(v); out.push(btoa(bin));
    }
    return out;
  }, specs);
  return specs.map((s, i) => ({ name: s.name || `IMG_${1000 + i}.jpg`, mimeType: 'image/jpeg', buffer: Buffer.from(b64[i], 'base64') }));
}
const view = (p) => p.evaluate(() => {
  const t = (s) => document.querySelector(s)?.textContent ?? null, vis = (s) => { const e = document.querySelector(s); return !!e && !e.hidden && e.offsetParent !== null; };
  return { strength: t('#strength'), pNot: t('#pNot'), fixes: [...document.querySelectorAll('#fixes li')].map((l) => l.innerText.replace(/\n/g, ' | ')), all: t('#allFixes'),
    cover: [...document.querySelectorAll('#coverRank figcaption')].map((f) => f.textContent), thumbs: document.querySelectorAll('.thumb').length,
    photoMsgs: [...document.querySelectorAll('#photoMsgs li')].map((l) => l.textContent), clip: t('#clipStatus'), pending: vis('#photoPending'),
    hint: t('#descHint'), goal: t('#goal'), fundMsg: t('#fundMsg'), makeDisabled: document.querySelector('#makeCard').disabled,
    costMsg: vis('#costMsg') ? t('#costMsg') : '', linkMsg: vis('#linkMsg') ? t('#linkMsg') : '', linkClass: document.querySelector('#linkMsg').className,
    idMsg: vis('#idMsg') ? t('#idMsg') : '', vetMsg: vis('#vetMsg') ? t('#vetMsg') : '', quiet: vis('#fundQuiet'), fundBody: vis('#fundBody'),
    ownRow: vis('#ownPageRow'), formError: vis('#formError') };
});
async function openFund(p) { if (await p.isVisible('#fundOpen')) await p.click('#fundOpen'); }
async function setFund(p, v) {
  await openFund(p);
  for (const [k, sel] of [['cost', '#dailyCost'], ['id', '#listingId'], ['link', '#donateLink'], ['vet', '#vetBill'], ['note', '#vetNote']]) if (k in v) await p.fill(sel, String(v[k]));
  if (v.own !== undefined) await p.setChecked('#ownPage', v.own);
  return view(p);
}
const noErrors = (errors) => ok(!errors.length, `page errors: ${errors.join(' // ')}`);

// ---------- fund safeguards (no photos, so CLIP is never downloaded) ----------
await test('lazy CLIP: no model download before the first photo', async () => {
  const { ctx, page, errors, requests } = await open();
  const v = await view(page);
  ok(!requests.some((u) => /vision_model_q4/.test(u)), 'CLIP was requested on page load');
  ok(/starts when you add/.test(v.clip), `status: ${v.clip}`);
  noErrors(errors); await ctx.close();
});

await test('daily cost: RM 1e9 is blocked, RM 31 warns, RM 100 passes', async () => {
  const { ctx, page, errors } = await open();
  let v = await setFund(page, { id: '123456', link: 'https://paypal.me/momorescue', cost: '1e9' });
  ok(v.makeDisabled, 'card enabled at RM 1e9/day'); ok(/most a HomeSooner card allows/.test(v.costMsg), `cost message: ${v.costMsg}`); ok(v.goal === '–', `goal shown: ${v.goal}`);
  for (const bad of ['0', '-10', '100.5', '5000']) { v = await setFund(page, { cost: bad }); ok(v.makeDisabled && v.costMsg, `RM ${bad}/day not blocked`); }
  v = await setFund(page, { cost: '31' }); ok(!v.makeDisabled && /high for daily care/.test(v.costMsg), `RM 31: ${v.costMsg} disabled=${v.makeDisabled}`);
  v = await setFund(page, { cost: '100' }); ok(!v.makeDisabled, 'RM 100 blocked');
  const days = Number(v.goal.match(/~(\d+) days/)[1]), goal = Number(v.goal.match(/suggested goal RM ([\d,]+)/)[1].replace(/,/g, ''));
  ok(days <= 100 && goal === Math.round((days * 100) / 10) * 10, `goal ${goal} for ${days} days at RM 100`);
  noErrors(errors); await ctx.close();
});

await test('goal = days x cost x pets; vet bill capped at RM 5,000 and needs a reason', async () => {
  const { ctx, page, errors } = await open();
  await page.fill('[name=Quantity]', '3'); await idle(page);
  let v = await setFund(page, { id: '123456', link: 'https://paypal.me/momorescue', cost: '10' });
  const days = Number(v.goal.match(/~(\d+) days/)[1]);
  ok(v.goal.includes('× 3 pets') && v.goal.includes(`RM ${(Math.round((days * 30) / 10) * 10).toLocaleString('en-MY')}`), `goal: ${v.goal}`);
  v = await setFund(page, { vet: '6000', note: 'Leg surgery' }); ok(v.makeDisabled && /at most RM 5,000/.test(v.vetMsg), `vet 6000: ${v.vetMsg}`);
  v = await setFund(page, { vet: '800', note: '' }); ok(v.makeDisabled && /what the vet bill is for/i.test(v.vetMsg), `vet without reason: ${v.vetMsg}`);
  v = await setFund(page, { note: 'Leg fracture surgery' }); ok(!v.makeDisabled && /one-off vet bill of RM 800/.test(v.goal), `vet ok: ${v.goal}`);
  noErrors(errors); await ctx.close();
});

await test('donation link attacks are rejected with a clear message', async () => {
  const { ctx, page, errors } = await open();
  await setFund(page, { id: '123456', cost: '10' });
  const attacks = {
    'javascript:alert(1)': /isn’t a web page address/, 'JavaScript:alert(document.cookie)': /isn’t a web page address/,
    'data:text/html,<script>alert(1)</script>': /isn’t a web page address/, 'http://example.org/donate': /https:\/\//,
    'https://pеtfinder.my/donate': /non-Latin/, 'https://xn--ptfinder-9fg.my/x': /non-Latin/,
    'https://petfinder.my@evil.example/pay': /“@”/, 'https://bit.ly/3abcd': /Short links/, 'https://192.168.1.10/pay': /number address/,
    'https://petfinder-my.donate-now.com/momo': /looks like PetFinder\.my/, 'https://www.petflnder.my/momo': /looks like PetFinder\.my/,
    'https://paypa1.me/momo': /looks like PayPal/, 'https://spca-selangor-donation.org/give': /looks like an SPCA/,
    'https://maybank2u.com.my.secure-login.xyz/': /looks like Maybank/, 'call 012-345 6789': /isn’t a web page address/,
    '012-345 6789': /\+60/, '+44 20 7946 0958': /Malaysian/,
  };
  for (const [link, re] of Object.entries(attacks)) {
    const v = await setFund(page, { link });
    ok(v.makeDisabled, `card allowed for ${link}`); ok(re.test(v.linkMsg) && /error/.test(v.linkClass), `${link}: message "${v.linkMsg}"`);
  }
  noErrors(errors); await ctx.close();
});

await test('empty link and missing listing ID block the card with a message', async () => {
  const { ctx, page, errors } = await open();
  let v = await setFund(page, { cost: '10', link: '', id: '' });
  ok(v.makeDisabled && /add your donation link/.test(v.fundMsg) && /listing ID/.test(v.fundMsg), `fundMsg: ${v.fundMsg}`);
  await page.click('#donateLink'); await page.click('#listingId'); await page.click('#dailyCost'); v = await view(page);
  ok(v.linkMsg && v.idMsg, 'no field messages after leaving the empty fields');
  v = await setFund(page, { id: 'https://www.petfinder.my/pets/123456/momo' }); ok(!v.idMsg, `pasted listing address rejected: ${v.idMsg}`);
  ok(await page.inputValue('#listingId') !== '', 'listing field cleared');
  v = await setFund(page, { id: '<script>' }); ok(v.idMsg, 'bad listing ID accepted');
  noErrors(errors); await ctx.close();
});

await test('accepted links: payment pages, DuitNow, +60, own page after confirmation', async () => {
  const { ctx, page, errors } = await open();
  await setFund(page, { id: '123456', cost: '10' });
  for (const link of ['paypal.me/momorescue', 'https://www.toyyibpay.com/Momo', 'DuitNow 202001012345', 'DuitNow: +60 12-345 6789', '+60 12-345 6789', 'https://www.petfinder.my/donate']) {
    const v = await setFund(page, { link }); ok(!v.makeDisabled, `${link} blocked: ${v.linkMsg}`); ok(!v.ownRow, `${link} asked for confirmation`);
  }
  let v = await setFund(page, { link: 'https://kucingku-rescue.example.org/give?pet=momo' });
  ok(v.makeDisabled && v.ownRow && /doesn’t recognise kucingku-rescue\.example\.org/.test(v.linkMsg), `unknown site: ${v.linkMsg}`);
  v = await setFund(page, { own: true }); ok(!v.makeDisabled, 'own page still blocked after confirming');
  v = await setFund(page, { link: 'https://another-site.example.org/give' }); ok(v.makeDisabled, 'confirmation carried over to a different site');
  noErrors(errors); await ctx.close();
});

await test('card: listing ID, QR to the campaign page, state round-trip, share-text fallback', async () => {
  const init = () => Object.defineProperty(Navigator.prototype, 'clipboard', { configurable: true, get: () => ({ writeText: () => Promise.reject(new DOMException('denied', 'NotAllowedError')) }) });
  const { ctx, page, errors } = await open({ init });
  await page.fill('[name=Name]', 'Momo'); await page.check('input[name=Type][value="2"]'); await page.fill('[name=Quantity]', '2'); await idle(page);
  const v = await setFund(page, { id: '123456', link: 'paypal.me/momorescue', cost: '12', vet: '800', note: 'Leg fracture surgery' });
  ok(!v.makeDisabled, `card blocked: ${v.fundMsg}`);
  await page.click('#makeCard'); await page.waitForSelector('#cardPreview:not([hidden])');
  const url = await page.getAttribute('#cardPreview', 'data-campaign-url');
  ok(url.startsWith(new URL('campaign.html#', BASE).href), `campaign url: ${url}`);
  const st = await page.evaluate(async (h) => (await import('./app.js')).decodeCampaign(h), url.split('#')[1]);
  const days = Number(v.goal.match(/~(\d+) days/)[1]);
  ok(st.name === 'Momo' && st.species === 'cat' && st.listingId === '123456' && st.link === 'https://paypal.me/momorescue' && st.dailyCost === 12 && st.raised === 0
    && st.qty === 2 && st.vet === 800 && st.vetNote === 'Leg fracture surgery' && st.days === days && st.goal === Math.round((days * 24) / 10) * 10 + 800
    && /^\d{4}-\d\d-\d\d$/.test(st.created), `state: ${JSON.stringify(st)}`);
  ok(url.length < 400, `campaign url is ${url.length} characters`);
  if (process.env.JSQR) {
    await page.addScriptTag({ path: process.env.JSQR });
    const decoded = await page.evaluate(() => { const c = document.querySelector('#cardCanvas'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height); return window.jsQR(d.data, d.width, d.height)?.data; });
    ok(decoded === url, `QR decodes to ${decoded}`);
  }
  await page.click('#copyText'); await page.waitForSelector('#shareFallback:not([hidden])');
  const share = await page.inputValue('#shareFallback');
  ok(share.includes('listing ID 123456') && share.includes(url) && share.includes('https://paypal.me/momorescue'), `share text: ${share}`);
  noErrors(errors); await ctx.close();
});

// ---------- form validation and description ----------
await test('form validation: age, quantity, fee', async () => {
  const { ctx, page, errors } = await open();
  const s0 = (await view(page)).strength;
  for (const [k, bad] of [['Age', ''], ['Age', '999'], ['Age', '-5'], ['Age', '3.5'], ['Quantity', '0'], ['Quantity', '50'], ['Fee', '-100'], ['Fee', '99999'], ['VideoAmt', '99']]) {
    await page.fill(`[name=${k}]`, bad); await idle(page); const v = await view(page);
    ok(v.formError && await page.isVisible(`#err-${k}`), `${k}=${JSON.stringify(bad)} accepted`);
    ok(v.strength === s0, `${k}=${JSON.stringify(bad)} changed the score`);
    ok(v.makeDisabled, `card enabled with ${k}=${bad}`);
    await page.fill(`[name=${k}]`, { Age: '3', Quantity: '1', Fee: '0', VideoAmt: '0' }[k]); await idle(page);
  }
  const v = await view(page); ok(!v.formError && v.strength === s0, 'did not recover after fixing the fields');
  noErrors(errors); await ctx.close();
});

await test('empty description always gets the description fix; zero photos get a real "Add photos" gain', async () => {
  const { ctx, page, errors } = await open();
  const v = await view(page);
  ok(v.fixes.some((f) => /Write a description/.test(f)), `fixes: ${v.fixes}`);
  const add = v.fixes.find((f) => /^\+\d+ \| Add 5 photos/.test(f));
  ok(add && Number(add.match(/^\+(\d+)/)[1]) >= 1, `zero-photo fix: ${v.fixes}`);
  noErrors(errors); await ctx.close();
});

await test('112,000-character description: capped at the training 99th percentile, page stays responsive', async () => {
  const { ctx, page, errors } = await open();
  const unit = 'Momo is a calm and gentle cat who likes naps in the sun. ';
  await page.fill('[name=Description]', unit.repeat(40).trim()); await idle(page); const capped = await view(page);
  const big = unit.repeat(Math.round(112000 / unit.length)).trim();   // whole sentences, about 112,000 characters
  const t0 = Date.now(); await page.fill('[name=Description]', big); await idle(page); const ms = Date.now() - t0; const v = await view(page);
  ok(v.strength === capped.strength, `112k chars scored ${v.strength} vs ${capped.strength} at the cap`);
  ok(/plenty/.test(v.hint), `hint: ${v.hint}`); ok(ms < 8000, `took ${ms} ms`);
  noErrors(errors); await ctx.close();
});

// ---------- photos ----------
await test('corrupt, HEIC, text and good files together; more than 10 photos', async () => {
  const { ctx, page, errors } = await open();
  const good = await photos(page, [{ bg: '#b07040', seed: 3 }, { bg: '#506070', seed: 5 }]);
  await page.setInputFiles('#photos', [
    { name: 'IMG_0001.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('this is not a jpeg at all'.repeat(40)) }, good[0],
    { name: 'IMG_0002.heic', mimeType: 'image/heic', buffer: Buffer.from('ftypheic but not really'.repeat(30)) },
    { name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('hello') }, good[1]]);
  await idle(page); let v = await view(page);
  ok(v.thumbs === 2, `thumbs: ${v.thumbs}`);
  ok(v.photoMsgs.some((m) => /Couldn’t read “IMG_0001\.jpg”/.test(m)) && v.photoMsgs.some((m) => /IMG_0002\.heic.*HEIC/.test(m)) && v.photoMsgs.some((m) => /notes\.txt.*isn’t a photo/.test(m)), `messages: ${v.photoMsgs}`);
  ok(/ready/.test(v.clip) && !v.pending, `clip: ${v.clip}, pending ${v.pending}`);
  const more = await photos(page, Array.from({ length: 10 }, (_, i) => ({ bg: `hsl(${i * 36},40%,45%)`, seed: 11 + i })));
  await page.setInputFiles('#photos', more); await idle(page); v = await view(page);
  ok(v.thumbs === 10 && v.photoMsgs.some((m) => /up to 10 photos, so 2 photos were not added/.test(m)), `after 12 more: ${v.thumbs}, ${v.photoMsgs}`);
  noErrors(errors); await ctx.close();
});

await test('upload during CLIP load gives the same result as uploading after it', async () => {
  const imgs = async (page) => photos(page, [{ bg: '#c8a070', seed: 21 }, { bg: '#405060', seed: 22 }, { bg: '#8a6a50', seed: 23 }]);
  const a = await open(), fa = await imgs(a.page);
  await a.page.setInputFiles('#photos', [fa[0]]);
  await a.page.setInputFiles('#photos', [fa[1], fa[2]]);
  const during = (await view(a.page)).clip;
  await idle(a.page); const va = await view(a.page);
  const b = await open(), fb = await imgs(b.page);
  await b.page.setInputFiles('#photos', [fb[0]]); await idle(b.page); ok(/ready/.test((await view(b.page)).clip), 'CLIP not ready');
  await b.page.setInputFiles('#photos', [fb[1], fb[2]]); await idle(b.page); const vb = await view(b.page);
  ok(!/ready/.test(during), `CLIP was already ready during the upload: ${during}`);
  ok(va.strength === vb.strength && JSON.stringify(va.cover) === JSON.stringify(vb.cover) && JSON.stringify(va.fixes) === JSON.stringify(vb.fixes),
    `during-load ${va.strength} ${va.cover} vs after-load ${vb.strength} ${vb.cover}`);
  ok(va.cover.length === 3, `cover ranking: ${va.cover}`);
  noErrors(a.errors); noErrors(b.errors); await a.ctx.close(); await b.ctx.close();
});

await test('card uses the chosen cover; keyboard picks the cover and keeps focus', async () => {
  const { ctx, page, errors } = await open();
  const f = await photos(page, [{ bg: '#d02010', seed: 31 }, { bg: '#1030d0', seed: 32 }]);
  await page.setInputFiles('#photos', f); await idle(page);
  await page.focus('.thumb:nth-child(2) img'); await page.keyboard.press('Enter'); await idle(page);
  const st = await page.evaluate(() => ({ pressed: document.querySelector('.thumb:nth-child(2) img').getAttribute('aria-pressed'), cover: document.querySelector('.thumb.cover img').alt, focus: document.activeElement.alt }));
  ok(st.pressed === 'true' && st.cover === 'Photo 2' && st.focus === 'Photo 2', `keyboard cover: ${JSON.stringify(st)}`);
  await setFund(page, { id: '123456', link: 'https://paypal.me/momorescue', cost: '10' });
  await page.click('#makeCard'); await page.waitForSelector('#cardPreview:not([hidden])');
  const px = await page.evaluate(() => Array.from(document.querySelector('#cardCanvas').getContext('2d').getImageData(20, 20, 1, 1).data));
  ok(px[2] > 150 && px[0] < 100, `card corner pixel ${px} is not from the chosen (blue) cover`);
  noErrors(errors); await ctx.close();
});

await test('Data Saver: lite mode until asked, then the full model loads without errors', async () => {
  const init = () => Object.defineProperty(Navigator.prototype, 'connection', { configurable: true, get: () => ({ saveData: true, effectiveType: '4g', addEventListener() {}, removeEventListener() {} }) });
  const { ctx, page, errors, requests } = await open({ init });
  let v = await view(page); ok(/Data Saver/.test(v.clip) && await page.isVisible('#clipGo'), `status: ${v.clip}`);
  await page.setInputFiles('#photos', await photos(page, [{ bg: '#907050', seed: 41 }])); await idle(page); v = await view(page);
  ok(!requests.some((u) => /vision_model_q4/.test(u)), 'CLIP downloaded in Data Saver mode'); ok(!v.pending && v.thumbs === 1, 'photo not scored in lite mode');
  await page.click('#clipGo'); await idle(page); v = await view(page);
  ok(/ready/.test(v.clip), `after opting in: ${v.clip}`);
  noErrors(errors); await ctx.close();
});

await test('Hugging Face fails: falls back to this site’s copy of the model', async () => {
  const route = (p) => p.route(HF, (r) => r.abort('failed'));
  const { ctx, page, errors, requests } = await open({ local: false, route, ignore: /Failed to load resource|ERR_FAILED|CORS/ });
  await page.setInputFiles('#photos', await photos(page, [{ bg: '#708090', seed: 51 }])); await idle(page);
  const v = await view(page);
  ok(/ready/.test(v.clip), `status: ${v.clip}`); ok(requests.some((u) => u.endsWith('model/clip/vision_model_q4.onnx')), 'same-origin copy not requested');
  noErrors(errors); await ctx.close();
});

await test('both model sources fail: clear status, no stuck "loading" note, retry button', async () => {
  const route = async (p) => { await p.route(HF, (r) => r.fulfill({ status: 503, body: 'down' })); await p.route(/model\/clip\//, (r) => r.fulfill({ status: 404, body: 'missing' })); };
  const { ctx, page, errors } = await open({ local: false, route, ignore: /Failed to load resource|status of 50[0-9]|status of 404/ });
  await page.setInputFiles('#photos', await photos(page, [{ bg: '#605040', seed: 61 }])); await idle(page);
  const v = await view(page);
  ok(/unavailable/.test(v.clip) && await page.isVisible('#clipGo'), `status: ${v.clip}`); ok(!v.pending, 'photo-pending note still shown');
  noErrors(errors); await ctx.close();
});

// ---------- fund prominence, keyboard, tap targets ----------
await test('fund is prominent only when P(still waiting at 100 days) >= 30%', async () => {
  const { ctx, page, errors } = await open();
  const check = async () => { const v = await view(page), p = Number(v.pNot.replace('%', '')); ok(v.quiet === (p < 30) && v.fundBody === (p >= 30), `pNot ${p}%: quiet=${v.quiet} body=${v.fundBody}`); return p; };
  const p0 = await check();
  await page.fill('[name=Name]', 'Momo'); await page.fill('[name=Age]', '2'); await page.check('input[name=Type][value="2"]');
  await page.fill('[name=Description]', 'Momo is a playful, friendly and affectionate kitten. She is litter trained, vaccinated and dewormed, loves kids and other cats. Please contact me on WhatsApp to meet her. '.repeat(3));
  await page.setInputFiles('#photos', await photos(page, [{ bg: '#c09070', seed: 71 }, { bg: '#b08060', seed: 72 }, { bg: '#a07050', seed: 73 }]));
  await idle(page); const p1 = await check();
  ok(p0 >= 30 && p1 < 30, `expected one prominent and one quiet state, got ${p0}% and ${p1}%`);
  await page.click('#fundOpen'); const v = await view(page); ok(v.fundBody && !v.quiet, 'fund did not open');
  noErrors(errors); await ctx.close();
});

await test('keyboard reaches the photo picker; tap targets are at least 44 px', async () => {
  const { ctx, page, errors } = await open();
  const stops = [];   // the page links and the example button come first, then the photo picker
  for (let i = 0; i < 6 && stops.at(-1) !== 'photos'; i++) { await page.keyboard.press('Tab'); stops.push(await page.evaluate(() => document.activeElement.id || document.activeElement.getAttribute('href'))); }
  ok(JSON.stringify(stops) === JSON.stringify(['sponsor.html', 'campaign.html#example', 'tryExample', 'photos']), `Tab order: ${stops}`);
  await page.setInputFiles('#photos', await photos(page, [{ bg: '#887766', seed: 81 }, { bg: '#665544', seed: 82 }])); await idle(page);
  const small = await page.evaluate(() => [...document.querySelectorAll('button, select, textarea, input:not([type=radio]):not([type=checkbox]):not(#photos), .drop, .seg label, label.check, .thumb img, .cover-rank figure')]
    .filter((e) => e.offsetParent !== null).map((e) => { const r = e.getBoundingClientRect(); return [e.id || e.className || e.tagName, Math.round(r.width), Math.round(r.height)]; })
    .filter(([, w, h]) => w < 44 || h < 44));
  ok(!small.length, `small targets: ${JSON.stringify(small)}`);
  noErrors(errors); await ctx.close();
});

// ---------- pet-photo gate, scam text, stale cards, phone score bar ----------
// Non-pet images drawn in the browser: white, noise, a tan rectangle and a rendered "invoice".
async function nonPets(page) {
  const b64 = await page.evaluate(async () => {
    const out = [], mk = async (draw) => { const c = new OffscreenCanvas(800, 600), x = c.getContext('2d'); draw(x, c);
      const buf = new Uint8Array(await (await c.convertToBlob({ type: 'image/jpeg', quality: 0.9 })).arrayBuffer()); let bin = ''; for (const v of buf) bin += String.fromCharCode(v); out.push(btoa(bin)); };
    await mk((x, c) => { x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height); });
    await mk((x, c) => { const d = x.createImageData(c.width, c.height); let s = 7; for (let i = 0; i < d.data.length; i++) { s = (s * 16807) % 2147483647; d.data[i] = i % 4 === 3 ? 255 : s & 255; } x.putImageData(d, 0, 0); });
    await mk((x, c) => { x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height); x.fillStyle = '#d2b48c'; x.fillRect(150, 120, 500, 360); });
    await mk((x, c) => { x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height); x.fillStyle = '#111'; x.font = 'bold 44px sans-serif'; x.fillText('INVOICE 2026-118', 40, 70);
      x.font = '24px sans-serif'; for (let i = 0; i < 14; i++) x.fillText(`Item ${i + 1}   vet consultation and medicine   RM ${(i + 3) * 17}.00`, 40, 130 + i * 32); });
    return out;
  });
  return ['white.jpg', 'noise.jpg', 'tan.jpg', 'invoice.jpg'].map((name, i) => ({ name, mimeType: 'image/jpeg', buffer: Buffer.from(b64[i], 'base64') }));
}
await test('pet-photo gate: blank, noise, flat-colour and document images are not added or scored', async () => {
  const { ctx, page, errors } = await open({ gate: true });
  const before = (await view(page)).strength;
  await page.setInputFiles('#photos', await nonPets(page)); await idle(page);
  const v = await view(page);
  ok(v.thumbs === 0 && v.photoMsgs.length === 4 && v.strength === before, `thumbs ${v.thumbs}, strength ${before} -> ${v.strength}, msgs ${JSON.stringify(v.photoMsgs)}`);
  ok(/blank or is a single colour/.test(v.photoMsgs.join(' ')) && /doesn’t look like a photo of a dog or cat/.test(v.photoMsgs.join(' ')), JSON.stringify(v.photoMsgs));
  if (process.env.HS_PET_PHOTO) {   // optional: a real dog or cat photo must pass the gate
    const fs = require('fs'), path = require('path');
    await page.setInputFiles('#photos', { name: path.basename(process.env.HS_PET_PHOTO), mimeType: 'image/jpeg', buffer: fs.readFileSync(process.env.HS_PET_PHOTO) }); await idle(page);
    ok((await view(page)).thumbs === 1, 'a real pet photo was rejected');
  }
  noErrors(errors); await ctx.close();
});

await test('lite mode (no CLIP): a blank image is still refused by the pixel check', async () => {
  const init = () => Object.defineProperty(Navigator.prototype, 'connection', { configurable: true, get: () => ({ saveData: true, effectiveType: '4g', addEventListener() {}, removeEventListener() {} }) });
  const { ctx, page, errors, requests } = await open({ init, gate: true });
  await page.setInputFiles('#photos', (await nonPets(page)).slice(0, 1)); await idle(page);
  const v = await view(page);
  ok(v.thumbs === 0 && /blank/.test(v.photoMsgs.join(' ')) && !requests.some((u) => /vision_model_q4/.test(u)), JSON.stringify(v.photoMsgs));
  noErrors(errors); await ctx.close();
});

await test('scam text in the pet name or vet-bill note blocks the card', async () => {
  const { ctx, page, errors } = await open();
  await setFund(page, { id: '555111', link: '+60 12-345 6789', cost: '10' });
  const tryName = async (name) => { await page.fill('[name=Name]', name); await idle(page); return { dis: await page.isDisabled('#makeCard'), msg: await page.isVisible('#nameMsg') ? await page.innerText('#nameMsg') : '' }; };
  for (const name of ['Momo - SEND TO MAYBANK 5123 4567 8901 or bit.ly/pay', 'Momo www.evil.com', 'Momo – verified by PetFinder', 'DuitNow 0123456', 'Momo pay@evil', 'Momo 012-345 6789']) {
    const r = await tryName(name); ok(r.dis && /pet’s name can’t/.test(r.msg), `name accepted: ${name} (${JSON.stringify(r)})`);
  }
  for (const name of ['Momo', 'Sir Barks-a-Lot', 'Banksy', 'Donatello', 'Lucky 7', '小白', 'Si Comel']) {
    const r = await tryName(name); ok(!r.dis && !r.msg, `honest name refused: ${name} (${JSON.stringify(r)})`);
  }
  for (const note of ['www.evil.com/pay', 'pay Maybank acct 5123 4567 8901 not the link', 'send to DuitNow instead', 'surgery, official PetFinder appeal']) {
    const v = await setFund(page, { vet: '1000', note }); ok(v.makeDisabled && /vet bill note can’t/.test(v.vetMsg), `vet note accepted: ${note} (${v.vetMsg})`);
  }
  const v = await setFund(page, { vet: '1000', note: 'Leg fracture surgery' }); ok(!v.makeDisabled && !v.vetMsg, `honest vet note refused: ${v.vetMsg}`);
  noErrors(errors); await ctx.close();
});

await test('link pages, chat invites and free-text "DuitNow" are rejected', async () => {
  const { ctx, page, errors } = await open();
  await setFund(page, { id: '123456', cost: '10' });
  for (const link of ['https://buff.ly/x', 'https://lnkd.in/x', 'https://cutt.us/x', 'https://shorturl.asia/x', 'https://linktr.ee/x', 'https://forms.gle/x', 'https://t.me/scammer',
    'DuitNow paypal me evil', 'DuitNow evil-site com', 'DuitNow idid123456']) {
    const v = await setFund(page, { link }); ok(v.makeDisabled && /error/.test(v.linkClass) && !v.ownRow, `accepted: ${link} (${v.linkMsg})`);
  }
  for (const link of ['DuitNow 202001012345', 'DuitNow 900101-14-5678', 'DuitNow 1234567-A', 'DuitNow +60 12-345 6789']) {
    const v = await setFund(page, { link }); ok(!v.makeDisabled, `refused: ${link} (${v.linkMsg})`);
  }
  noErrors(errors); await ctx.close();
});

await test('a card is taken down when its inputs change; a large ask gets a warning; raised is capped', async () => {
  const { ctx, page, errors } = await open();
  await setFund(page, { id: '123456', link: 'https://paypal.me/abc', cost: '10' });
  await page.click('#makeCard'); await page.waitForSelector('#cardPreview:not([hidden])');
  const shown = () => page.evaluate(() => ['cardPreview', 'cardDownload', 'campaignLink'].map((id) => { const e = document.getElementById(id); return !e.hidden && e.offsetParent !== null; }));
  ok((await shown()).every(Boolean), 'card not shown');
  await page.fill('#donateLink', 'https://paypal.me/someoneelse');
  ok((await shown()).every((x) => !x) && await page.isVisible('#cardStale') && !(await page.getAttribute('#cardDownload', 'href')), 'old card still on screen after the link changed');
  await page.click('#makeCard'); await page.waitForSelector('#cardPreview:not([hidden])'); ok(!(await page.isVisible('#cardStale')), 'notice stayed after a new card');
  await page.fill('[name=Age]', '100'); ok((await shown()).every((x) => !x), 'old card still on screen after the pet details changed');
  await idle(page);
  ok(!(await page.isVisible('#askMsg')), 'large-ask warning on a small goal');
  await page.fill('[name=Quantity]', '20'); await idle(page); const v = await setFund(page, { cost: '100', vet: '5000', note: 'Surgery' });
  ok(await page.isVisible('#askMsg') && !v.makeDisabled, `no warning on ${v.goal}`);
  await page.fill('[name=Quantity]', '1'); await idle(page); await setFund(page, { cost: '10', vet: '' });
  await page.fill('#raisedSoFar', '999999'); ok(await page.isDisabled('#makeCard') && /3 times the goal/.test(await page.innerText('#raisedMsg')), 'raised far above the goal accepted');
  noErrors(errors); await ctx.close();
});

await test('keyboard: choosing a cover in the ranking keeps focus on that photo', async () => {
  const { ctx, page, errors } = await open();
  await page.setInputFiles('#photos', await photos(page, [{ bg: '#d02010', seed: 31 }, { bg: '#1030d0', seed: 32 }])); await idle(page);
  await page.focus('#coverRank figure:nth-child(2)');
  const label = await page.evaluate(() => document.activeElement.getAttribute('aria-label').match(/photo (\d+)/)[1]);
  await page.keyboard.press(' '); await idle(page);
  const st = await page.evaluate(() => ({ tag: document.activeElement.tagName, label: document.activeElement.getAttribute('aria-label') || '', cover: document.querySelector('.thumb.cover img').alt }));
  ok(st.tag === 'FIGURE' && st.label.includes(`photo ${label} `) && st.cover === `Photo ${label}`, JSON.stringify(st));
  noErrors(errors); await ctx.close();
});

await test('phone: a sticky bar keeps the score in view while editing', async () => {
  const { ctx, page, errors } = await open({ viewport: { width: 390, height: 844 } });
  await page.fill('[name=Age]', '60'); await idle(page);
  await page.locator('[name=Description]').scrollIntoViewIfNeeded();
  const st = await page.evaluate(() => { const r = document.querySelector('#miniScore').getBoundingClientRect(); return { top: Math.round(r.top), h: Math.round(r.height), mini: document.querySelector('#miniStrength').textContent,
    full: document.querySelector('#strength').textContent, not: document.querySelector('#miniNot').textContent, pNot: document.querySelector('#pNot').textContent, y: scrollY, sw: document.documentElement.scrollWidth }; });
  ok(st.y > 300 && st.top === 0 && st.h >= 44 && st.mini === st.full && st.not === st.pNot && st.sw === 390, JSON.stringify(st));
  const wide = await open(); ok(!(await wide.page.isVisible('#miniScore')), 'bar shown on a wide screen'); await wide.ctx.close();
  noErrors(errors); await ctx.close();
});

// ---------- example pet, rescuer size, cover noise floor, background worker, progress, word counts ----------
// Serve the real model metadata with extra fields, e.g. the cover noise floor the training run writes.
const withMeta = (extra) => async (page) => page.route(/model\/adoption_meta\.json/, async (r) => {
  const res = await r.fetch(), meta = await res.json(); for (const [k, v] of Object.entries(extra)) { if (v === undefined) delete meta[k]; else meta[k] = v; }
  await r.fulfill({ response: res, contentType: 'application/json', body: JSON.stringify(meta) });
});
const fourPhotos = (page) => photos(page, [{ bg: '#c8a070', seed: 41 }, { bg: '#304050', seed: 42 }, { bg: '#e0e0d0', seed: 43 }, { bg: '#703020', seed: 44 }]);
const coverView = (p) => p.evaluate(() => ({ title: document.querySelector('#coverTitle').textContent, note: document.querySelector('#coverNote').hidden ? '' : document.querySelector('#coverNote').textContent,
  range: document.querySelector('#coverRange').hidden ? '' : document.querySelector('#coverRange').textContent, tags: [...document.querySelectorAll('#coverRank figcaption')].map((f) => f.textContent),
  coverFix: [...document.querySelectorAll('#fixes li')].some((l) => /as the cover/.test(l.textContent)) }));

await test('"Try an example" fills a made-up pet, adds no photos and says to add your own', async () => {
  const { ctx, page, errors } = await open();
  const s0 = (await view(page)).strength;
  await page.click('#tryExample'); await idle(page);
  const st = await page.evaluate(() => { const f = document.querySelector('#form').elements;
    return { name: f.Name.value, age: f.Age.value, type: f.Type.value, breed: f.Breed1.value, rescuer: f.RescuerSize.value, desc: f.Description.value.length, note: document.querySelector('#exampleNote').textContent,
      noteShown: !document.querySelector('#exampleNote').hidden }; });
  const v = await view(page);
  ok(st.name === 'Biscuit' && st.age === '30' && st.type === '1' && st.breed === '307' && st.rescuer === '2' && st.desc > 50, JSON.stringify(st));
  ok(st.noteShown && /made-up pet/.test(st.note) && /Add your own photos to see photo advice/.test(st.note), st.note);
  ok(v.thumbs === 0 && !v.formError && /^\d+$/.test(v.strength) && v.strength !== s0, `after example: ${JSON.stringify(v)}`);
  ok(v.fixes.some((f) => /Add 5 photos/.test(f)), `fixes: ${v.fixes}`);
  // with photos already added, they are kept and the note says so
  await page.setInputFiles('#photos', await photos(page, [{ bg: '#a08060', seed: 45 }])); await idle(page);
  await page.click('#tryExample'); await idle(page);
  ok((await view(page)).thumbs === 1 && /photos already here were kept/.test(await page.textContent('#exampleNote')), 'photos not kept');
  noErrors(errors); await ctx.close();
});

await test('"How many listings have you posted on PetFinder.my?": optional, unselected by default, four bands', async () => {
  const { ctx, page, errors } = await open();
  const st = await page.evaluate(() => { const s = document.querySelector('#rescuerSize');
    return { name: s.name, value: s.value, opts: [...s.options].map((o) => o.value), label: s.labels[0].textContent, required: s.required }; });
  ok(st.name === 'RescuerSize' && st.value === '' && JSON.stringify(st.opts) === '["","1","2","3","4"]' && /How many listings have you posted on PetFinder\.my, including this one\?/.test(st.label) && !st.required, JSON.stringify(st));
  for (const v of ['1', '4', '']) { await page.selectOption('#rescuerSize', v); await idle(page); ok(!(await view(page)).formError, `form error with ${v}`); }
  noErrors(errors); await ctx.close();
});

await test('cover noise floor: wide floor says "any of these work" with no swap; no floor in the metadata, no note', async () => {
  const wide = await open({ route: withMeta({ cover_noise_sd: 100 }) });
  await wide.page.setInputFiles('#photos', await fourPhotos(wide.page)); await idle(wide.page);
  const w = await coverView(wide.page);
  ok(w.title === 'Cover photo: any of these work' && /^Any of these work as the cover\./.test(w.note) && /no need to swap/.test(w.note) && !w.coverFix && w.tags.every((t) => /^Works well · \d+$/.test(t)), JSON.stringify(w));
  noErrors(wide.errors); await wide.ctx.close();
  const none = await open({ route: withMeta({ cover_noise_sd: undefined }) });
  await none.page.setInputFiles('#photos', await fourPhotos(none.page)); await idle(none.page);
  const n = await coverView(none.page);
  ok(n.title === 'Best cover photo' && n.note === '' && n.tags.filter((t) => /^Best cover/.test(t)).length === 1, JSON.stringify(n));
  noErrors(none.errors); await none.ctx.close();
  const tiny = await open({ route: withMeta({ cover_noise_sd: 1e-9 }) });
  await tiny.page.setInputFiles('#photos', await fourPhotos(tiny.page)); await idle(tiny.page);
  const t = await coverView(tiny.page);
  ok(t.title === 'Best cover photo' && /clearly/.test(t.note), JSON.stringify(t));
  noErrors(tiny.errors); await tiny.ctx.close();
});

await test('the score’s range across cover photos is shown, and matches the cover ranking', async () => {
  const { ctx, page, errors } = await open();
  await page.setInputFiles('#photos', await fourPhotos(page)); await idle(page);
  const c = await coverView(page), vals = c.tags.map((t) => Number(t.split('· ')[1])), lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi > lo) {
    const m = c.range.match(/from (\d+) to (\d+) across your 4 photos, shown here for photo (\d+)/);
    ok(m && Number(m[1]) === lo && Number(m[2]) === hi && /not a change in the pet/.test(c.range), `range "${c.range}" vs ranking ${vals}`);
    console.log(`   measured: strength ${lo} to ${hi} across 4 drawn test photos`);
  } else ok(c.range === '', 'range shown although every cover scores the same');
  noErrors(errors); await ctx.close();
});

await test('models run in a background worker without cross-origin isolation; same scores as on the page', async () => {
  const runs = [];
  for (const query of ['', '&worker=0']) {
    const { ctx, page, errors } = await open({ query });
    const iso = await page.evaluate(() => [document.documentElement.dataset.worker, self.crossOriginIsolated]);
    await page.setInputFiles('#photos', await photos(page, [{ bg: '#b07040', seed: 51 }, { bg: '#506070', seed: 52 }])); await idle(page);
    runs.push({ iso, v: await view(page) }); noErrors(errors); await ctx.close();
  }
  ok(runs[0].iso[0] === '1' && runs[0].iso[1] === false && runs[1].iso[0] === '0', JSON.stringify(runs.map((r) => r.iso)));
  ok(runs[0].v.strength === runs[1].v.strength && JSON.stringify(runs[0].v.cover) === JSON.stringify(runs[1].v.cover) && JSON.stringify(runs[0].v.fixes) === JSON.stringify(runs[1].v.fixes),
    `worker ${runs[0].v.strength} ${runs[0].v.cover} vs page ${runs[1].v.strength} ${runs[1].v.cover}`);
});

await test('progress line counts photos ("Analysing photo 2 of 3") and the page answers input meanwhile', async () => {
  const init = () => { window.__prog = []; document.addEventListener('DOMContentLoaded', () => {
    const el = document.querySelector('#photoProgress'); new MutationObserver(() => { if (!el.hidden) window.__prog.push(el.textContent); }).observe(el, { childList: true, characterData: true, subtree: true, attributes: true }); }); };
  const { ctx, page, errors } = await open({ init });
  await page.setInputFiles('#photos', [(await photos(page, [{ bg: '#c0a080', seed: 61 }]))[0]]); await idle(page);   // the model is ready from here on
  const t0 = Date.now(); await page.setInputFiles('#photos', await photos(page, [{ bg: '#a08060', seed: 62 }, { bg: '#608090', seed: 63 }]));
  const typed = await page.evaluate(async () => { const t = performance.now(); await new Promise((r) => setTimeout(r, 0)); return performance.now() - t; });
  await idle(page);
  const prog = await page.evaluate(() => window.__prog);
  ok(prog.some((t) => /^Analysing photo [23] of 3…$/.test(t)) && await page.isHidden('#photoProgress'), `progress texts: ${JSON.stringify(prog)}`);
  ok(typed < 250, `page blocked for ${Math.round(typed)} ms while photos were analysed`);
  console.log(`   measured: 2 photos analysed in ${Date.now() - t0} ms; a timer during analysis fired after ${Math.round(typed)} ms`);
  noErrors(errors); await ctx.close();
});

await test('word count hint counts Chinese and Thai words without spaces', async () => {
  const { ctx, page, errors } = await open();
  await page.fill('[name=Description]', '这只小猫很可爱，喜欢玩耍和睡觉。它已经打过疫苗了。'); await idle(page);
  const zh = Number((await view(page)).hint.match(/^(\d+) word/)[1]);
  await page.fill('[name=Description]', 'Momo is calm and gentle.'); await idle(page);
  const en = (await view(page)).hint;
  ok(zh >= 8 && /^5 words/.test(en), `zh ${zh}, en "${en}"`);
  noErrors(errors); await ctx.close();
});

await test('"Doing all of these" appears only with two or more shown fixes', async () => {
  const { ctx, page, errors } = await open();
  let v = await view(page);
  ok(v.fixes.length >= 2 && /^Doing all of these: strength \d+ → \d+\.$/.test(v.all), `fixes ${v.fixes.length}, "${v.all}"`);
  const [a, b] = v.all.match(/\d+/g).map(Number); ok(b > a && String(a) === v.strength, v.all);
  await page.fill('[name=Description]', 'Biscuit is calm and gentle and walks well on a lead. '.repeat(12)); await page.fill('[name=Name]', 'Biscuit');
  await page.setInputFiles('#photos', await photos(page, Array.from({ length: 5 }, (_, i) => ({ bg: `hsl(${i * 60},35%,50%)`, seed: 71 + i })))); await idle(page);
  v = await view(page);
  ok(v.fixes.length >= 2 || v.all === '', `one fix shown but "${v.all}"`);
  noErrors(errors); await ctx.close();
});

await test('no page claims to work offline (there is no service worker)', async () => {
  const { ctx, page, errors } = await open();
  for (const path of ['', 'campaign.html', 'sponsor.html']) {
    await page.goto(BASE + path); const t = await page.evaluate(() => document.documentElement.innerText + document.head.innerHTML);
    ok(!/offline|without (an )?internet/i.test(t), `${path || 'index'} mentions offline use`);
  }
  ok(!(await page.evaluate(() => navigator.serviceWorker?.controller)), 'a service worker controls the page');
  noErrors(errors); await ctx.close();
});

// ---------- lite mode with photos, the listings-count answer and the fund goal, links, status text ----------
const liteInit = (saveData, effectiveType) => `Object.defineProperty(Navigator.prototype, 'connection', { configurable: true, get: () => ({ saveData: ${saveData}, effectiveType: '${effectiveType}', addEventListener() {}, removeEventListener() {} }) });`;
await test('lite mode with photos: typical photo score (not an empty one), a note on the score, no cover range or swap', async () => {
  const run = async (flag) => {
    const { ctx, page, errors, requests } = await open({ init: liteInit(true, '4g'), route: flag === undefined ? null : withMeta({ lite_typical_clip: flag }) });
    await page.click('#tryExample'); await idle(page);
    await page.setInputFiles('#photos', await photos(page, [{ bg: '#c8a070', seed: 41 }, { bg: '#304050', seed: 42 }, { bg: '#e0e0d0', seed: 43 }])); await idle(page);
    const v = await view(page), c = await coverView(page);
    const note = await page.isVisible('#liteNote') ? await page.textContent('#liteNote') : '';
    ok(!requests.some((u) => /vision_model_q4/.test(u)), 'CLIP downloaded in lite mode');
    noErrors(errors); await ctx.close();
    return { pNot: parseInt(v.pNot, 10), strength: Number(v.strength), note, range: c.range, coverFix: c.coverFix, fixes: v.fixes };
  };
  const typ = await run(undefined), empty = await run(false);
  ok(/without photo analysis, so it is less accurate/.test(typ.note), `lite note: "${typ.note}"`);
  ok(typ.range === '' && !typ.coverFix, `range "${typ.range}", cover fix ${typ.coverFix}`);
  ok(typ.pNot < empty.pNot && typ.strength > empty.strength, `typical photo score ${JSON.stringify(typ)} vs empty ${JSON.stringify(empty)}`);
  console.log(`   measured: example pet + 3 drawn photos in lite mode: strength ${typ.strength}, ${typ.pNot}% still waiting (empty photo score: ${empty.strength}, ${empty.pNot}%)`);
});

await test('the listings-count answer changes the score but never raises the fund goal', async () => {
  const { ctx, page, errors } = await open();
  await page.click('#tryExample'); await idle(page); await setFund(page, { cost: '10' });
  const goalOf = async (v) => { await page.selectOption('#rescuerSize', v); await idle(page); const t = await page.textContent('#goal');
    return { rm: Number((t.match(/suggested goal RM ([\d,]+)/) || [])[1]?.replace(/,/g, '')), lowered: /leave out your listings-count answer/.test(t), strength: (await view(page)).strength }; };
  const blank = await goalOf(''), rows = { blank };
  for (const v of ['1', '2', '3', '4']) {
    const r = rows[v] = await goalOf(v);
    ok(Number.isFinite(r.rm) && r.rm <= blank.rm, `answer ${v} raised the goal: ${r.rm} > ${blank.rm}`);
  }
  ok(Object.values(rows).some((r) => r.lowered) || Object.values(rows).every((r) => r.rm === blank.rm), JSON.stringify(rows));
  ok(new Set(Object.values(rows).map((r) => r.strength)).size > 1, `the answer did not change the score: ${JSON.stringify(rows)}`);
  console.log(`   measured: example pet at RM 10 a day, goal by answer blank/1/2/3/4: ${['blank', '1', '2', '3', '4'].map((k) => `RM ${rows[k].rm} (strength ${rows[k].strength})`).join(', ')}`);
  noErrors(errors); await ctx.close();
});

await test('page links open in a new tab (the listing is kept); the campaign link opens the example directly', async () => {
  const { ctx, page, errors } = await open();
  const links = await page.evaluate(() => [...document.querySelectorAll('.top-nav a, .footnote a')].map((a) => [a.getAttribute('href'), a.target, a.rel]));
  ok(links.length >= 3 && links.every(([h, t, r]) => t === '_blank' && /noopener/.test(r)), JSON.stringify(links));
  await page.goto(`${BASE}campaign.html#example`); await page.waitForSelector('html[data-ready="1"]');
  ok(await page.isVisible('#campaignView') && await page.isVisible('#demoFlag') && /Momo/.test(await page.textContent('#petTitle')), 'example campaign not shown');
  noErrors(errors); await ctx.close();
});

await test('status text: a slow connection without Data Saver is not called Data Saver; example note goes once photos are added', async () => {
  const { ctx, page, errors } = await open({ init: liteInit(false, '3g') });
  const st = await page.textContent('#clipStatus');
  ok(/slow connection/.test(st) && !/Data Saver/.test(st), st);
  await page.click('#tryExample'); await idle(page); ok(await page.isVisible('#exampleNote'), 'example note missing');
  await page.setInputFiles('#photos', await photos(page, [{ bg: '#a08060', seed: 45 }])); await idle(page);
  ok(await page.isHidden('#exampleNote'), 'example note still says the example has no photos');
  noErrors(errors); await ctx.close();
});

await browser.close();
const failed = results.filter((r) => r[0] === 'FAIL');
console.log(`\n${results.length - failed.length}/${results.length} passed`);
process.exit(failed.length ? 1 : 0);
