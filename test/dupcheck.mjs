// Stolen-photo check (notebook section 14): edited copies of a registry photo are flagged, a different photo is not,
// the rescuer's override works, and a campaign card made on this device is matched later.
// Serve web/ (with a copy of the CLIP file at model/clip/vision_model_q4.onnx) and run:
//   HS_URL=http://127.0.0.1:8810/homesooner/ node test/dupcheck.mjs
import { createRequire } from 'module'; const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const BASE = process.env.HS_URL || 'http://127.0.0.1:8810/homesooner/';
const browser = await chromium.launch(process.env.HTTPS_PROXY ? { proxy: { server: process.env.HTTPS_PROXY, bypass: '127.0.0.1,localhost' } } : {});
const results = [];
const ok = (cond, msg) => { if (!cond) throw new Error(msg); };
async function test(name, fn) {
  if (process.env.HS_ONLY && !new RegExp(process.env.HS_ONLY, 'i').test(name)) return;
  const t0 = Date.now();
  try { await fn(); results.push(['PASS', name, `${((Date.now() - t0) / 1000).toFixed(1)} s`]); }
  catch (e) { results.push(['FAIL', name, e.message.split('\n')[0]]); }
  console.log(results.at(-1).join(' | '));
}
const idle = (p, timeout = 240000) => p.waitForFunction(() => document.documentElement.dataset.busy === '0', null, { timeout });
// The drawn test pictures are not pets, so the pet-photo gate is replaced by one that accepts everything.
const OPEN_GATE = JSON.stringify({ scale: 100, threshold: 0, species_ratio: 1e9, n_dog: 1, n_cat: 1, prompts: [], embeds: [new Array(512).fill(0), new Array(512).fill(0)] });
async function open({ ctx = null, registry = null } = {}) {
  ctx ??= await browser.newContext({ viewport: { width: 1280, height: 900 } });
  const page = await ctx.newPage(), errors = [];
  await page.route(/model\/pet_gate\.json/, (r) => r.fulfill({ contentType: 'application/json', body: OPEN_GATE }));
  if (registry) await page.route(/model\/dup_check\.json/, async (r) => {   // the shipped file, with the test's own registry
    const j = await (await r.fetch()).json(); j.registry = registry; r.fulfill({ contentType: 'application/json', body: JSON.stringify(j) });
  });
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`console: ${m.text()}`); });
  await page.goto(`${BASE}?clip=local`); await page.waitForSelector('#score:not([hidden])'); await idle(page);
  return { ctx, page, errors };
}
const noErrors = (errors) => ok(!errors.length, `page errors: ${errors.join(' // ')}`);
// A drawn "photo" (background, soft shapes, a few lines), then optional edits as a copier might make them.
async function pictures(page, specs) {
  const b64 = await page.evaluate(async (specs) => {
    const out = [];
    for (const s of specs) {
      const c = new OffscreenCanvas(640, 480), x = c.getContext('2d');
      let seed = s.seed; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
      const g = x.createLinearGradient(0, 0, 640, 480); g.addColorStop(0, s.bg); g.addColorStop(1, `hsl(${Math.floor(rnd() * 360)},45%,35%)`);
      x.fillStyle = g; x.fillRect(0, 0, 640, 480);
      for (let i = 0; i < 9; i++) { x.fillStyle = `hsla(${Math.floor(rnd() * 360)},65%,${25 + rnd() * 55}%,.9)`; x.beginPath();
        x.ellipse(640 * rnd(), 480 * rnd(), 20 + rnd() * 140, 20 + rnd() * 100, rnd() * 3, 0, 7); x.fill(); }
      for (let i = 0; i < 6; i++) { x.strokeStyle = `hsl(${Math.floor(rnd() * 360)},70%,50%)`; x.lineWidth = 4 + rnd() * 10; x.beginPath(); x.moveTo(640 * rnd(), 480 * rnd()); x.lineTo(640 * rnd(), 480 * rnd()); x.stroke(); }
      let o = c;
      if (s.edit === 'mirror') { o = new OffscreenCanvas(640, 480); const y = o.getContext('2d'); y.translate(640, 0); y.scale(-1, 1); y.drawImage(c, 0, 0); }
      if (s.edit === 'crop') { o = new OffscreenCanvas(560, 420); o.getContext('2d').drawImage(c, 50, 30, 560, 420, 0, 0, 560, 420); }   // 12.5% off each side length
      if (s.edit === 'banner') { const y = c.getContext('2d'); y.fillStyle = '#d42a2a'; y.fillRect(0, 380, 640, 100); y.fillStyle = '#fff'; y.font = 'bold 44px sans-serif'; y.textAlign = 'center'; y.fillText('ADOPT ME! WhatsApp now', 320, 446); }
      if (s.edit === 'small') { o = new OffscreenCanvas(448, 336); o.getContext('2d').drawImage(c, 0, 0, 448, 336); }   // 70% size
      const buf = new Uint8Array(await (await o.convertToBlob({ type: 'image/jpeg', quality: s.q || 0.9 })).arrayBuffer());
      let bin = ''; for (const v of buf) bin += String.fromCharCode(v); out.push(btoa(bin));
    }
    return out;
  }, specs);
  return specs.map((s, i) => ({ name: `IMG_${2000 + i}.jpg`, mimeType: 'image/jpeg', buffer: Buffer.from(b64[i], 'base64') }));
}
// The check embedding the app computes for a file (CLIP must already be loaded on the page).
const embOf = (page, file) => page.evaluate(async (b64) => {
  const P = await import('./predict.js'), bin = atob(b64), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  const f = await P.photoFeatures(new Blob([u], { type: 'image/jpeg' })); f.bmp.close?.(); return P.encodeEmb(f.emb);
}, file.buffer.toString('base64'));
const dupView = (page) => page.evaluate(() => ({ note: !document.querySelector('#dupNote').hidden, which: document.querySelector('#dupWhich').textContent,
  marked: [...document.querySelectorAll('.thumb')].map((t) => t.classList.contains('dup')), own: document.querySelector('#dupOwn').checked,
  makeDisabled: document.querySelector('#makeCard').disabled, fundMsg: document.querySelector('#fundMsg').textContent }));
async function setFund(page, id) {
  if (await page.isVisible('#fundOpen')) await page.click('#fundOpen');
  await page.fill('#dailyCost', '10'); await page.fill('#listingId', id); await page.fill('#donateLink', 'https://paypal.me/momorescue');
}
const BASE_PIC = { bg: '#c08a50', seed: 7 }, OTHER_PIC = { bg: '#3a6f9a', seed: 4242 };

// The registry entry is the app's own embedding of the drawn picture, served as part of model/dup_check.json.
let registry = null;
{
  const { ctx, page } = await open();
  const [orig] = await pictures(page, [BASE_PIC]);
  await page.setInputFiles('#photos', [orig]); await idle(page);
  registry = [{ id: 't1', label: 'a test registry photo', author: 'test', license: 'CC0', source: 'test', emb: await embOf(page, orig) }];
  await ctx.close();
}

await test('trim: a text banner along the bottom is cut before the check', async () => {
  const { ctx, page, errors } = await open();
  const box = await page.evaluate(async () => {
    const C = await import('./clip.js'), c = new OffscreenCanvas(400, 300), x = c.getContext('2d');
    for (let i = 0; i < 400; i += 8) for (let j = 0; j < 300; j += 8) { x.fillStyle = `hsl(${(i * 7 + j * 13) % 360},60%,${35 + ((i + j) % 5) * 8}%)`; x.fillRect(i, j, 8, 8); }   // busy picture
    x.fillStyle = '#ffc800'; x.fillRect(0, 240, 400, 60); x.fillStyle = '#000'; x.font = 'bold 30px sans-serif'; x.fillText('ADOPT ME', 120, 282);
    const d = x.getImageData(0, 0, 400, 300).data; return C.dupBox(d, 400, 300);
  });
  ok(box.y0 === 0 && box.x0 === 0 && box.w === 400 && box.h <= 242 && box.h >= 238, `box ${JSON.stringify(box)}`);
  noErrors(errors); await ctx.close();
});

await test('mirrored, cropped, bannered, shrunk and re-saved copies of a registry photo are flagged; a different photo is not', async () => {
  const { ctx, page, errors } = await open({ registry });
  const files = await pictures(page, [{ ...BASE_PIC, edit: 'mirror' }, { ...BASE_PIC, edit: 'crop' }, { ...BASE_PIC, edit: 'banner' },
    { ...BASE_PIC, edit: 'small' }, { ...BASE_PIC, q: 0.5 }, OTHER_PIC]);
  await page.setInputFiles('#photos', files); await idle(page);
  const v = await dupView(page);
  ok(v.note && /closely matches a photo already listed elsewhere/.test(await page.textContent('#dupNote')), 'no warning shown');
  ok(JSON.stringify(v.marked) === JSON.stringify([true, true, true, true, true, false]), `marked photos: ${v.marked}`);
  ok(/Photo 1 matches a test registry photo/.test(v.which) && !/Photo 6/.test(v.which), `which: ${v.which}`);
  ok(/registry of listed photos on its server/.test(await page.textContent('#dupNote')), 'production note missing');
  // the different photo alone: no warning at all
  await page.evaluate(() => document.querySelectorAll('.thumb .rm').forEach((b, i) => { if (i < 5) b.click(); }));   // remove photos 1-5
  await idle(page); const w = await dupView(page);
  ok(!w.note && JSON.stringify(w.marked) === '[false]', `after removing the copies: ${JSON.stringify(w)}`);
  noErrors(errors); await ctx.close();
});

await test('override: the card waits until the rescuer confirms the photo is their own; unticking takes the card down', async () => {
  const { ctx, page, errors } = await open({ registry });
  await page.setInputFiles('#photos', await pictures(page, [{ ...BASE_PIC, edit: 'mirror' }])); await idle(page);
  await setFund(page, '123456');
  let v = await dupView(page);
  ok(v.note && v.makeDisabled && /confirm that the matched photo is your own/.test(v.fundMsg), `before override: ${JSON.stringify(v)}`);
  await page.check('#dupOwn'); v = await dupView(page);
  ok(!v.makeDisabled && v.own && v.note, `after override: ${JSON.stringify(v)}`);
  await page.click('#makeCard'); await page.waitForSelector('#cardPreview:not([hidden])');
  await page.uncheck('#dupOwn'); v = await dupView(page);
  ok(v.makeDisabled && await page.isHidden('#cardPreview'), 'card still shown after the override was withdrawn');
  noErrors(errors); await ctx.close();
});

await test('a campaign card made on this device is matched later, except for the same listing', async () => {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
  let { page, errors } = await open({ ctx });
  const [orig] = await pictures(page, [BASE_PIC]);
  await page.setInputFiles('#photos', [orig]); await idle(page);
  await setFund(page, '111111'); ok(!(await dupView(page)).note, 'the first upload was flagged');
  await page.click('#makeCard'); await page.waitForSelector('#cardPreview:not([hidden])');
  const stored = await page.evaluate(() => JSON.parse(localStorage.getItem('hs-dup-v1:campaigns') || '[]'));
  ok(stored.length === 1 && stored[0].id === '111111' && stored[0].emb.length > 2000, `stored: ${JSON.stringify(stored).slice(0, 120)}`);
  noErrors(errors); await page.close();
  ({ page, errors } = await open({ ctx }));   // a later visit on the same device
  await page.setInputFiles('#photos', await pictures(page, [{ ...BASE_PIC, edit: 'crop' }])); await idle(page);
  let v = await dupView(page);
  ok(v.note && /campaign card made on this device for PetFinder\.my listing ID 111111/.test(v.which), `later upload: ${JSON.stringify(v)}`);
  await setFund(page, '111111'); v = await dupView(page);
  ok(!v.note && !v.makeDisabled, `same listing still flagged: ${JSON.stringify(v)}`);
  await page.fill('#listingId', '222222'); v = await dupView(page);
  ok(v.note && v.makeDisabled, `another listing not flagged: ${JSON.stringify(v)}`);
  // a corrupted stored list is ignored, not trusted
  await page.evaluate(() => localStorage.setItem('hs-dup-v1:campaigns', JSON.stringify([{ id: '<b>x</b>', emb: 'AAAA' }, 'junk', null])));
  ({ page, errors } = await open({ ctx }));
  await page.setInputFiles('#photos', await pictures(page, [{ ...BASE_PIC, edit: 'crop' }])); await idle(page);
  ok(!(await dupView(page)).note, 'corrupted registry entry matched');
  noErrors(errors); await ctx.close();
});

await test('timing: the check on a 12-megapixel photo with a banner', async () => {
  const { ctx, page, errors } = await open();
  await page.setInputFiles('#photos', await pictures(page, [BASE_PIC])); await idle(page);   // loads CLIP
  const t = await page.evaluate(async () => {
    const P = await import('./predict.js'), C = await import('./clip.js'), c = new OffscreenCanvas(4000, 3000), x = c.getContext('2d');
    for (let i = 0; i < 4000; i += 40) for (let j = 0; j < 3000; j += 40) { x.fillStyle = `hsl(${(i * 7 + j * 13) % 360},55%,${30 + ((i + j) % 7) * 6}%)`; x.fillRect(i, j, 40, 40); }
    const plain = await c.convertToBlob({ type: 'image/jpeg', quality: 0.85 });
    x.fillStyle = '#111'; x.fillRect(0, 2500, 4000, 500);
    const blob = await c.convertToBlob({ type: 'image/jpeg', quality: 0.85 }), { rgba, W, H } = await P.decode(blob);
    let t0 = performance.now(); C.dupBox(rgba, W, H); const trim = performance.now() - t0;
    await P.photoFeatures(plain).then((f) => f.bmp.close?.());   // warm-up
    t0 = performance.now(); await P.photoFeatures(plain).then((f) => f.bmp.close?.()); const noTrim = performance.now() - t0;
    t0 = performance.now(); const f = await P.photoFeatures(blob); const all = performance.now() - t0; f.bmp.close?.();
    const reg = Array.from({ length: 60 }, () => f.emb); t0 = performance.now(); for (let k = 0; k < 10; k++) reg.forEach((e) => C.cosine(f.emb, e)); const match = performance.now() - t0;
    return { trim: Math.round(trim), photoFeaturesNoBorder: Math.round(noTrim), photoFeaturesBanner: Math.round(all), match10x60: +match.toFixed(2) };
  });
  console.log('  timing (ms):', JSON.stringify(t));
  ok(t.match10x60 < 50, 'matching is slow');
  noErrors(errors); await ctx.close();
});

await browser.close();
const failed = results.filter((r) => r[0] === 'FAIL');
console.log(`\n${results.length - failed.length}/${results.length} passed`);
process.exit(failed.length ? 1 : 0);
