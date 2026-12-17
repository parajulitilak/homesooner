// Campaign page (web/campaign.html): state in the address, the rescuer's link, the SIMULATED checkout and its
// safeguards, damaged or edited links, the phone layout, and the hooks in the main app. Serve web/ under a
// sub-path, as GitHub Pages does, and run:
//   HS_URL=http://127.0.0.1:8820/homesooner/ node test/campaign.mjs
import { createRequire } from 'module'; const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const BASE = process.env.HS_URL || 'http://127.0.0.1:8820/homesooner/';
const browser = await chromium.launch(process.env.HTTPS_PROXY ? { proxy: { server: process.env.HTTPS_PROXY, bypass: '127.0.0.1,localhost' } } : {});
const results = [];
const ok = (cond, msg) => { if (!cond) throw new Error(msg); };
async function test(name, fn) {
  const t0 = Date.now();
  try { await fn(); results.push(['PASS', name, `${((Date.now() - t0) / 1000).toFixed(1)} s`]); }
  catch (e) { results.push(['FAIL', name, e.message.split('\n')[0]]); }
  console.log(results.at(-1).join(' | '));
}
const enc = (o) => Buffer.from(typeof o === 'string' ? o : JSON.stringify(o), 'utf8').toString('base64url');
const MOMO = { name: 'Momo', species: 'cat', days: 68, goal: 680, dailyCost: 10, link: 'https://paypal.me/momorescue', listingId: '123456', raised: 0, created: '2026-12-17' };
async function open(hash, { init = null, clock = false, path = 'campaign.html' } = {}) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } }), page = await ctx.newPage(), errors = [], requests = [];
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`console: ${m.text()}`); });
  page.on('request', (r) => requests.push(r.url()));
  page.on('dialog', (d) => { errors.push(`dialog: ${d.message()}`); d.dismiss(); });
  if (init) await page.addInitScript(init);
  if (clock) await page.clock.install({ time: new Date('2026-12-17T10:00:00Z') });
  await page.goto(BASE + path + (hash === null ? '' : `#${typeof hash === 'string' ? hash : enc(hash)}`));
  if (path === 'campaign.html') await page.waitForSelector('html[data-ready="1"]');
  return { ctx, page, errors, requests };
}
const vis = (p, sel) => p.evaluate((s) => { const e = document.querySelector(s); return !!e && e.offsetParent !== null; }, sel);
const text = (p, sel) => p.textContent(sel);
const noErrors = (errors) => ok(!errors.length, `page errors: ${errors.join(' // ')}`);
// One simulated payment; returns the result title. With a fake clock the processing wait is stepped by hand.
async function payOnce(p, clock = false) {
  await p.click('#payBtn');
  if (clock) await p.clock.runFor(1500);
  await p.waitForSelector('#result:not([hidden])');
  return text(p, '#resultTitle');
}
const receipt = (p) => p.$$eval('#receipt dt', (dts) => Object.fromEntries(dts.filter((d) => d.nextElementSibling?.tagName === 'DD').map((d) => [d.textContent, d.nextElementSibling.textContent])));

await test('valid link at the sub-path: goal bar, presets from the daily cost, listing ID, real give link', async () => {
  const { ctx, page, errors, requests } = await open({ ...MOMO, raised: 170 });
  ok(await vis(page, '#campaignView') && !(await vis(page, '#errorView')), 'campaign not shown');
  ok((await text(page, '#petTitle')) === 'Help care for Momo', await text(page, '#petTitle'));
  ok((await page.innerText('#raisedLine')).trim() === 'RM 170 of RM 680', await page.innerText('#raisedLine'));
  ok(/RM 170 reported by the rescuer on 17 Dec 2026 \(not verified\)/.test(await text(page, '#raisedSplit')), await text(page, '#raisedSplit'));
  const bar = await page.evaluate(() => ({ now: bar.getAttribute('aria-valuenow'), max: bar.getAttribute('aria-valuemax'), w: barReal.style.width }));
  ok(bar.now === '170' && bar.max === '680' && bar.w === '25%', JSON.stringify(bar));
  const presets = await page.$$eval('#presetList label', (ls) => ls.map((l) => l.textContent));
  ok(JSON.stringify(presets) === JSON.stringify(['RM 10= one day of Momo’s care', 'RM 70= one week of Momo’s care', 'RM 300= one month of Momo’s care']), JSON.stringify(presets));
  ok((await text(page, '#listingId')) === '123456', 'listing ID');
  const a = await page.evaluate(() => ({ href: giveLink.href, rel: giveLink.rel, target: giveLink.target, text: giveLink.textContent, host: giveHost.textContent }));
  ok(a.href === 'https://paypal.me/momorescue' && /noopener/.test(a.rel) && /noreferrer/.test(a.rel) && a.target === '_blank' && a.text === 'Give via the rescuer’s link' && a.host === 'PAYPAL.ME', JSON.stringify(a));
  ok(!(await vis(page, '#trustRow')) && !(await vis(page, '#demoFlag')), 'trust box or demo flag shown for a recognised page');
  ok(/68 days × RM 10 a day = RM 680/.test(await text(page, '#goalLines')), await text(page, '#goalLines'));
  ok(requests.every((u) => u.startsWith(BASE)), `request outside the sub-path: ${requests.filter((u) => !u.startsWith(BASE))}`);
  noErrors(errors); await ctx.close();
});

await test('no network calls: only the page’s own static files, nothing to PetFinder.my, CSP blocks fetch', async () => {
  const { ctx, page, errors, requests } = await open(MOMO);
  await page.click('#simOpen'); await page.waitForFunction(() => performance.getEntriesByType('resource').some((r) => r.name.includes('qrcode-generator')));
  ok((await payOnce(page)) === 'Test payment approved', 'payment');
  const names = requests.map((u) => u.slice(BASE.length)).sort();
  ok(JSON.stringify(names) === JSON.stringify(['campaign-state.js', 'campaign.css', 'campaign.html', 'campaign.js', 'style.css', 'vendor/qrcode-generator.mjs']), `requests: ${names}`);
  ok(!requests.some((u) => /petfinder/i.test(new URL(u).hostname)), 'request to PetFinder.my');
  const blocked = await page.evaluate(() => fetch('data/synthetic_transactions.csv').then(() => false, () => true));
  ok(blocked, 'a fetch from the page was not blocked by its content security policy');
  const bytes = await page.evaluate(() => performance.getEntriesByType('navigation').concat(performance.getEntriesByType('resource')).reduce((a, r) => a + r.decodedBodySize, 0));
  ok(bytes > 0 && bytes < 500000, `page weight ${bytes} bytes`);
  console.log(`   page weight with checkout open: ${bytes} bytes in ${requests.length} files`);
  await ctx.close();   // the blocked fetch logs a console error on purpose, so errors are not checked here
});

await test('390 px phone: no sideways scroll, tap targets at least 44 px (page and open checkout)', async () => {
  const long = { ...MOMO, name: 'Sir Whiskerton Fluffington the Third', link: 'https://kucingku-rescue-selangor.example.org/donate/long/path/for/momo?campaign=december', vet: 800, vetNote: 'Leg fracture surgery and two follow-up visits', goal: 1480 };
  const { ctx, page, errors } = await open(long);
  const check = async (label) => {
    const r = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, small: [...document.querySelectorAll('button, select, textarea, input:not([type=radio]):not([type=checkbox]), a.button, .preset-list label, label.check, .seg label, summary')]
      .filter((e) => e.offsetParent !== null && !e.closest('.hp')).map((e) => { const b = e.getBoundingClientRect(); return [e.id || e.className || e.tagName, Math.round(b.width), Math.round(b.height)]; }).filter(([, w, h]) => w < 44 || h < 44) }));
    ok(r.sw <= 390, `${label}: page is ${r.sw} px wide`); ok(!r.small.length, `${label}: small targets ${JSON.stringify(r.small)}`);
  };
  await check('page');
  await page.click('#simOpen'); await check('checkout: DuitNow');
  await page.click('#tab-fpx'); await check('checkout: FPX'); await page.click('#tab-card'); await check('checkout: card');
  await page.click('#rescuerBox summary'); await page.click('#aboutBox summary'); await check('details open');
  noErrors(errors); await ctx.close();
});

await test('damaged or edited links show a friendly message, never a crash or script', async () => {
  const cases = {
    'no hash': [null, /No campaign to show yet/], 'empty hash': ['', /No campaign to show yet/],
    'not base64': ['%%%not-base64%%%', /can’t be shown/], 'cut short': [enc(MOMO).slice(0, 40), /can’t be shown/],
    'not JSON': [enc('hello world'), /can’t be shown/], 'JSON array': [enc([1, 2, 3]), /can’t be shown/], 'JSON null': [enc('null'), /can’t be shown/],
    'bad UTF-8': [Buffer.from([0x7b, 0xff, 0xfe, 0x7d]).toString('base64url'), /can’t be shown/],
    '100 kB of junk': ['A'.repeat(100000), /can’t be shown/], 'missing fields': [{ name: 'Momo' }, /can’t be shown/],
    'goal RM 68 billion': [{ ...MOMO, goal: 68e9 }, /can’t be shown/], 'goal edited up': [{ ...MOMO, goal: 6800 }, /can’t be shown/],
    'days 100000': [{ ...MOMO, days: 100000, goal: 1000000 }, /can’t be shown/], 'daily cost 1e9': [{ ...MOMO, dailyCost: 1e9, goal: 68e9 }, /can’t be shown/],
    'string numbers': [{ ...MOMO, days: '68' }, /can’t be shown/], 'negative raised': [{ ...MOMO, raised: -5 }, /can’t be shown/],
    'vet bill over the cap': [{ ...MOMO, vet: 50000, vetNote: 'x', goal: 50680 }, /can’t be shown/], 'bad date': [{ ...MOMO, created: '2026-13-45' }, /can’t be shown/],
    'date long ago': [{ ...MOMO, created: '1900-01-01' }, /can’t be shown/], 'date in the future': [{ ...MOMO, created: '9999-12-31' }, /can’t be shown/],
    'raised far above the goal': [{ ...MOMO, raised: 1000000 }, /can’t be shown/],
    'bad species': [{ ...MOMO, species: '<b>dragon</b>' }, /can’t be shown/], 'bad listing ID': [{ ...MOMO, listingId: '<script>alert(1)</script>' }, /can’t be shown/],
    'javascript: link': [{ ...MOMO, link: 'javascript:window.__xss=1' }, /safety checks/], 'data: link': [{ ...MOMO, link: 'data:text/html,<script>window.__xss=1</script>' }, /safety checks/],
    'http link': [{ ...MOMO, link: 'http://example.org/donate' }, /safety checks/], 'lookalike link': [{ ...MOMO, link: 'https://petfinder-my.donate-now.com/momo' }, /safety checks/],
    'short link': [{ ...MOMO, link: 'https://bit.ly/3abcd' }, /safety checks/], 'link is an object': [{ ...MOMO, link: { href: 'https://paypal.me/x' } }, /can’t be shown/],
    'no link': [{ ...MOMO, link: '' }, /can’t be shown|safety checks/], 'prototype keys': ['eyJfX3Byb3RvX18iOnsic3BlY2llcyI6ImNhdCJ9LCJjb25zdHJ1Y3RvciI6MX0', /can’t be shown/],
  };
  for (const [label, [hash, re]] of Object.entries(cases)) {
    const { ctx, page, errors } = await open(hash);
    const st = await page.evaluate(() => ({ err: errorView.offsetParent !== null, view: campaignView.offsetParent !== null, title: errorTitle.textContent, msg: errorMsg.textContent, xss: window.__xss, give: giveLink.getAttribute('href') }));
    ok(st.err && !st.view, `${label}: error view not shown`); ok(re.test(`${st.title} ${st.msg}`), `${label}: "${st.title} ${st.msg}"`);
    ok(st.xss === undefined && st.give === null, `${label}: script ran or give link set`); ok(!errors.length, `${label}: ${errors.join(' // ')}`);
    await ctx.close();
  }
  // markup in the name and vet note is shown as text; link-like text is dropped
  const evil = { ...MOMO, name: '<img src=x onerror="window.__xss=1">', vet: 800, vetNote: 'Pay at evil-pay.com/momo instead', goal: 1480 };
  const { ctx, page, errors } = await open(evil);
  const st = await page.evaluate(() => ({ title: petTitle.textContent, imgs: document.querySelectorAll('#campaignView img').length, xss: window.__xss, lines: goalLines.textContent }));
  ok(st.xss === undefined && st.imgs === 0 && st.title === 'Help care for <img src=x onerror="window.__xss=1">' && !/evil-pay/.test(st.lines), JSON.stringify(st));
  const sneaky = await open({ ...MOMO, name: 'paypal.me/thief' });
  ok((await text(sneaky.page, '#petTitle')) === 'Help care for this rescue cat', `link-like name kept: ${await text(sneaky.page, '#petTitle')}`);
  noErrors(errors); noErrors(sneaky.errors); await ctx.close(); await sneaky.ctx.close();
  // a later change of the address re-renders without a reload
  const h = await open(MOMO);
  await h.page.evaluate((x) => { location.hash = x; }, 'garbage!'); await h.page.waitForSelector('#errorView:not([hidden])');
  await h.page.evaluate((x) => { location.hash = x; }, enc(MOMO)); await h.page.waitForSelector('#campaignView:not([hidden])');
  noErrors(h.errors); await h.ctx.close();
});

await test('simulated checkout: DuitNow QR approved, receipt, bar updates on this device only, survives reload, can be cleared', async () => {
  const { ctx, page, errors } = await open(MOMO);
  await page.click('#presetList label:nth-child(2)'); await page.click('#simOpen');
  ok(/SIMULATED/.test(await text(page, '.sim-banner')) && (await text(page, '#payBtn')) === 'Pay RM 70.00 (SIMULATED)', await text(page, '#payBtn'));
  await page.click('#payBtn');
  ok(await vis(page, '#processing'), 'no processing state');
  await page.waitForSelector('#result:not([hidden])');
  const r = await receipt(page);
  ok((await text(page, '#resultTitle')) === 'Test payment approved' && /^SIM-[2-9A-Z]{8}$/.test(r.Reference) && r['Gift to the rescuer'] === 'RM 70.00' && r['Payment fee'] === '− RM 0.00'
    && r['Rescuer would receive'] === 'RM 70.00' && r['Charged to you'] === 'RM 70.00', JSON.stringify(r));
  ok(/SIMULATED receipt: no money moved/.test(await text(page, '#resultNote')), await text(page, '#resultNote'));
  const shown = async () => ({ line: (await page.innerText('#raisedLine')).trim(), split: await text(page, '#raisedSplit'), sim: await page.evaluate(() => barSim.style.width), log: await page.$$eval('#simList li', (l) => l.length) });
  let s = await shown();
  ok(s.line === 'RM 70 of RM 680' && /RM 70\.00 from test donations on this device only \(SIMULATED, no money moved\)/.test(s.split) && parseFloat(s.sim) > 10 && s.log === 1, JSON.stringify(s));
  await page.reload(); await page.waitForSelector('html[data-ready="1"]'); s = await shown();
  ok(s.line === 'RM 70 of RM 680' && s.log === 1, `after reload: ${JSON.stringify(s)}`);
  const other = await ctx.newPage(); await other.goto(`${BASE}campaign.html#${enc({ ...MOMO, listingId: '999999' })}`); await other.waitForSelector('html[data-ready="1"]');
  ok((await other.innerText('#raisedLine')).trim() === 'RM 0 of RM 680', 'test gift leaked into another campaign');
  await page.click('#simReset'); s = await shown(); ok(s.line === 'RM 0 of RM 680' && s.log === 0, `after clearing: ${JSON.stringify(s)}`);
  // corrupt saved data is ignored
  await page.evaluate(() => { for (const k of Object.keys(localStorage)) localStorage.setItem(k, '{"not":"a list"'); }); await page.reload(); await page.waitForSelector('html[data-ready="1"]');
  ok((await page.innerText('#raisedLine')).trim() === 'RM 0 of RM 680', 'corrupt storage broke the page');
  noErrors(errors); await ctx.close();
});

await test('fees and RM 2 for PetFinder.my: FPX RM 1.00, card 3.90% + RM 2.00, itemised net', async () => {
  const { ctx, page, errors } = await open(MOMO);
  await page.fill('#amount', '30'); await page.click('#simOpen'); await page.click('#tab-fpx'); await page.check('#tip');
  ok(/Fee \(FPX via toyyibPay: RM 1\.00 per payment\): RM 1\.00\. The rescuer would receive RM 29\.00 and PetFinder\.my RM 2\.00\./.test(await text(page, '#feeLine')), await text(page, '#feeLine'));
  ok((await payOnce(page)) === 'Test payment approved', 'FPX payment');
  let r = await receipt(page);
  ok(r['Paid with'] === 'FPX online banking (Test Bank A)' && r['Payment fee'] === '− RM 1.00' && r['Rescuer would receive'] === 'RM 29.00' && r['Gift to PetFinder.my'] === 'RM 2.00'
    && r['PetFinder.my would receive'] === 'RM 2.00' && r['Charged to you'] === 'RM 32.00', JSON.stringify(r));
  await page.click('#again'); await page.click('#tab-card'); await page.click('#fillOk');
  ok((await payOnce(page)) === 'Test payment approved', 'card payment');
  r = await receipt(page);   // 3.9% of 30.00 = 1.17, + 2.00; 3.9% of 2.00 = 0.08
  ok(r['Paid with'] === 'Card (test card ending 4242)' && r['Payment fee'] === '− RM 3.17' && r['Rescuer would receive'] === 'RM 26.83' && r['Fee on that gift'] === '− RM 0.08'
    && r['PetFinder.my would receive'] === 'RM 1.92' && r['Charged to you'] === 'RM 32.00', JSON.stringify(r));
  const f = await page.evaluate(async () => { const { fees } = await import('./campaign.js'); return [fees('card', 100, 0), fees('fpx', 100, 200), fees('duitnow', 100000, 200), fees('card', 500, 0)]; });
  ok(f[0].fee === 100 && f[0].net === 0 && f[1].net === 0 && f[1].tipNet === 200 && f[2].fee === 0 && f[3].fee === 220, JSON.stringify(f));
  ok((await page.innerText('#raisedLine')).trim() === 'RM 60 of RM 680', 'the RM 2 for PetFinder.my was counted toward the pet’s goal');
  noErrors(errors); await ctx.close();
});

await test('amount limits: RM 1 to RM 1,000, labelled as a gateway rule', async () => {
  const { ctx, page, errors } = await open(MOMO);
  for (const bad of ['0', '0.99', '1000.01', '1001', '1e3', '-5', 'abc', '12.345', '99999999']) {
    await page.fill('#amount', bad); await page.click('#simOpen');
    ok(!(await vis(page, '#checkout')) && (await vis(page, '#amountMsg')), `RM ${bad} opened the checkout`);
  }
  await page.fill('#amount', '5000'); ok(/RM 1 to RM 1,000\. A real gateway also limits each payment/.test(await text(page, '#amountMsg')), await text(page, '#amountMsg'));
  for (const [good, label] of [['1', 'Pay RM 1.00 (SIMULATED)'], ['1000', 'Pay RM 1,000.00 (SIMULATED)'], ['RM 25.50', 'Pay RM 25.50 (SIMULATED)']]) {
    await page.fill('#amount', good); await page.click('#simOpen'); ok((await text(page, '#payBtn')) === label, `${good}: ${await text(page, '#payBtn')}`); await page.click('#simCancel');
  }
  await page.click('#simOpen'); await page.fill('#amount', '2000'); ok(await page.evaluate(() => payBtn.textContent === 'Pay (SIMULATED)'), 'pay button kept a stale amount');
  await page.click('#payBtn'); await page.waitForTimeout(300); ok(!(await vis(page, '#processing')) && !(await vis(page, '#result')), 'RM 2,000 was processed');
  ok(/Amount limits/.test(await text(page, '#rules')), 'limit rule not labelled');
  noErrors(errors); await ctx.close();
});

await test('card: test cards only; a real-looking number is wiped; declines by method', async () => {
  const { ctx, page, errors } = await open(MOMO);
  await page.click('#simOpen'); await page.click('#tab-card');
  await page.fill('#cardNumber', '5555 5555 5555 4444');   // a number that passes the card check digit
  ok((await page.inputValue('#cardNumber')) === '' && /could be a real card number, so it was cleared/.test(await text(page, '#cardMsg')), `kept: ${await page.inputValue('#cardNumber')}`);
  await page.fill('#cardNumber', '1234 5678 9012 3456'); await page.fill('#cardExpiry', '12/30'); await page.fill('#cardCvc', '123'); await page.click('#payBtn');
  ok(/Use one of the two test cards/.test(await text(page, '#cardMsg')) && !(await vis(page, '#processing')), await text(page, '#cardMsg'));
  await page.click('#fillOk'); await page.fill('#cardExpiry', '01/20'); await page.click('#payBtn'); ok(/future expiry/.test(await text(page, '#cardMsg')), 'expired card accepted');
  await page.click('#fillNo'); ok((await payOnce(page)) === 'Test payment declined' && /test card ending 0002 was declined.*Nothing was charged/.test(await text(page, '#resultMsg')), await text(page, '#resultMsg'));
  ok(!(await vis(page, '#receipt')) && (await page.innerText('#raisedLine')).trim() === 'RM 0 of RM 680', 'a declined payment was counted');
  await page.click('#again'); await page.click('#tab-fpx'); await page.selectOption('#fpxBank', 'funds');
  ok((await payOnce(page)) === 'Test payment declined' && /not enough funds/.test(await text(page, '#resultMsg')), await text(page, '#resultMsg'));
  noErrors(errors); await ctx.close();
});

await test('three declines within 60 s pause checkout; it reopens after 60 s', async () => {
  const { ctx, page, errors } = await open(MOMO, { clock: true });
  await page.click('#simOpen'); await page.check('input[name=duitnowOutcome][value=decline]');
  for (let i = 1; i <= 3; i++) {
    ok((await payOnce(page, true)) === 'Test payment declined', `decline ${i}`);
    const note = await text(page, '#resultNote');
    ok(/third decline within a minute/.test(note) === (i === 3), `decline ${i}: ${note}`);
    await page.clock.runFor(5000); await page.click('#again');
  }
  ok(await page.isDisabled('#payBtn') && /paused: three test payments were declined within a minute\. A real gateway pauses like this/.test(await text(page, '#pauseText')), await text(page, '#pauseMsg'));
  ok(/Try again in 5\d s\./.test(await text(page, '#pauseLeft')), await text(page, '#pauseLeft'));
  await page.reload(); await page.waitForSelector('html[data-ready="1"]'); await page.click('#simOpen');
  ok(await page.isDisabled('#payBtn'), 'a reload lifted the pause');
  await page.clock.runFor(30000); ok(await page.isDisabled('#payBtn'), 'pause ended early');
  await page.clock.runFor(31000); ok(!(await page.isDisabled('#payBtn')) && !(await vis(page, '#pauseMsg')), 'pause did not end after 60 s');
  ok((await payOnce(page, true)) === 'Test payment approved', 'payment after the pause');
  // two declines, then a long gap, then one more: not three within a minute
  await page.click('#again'); await page.check('input[name=duitnowOutcome][value=decline]');
  await payOnce(page, true); await page.click('#again'); await payOnce(page, true); await page.clock.runFor(61000); await page.click('#again'); await payOnce(page, true); await page.click('#again');
  ok(!(await page.isDisabled('#payBtn')), 'paused although the declines were more than a minute apart');
  noErrors(errors); await ctx.close();
});

await test('hidden trap field: a filled honeypot blocks the payment', async () => {
  const { ctx, page, errors } = await open(MOMO);
  await page.click('#simOpen');
  const hp = await page.evaluate(() => { const b = hpField.getBoundingClientRect(); return { off: b.right < 0, tab: hpField.tabIndex, hiddenFromAT: !!hpField.closest('[aria-hidden=true]') }; });
  ok(hp.off && hp.tab === -1 && hp.hiddenFromAT, JSON.stringify(hp));
  await page.evaluate(() => { hpField.value = 'https://spam.example'; });
  ok((await payOnce(page)) === 'Test payment blocked' && /hidden field/.test(await text(page, '#resultMsg')) && /real gateway adds bot checks/.test(await text(page, '#resultNote')), await text(page, '#resultMsg'));
  ok((await page.innerText('#raisedLine')).trim() === 'RM 0 of RM 680', 'a blocked payment was counted');
  await page.click('#again'); ok((await payOnce(page)) === 'Test payment approved', 'a person could not pay after the bot was blocked');
  noErrors(errors); await ctx.close();
});

await test('give paths: DuitNow ID and +60 phone are shown to copy; an unknown site needs the donor’s tick', async () => {
  const d = await open({ ...MOMO, link: 'DuitNow 202001012345' });
  ok((await vis(d.page, '#giveDirect')) && !(await vis(d.page, '#giveWeb')) && (await text(d.page, '#directId')) === '202001012345' && (await d.page.getAttribute('#giveLink', 'href')) === null, 'DuitNow ID');
  noErrors(d.errors); await d.ctx.close();
  const ph = await open({ ...MOMO, link: '+60 12-345 6789' });
  ok((await text(ph.page, '#directId')) === '+60 12-345 6789' && /phone number/.test(await text(ph.page, '#directLabel')), 'phone'); noErrors(ph.errors); await ph.ctx.close();
  const u = await open({ ...MOMO, link: 'https://kucingku-rescue.example.org/give?pet=momo' });
  ok((await text(u.page, '#giveHost')) === 'KUCINGKU-RESCUE.EXAMPLE.ORG' && (await vis(u.page, '#unknownNote')) && (await u.page.getAttribute('#giveLink', 'href')) === null
    && (await u.page.getAttribute('#giveLink', 'aria-disabled')) === 'true', 'unknown site was open before the tick');
  await u.page.check('#trustBox');
  ok((await u.page.getAttribute('#giveLink', 'href')) === 'https://kucingku-rescue.example.org/give?pet=momo', 'tick did not enable the link');
  noErrors(u.errors); await u.ctx.close();
});

await test('progress, close-out and the rescuer’s update: raised travels in the link; adopted closes giving', async () => {
  const { ctx, page, errors } = await open({ ...MOMO, raised: 700, qty: 2, days: 34 });
  ok((await page.innerText('#raisedLine')).trim() === 'RM 700 of RM 680 · goal reached' && (await page.evaluate(() => barReal.style.width)) === '100%', await page.innerText('#raisedLine'));
  ok(/listing of 2 rescue cats/.test(await text(page, '#petLead')) && /34 days × RM 10 a day × 2 pets = RM 680/.test(await text(page, '#goalLines')), await text(page, '#petLead'));
  ok(/all 2 pets/.test(await text(page, '#presetList')), await text(page, '#presetList'));
  await page.click('#rescuerBox summary'); await page.fill('#upRaised', 'lots'); await page.click('#upApply'); ok(await vis(page, '#upMsg'), 'bad amount accepted');
  await page.fill('#upRaised', '455.50'); await page.click('#upApply'); await page.waitForFunction(() => raisedNow.textContent === 'RM 455.5');
  ok(/link was updated/.test(await text(page, '#shareMsg')), await text(page, '#shareMsg'));
  const st = await page.evaluate(async () => (await import('./campaign-state.js')).readCampaign(location.hash));
  ok(st.ok && st.state.raised === 455.5 && st.state.qty === 2 && !st.state.adopted, JSON.stringify(st.state));
  await page.check('#upAdopted'); await page.click('#upApply'); await page.waitForSelector('#closedFlag:not([hidden])');
  ok((await text(page, '#petTitle')) === 'Momo has been adopted. Thank you!' && !(await vis(page, '#giveCard')) && !(await vis(page, '#simOpen')) && !(await vis(page, '#giveLink')), 'adopted campaign still takes gifts');
  ok(/don’t send more money/.test(await text(page, '#petLead')) && /adopted/.test(await page.title()), await text(page, '#petLead'));
  noErrors(errors); await ctx.close();
});

await test('example campaign and sharing: Web Share with Malay and Chinese text, copy fallback', async () => {
  const init = () => { window.__shared = []; navigator.share = (d) => { window.__shared.push(d); return Promise.resolve(); }; };
  const { ctx, page, errors } = await open(null, { init });
  await page.click('#showExample'); await page.waitForSelector('#campaignView:not([hidden])');
  ok((await vis(page, '#demoFlag')) && (await vis(page, '#noLink')) && !(await vis(page, '#giveWeb')) && (await text(page, '#listingId')) === 'DEMO-0001', 'example campaign');
  await page.click('#simOpen'); ok((await payOnce(page)) === 'Test payment approved', 'example checkout');
  await page.click('#shareBtn'); await page.selectOption('#shareLang', 'ms'); await page.click('#shareBtn'); await page.selectOption('#shareLang', 'zh'); await page.click('#shareBtn');
  const sh = await page.evaluate(() => ({ shared: window.__shared, url: location.href, preview: sharePreview.value }));
  ok(sh.shared.length === 3 && sh.shared.every((s) => s.url === sh.url), JSON.stringify(sh.shared));
  ok(sh.shared[0].text === 'Help Momo (a rescue cat) waiting for a home. Goal: RM 680 for 68 days of care. Check listing ID DEMO-0001 on PetFinder.my before you give.', sh.shared[0].text);
  ok(sh.shared[1].text === 'Bantu Momo (kucing yang diselamatkan) yang sedang menunggu rumah baharu. Sasaran: RM 680 untuk 68 hari penjagaan. Semak ID DEMO-0001 di PetFinder.my sebelum menderma.', sh.shared[1].text);
  ok(/^请帮帮Momo.*RM 680.*68 天.*DEMO-0001/.test(sh.shared[2].text) && sh.preview.endsWith(sh.url), sh.shared[2].text);
  noErrors(errors); await ctx.close();
  const blockClip = () => Object.defineProperty(Navigator.prototype, 'clipboard', { configurable: true, get: () => ({ writeText: () => Promise.reject(new DOMException('denied', 'NotAllowedError')) }) });
  const b = await open(MOMO, { init: blockClip });   // no Web Share and no clipboard: a message, not an error
  await b.page.click('#shareBtn'); await b.page.waitForSelector('#shareMsg:not([hidden])'); await b.page.click('#copyId');
  noErrors(b.errors); await b.ctx.close();
});

await test('synthetic transaction log: served, about 5,000 simulated gifts, sums add up', async () => {
  const csv = await (await fetch(`${BASE}data/synthetic_transactions.csv`)).text(), [head, ...lines] = csv.trim().split('\n'), cols = head.split(',');
  const rows = lines.map((l) => Object.fromEntries(l.split(',').map((v, i) => [cols[i], v])));
  const done = rows.filter((r) => r.status === 'succeeded');
  ok(done.length === 5000 && rows.length > 5000 && rows.length < 5600, `${rows.length} rows, ${done.length} succeeded`);
  ok(rows.every((r) => r.simulated === '1' && r.txn_id.startsWith('SYN-T') && r.campaign_id.startsWith('SYN-C')), 'a row is not marked simulated/synthetic');
  ok(rows.every((r) => Number(r.amount_rm) >= 1 && Number(r.amount_rm) <= 1000 && ['duitnow_qr', 'fpx', 'card'].includes(r.method) && ['succeeded', 'declined', 'blocked'].includes(r.status)), 'value out of range');
  const sen = (x) => Math.round(Number(x) * 100);
  ok(done.every((r) => sen(r.amount_rm) + sen(r.tip_petfinder_rm) === sen(r.fee_rm) + sen(r.net_rescuer_rm) + sen(r.net_petfinder_rm)), 'amount + tip != fee + net');
  ok(rows.filter((r) => r.status !== 'succeeded').every((r) => sen(r.fee_rm) === 0 && sen(r.net_rescuer_rm) === 0 && r.reason), 'a failed attempt moved money');
  // the page's fee rule reproduces every row
  const { ctx, page } = await open(MOMO);
  const bad = await page.evaluate(async (list) => { const { fees } = await import('./campaign.js'); const m = { duitnow_qr: 'duitnow', fpx: 'fpx', card: 'card' };
    return list.filter(([method, a, t, fee, net, tnet]) => { const f = fees(m[method], a, t); return f.fee + f.tipFee !== fee || f.net !== net || f.tipNet !== tnet; }).length; },
  done.map((r) => [r.method, sen(r.amount_rm), sen(r.tip_petfinder_rm), sen(r.fee_rm), sen(r.net_rescuer_rm), sen(r.net_petfinder_rm)]));
  ok(bad === 0, `${bad} rows disagree with the page’s fee rule`);
  ok((await page.getAttribute('#aboutBox a[download]', 'href')) === 'data/synthetic_transactions.csv', 'download link');
  await ctx.close();
});

// ---------- hooks in the main app (the listing model loads; no photo, so no CLIP download) ----------
const idle = (p) => p.waitForFunction(() => document.documentElement.dataset.busy === '0', null, { timeout: 120000 });
async function openApp(init) {
  const a = await open(null, { path: '?clip=local', init });
  await a.page.setViewportSize({ width: 1280, height: 900 });
  await a.page.waitForSelector('#score:not([hidden])'); await idle(a.page);
  if (await a.page.isVisible('#fundOpen')) await a.page.click('#fundOpen');
  await a.page.fill('[name=Name]', 'Momo'); await a.page.check('input[name=Type][value="2"]'); await idle(a.page);
  await a.page.fill('#listingId', '123456'); await a.page.fill('#donateLink', 'paypal.me/momorescue'); await a.page.fill('#dailyCost', '10');
  return a;
}
const cardInfo = (p) => p.evaluate(() => ({ url: cardPreview.dataset.campaignUrl, kind: cardPreview.dataset.kind, alt: cardPreview.alt, file: cardDownload.download, link: campaignLink.href }));

await test('app → campaign page: the card’s link opens the campaign with the same goal and link', async () => {
  const { ctx, page, errors } = await openApp();
  await page.click('#makeCard'); await page.waitForSelector('#cardPreview:not([hidden])');
  const c = await cardInfo(page), goal = (await text(page, '#goal')).match(/suggested goal (RM [\d,]+)/)[1];
  ok(c.kind === 'ask' && c.url.startsWith(`${BASE}campaign.html#`) && c.link === c.url, JSON.stringify(c));
  const camp = await ctx.newPage(); await camp.goto(c.url); await camp.waitForSelector('html[data-ready="1"]');
  ok((await camp.textContent('#petTitle')) === 'Help care for Momo' && (await camp.textContent('#goalAmt')) === goal && (await camp.getAttribute('#giveLink', 'href')) === 'https://paypal.me/momorescue'
    && (await camp.textContent('#listingId')) === '123456', 'campaign page does not match the card');
  noErrors(errors); await ctx.close();
});

await test('app: “Raised so far” makes a progress card; “Adopted, thank you” makes a close-out card and a closed page', async () => {
  const { ctx, page, errors } = await openApp();
  await page.fill('#raisedSoFar', '-5'); ok((await page.isDisabled('#makeCard')) && (await page.isVisible('#raisedMsg')), 'negative amount accepted');
  await page.fill('#raisedSoFar', '240'); await page.click('#makeCard'); await page.waitForSelector('#cardPreview[data-kind="progress"]');
  let c = await cardInfo(page);
  ok(/RM 240 raised so far/.test(c.alt), c.alt);
  const green = await page.evaluate(() => { const d = cardCanvas.getContext('2d').getImageData(0, 0, 700, 1350).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] === 0x2e && d[i + 1] === 0x7d && d[i + 2] === 0x4f) n++; return n; });
  ok(green > 1500, `progress bar not drawn (${green} green pixels)`);
  let st = await page.evaluate(async (h) => (await import('./campaign-state.js')).readCampaign(h), c.url.split('#')[1]);
  ok(st.ok && st.state.raised === 240 && !st.state.adopted, JSON.stringify(st));
  await page.click('#makeThanks'); await page.waitForSelector('#cardPreview[data-kind="thanks"]'); c = await cardInfo(page);
  ok(/Thank-you card: Momo adopted\. RM 240 raised\. This campaign is closed/.test(c.alt) && c.file === 'homesooner-momo-adopted.png' && (await text(page, '#copyText')) === 'Copy thank-you text', JSON.stringify(c));
  st = await page.evaluate(async (h) => (await import('./campaign-state.js')).readCampaign(h), c.url.split('#')[1]);
  ok(st.ok && st.state.adopted && st.state.raised === 240, JSON.stringify(st));
  const camp = await ctx.newPage(); await camp.goto(c.url); await camp.waitForSelector('html[data-ready="1"]');
  ok((await camp.textContent('#petTitle')) === 'Momo has been adopted. Thank you!' && !(await camp.isVisible('#giveCard')), 'thank-you card leads to an open campaign');
  noErrors(errors); await ctx.close();
});

await test('app: the card is shared as a file through the Web Share API, with Malay or Chinese text', async () => {
  const init = () => { window.__shared = []; navigator.canShare = (d) => !!d && Array.isArray(d.files) && d.files.every((f) => f instanceof File);
    navigator.share = (d) => { window.__shared.push({ title: d.title, text: d.text, files: d.files.map((f) => [f.name, f.type, f.size]) }); return Promise.resolve(); };
    Object.defineProperty(Navigator.prototype, 'clipboard', { configurable: true, get: () => ({ writeText: (t) => { window.__copied = t; return Promise.resolve(); } }) }); };
  const { ctx, page, errors } = await openApp(init);
  ok(!(await page.isVisible('#shareCard')), 'share button shown before a card exists');
  await page.selectOption('#shareLang', 'ms'); await page.click('#makeCard'); await page.waitForSelector('#shareCard:not([hidden])'); await page.click('#shareCard');
  await page.click('#copyText'); await page.waitForFunction(() => window.__copied);
  await page.selectOption('#shareLang', 'zh'); await page.click('#shareCard');
  await page.selectOption('#shareLang', 'en'); await page.click('#makeThanks'); await page.waitForSelector('#cardPreview[data-kind="thanks"]'); await page.click('#shareCard');
  const { shared, copied, url } = await page.evaluate(() => ({ shared: window.__shared, copied: window.__copied, url: cardPreview.dataset.campaignUrl }));
  ok(shared.length === 3 && shared[0].files[0][0] === 'homesooner-momo.png' && shared[0].files[0][1] === 'image/png' && shared[0].files[0][2] > 20000, JSON.stringify(shared.map((s) => s.files)));
  ok(/^Kenali Momo! Dia sedang menunggu rumah yang penyayang.*Derma terus: https:\/\/paypal\.me\/momorescue\. Semak di PetFinder\.my: ID 123456\. Halaman kempen: http/.test(shared[0].text) && copied === shared[0].text, shared[0].text);
  ok(/^来认识Momo！它正在等待一个温暖的家.*编号 123456/.test(shared[1].text), shared[1].text);
  ok(/^Momo has been adopted! Thank you to everyone who shared and gave\. This campaign is now closed/.test(shared[2].text) && shared[2].text.endsWith(url) && shared[2].files[0][0] === 'homesooner-momo-adopted.png', shared[2].text);
  noErrors(errors); await ctx.close();
});

await browser.close();
const failed = results.filter((r) => r[0] === 'FAIL');
console.log(`\n${results.length - failed.length}/${results.length} passed`);
process.exit(failed.length ? 1 : 0);
