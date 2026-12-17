// Sponsor pool page (web/sponsor.html): made-up roster scored live with the shipped model, budget checks, the need
// split (floor, cap, exact sum) against an equal split, the SIMULATED checkout and receipt, keyboard and phone use.
// Serve web/ under a sub-path, as GitHub Pages does, and run:
//   HS_URL=http://127.0.0.1:8820/homesooner/ node test/sponsor.mjs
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
async function open({ viewport = { width: 390, height: 844 }, clock = false } = {}) {
  const ctx = await browser.newContext({ viewport }), page = await ctx.newPage(), errors = [], requests = [];
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') errors.push(`console ${m.type()}: ${m.text()}`); });
  page.on('request', (r) => requests.push(r.url()));
  page.on('dialog', (d) => { errors.push(`dialog: ${d.message()}`); d.dismiss(); });
  if (clock) await page.clock.install({ time: new Date('2026-12-17T10:00:00Z') });
  await page.goto(BASE + 'sponsor.html');
  await page.waitForSelector('html[data-ready="1"]', { timeout: 60000 });
  return { ctx, page, errors, requests };
}
const noErrors = (errors) => ok(!errors.length, `page errors: ${errors.join(' // ')}`);
const sen = (t) => Math.round(Number(String(t).replace(/[^\d.]/g, '')) * 100);
// Amounts shown in the roster (all listings), in sen.
async function shown(page) {
  if ((await page.getAttribute('#showAll', 'aria-expanded')) !== 'true') await page.click('#showAll');
  return page.evaluate(() => [...document.querySelectorAll('#roster .pet-amt')].map((e) => e.firstChild.textContent));
}
async function setBudget(page, v) { await page.fill('#budget', v); }

await test('roster: 24 made-up listings scored on this device, labelled synthetic, own files only', async () => {
  const { ctx, page, errors, requests } = await open();
  ok(/Made-up pets, simulated checkout/.test(await page.textContent('#synthFlag')) && await page.isVisible('#synthFlag'), 'synthetic label missing');
  ok((await page.locator('#roster .pet').count()) === 8, 'short list should show 8');
  const rows = await page.evaluate(() => { document.querySelector('#showAll').click(); return [...document.querySelectorAll('#roster .pet-facts')].map((e) => e.textContent); });
  ok(rows.length === 24, `rows ${rows.length}`);
  const chances = rows.map((t) => Number(t.match(/^(\d+)% chance still waiting at 100 days/)[1]));
  ok(new Set(chances).size >= 4 && Math.min(...chances) >= 1 && Math.max(...chances) <= 99, `chances ${chances}`);
  ok(requests.every((u) => u.startsWith(new URL(BASE).origin) || u.startsWith('data:')), `outside requests: ${requests.filter((u) => !u.startsWith(new URL(BASE).origin))}`);
  ok(requests.some((u) => /model\/adoption\.onnx$/.test(u)), 'the shipped model was not loaded');
  ok(/never a judgement of worth/i.test(await page.textContent('.need-note')), 'need-based framing missing');
  ok(/project notebook/.test(await page.textContent('#ruleBox')) && /not part of that test/.test(await page.textContent('#ruleBox')), 'validation pointer missing');
  noErrors(errors); await ctx.close();
});

await test('budget validation: empty, text, too small, too large, negative, exponent; RM and commas accepted', async () => {
  const { ctx, page, errors } = await open();
  for (const [v, re] of [['', /Enter a budget/], ['abc', /as a number/], ['50', /smallest pool in this demo is RM 100/], ['4,99', /as a number/], ['1,0,0,0', /as a number/], ['12,34.5', /as a number/], ['2000000', /stops at RM 1,000,000/], ['-5', /as a number/], ['1e9', /as a number/], ['10.555', /as a number/]]) {
    await setBudget(page, v);
    const st = await page.evaluate(() => ({ msg: document.querySelector('#budgetMsg').hidden ? '' : document.querySelector('#budgetMsg').textContent,
      inv: document.querySelector('#budget').getAttribute('aria-invalid'), give: document.querySelector('#simOpen').disabled, stale: document.querySelector('#compare').classList.contains('stale') }));
    ok(re.test(st.msg) && st.inv === 'true' && st.give && st.stale, `${JSON.stringify(v)}: ${JSON.stringify(st)}`);
  }
  await setBudget(page, 'RM 12,345.67');
  ok(await page.isHidden('#budgetMsg') && !(await page.isDisabled('#simOpen')), 'RM 12,345.67 should be accepted');
  const a = await shown(page); ok(a.reduce((s, t) => s + sen(t), 0) === 1234567, `sum ${a.reduce((s, t) => s + sen(t), 0)}`);
  noErrors(errors); await ctx.close();
});

await test('split adds up to the budget to the sen, by need and equally, for awkward budgets', async () => {
  const { ctx, page, errors } = await open();
  for (const b of ['100', '101.01', '5000', '7777.77', '1000000']) {
    await setBudget(page, b);
    const need = await shown(page); await page.check('input[name=view][value=equal]'); const eq = await shown(page); await page.check('input[name=view][value=need]');
    const want = sen(b), sn = need.reduce((s, t) => s + sen(t), 0), se = eq.reduce((s, t) => s + sen(t), 0);
    ok(sn === want && se === want, `budget ${b}: need ${sn}, equal ${se}`);
    ok(Math.max(...eq.map(sen)) - Math.min(...eq.map(sen)) <= 1, `equal split not equal at ${b}`);
    const csv = decodeURIComponent((await page.getAttribute('#csvLink', 'href')).split(',').slice(1).join(','));
    const rows = csv.trim().split('\n').filter((l) => /^P\d\d,/.test(l));
    ok(rows.length === 24 && Math.round(rows.reduce((s, l) => s + Number(l.split(',')[7]) * 100, 0)) === want && /SYNTHETIC/.test(csv), `csv at ${b}`);
  }
  noErrors(errors); await ctx.close();
});

await test('floor and cap: no listing gets nothing, none gets more than 3 equal shares, money above a cap is passed on', async () => {
  const { ctx, page, errors } = await open();
  const r = await page.evaluate(async () => {
    const m = await import('./sponsor.js'), out = {};
    const check = (budget, w) => { const a = m.needSplit(budget, w), eq = budget / w.length;
      return { sum: a.reduce((s, v) => s + v, 0), min: Math.min(...a), max: Math.max(...a), eq, ints: a.every(Number.isInteger), a }; };
    out.skewed = check(500000, [1000, ...new Array(23).fill(0.001)]);          // one huge weight: capped, rest share by weight
    out.zeros = check(10000, new Array(24).fill(0));                           // no information: equal
    out.twoBig = check(123457, [50, 50, ...new Array(22).fill(1)]);
    out.small = check(10000, Array.from({ length: 24 }, (_, i) => i + 1));
    return out;
  });
  for (const [k, v] of Object.entries(r)) {
    ok(v.ints && v.min >= Math.floor(0.25 * v.eq) && v.max <= Math.ceil(3 * v.eq), `${k}: min ${v.min} max ${v.max} eq ${v.eq}`);
  }
  ok(r.skewed.sum === 500000 && r.skewed.max === Math.round(3 * r.skewed.eq) && r.skewed.min >= Math.floor(0.25 * r.skewed.eq), `skewed ${JSON.stringify(r.skewed.a)}`);
  ok(r.zeros.sum === 10000 && r.zeros.max - r.zeros.min <= 1, 'zeros not equal');
  ok(r.twoBig.sum === 123457 && r.small.sum === 10000, 'sums');
  ok(r.small.a.every((v, i) => i === 0 || v >= r.small.a[i - 1]), 'larger weight should never get less');
  noErrors(errors); await ctx.close();
});

await test('need split sends more to likely long-stay pets than an equal split; views and order agree', async () => {
  const { ctx, page, errors } = await open();
  const need = Number((await page.textContent('#needShare')).replace('%', '')), eq = Number((await page.textContent('#equalShare')).replace('%', ''));
  ok(need > eq, `need ${need}% vs equal ${eq}%`);
  const rows = await page.evaluate(() => { document.querySelector('#showAll').click(); return [...document.querySelectorAll('#roster .pet')].map((li) => ({
    amt: li.querySelector('.pet-amt').firstChild.textContent, p: Number(li.querySelector('.pet-facts').textContent.match(/^(\d+)%/)[1]) })); });
  const amts = rows.map((r) => sen(r.amt));
  ok(amts.every((v, i) => i === 0 || v <= amts[i - 1]), 'roster not sorted by amount');
  const top = rows.slice(0, 6).reduce((s, r) => s + r.p, 0) / 6, bottom = rows.slice(-6).reduce((s, r) => s + r.p, 0) / 6;
  ok(top > bottom, `top six average ${top}% vs bottom six ${bottom}%`);
  console.log(`   measured at RM 5,000: ${need}% by need vs ${eq}% equal; largest ${rows[0].amt}, smallest ${rows.at(-1).amt}`);
  noErrors(errors); await ctx.close();
});

await test('simulated checkout: labelled, approve gives a receipt with the long-stay share, decline and bot trap', async () => {
  const { ctx, page, errors } = await open({ clock: true });
  await setBudget(page, '5000');
  await page.click('#simOpen');
  ok(/SIMULATED checkout\. Do not enter real payment details\./.test(await page.textContent('.sim-banner')), 'banner');
  ok(/^Pay RM 5,000\.00 \(SIMULATED\)$/.test(await page.textContent('#payBtn')), await page.textContent('#payBtn'));
  ok(/FPX via toyyibPay: RM 1\.00 per payment\): RM 1\.00\. The pool would receive RM 4,999\.00/.test(await page.textContent('#feeLine')), await page.textContent('#feeLine'));
  await page.click('#payBtn'); await page.clock.runFor(1500); await page.waitForSelector('#result:not([hidden])');
  ok((await page.textContent('#resultTitle')) === 'Test payment approved', await page.textContent('#resultTitle'));
  const head = await page.textContent('#receiptHead');
  ok(/^\d+% of your RM goes to pets predicted to wait 100\+ days \(split equally: \d+%\)\.$/.test(head), head);
  const receipt = await page.textContent('#receipt');
  ok(/SIM-[2-9A-Z]{8}/.test(receipt) && /Split across the pets\s*RM 4,999\.00/.test(receipt) && /SIMULATED receipt: no money moved/.test(await page.textContent('#resultNote')), receipt);
  ok((await page.evaluate(() => document.activeElement.id)) === 'resultTitle', 'focus not on the result');
  // decline via DuitNow, then the hidden bot field
  await page.click('#again'); await page.click('#tab-duitnow'); await page.check('input[name=duitnowOutcome][value=decline]');
  ok(/free for consumers\): RM 0\.00\. The pool would receive RM 5,000\.00/.test(await page.textContent('#feeLine')), 'duitnow fee');
  await page.click('#payBtn'); await page.clock.runFor(1500); await page.waitForSelector('#result:not([hidden])');
  ok((await page.textContent('#resultTitle')) === 'Test payment declined' && await page.isHidden('#receiptHead') && await page.isHidden('#receipt'), 'decline');
  await page.click('#again'); await page.check('input[name=duitnowOutcome][value=approve]'); await page.evaluate(() => { document.querySelector('#hpField').value = 'bot'; });
  await page.click('#payBtn'); await page.clock.runFor(1500); await page.waitForSelector('#result:not([hidden])');
  ok((await page.textContent('#resultTitle')) === 'Test payment blocked', 'trap');
  // changing the budget while a payment is processing abandons it: no receipt for the old amount appears later
  await page.click('#again'); await page.evaluate(() => { document.querySelector('#hpField').value = ''; }); await page.click('#payBtn');
  await setBudget(page, '100000'); await page.clock.runFor(1500);
  ok(await page.isHidden('#result') && await page.isHidden('#processing') && !(await page.isDisabled('#simOpen')), 'stale receipt or stuck processing after a budget change');
  // an invalid budget closes the checkout and blocks a new one
  await page.click('#simOpen'); await setBudget(page, '5');
  ok(await page.isHidden('#checkout') && await page.isDisabled('#simOpen'), 'checkout still open with a bad budget');
  noErrors(errors); await ctx.close();
});

await test('keyboard: budget, view, show-all, checkout tabs with arrows; visible focus; labels; 44 px targets', async () => {
  const { ctx, page, errors } = await open({ viewport: { width: 1280, height: 900 } });
  const stops = [];
  for (let i = 0; i < 12 && !stops.includes('simOpen'); i++) { await page.keyboard.press('Tab'); stops.push(await page.evaluate(() => document.activeElement.id || document.activeElement.getAttribute('href') || document.activeElement.name)); }
  ok(['budget', 'budgetApply', 'simOpen'].every((s) => stops.includes(s)), `Tab order: ${stops}`);
  const ring = await page.evaluate(() => { const s = getComputedStyle(document.activeElement); return `${s.outlineStyle} ${s.outlineWidth}`; });
  ok(/solid [23]px/.test(ring), `no visible focus ring: ${ring}`);
  await page.keyboard.press('Enter'); ok((await page.evaluate(() => document.activeElement.id)) === 'tab-fpx', 'checkout did not focus the method tabs');
  await page.keyboard.press('ArrowRight'); ok((await page.evaluate(() => document.activeElement.id)) === 'tab-duitnow' && await page.isVisible('#panel-duitnow'), 'arrow key');
  await page.focus('#showAll'); await page.keyboard.press('Enter'); ok((await page.locator('#roster .pet').count()) === 24, 'show all by keyboard');
  const unlabelled = await page.evaluate(() => [...document.querySelectorAll('input:not([type=hidden]), select, button')].filter((e) => e.offsetParent !== null && !e.closest('.hp'))
    .filter((e) => !(e.labels?.length || e.getAttribute('aria-label') || e.textContent.trim())).map((e) => e.id || e.name));
  ok(!unlabelled.length, `unlabelled: ${unlabelled}`);
  const small = await page.evaluate(() => [...document.querySelectorAll('button, select, input:not([type=radio]), .seg label, a.button, .top-nav a')]
    .filter((e) => e.offsetParent !== null && !e.closest('.hp')).map((e) => { const r = e.getBoundingClientRect(); return [e.id || e.textContent.trim().slice(0, 20), Math.round(r.width), Math.round(r.height)]; })
    .filter(([, w, h]) => w < 44 || h < 44));
  ok(!small.length, `small targets: ${JSON.stringify(small)}`);
  noErrors(errors); await ctx.close();
});

await test('phone at 360 px: no sideways scrolling, amounts readable, checkout fits', async () => {
  const { ctx, page, errors } = await open({ viewport: { width: 360, height: 740 } });
  await page.click('#showAll'); await page.click('#simOpen');
  const st = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth,
    wide: [...document.querySelectorAll('.pet, .tile, #checkout, .card')].filter((e) => e.getBoundingClientRect().right > 360.5).map((e) => e.id || e.className) }));
  ok(st.sw === 360 && !st.wide.length, JSON.stringify(st));
  noErrors(errors); await ctx.close();
});

await test('linked from the main page and the campaign page', async () => {
  const ctx = await browser.newContext(), page = await ctx.newPage();
  await page.goto(BASE); ok(await page.isVisible('.top-nav a[href="sponsor.html"]'), 'main page link');
  await page.goto(BASE + 'campaign.html'); ok((await page.locator('a[href="sponsor.html"]').count()) >= 1, 'campaign page link');
  await page.goto(BASE + 'sponsor.html'); await page.waitForSelector('html[data-ready="1"]');
  ok(await page.locator('.top-nav a[href="./"]').count() === 1, 'no way back to the coach');
  await ctx.close();
});

await browser.close();
const failed = results.filter((r) => r[0] === 'FAIL');
console.log(`\n${results.length - failed.length}/${results.length} passed`);
process.exit(failed.length ? 1 : 0);
