// Shared by the app (app.js) and the campaign page (campaign.js): the donation-link rules, the listing-ID
// rule, the campaign state that travels in the address after "campaign.html#", and this device's storage. No DOM, no network.

// Fund limits. The goal is always days × daily cost × pets (rounded to RM 10) plus an optional vet bill.
export const COST_WARN = 30, COST_MAX = 100, VET_MAX = 5000, MAX_DAYS = 100, QTY_MAX = 20, RAISED_MAX = 1000000;
export const money = (x) => `RM ${Number(x).toLocaleString('en-MY', { maximumFractionDigits: 2 })}`;
export const careGoal = (days, dailyCost, qty) => Math.round((days * dailyCost * qty) / 10) * 10;

// Donation link rules: https only, or a DuitNow ID, or a +60 phone number. Known payment pages pass; names that
// imitate PetFinder.my, an SPCA or a payment brand are blocked; any other site needs the rescuer to confirm it.
const RAILS = ['paypal.me', 'paypal.com', 'toyyibpay.com', 'billplz.com', 'maybank2u.com.my', 'cimbclicks.com.my', 'cimb.com.my',
  'pbebank.com', 'rhbgroup.com', 'hlb.com.my', 'ambank.com.my', 'bankislam.com', 'touchngo.com.my', 'gofundme.com',
  'give.asia', 'simplygiving.com', 'ko-fi.com', 'buymeacoffee.com', 'wa.me', 'petfinder.my', 'spca.org.my'];
const BRANDS = [['petfinder', 'PetFinder.my', ['petfinder.my']], ['spca', 'an SPCA', ['spca.org.my']], ['paypal', 'PayPal', ['paypal.me', 'paypal.com']],
  ['maybank', 'Maybank', ['maybank2u.com.my']], ['toyyibpay', 'ToyyibPay', ['toyyibpay.com']], ['billplz', 'Billplz', ['billplz.com']],
  ['gofundme', 'GoFundMe', ['gofundme.com']], ['duitnow', 'DuitNow', []]];
// Short links, link-in-bio pages, forms and chat invites: each hides where the money would really go.
const SHORTENERS = ['bit.ly', 'bitly.com', 'tinyurl.com', 't.co', 'goo.gl', 's.id', 'cutt.ly', 'cutt.us', 'rb.gy', 'is.gd', 'v.gd', 'ow.ly', 'buff.ly',
  'lnkd.in', 'shorturl.at', 'shorturl.asia', 'tiny.cc', 'tiny.one', 'rebrand.ly', 't.ly', 'adf.ly', 'shorte.st', 'lnk.to', 'qrco.de', 'linktr.ee',
  'linkin.bio', 'bio.link', 'beacons.ai', 'taplink.cc', 'forms.gle', 't.me', 'telegram.me'];
const GENERIC = new Set(['www', 'com', 'my', 'org', 'net', 'co', 'gov', 'edu', 'io', 'me', 'app', 'asia', 'info', 'page', 'site']);
const onDomain = (host, d) => host === d || host.endsWith('.' + d);
function lev(a, b) {
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    prev = cur;
  }
  return prev[b.length];
}
const deglyph = (s) => s.replace(/rn/g, 'm').replace(/vv/g, 'w').replace(/[01345789]/g, (d) => ({ 0: 'o', 1: 'l', 3: 'e', 4: 'a', 5: 's', 7: 't', 8: 'b', 9: 'g' }[d]));
export function lookalike(host) {
  const labels = host.split('.'), flat = deglyph(host.replace(/[.-]/g, ''));
  for (const [brand, name, official] of BRANDS) {
    if (official.some((d) => onDomain(host, d))) continue;
    if (brand.length >= 6 && flat.includes(brand)) return name;
    for (const label of labels) {
      if (GENERIC.has(label)) continue;
      const tokens = [deglyph(label.replace(/-/g, '')), ...label.split('-').map(deglyph)];
      if (tokens.some((t) => t.startsWith(brand) || t.endsWith(brand) || (t.length >= 3 && lev(t, brand) <= (brand.length >= 6 ? 2 : 1)))) return name;
    }
  }
  return null;
}
// A DuitNow ID is a phone number, an identity-card number or a business registration number: digits, with
// spaces or hyphens, and at most one letter at the end (old registration numbers). Never free text.
const DUITNOW_ID = /^(?=(?:\D*\d){6,20}\D*$)\d[\d -]*\d(?:-?[A-Za-z])?$/;
const MY_PHONE = /^\+60[\s-]?\d(?:[\s-]?\d){7,9}$/;
export function checkLink(raw) {
  const s = String(raw || '').trim().replace(/\s+/g, ' ');
  if (!s) return { level: 'empty', ok: false, msg: '' };
  const bad = (msg) => ({ level: 'error', ok: false, msg });
  if (s.length > 200) return bad('That is too long for a card (over 200 characters). Use the short address of your donation page.');
  const duit = s.match(/^duit\s*now(?:\s*id)?\s*[:#-]?\s*(.+)$/i);
  if (duit) {
    const id = duit[1].trim();
    if (MY_PHONE.test(id) || DUITNOW_ID.test(id)) return { level: 'duitnow', ok: true, value: `DuitNow ${id}`, big: `DuitNow: ${id}`, msg: 'DuitNow ID. Check that it is typed exactly right.' };
    return bad('That DuitNow ID doesn’t look right. Use your registered phone (+60…) or business number, e.g. “DuitNow 202001012345”.');
  }
  if (/^\+/.test(s)) return MY_PHONE.test(s) ? { level: 'phone', ok: true, value: s, big: s, msg: 'Malaysian phone number for DuitNow or a bank transfer. Check every digit.' }
    : bad('Phone numbers must be Malaysian, written as +60 followed by 8 to 10 digits, e.g. +60 12-345 6789.');
  if (/^0\d[\d\s-]{6,}$/.test(s)) return bad('Write the phone number with +60, e.g. +60 12-345 6789.');
  let str = s;
  const scheme = str.match(/^([a-z][a-z0-9+.-]*):/i);
  if (scheme && !/^https?$/i.test(scheme[1])) return bad('That isn’t a web page address. Paste an https:// donation page, “DuitNow” and your ID, or a +60 phone number.');
  if (/^http:/i.test(str)) return bad('Use a secure address that starts with https:// (plain http:// links can be changed on the way).');
  if (!scheme) { if (/^[^\s/?#:@]+\.[a-z]{2,}(?:[/?#]|$)/i.test(str)) str = 'https://' + str; else return bad('That isn’t a web page address. Paste an https:// donation page, “DuitNow” and your ID, or a +60 phone number.'); }
  let u; try { u = new URL(str); } catch { return bad('That address can’t be read. Copy it again from your browser’s address bar.'); }
  if (u.protocol !== 'https:') return bad('Use a secure address that starts with https://.');
  if (/\s/.test(str)) return bad('A web address can’t contain spaces.');
  if (u.username || u.password || /@/.test(str.split(/[/?#]/, 3)[2] || '')) return bad('Addresses with a name and “@” before the site can hide where the link really goes.');
  const host = u.hostname.toLowerCase().replace(/\.$/, '');
  if (host.split('.').some((l) => l.startsWith('xn--'))) return bad('Addresses with special or non-Latin letters can imitate other sites, so they can’t go on a card.');
  if (/^[\d.]+$/.test(host) || host.startsWith('[')) return bad('Use a named web address, not a number address.');
  if (!host.includes('.') || host === 'localhost' || host.endsWith('.local')) return bad('That isn’t a public web address.');
  if (u.port) return bad('Donation pages don’t need a port number (“:1234”) in the address.');
  if (SHORTENERS.some((d) => onDomain(host, d))) return bad('Short links, link pages and chat invites hide where money goes. Paste the full address of your donation page.');
  const like = lookalike(host);
  if (like) return bad(`“${host}” looks like ${like} but isn’t its official site, so it can’t go on a card. Scam pages often copy well-known names. Use your own page, a DuitNow ID or a +60 number.`);
  const site = host.replace(/^www\./, ''), rest = (u.pathname === '/' ? '' : u.pathname) + u.search + u.hash;
  const base = { ok: true, value: u.href, host, site, rest };
  if (RAILS.some((d) => onDomain(host, d))) return { ...base, level: 'rail', msg: `Recognised payment page: ${site}` };
  return { ...base, level: 'unknown', msg: `HomeSooner doesn’t recognise ${site}. Tick the box below to confirm it is your own page; the card prints ${site} in large letters so donors can see where money goes.` };
}
export function parseListingId(raw) {
  let s = String(raw || '').trim();
  if (!s) return { ok: false, empty: true, msg: '' };
  if (/petfinder\.my/i.test(s) || s.includes('/')) {   // a pasted listing address: keep the one long number in it
    const nums = s.match(/\d{4,}/g) || [];
    if (nums.length !== 1) return { ok: false, msg: 'Enter just the listing ID from your PetFinder.my listing, not the whole address.' };
    s = nums[0];
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9-]{2,19}$/.test(s)) return { ok: false, msg: 'Use the ID from your PetFinder.my listing: 3 to 20 letters or numbers.' };
  return { ok: true, id: s };
}

// ---------- campaign state ----------
// State: { name, species, days, goal, dailyCost, link, listingId, raised, created } plus, when present,
// qty (pets in the listing), vet and vetNote (the one-off vet bill), adopted (1 once the pet has a home) and
// demo (1 for the built-in example, which has no donation link). `link` is an https:// address,
// "DuitNow <id>" or a +60 phone number. Encoded as base64url of the UTF-8 JSON after "campaign.html#".
function b64url(str) { let bin = ''; for (const b of new TextEncoder().encode(str)) bin += String.fromCharCode(b); return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, ''); }
export function encodeCampaign(state) { return b64url(JSON.stringify(state)); }
export function campaignUrl(state, base = location.href) { return `${new URL('campaign.html', base).href}#${encodeCampaign(state)}`; }
export function decodeCampaign(hash) {
  const s = String(hash).replace(/^#/, '').replace(/-/g, '+').replace(/_/g, '/');
  const bin = atob(s + '='.repeat((4 - (s.length % 4)) % 4));
  return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(bin, (c) => c.charCodeAt(0))));
}

// Text that came from a link is only ever shown as text. A name or note that reads like a web address,
// an e-mail or a phone number is dropped, so a campaign link cannot smuggle in a second "donate here".
const LINKISH = /[\/\\@]|www\.|\.\s?(?:com|my|me|org|net|ly|co|io|xyz|info|site|app|link|page)\b|\d[\d\s-]{5,}\d/i;
// Words that point to another way to pay, or claim a check nobody made.
const CLAIM = /verif|official|endorse|duit\s*now|pay\s*pal|may\s*bank|cimb|\bbank(?:s|ing)?\b|\bacc(?:oun)?t\b|transfer|send\s+(?:to|money)|\bpay\b|\bdonat(?:e|ion)s?\b|touch\s*.?n\s*go|\btng\b|e-?wallet/i;
// Why a pet name or vet-bill note can't be printed: 'link' (address, e-mail, phone or account number),
// 'claim' (payment or "verified" wording), or '' when it is fine. Used by the app and the campaign page.
export const riskyText = (s) => (LINKISH.test(String(s)) ? 'link' : CLAIM.test(String(s)) ? 'claim' : '');
export const RISKY_MSG = { link: 'can’t contain a web address, e-mail, phone or account number', claim: 'can’t mention payment, banks or “verified”/“official”' };
// The amount raised can be at most this many times the goal (it is typed by the rescuer, not checked).
export const RAISED_X = 3;
export const CREATED_MIN = '2026-01-01';
const tidy = (s, max) => String(s).replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2066-\u2069]/g, '').replace(/\s+/g, ' ').trim().slice(0, max);
const isDate = (s) => typeof s === 'string' && /^\d{4}-\d\d-\d\d$/.test(s) && !Number.isNaN(Date.parse(`${s}T00:00:00Z`)) && new Date(`${s}T00:00:00Z`).toISOString().slice(0, 10) === s;
const num = (x) => typeof x === 'number' && Number.isFinite(x);
const whole = (x, lo, hi) => num(x) && Number.isInteger(x) && x >= lo && x <= hi;

export const MAX_HASH = 2000;
// Reads the part after "#". Returns { ok: true, state, link } with every field checked again (a link can be
// edited by anyone), or { ok: false, code, msg }. Never throws.
export function readCampaign(hash) {
  const bad = (code, msg) => ({ ok: false, code, msg });
  const damaged = 'This campaign link is incomplete or damaged. Ask the rescuer to send it again, or scan the QR code on the card.';
  const altered = 'This campaign link has been changed or was not made by HomeSooner, so it can’t be shown.';
  const raw = String(hash ?? '').replace(/^#/, '');
  if (!raw) return bad('empty', 'This page shows one pet’s campaign. Open it from the link or QR code on a HomeSooner card.');
  if (raw.length > MAX_HASH || !/^[A-Za-z0-9_-]+$/.test(raw)) return bad('damaged', damaged);
  let o;
  try { o = decodeCampaign(raw); } catch { return bad('damaged', damaged); }
  if (o === null || typeof o !== 'object' || Array.isArray(o)) return bad('damaged', damaged);
  const get = (k) => (Object.prototype.hasOwnProperty.call(o, k) ? o[k] : undefined);
  const demo = get('demo') === 1 || get('demo') === true;
  const species = get('species'), days = get('days'), dailyCost = get('dailyCost'), goal = get('goal');
  if (species !== 'dog' && species !== 'cat') return bad('altered', altered);
  if (!whole(days, 1, MAX_DAYS) || !num(dailyCost) || dailyCost < 1 || dailyCost > COST_MAX) return bad('altered', altered);
  const qty = get('qty') === undefined ? 1 : get('qty'), vet = get('vet') === undefined ? 0 : get('vet');
  if (!whole(qty, 1, QTY_MAX) || !whole(vet, 0, VET_MAX)) return bad('altered', altered);
  // the goal must be the one the app computes: nobody can type a bigger ask into the link
  if (!num(goal) || goal <= 0 || goal !== careGoal(days, dailyCost, qty) + vet) return bad('altered', altered);
  const raised = get('raised') === undefined ? 0 : get('raised');
  if (!num(raised) || raised < 0 || raised > Math.min(RAISED_MAX, RAISED_X * goal)) return bad('altered', altered);
  const created = get('created');   // a real date, from this year on and not in the future (two days of slack for time zones)
  if (!isDate(created) || created < CREATED_MIN || Date.parse(`${created}T00:00:00Z`) > Date.now() + 2 * 864e5) return bad('altered', altered);
  const id = parseListingId(typeof get('listingId') === 'string' ? get('listingId') : '');
  if (!id.ok || id.id !== get('listingId')) return bad('altered', altered);
  const rawName = typeof get('name') === 'string' ? tidy(get('name'), 40) : '';
  const rawNote = vet > 0 && typeof get('vetNote') === 'string' ? tidy(get('vetNote'), 60) : '';
  const state = { name: riskyText(rawName) ? '' : rawName, species, days, goal, dailyCost, qty, vet,
    vetNote: riskyText(rawNote) ? '' : rawNote, listingId: id.id, raised: Math.round(raised * 100) / 100, created,
    adopted: get('adopted') === 1 || get('adopted') === true, demo, link: '' };
  let link = { level: 'none', ok: false, msg: '' };
  const rawLink = get('link');
  if (!(demo && (rawLink === undefined || rawLink === ''))) {
    if (typeof rawLink !== 'string') return bad('altered', altered);
    link = checkLink(rawLink);
    if (!link.ok) return bad('link', 'This campaign’s donation link did not pass HomeSooner’s safety checks, so the page can’t be shown. If someone sent you this link asking for money, do not pay.');
    state.link = link.value;
  }
  return { ok: true, state, link };
}
// The state to put back into an address (same field order as the app writes).
export function writeCampaign(s) {
  const o = { name: s.name, species: s.species, days: s.days, goal: s.goal, dailyCost: s.dailyCost, link: s.link, listingId: s.listingId, raised: s.raised, created: s.created };
  if (s.qty > 1) o.qty = s.qty;
  if (s.vet) { o.vet = s.vet; o.vetNote = s.vetNote; }
  if (s.adopted) o.adopted = 1;
  if (s.demo) o.demo = 1;
  return o;
}

// ---------- this device's storage (never trusted: every reader checks what it gets back) ----------
// localStorage when the browser allows it, otherwise memory for this visit only. The campaign page keeps its simulated
// donations here, and the app keeps the campaigns made on this device for the stolen-photo check.
const mem = {};
export const deviceStore = {
  get(k) { try { const v = localStorage.getItem(k); return v === null ? mem[k] : JSON.parse(v); } catch { return mem[k]; } },
  set(k, v) { mem[k] = v; try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* storage blocked: this visit only */ } },
};
