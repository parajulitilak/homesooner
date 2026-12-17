import fs from 'fs';
import { textFeats } from '../web/features.js';
const rows = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let worst = {}, bad = 0;
for (const r of rows) {
  const js = textFeats(r.Description, r.Name); let rowBad = false;
  for (const [k, pv] of Object.entries(r.py)) {
    const d = Math.abs(js[k] - pv);
    if (!(k in worst) || d > worst[k]) worst[k] = d;
    if (d > 1e-9) rowBad = true;
  }
  if (rowBad) bad++;
}
console.log(`rows=${rows.length} rows_with_any_mismatch=${bad}`);
for (const [k, d] of Object.entries(worst)) if (d > 1e-9) console.log(`  MISMATCH ${k}: max abs diff ${d}`);
if (!bad) console.log('  all text features identical in JS and Python');
