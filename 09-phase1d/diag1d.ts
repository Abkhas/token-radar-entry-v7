// Scratch: confirm the hazard's calibration converges inside the fold-B training sets.
//   node 09-phase1d/diag1d.ts
import { loadSnap, temanSet, rowsOf, round, blocksOf, asOfMs } from './common1d.ts';
import { CUTS, fitHazard, type CovKey } from './hazard.ts';
import { auc, brier } from '../lib/stat.ts';

const { s } = loadSnap();
const teman = temanSet(s);
const tem = rowsOf(s, (p) => teman.has(p.slug), 'teman');
const cov: CovKey[] = ['ln_tvl', 'growth', 'category', 'offlist', 'undated', 'growth_missing'];
const bySlug = blocksOf(s);
const blk = tem.rows.map((p) => bySlug.get(p.slug) ?? 5);
const ids = tem.rows.map((_, i) => i);

for (const link of ['logit', 'cloglog'] as const) {
  console.log('\n' + link);
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const te = ids.filter((i) => blk[i] === b);
    const f = fitHazard(tem, s, { id: 'chk', link, cuts: CUTS, cov, l2: null, perProtocolWeight: false, undatedStratum: false }, tr);
    const raw = te.map((i) => f.cum(i));
    const cal = te.map((i) => f.at(i));
    const y = te.map((i) => tem.y[i]);
    const mean = (v: number[]) => v.reduce((a, c) => a + c, 0) / v.length;
    console.log(
      `  b${b} n=${te.length} λ=${f.l2} A=${round(f.A, 3)} C=${round(f.C, 3)}` +
      ` raw ${round(brier(raw, y), 4)}/${round(auc(raw, y), 3)} mean ${round(mean(raw), 3)}` +
      ` cal ${round(brier(cal, y), 4)}/${round(auc(cal, y), 3)} mean ${round(mean(cal), 3)} rate ${round(mean(y), 3)}`,
    );
  }
}
