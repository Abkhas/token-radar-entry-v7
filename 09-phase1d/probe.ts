import { loadSnap, temanSet, rowsOf, round } from './common1d.ts';
import { CUTS, fitHazard, type CovKey } from './hazard.ts';
import { sig } from '../lib/stat.ts';
const { s } = loadSnap();
const teman = temanSet(s);
const tem = rowsOf(s, (p) => teman.has(p.slug), 'teman');
const tr = tem.rows.map((_, i) => i);
const cov: CovKey[] = ['ln_tvl', 'growth', 'category', 'offlist', 'undated', 'growth_missing'];
const F = fitHazard(tem, s, { id: 'p', link: 'logit', cuts: CUTS, cov, l2: 3, perProtocolWeight: false, undatedStratum: false }, tr);
const byJ = new Map<number, { n: number; ev: number; sh: number }>();
for (let r = 0; r < F.X.length; r++) {
  const x = F.X[r];
  let j = 0;
  for (let d = 1; d <= 6; d++) if (x[d] === 1) j = d;
  const h = sig(x.reduce((a, v, k) => a + v * F.beta[k], 0));
  const cur = byJ.get(j) ?? { n: 0, ev: 0, sh: 0 };
  cur.n++; cur.ev += F.y[r]; cur.sh += h;
  byJ.set(j, cur);
}
console.log('j rows events fitted_mean_h empirical_rate');
for (const [j, v] of [...byJ.entries()].sort((a, b) => a[0] - b[0])) {
  console.log(`  ${j} ${v.n} ${v.ev} ${round(v.sh / v.n, 4)} ${round(v.ev / v.n, 4)}`);
}
console.log('beta0', round(F.beta[0], 2), 'dummies', F.beta.slice(1, 7).map((v) => round(v, 2)).join(' '));
