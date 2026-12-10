// Phase 0 diagnostic: reproduce the shipped baseline on the sealed snapshot, decompose it,
// and recompute the comparison set without the infrastructure categories.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { auc, brier, fnv1a } from '../lib/stat.ts';
import { buildOdds, ODDS_BASE, isPriced, INFRA, VALUE_BASE, type Snap } from '../lib/spec.ts';
import { decompose, foldA, foldB, ODDS_CFG, pricedDated, subAuc, valueFoldA, valueFoldB } from '../lib/eval.ts';

const s: Snap = JSON.parse(readFileSync('input/snapshot.json', 'utf8'));
const all = s.protocols;
const watch = new Set(s.watchlist);

const d = buildOdds(s, ODDS_BASE);
console.log('n', d.rows.length, 'k', d.names.length, 'base', (d.y.reduce((a, b) => a + b, 0) / d.y.length).toFixed(6));

const a = foldA(d, ODDS_CFG);
const b = foldB(d, ODDS_CFG, s);
console.log('fold A', JSON.stringify({ brier: a.brier, auc: a.auc, n: a.n, pos: a.pos }));
console.log('fold B', JSON.stringify({ brier: b.brier, auc: b.auc, n: b.n, pos: b.pos }));

const dec = decompose(a);
console.log('decomp A', JSON.stringify({ rel: dec.reliability, res: dec.resolution, unc: dec.uncertainty, base: dec.base }));

const split = (sc: any, keep: (i: number) => boolean, label: string) => {
  console.log(label, JSON.stringify(subAuc(sc, keep)));
};
split(a, (i) => all[i].listed_at !== null, 'A dated');
split(a, (i) => all[i].listed_at === null, 'A undated');
split(a, (i) => watch.has(all[i].slug), 'A watch');
split(a, (i) => !watch.has(all[i].slug), 'A offlist');
split(b, (i) => all[i].listed_at !== null, 'B dated');
split(b, (i) => all[i].listed_at === null, 'B undated');
split(b, (i) => watch.has(all[i].slug), 'B watch');
split(b, (i) => !watch.has(all[i].slug), 'B offlist');

const dd = buildOdds(s, { ...ODDS_BASE, subset: 'dated' });
const da = foldA(dd, ODDS_CFG);
const db = foldB(dd, ODDS_CFG, s);
console.log('dated-only A', JSON.stringify({ brier: da.brier, auc: da.auc, n: da.n, pos: da.pos }));
console.log('dated-only B', JSON.stringify({ brier: db.brier, auc: db.auc, n: db.n, pos: db.pos }));

// value baseline
const vA = valueFoldA(s, VALUE_BASE);
const vB = valueFoldB(s, VALUE_BASE);
console.log('value A oof', JSON.stringify(vA.oof));
console.log('value A in', JSON.stringify(vA.insample));
console.log('value B', JSON.stringify(vB));

// comparison set
const priced = all.filter(isPriced);
const pricedD = pricedDated(s);
const rc = all.filter((p) => p.category === 'Risk Curators');
console.log('priced', priced.length, 'dated', pricedD.length, 'rc all', rc.length, 'rc priced', rc.filter(isPriced).length);
const noInfra = all.filter((p) => isPriced(p) && !INFRA.has(p.category));
const noInfraD = noInfra.filter((p) => p.listed_at !== null);
console.log('noInfra priced', noInfra.length, 'dated', noInfraD.length, 'rc in noInfra', noInfra.filter((p) => p.category === 'Risk Curators').length);

mkdirSync('out', { recursive: true });
writeFileSync('out/phase0-raw.json', JSON.stringify({ a, b, dec, da, db, vA, vB }, null, 1));
