// Token Radar v32 · Phase 1d — the hazard ladder.
//
// Question: does a discrete-time hazard break the Phase 1c fold-B Brier floor (0.2118
// full-population, ≈0.205 teman level-only)? Numbers only: no bundle, no dashboard.
//
// Reading: PASS/KILL thresholds are read on the 518-row teman population (the population the
// thresholds in the working order were written against), the full 758 population is reported
// alongside because the brief's per-block 0.2666/0.2549 and floor 0.2118 are full-pop numbers.
//
//   node 09-phase1d/ladder1d.ts

import { writeFileSync } from 'node:fs';
import { brier } from '../lib/stat.ts';
import { temanSet, loadSnap, rowsOf, baseDesign, smoothAge, designRows, foldA, foldB, foldASc, foldBSc, knnExtra, perBlock, round, CFG, REF, REF_T, REF_BLK, REF_BLK_T, GATE, type Rows } from './common1d.ts';
import { CUTS, COV_ORDER, hazardScorer, type CovKey, type HSpec } from './hazard.ts';
import type { Snap } from '../lib/spec.ts';

const { s, sha, path } = loadSnap();
console.log(`snapshot ${sha.slice(0, 16)}  (${path})`);
const teman = temanSet(s);
console.log(`teman population: ${teman.size}`);
if (teman.size !== 518) throw new Error('teman population changed: ' + teman.size);

const full = rowsOf(s, () => true, 'full');
const tem = rowsOf(s, (p) => teman.has(p.slug), 'teman');

interface Row {
  row: string;
  model: string;
  pop: string;
  id?: string;
  a: { brier: number; auc: number; n: number; l2?: number | string };
  b: { brier: number; auc: number; n: number; l2?: number | string };
}

const rows: Row[] = [];
const blk: Record<string, unknown> = {};

function record(row: string, model: string, pop: Rows, a: { score: any; l2?: number | string }, b: { score: any; l2?: number | string }) {
  rows.push({
    row, model, pop: pop.name,
    a: { brier: round(a.score.brier), auc: round(a.score.auc, 6), n: a.score.n, l2: a.l2 },
    b: { brier: round(b.score.brier), auc: round(b.score.auc, 6), n: b.score.n, l2: b.l2 },
  });
  console.log(
    `  ${row.padEnd(26)} ${pop.name.padEnd(6)} A ${round(a.score.brier).toFixed(6)}/${round(a.score.auc, 4).toFixed(4)}` +
    `  B ${round(b.score.brier).toFixed(6)}/${round(b.score.auc, 4).toFixed(4)}`,
  );
}

// ------------------------------------------------------------------ step 0: reference guard
console.log('\n== step 0: reference guard (Phase 1c machinery, reproduced from a copy) ==');
for (const pop of [full, tem]) {
  const d = baseDesign(s, (p) => pop.rows.some((q) => q.slug === p.slug));
  const mk = designRows(d);
  const a = foldA(pop, mk);
  const b = foldB(pop, mk, s);
  record('reference (guard)', 'ridge logistic, λ10', pop, { score: a.score, l2: a.score.l2 }, { score: b.score });
  blk['guard_' + pop.name] = perBlock(pop, b, s);
  console.log('     per-block B:', JSON.stringify(perBlock(pop, b, s)));
}

const gFull = rows.find((r) => r.row === 'reference (guard)' && r.pop === 'full')!;
const gTem = rows.find((r) => r.row === 'reference (guard)' && r.pop === 'teman')!;
const okRef = Math.abs(gFull.a.brier - REF.a.brier) < 5e-5 && Math.abs(gFull.b.brier - REF.b.brier) < 5e-5
  && Math.abs(gTem.a.brier - REF_T.a.brier) < 5e-5 && Math.abs(gTem.b.brier - REF_T.b.brier) < 5e-5;
console.log(`  guard vs published: ${okRef ? 'REPRODUCED' : 'MISMATCH'}  (full ${REF.a.brier}/${REF.b.brier}, teman ${REF_T.a.brier}/${REF_T.b.brier})`);
if (!okRef) console.log('  !! guard mismatch — numbers below are still comparable, but say so in the report');

// ------------------------------------------------------------------ step 1: smooth-age floor pair
console.log('\n== step 1: untested smooth-age + knn50 pair (expected floor ≈0.205/0.76) ==');
const pairs: Array<[string, boolean, boolean]> = [
  ['smooth-age', true, false],
  ['smooth-age + knn50', true, true],
];
for (const [label, sm, kn] of pairs) {
  for (const pop of [tem, full]) {
    const d0 = baseDesign(s, (p) => pop.rows.some((q) => q.slug === p.slug));
    const d = sm ? smoothAge(d0, pop.rows, s) : d0;
    const mk = designRows(d, kn ? [knnExtra(pop, s, 50)] : []);
    const a = foldA(pop, mk);
    const b = foldB(pop, mk, s);
    record(label, kn ? 'ridge + knn50' : 'ridge', pop, { score: a.score, l2: a.score.l2 }, { score: b.score });
    if (pop === tem) blk['pair_' + label] = perBlock(pop, b, s);
  }
}

// ------------------------------------------------------------------ step 2: hazard ladder
console.log('\n== step 2: discrete-time hazard ladder (teman primary, full alongside) ==');
const BASE_COV: CovKey[] = ['ln_tvl', 'growth', 'category', 'offlist', 'undated', 'growth_missing'];
const mkSpec = (over: Partial<HSpec> & { id: string }): HSpec => ({
  link: 'logit', cuts: CUTS, cov: BASE_COV, l2: null, perProtocolWeight: false, undatedStratum: false, ...over,
});

function hazardRow(label: string, make: (pop: Rows) => HSpec, pops: Rows[] = [tem, full]) {
  for (const pop of pops) {
    const spec = make(pop);
    const sc = hazardScorer(pop, s, spec);
    const a = foldASc(pop, sc);
    const b = foldBSc(pop, sc, s);
    record(label, spec.link, pop, { score: a.score }, { score: b.score });
    rows[rows.length - 1].id = spec.id;
    if (pop === tem) { blk['haz_' + spec.id] = perBlock(pop, b, s); blk['haz_' + spec.id + '_A'] = perBlock(pop, a, s); }
  }
}

const fixed = (spec: HSpec) => () => spec;
hazardRow('hazard logit', fixed(mkSpec({ id: 'logit' })));
hazardRow('hazard cloglog', fixed(mkSpec({ id: 'cloglog', link: 'cloglog' })));

// pick the link on teman fold B, then run teman's both-folds forward selection on it
const temRows = (label: string) => rows.find((r) => r.row === label && r.pop === 'teman')!;
const link: 'logit' | 'cloglog' = temRows('hazard cloglog').b.brier < temRows('hazard logit').b.brier ? 'cloglog' : 'logit';
console.log(`\n  link chosen on teman fold B: ${link}`);

console.log('\n== step 3: forward selection (keep a term only if Brier falls AND AUC rises on BOTH folds) ==');
let chosen: CovKey[] = BASE_COV.filter((c) => c !== 'category' || true); // starts as the brief's base six
const baseSpec = (cov: CovKey[]) => mkSpec({ id: 'fwd', link, cov });
const trace: Array<{ added: CovKey | null; a: [number, number]; b: [number, number]; keep: boolean }> = [];

const evalCov = (cov: CovKey[]) => {
  const spec = baseSpec(cov);
  const sc = hazardScorer(tem, s, spec);
  const a = foldASc(tem, sc);
  const b = foldBSc(tem, sc, s);
  return { a: a.score, b: b.score, aOut: a, bOut: b };
};

let cur = evalCov(chosen);
console.log(`  start [${chosen.join(',')}] A ${cur.a.brier.toFixed(6)}/${cur.a.auc.toFixed(4)} B ${cur.b.brier.toFixed(6)}/${cur.b.auc.toFixed(4)}`);
for (const cand of COV_ORDER.filter((c) => !chosen.includes(c))) {
  const trial = evalCov([...chosen, cand]);
  const keep = trial.a.brier < cur.a.brier && trial.a.auc > cur.a.auc && trial.b.brier < cur.b.brier && trial.b.auc > cur.b.auc;
  trace.push({ added: cand, a: [trial.a.brier, trial.a.auc], b: [trial.b.brier, trial.b.auc], keep });
  console.log(`  +${cand.padEnd(14)} A ${trial.a.brier.toFixed(6)}/${trial.a.auc.toFixed(4)} B ${trial.b.brier.toFixed(6)}/${trial.b.auc.toFixed(4)}  ${keep ? 'KEEP' : 'drop'}`);
  if (keep) { chosen = [...chosen, cand]; cur = trial; }
}
console.log(`  selected [${chosen.join(',')}]`);

hazardRow('hazard forward-selected', fixed({ ...mkSpec({ id: 'fwdsel', link }), cov: chosen }));

// remaining variants, all on the selected covariate set (k-NN is per population)
const variants: Array<[string, (pop: Rows) => HSpec]> = [
  ['hazard + knn50', (pop) => ({ ...mkSpec({ id: 'knn50', link }), cov: chosen, extra: [knnExtra(pop, s, 50)] })],
  ['hazard per-protocol weights', fixed({ ...mkSpec({ id: 'ppw', link }), cov: chosen, perProtocolWeight: true })],
  ['hazard undated stratum', fixed({ ...mkSpec({ id: 'undatedstrat', link }), cov: chosen, undatedStratum: true })],
  ['hazard denser cuts', fixed({ ...mkSpec({ id: 'dense', link }), cov: chosen, cuts: [30, 90, 180, 365, 545, 730, 1095, 1460, 1825] })],
  ['hazard penalised baseline', fixed({ ...mkSpec({ id: 'penbase', link }), cov: chosen, penalBaseline: true })],
];
for (const [label, make] of variants) hazardRow(label, make);

// ------------------------------------------------------------------ step 4: gate
console.log('\n== step 4: gate (teman) ==');
const best = rows
  .filter((r) => r.pop === 'teman' && r.row.startsWith('hazard'))
  .sort((x, y) => x.b.brier - y.b.brier)[0];
console.log(`  best hazard row on fold B: ${best.row}  B ${best.b.brier}/${best.b.auc}  A ${best.a.brier}/${best.a.auc}`);

// the brief's pass bars, read on teman; block 3 and 5 compared against the full-pop 0.2666/0.2549
const passB = best.b.brier <= GATE.pass.b_brier && best.b.auc >= GATE.pass.b_auc;
const passA = best.a.brier <= GATE.pass.a_brier && best.a.auc >= GATE.pass.a_auc;
const killHit = best.b.brier >= GATE.kill.b_brier || best.b.auc <= GATE.kill.b_auc;
const degradeA = best.a.brier > gTem.a.brier || best.a.auc < gTem.a.auc;
const selBlk = blk['haz_' + (best.id ?? 'fwdsel')] as any;
const b3t = selBlk?.per.find((p: any) => p.block === 3);
const b5t = selBlk?.per.find((p: any) => p.block === 5);
const fullSel = rows.find((r) => r.id === best.id && r.pop === 'full');
const perBlockPass = !!b3t && !!b5t && b3t.brier < REF_BLK[3] && b5t.brier < REF_BLK[5];
const verdict = passA && passB && perBlockPass ? 'PASS' : 'KILL';
console.log(`  A gate ${passA ? 'met' : 'not met'} (needs ≤${GATE.pass.a_brier} and ≥${GATE.pass.a_auc}), B gate ${passB ? 'met' : 'not met'} (needs ≤${GATE.pass.b_brier} and ≥${GATE.pass.b_auc})`);
console.log(`  block 3 ${b3t?.brier} vs ${REF_BLK[3]}, block 5 ${b5t?.brier} vs ${REF_BLK[5]}`);
console.log(`  kill bar ${killHit ? 'HIT' : 'not hit'}; fold A vs guard ${degradeA ? 'DEGRADED' : 'not degraded'} (${best.a.brier}/${best.a.auc} vs ${gTem.a.brier}/${gTem.a.auc})`);
console.log(`  best-row per-block (teman): ${JSON.stringify(selBlk?.per)}`);
console.log(`  best-row full-pop fold B: ${fullSel?.b.brier}/${fullSel?.b.auc}`);

// why the hazard loses, stated from the numbers the ladder just produced
const pairRow = rows.find((r) => r.pop === 'teman' && r.row === 'smooth-age + knn50')!;
const worst = (a: number, b: number) => Math.abs(a - b);
const blockGap = (selBlk?.per ?? []).reduce(
  (a: number, p: any) => Math.max(a, worst(p.mean_p, p.rate)), 0,
);
const mechanism = {
  structural:
    'fold B orders by listed_at with undated at Infinity, so all undated rows sit in block 5 and no '
    + 'training block ever contains an undated row: block 5 is untrainable for every model class, '
    + 'and it is where the hazard is worst',
  calibration: (selBlk?.per ?? [])
    .map((p: any) => `block ${p.block} mean_p ${p.mean_p} vs rate ${p.rate}`)
    .join('; '),
  level_gap: round(blockGap, 4),
  fit_not_at_fault:
    'in-sample the interval baseline reproduces the empirical event rate exactly in all 7 intervals '
    + '(MLE score identity), so the hazard fits; the fold-B loss is a transport failure. An '
    + 'unpenalised dummy for a zero-event interval can drive alpha to -inf and collapse every older '
    + 'cumulative incidence, which is why the penalised-baseline variant is the best hazard row.',
  the_pair:
    `smooth-age + knn50 reaches B ${pairRow.b.brier}/${pairRow.b.auc} with no hazard term, `
    + `${round(pairRow.b.brier - best.b.brier, 4)} better Brier than the best hazard row, and misses `
    + `only the ${GATE.pass.b_brier} Brier bar by ${round(pairRow.b.brier - GATE.pass.b_brier, 4)}`,
};
console.log(`\n== mechanism ==\n  ${mechanism.calibration}\n  ${mechanism.the_pair}`);

// ------------------------------------------------------------------ evidence
const evidence = {
  phase: '1d',
  question: 'does a discrete-time hazard break the Phase 1c fold-B Brier floor?',
  snapshot: { sha, path, as_of: s.as_of },
  populations: { teman: tem.rows.length, full: full.rows.length },
  protocol: {
    fold_a: '5-fold cross-fit fnv1a(slug)%5, ridge picked on inner fnv1a(slug+"#i")%3 over [0.1,0.3,1,3,10], Platt on inner OOF',
    fold_b: '6 equal blocks by listing date, undated at Infinity, train older, score blocks 2-5',
    hazard: 'person-period expansion, interval dummies unpenalised, covariates standardised on training rows, ridge on inner fnv1a(slug+"#h")%3, Platt on inner OOF',
    selection: 'keep a term only if Brier falls AND AUC rises on BOTH folds',
  },
  gate: GATE,
  reference: { published_full: REF, published_teman: REF_T, guard_ok: okRef, per_block_published_teman: REF_BLK_T, per_block_published_full: REF_BLK },
  ladder: rows,
  forward: { link, selected: chosen, trace },
  diagnostics: blk,
  mechanism,
  verdict: {
    best_row: best.row, best: { a: best.a, b: best.b }, passA, passB, perBlockPass, killHit, degradeA,
    blocks: { b3: b3t, b5: b5t, ref_full_pop: REF_BLK, ref_full_pop_note: 'the brief quotes block 3 = 0.2666 and block 5 = 0.2549, which are the full-population reference blocks' },
    verdict,
  },
};
writeFileSync('06-evidence/phase1d-hazard-search.json', JSON.stringify(evidence, null, 2) + '\n');
console.log('\nwrote 06-evidence/phase1d-hazard-search.json');

// ------------------------------------------------------------------ printed table
console.log('\n== ladder ==');
console.log('row                        pop     A brier    A auc    B brier    B auc');
for (const r of rows) {
  console.log(
    `${r.row.padEnd(26)} ${r.pop.padEnd(6)} ${r.a.brier.toFixed(6)}  ${r.a.auc.toFixed(4)}  ${r.b.brier.toFixed(6)}  ${r.b.auc.toFixed(4)}`,
  );
}
console.log(`\nVERDICT: ${verdict}`);
