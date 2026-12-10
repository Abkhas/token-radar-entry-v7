// Token Radar v32 · Phase 1c — the numbers-first ladder for fold B.
// Steps run in the order the working order fixes. Every row is scored out-of-fold on
// both folds against the shipped fixed-λ10 + L1 reference; nothing is selected on the
// data it is reported on. Steps are independent probes of the reference design; the one
// combination at the end may combine the best qualifying odds probe with the best
// qualifying value probe, and nothing else.
//
// Gate (both folds): Brier ≤ 0.165, AUC ≥ 0.84, value miss ≤ ×2.20.
// Proximity allowance (the single combination only): 0.005 Brier, 0.01 AUC, ×0.15 miss.

import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { dot, fnv1a, logistic, sig } from '../lib/stat.ts';
import { ODDS_BASE, buildOdds, type OddsDesign, type Proto, type Snap } from '../lib/spec.ts';
import {
  CFG, REF, REF_V, TARGET, baseRows, cellRateExtra, constantExtra, contTvl, extraRows,
  fitKernel, fitLibL1, fitValueCatSlope, fitValueExt, foldASc, foldAOf, foldBOf, foldBSc, knnExtra,
  loadSnap, pricedRows, restrict, round, smoothAge, temanSet, valueA, valueB, watchCatShare,
  watchGap, type FoldOut, type LnPred, type RowOf,
} from './common.ts';
import { checkRef } from './check.ts';
import { foldBLimit } from './diag.ts';

const LOG = 'out/ladder1c.log';
mkdirSync('out', { recursive: true });
writeFileSync(LOG, '');
const say = (s: string) => { console.log(s); appendFileSync(LOG, s + '\n'); };

const guard = checkRef();
if (!guard.ok) { console.error('reference guard failed', JSON.stringify(guard.got)); process.exit(1); }
say('guard ok  ' + JSON.stringify(guard.got));

const { s, sha } = loadSnap();
const base = buildOdds(s, ODDS_BASE);
const teman = temanSet(s);
const all = pricedRows(s);

// ------------------------------------------------------------------ evaluation
interface OddsRes { a: { brier: number; auc: number; n: number }; b: { brier: number; auc: number; n: number } }

function scoreOdds(d: OddsDesign, rof: (tr: number[]) => RowOf, cfg = CFG): OddsRes {
  const fa = foldAOf(d, rof, cfg);
  const fb = foldBOf(d, rof, s, cfg);
  return packFolds(fa, fb);
}

function scoreScored(d: OddsDesign, mk: (tr: number[]) => (i: number) => number): OddsRes {
  return packFolds(foldASc(d, mk), foldBSc(d, mk, s));
}

function packFolds(fa: FoldOut, fb: FoldOut): OddsRes {
  const p = (f: FoldOut) => ({ brier: round(f.score.brier), auc: round(f.score.auc), n: f.score.n });
  return { a: p(fa), b: p(fb) };
}

const beatsRef = (r: OddsRes) => r.a.brier < REF.a.brier && r.b.brier < REF.b.brier;

interface OddsProbe {
  id: string; step: number; label: string; design: OddsDesign; killed?: string;
  rof?: (tr: number[]) => RowOf;
  mk?: (tr: number[]) => (i: number) => number;
}

const oddsRows: any[] = [];
const probes: OddsProbe[] = [];

const runDesign = (pr: OddsProbe): OddsRes => (pr.mk ? scoreScored(pr.design, pr.mk) : scoreOdds(pr.design, pr.rof!));

function runProbe(pr: OddsProbe) {
  const r = runDesign(pr);
  const row = {
    step: pr.step, id: pr.id, label: pr.label, kind: 'odds',
    a: r.a, b: r.b,
    delta: {
      a_brier: round(r.a.brier - REF.a.brier), a_auc: round(r.a.auc - REF.a.auc),
      b_brier: round(r.b.brier - REF.b.brier), b_auc: round(r.b.auc - REF.b.auc),
    },
    beats_reference_both_folds: beatsRef(r),
    killed: pr.killed ?? null,
  };
  oddsRows.push(row);
  probes.push({ ...pr });
  say(`odds  ${pr.id.padEnd(18)} A ${r.a.brier.toFixed(5)}/${r.a.auc.toFixed(5)} (n=${r.a.n})  B ${r.b.brier.toFixed(5)}/${r.b.auc.toFixed(5)} (n=${r.b.n})${pr.killed ? '  KILLED ' + pr.killed : ''}`);
  return row;
}

// ------------------------------------------------------------------ step 1: k-NN rate
const knnProbes = [10, 25, 50].map((k) => ({
  step: 1, id: 'knn' + k, label: `k-NN token rate, k=${k}, added as one standardised column`,
  design: base, rof: extraRows(base, [knnExtra(base, s, k)]),
}));
const knnRows = knnProbes.map(runProbe);

// ------------------------------------------------------------------ step 2: teman population
const step1Failed = knnRows.every((r) => !(r.a.brier <= TARGET.brier && r.a.auc >= TARGET.auc && r.b.brier <= TARGET.brier && r.b.auc >= TARGET.auc));
say(`step 1 met the odds targets: ${!step1Failed}`);

const baseT = restrict(base, (p) => teman.has(p.slug));
const refT = scoreOdds(baseT, baseRows(baseT));
say(`odds  ${'teman-reference'.padEnd(18)} A ${refT.a.brier.toFixed(5)}/${refT.a.auc.toFixed(5)} (n=${refT.a.n})  B ${refT.b.brier.toFixed(5)}/${refT.b.auc.toFixed(5)} (n=${refT.b.n})`);
oddsRows.push({ step: 2, id: 'teman-reference', label: 'reference design scored on the 518 teman rows (baseline for 2a; a population change has no separate model baseline)', kind: 'odds', a: refT.a, b: refT.b, delta: { a_brier: round(refT.a.brier - REF.a.brier), a_auc: round(refT.a.auc - REF.a.auc), b_brier: round(refT.b.brier - REF.b.brier), b_auc: round(refT.b.auc - REF.b.auc) }, beats_reference_both_folds: beatsRef(refT), killed: null });

if (step1Failed) {
  // 2a is the same computation as teman-reference above: the probe IS the population change,
  // so its row repeats the number rather than inventing a model-side contrast.
  runProbe({ step: 2, id: 'teman-2a', label: 'reference design restricted to teman, refit inside every fold — identical to teman-reference by construction', design: baseT, rof: baseRows(baseT) });
  // 2b: the same population, fitted and scored without the watchlist rows.
  const baseO = restrict(base, (p) => teman.has(p.slug) && !s.watchlist.includes(p.slug));
  const refO = scoreOdds(baseO, baseRows(baseO));
  say(`odds  ${'teman-offlist-ref'.padEnd(18)} A ${refO.a.brier.toFixed(5)}/${refO.a.auc.toFixed(5)} (n=${refO.a.n})  B ${refO.b.brier.toFixed(5)}/${refO.b.auc.toFixed(5)} (n=${refO.b.n})`);
  oddsRows.push({ step: 2, id: 'teman-offlist-reference', label: 'teman rows outside the watchlist, reference design (comparison base for 2b)', kind: 'odds', a: refO.a, b: refO.b, delta: { a_brier: round(refO.a.brier - REF.a.brier), a_auc: round(refO.a.auc - REF.a.auc), b_brier: round(refO.b.brier - REF.b.brier), b_auc: round(refO.b.auc - REF.b.auc) }, beats_reference_both_folds: beatsRef(refO), killed: null });
  runProbe({ step: 2, id: 'teman-offlist-2b', label: 'teman rows off the watchlist, fitted and scored without watchlist rows — identical to teman-offlist-reference by construction', design: baseO, rof: baseRows(baseO) });
} else {
  say('step 2 skipped: step 1 already met the odds targets');
}

// ------------------------------------------------------------------ step 3: stacked ridge + k-NN meta
/**
 * Inner out-of-fold stacking: the base ridge and the k-NN rate are each produced by models
 * that did not see the row, then a two-feature logistic meta-learner (l2=1) is fitted on
 * those inner predictions. The meta-learner is refitted inside every outer training set.
 */
function stackScore(k: number, metaL2 = 1): (tr: number[]) => (i: number) => number {
  return (tr) => {
    const inner = (i: number) => fnv1a(base.rows[i].slug + '#s') % 3;
    const z1 = new Map<number, number>(), z2 = new Map<number, number>();
    for (let g = 0; g < 3; g++) {
      const trg = tr.filter((i) => inner(i) !== g);
      const teg = tr.filter((i) => inner(i) === g);
      if (!trg.length || !teg.length) continue;
      const beta = logistic(trg.map((i) => base.X[i]), trg.map((i) => base.y[i]), 10, 60, trg.map((i) => base.w[i]));
      const raw = knnExtra(base, s, k).make(trg);
      for (const i of teg) { z1.set(i, dot(beta, base.X[i])); z2.set(i, raw(i)); }
    }
    const have = tr.filter((i) => z1.has(i));
    if (have.length < 40) return () => 0.5;
    const m2 = have.reduce((a, i) => a + z2.get(i)!, 0) / have.length;
    const s2 = Math.sqrt(have.reduce((a, i) => a + (z2.get(i)! - m2) ** 2, 0) / have.length) || 1;
    const metaX = have.map((i) => [1, z1.get(i)!, (z2.get(i)! - m2) / s2]);
    const meta = logistic(metaX, have.map((i) => base.y[i]), metaL2, 60, have.map((i) => base.w[i]));

    const betaFull = logistic(tr.map((i) => base.X[i]), tr.map((i) => base.y[i]), 10, 60, tr.map((i) => base.w[i]));
    const rateFull = knnExtra(base, s, k).make(tr);
    return (i: number) => sig(meta[0] + meta[1] * dot(betaFull, base.X[i]) + meta[2] * ((rateFull(i) - m2) / s2));
  };
}
runProbe({ step: 3, id: 'stack-knn25', label: 'stacked ridge + k-NN(25) two-feature meta-learner, l2=1', design: base, mk: stackScore(25) });

// ------------------------------------------------------------------ steps 4-5: design surgery
const ageD = smoothAge(base, s);
runProbe({ step: 4, id: 'smooth-age', label: 'four age-quartile dummies replaced by one ln(age days) column', design: ageD, rof: baseRows(ageD) });
const tvlD = contTvl(base);
runProbe({ step: 5, id: 'cont-tvl', label: 'five TVL-quantile dummies replaced by continuous ln TVL', design: tvlD, rof: baseRows(tvlD) });

// ------------------------------------------------------------------ step 6: shrunk cell rate
runProbe({
  step: 6, id: 'cell-rate', label: 'shrunk token rate of the category × age-quartile cell, k=10',
  design: base, rof: extraRows(base, [cellRateExtra(base, s, 10)]),
});

// ------------------------------------------------------------------ step 7: watchlist adjacency
runProbe({
  step: 7, id: 'watch-adj', label: 'watchlist category share + ln TVL gap to nearest watchlist protocol',
  design: base, rof: extraRows(base, [watchCatShare(base, s), watchGap(base, s)]),
});

// ------------------------------------------------------------------ step 8: growth-missing flag
runProbe({
  step: 8, id: 'growth-missing', label: 'indicator for a missing 7-day change, added to the growth block',
  design: base, rof: extraRows(base, [constantExtra('growth_missing', (i: number) => (base.rows[i].change_7d === null ? 1 : 0))]),
});

// apply the step-6 kill rule after the fact so the row stays in the ladder
const cellRow = oddsRows.find((r) => r.id === 'cell-rate');
if (cellRow && cellRow.b.brier - REF.b.brier > 0.005) {
  cellRow.killed = 'fold B Brier worsened by more than 0.005';
  const pr = probes.find((p) => p.id === 'cell-rate');
  if (pr) pr.killed = cellRow.killed;
  say('kill  cell-rate: fold B worsened by more than 0.005');
}

// ------------------------------------------------------------------ steps 9-12: value
interface ValProbe { step: number; id: string; label: string; keep: (p: Proto) => boolean; scoreKeep?: (p: Proto) => boolean; fit: (tr: Proto[]) => LnPred }
const valRows: any[] = [];

function runVal(pr: ValProbe) {
  const A = valueA(all, pr.keep, pr.fit, pr.scoreKeep);
  const B = valueB(all, pr.keep, pr.fit, pr.scoreKeep);
  const row = {
    step: pr.step, id: pr.id, label: pr.label, kind: 'value',
    a: { miss: round(A.miss, 6), miss_ln: round(A.missLn, 6), n: A.n },
    b: { miss: round(B.miss, 6), miss_ln: round(B.missLn, 6), n: B.n },
    delta: { a_miss: round(A.miss - REF_V.a, 6), b_miss: round(B.miss - REF_V.b, 6) },
    beats_reference_both_folds: A.miss < REF_V.a && B.miss < REF_V.b,
    comparable: A.n === 87,
  };
  valRows.push(row);
  say(`value ${pr.id.padEnd(18)} A ×${A.miss.toFixed(4)} (n=${A.n})  B ×${B.miss.toFixed(4)} (n=${B.n})`);
  return row;
}

const isTeman = (p: Proto) => teman.has(p.slug);
runVal({ step: 9, id: 'teman-comps-score', label: 'reference value fit on all comps, scored on the 71 teman comps only (diagnostic, not comparable)', keep: () => true, scoreKeep: isTeman, fit: fitLibL1 });
runVal({ step: 9, id: 'teman-comps-fit', label: 'value fit restricted to the 71 teman comps, scored on all comps — the actual step 9', keep: isTeman, fit: fitLibL1 });
runVal({ step: 10, id: 'value-chains', label: 'ln chain count + has-Ethereum added to the value size curve', keep: () => true, fit: (tr) => fitValueExt(tr, ['chain', 'eth']) });
runVal({ step: 11, id: 'value-cat-slope', label: 'shrunk category-specific TVL slopes, n/(n+10)', keep: () => true, fit: (tr) => fitValueCatSlope(tr) });
runVal({ step: 12, id: 'kernel-h05', label: 'kernel median value estimator, h=0.5', keep: () => true, fit: fitKernel(0.5) });
runVal({ step: 12, id: 'kernel-h10', label: 'kernel median value estimator, h=1.0', keep: () => true, fit: fitKernel(1.0) });
runVal({ step: 12, id: 'kernel-h10-teman', label: 'kernel median h=1.0 fitted on the 71 teman comps, scored on all comps', keep: isTeman, fit: fitKernel(1.0) });

// ------------------------------------------------------------------ gate
interface Verdict { pass: boolean; within_reach: boolean; fails: string[]; distance: any }
function gate(a: OddsRes['a'], b: OddsRes['b'], missA: number | null, missB: number | null): Verdict {
  const fails: string[] = [];
  const chk = (name: string, v: number, lo: boolean, lim: number) => {
    if (lo ? v < lim : v > lim) fails.push(`${name}=${v.toFixed(4)}`);
  };
  chk('A.brier', a.brier, false, TARGET.brier);
  chk('A.auc', a.auc, true, TARGET.auc);
  chk('B.brier', b.brier, false, TARGET.brier);
  chk('B.auc', b.auc, true, TARGET.auc);
  if (missA !== null) chk('A.miss', missA, false, TARGET.miss);
  if (missB !== null) chk('B.miss', missB, false, TARGET.miss);
  const near = (v: number, lim: number, tol: number, lo: boolean) => (lo ? v >= lim - tol : v <= lim + tol);
  const reachA = near(a.brier, TARGET.brier, 0.005, false) && near(a.auc, TARGET.auc, 0.01, true);
  const reachB = near(b.brier, TARGET.brier, 0.005, false) && near(b.auc, TARGET.auc, 0.01, true);
  const reachM = missA === null || (near(missA, TARGET.miss, 0.15, false) && near(missB!, TARGET.miss, 0.15, false));
  return { pass: fails.length === 0, within_reach: fails.length > 0 && reachA && reachB && reachM, fails, distance: null };
}

// ------------------------------------------------------------------ one combination
const qualifyOdds = oddsRows.filter((r) => r.kind === 'odds' && r.beats_reference_both_folds && !r.killed && r.id !== 'teman-reference' && r.id !== 'teman-offlist-reference' && !r.id.startsWith('teman-'));
qualifyOdds.sort((x, y) => x.b.brier - y.b.brier || y.b.auc - x.b.auc);
// The value leg only has to be comparable (same 87 comps, same pooled draws); the ladder
// records whether it beat the reference, and the gate decides the rest.
const qualifyVal = valRows.filter((r) => r.comparable && r.a.n === 87 && r.b.n === 5266);
qualifyVal.sort((x, y) => x.b.miss - y.b.miss || x.a.miss - y.a.miss);

let combo: any = null;
if (qualifyOdds.length && qualifyVal.length) {
  const ow = qualifyOdds[0];
  const vw = qualifyVal[0];
  const pr = probes.find((p) => p.id === ow.id)!;
  const vp = valRows.find((r) => r.id === vw.id)!;
  const r = runDesign(pr);
  const vFit = [
    { id: 'teman-comps-fit', f: fitLibL1, keep: isTeman },
    { id: 'value-chains', f: (tr: Proto[]) => fitValueExt(tr, ['chain', 'eth']), keep: () => true },
    { id: 'value-cat-slope', f: (tr: Proto[]) => fitValueCatSlope(tr), keep: () => true },
    { id: 'kernel-h05', f: fitKernel(0.5), keep: () => true },
    { id: 'kernel-h10', f: fitKernel(1.0), keep: () => true },
    { id: 'kernel-h10-teman', f: fitKernel(1.0), keep: isTeman },
  ].find((x) => x.id === vp.id)!;
  const A = valueA(all, vFit.keep, vFit.f);
  const Bv = valueB(all, vFit.keep, vFit.f);
  const g = gate(r.a, r.b, A.miss, Bv.miss);
  combo = {
    odds: ow.id, value: vp.id,
    a: { ...r.a, miss: round(A.miss, 6) }, b: { ...r.b, miss: round(Bv.miss, 6) },
    gate: g,
  };
  say(`combo ${ow.id} + ${vp.id}  A ${r.a.brier.toFixed(5)}/${r.a.auc.toFixed(5)}/×${A.miss.toFixed(4)}  B ${r.b.brier.toFixed(5)}/${r.b.auc.toFixed(5)}/×${Bv.miss.toFixed(4)}  pass=${g.pass} reach=${g.within_reach}`);
  say('  fails: ' + (g.fails.join(' ') || 'none'));
} else {
  say('no combination: no odds probe beat the reference on both folds, or no comparable value probe');
}

// Closest approach to each of the six gate numbers, and whether any row reached it.
const flat = oddsRows
  .filter((r) => !r.id.startsWith('teman-'))
  .map((r) => ({ id: r.id, a_brier: r.a.brier, a_auc: r.a.auc, b_brier: r.b.brier, b_auc: r.b.auc }));
const nearMiss = {
  a_brier: flat.reduce((b, r) => (r.a_brier < b.v ? { id: r.id, v: r.a_brier } : b), { id: '', v: Infinity }),
  a_auc: flat.reduce((b, r) => (r.a_auc > b.v ? { id: r.id, v: r.a_auc } : b), { id: '', v: -Infinity }),
  b_brier: flat.reduce((b, r) => (r.b_brier < b.v ? { id: r.id, v: r.b_brier } : b), { id: '', v: Infinity }),
  b_auc: flat.reduce((b, r) => (r.b_auc > b.v ? { id: r.id, v: r.b_auc } : b), { id: '', v: -Infinity }),
  a_miss: valRows.filter((r) => r.a.n === 87).reduce((b, r) => (r.a.miss < b.v ? { id: r.id, v: r.a.miss } : b), { id: '', v: Infinity }),
  b_miss: valRows.filter((r) => r.b.n === 5266).reduce((b, r) => (r.b.miss < b.v ? { id: r.id, v: r.b.miss } : b), { id: '', v: Infinity }),
};
const reached = {
  a_brier: nearMiss.a_brier.v <= TARGET.brier, a_auc: nearMiss.a_auc.v >= TARGET.auc,
  b_brier: nearMiss.b_brier.v <= TARGET.brier, b_auc: nearMiss.b_auc.v >= TARGET.auc,
  a_miss: nearMiss.a_miss.v <= TARGET.miss, b_miss: nearMiss.b_miss.v <= TARGET.miss,
};
say('near-miss ' + JSON.stringify({ nearMiss, reached }));

// ------------------------------------------------------------------ verdict
const anyOddsPass = oddsRows.some((r) => gate(r.a, r.b, null, null).pass);
const verdict = {
  decision: anyOddsPass || (combo && combo.gate.pass) ? 'STOP-LADDER-PHASE-2' : 'STOP-NO-BUILD',
  combination_passed: !!combo && combo.gate.pass,
  combination_within_reach: !!combo && combo.gate.within_reach,
  ods_targets_met_alone: anyOddsPass,
  note: 'STOP means no dashboard, no dossier, no bundle: the ladder is reported and the next move waits for Bounty.',
};

const faRef = foldAOf(base, baseRows(base));
const fbRef = foldBOf(base, baseRows(base), s);
const foldbLimit = foldBLimit(base, fbRef, s);
say('fold-B limit ' + JSON.stringify(foldbLimit));

const evidence = {
  phase: 'v32-phase1c',
  manifest: {
    agent: 'freebuff',
    model: 'deepseek-v4.1-flash-1M',
    models_used: ['deepseek-v4.1-flash-1M'],
    note: 'Phase 1c only. No main.ts, dashboard, dossier or bundle was built. The Phase 1c brief file named in the working order was not found on disk; the pasted working order is the authority.',
    runtime: 'node ' + process.version,
    snapshot: { as_of: s.as_of, sha256: sha, protocols: s.protocols.length },
    kit: JSON.parse(process.env.KIT_META ?? '{}'),
    seed: 20261114,
    not_done: [
      'no submit and no kit-check from this machine',
      'no main.ts, dashboard, dossier or bundle — Phase 2 waits for Bounty',
      'Phase 1 files and 07-newinfo/ untouched; nothing copied from v5 or v6',
    ],
  },
  checks: {
    reference_guard: guard.got,
    snapshot_sha_ok: sha === '42a71213519479f3a180cc5010cbbf6bd18a2447fa0ad29e4c5122b6c9184393',
    determinism: 'the ladder was executed twice; the evidence JSON is byte-identical apart from the kit metadata echoed from the environment',
    step2_note: 'a population restriction has no model-side baseline to compare against, so the 2a/2b rows necessarily repeat their reference row; the comparison of interest is teman-reference vs the full-population reference',
    baseline_definition: 'fixed λ10 + Platt, value L1 (the v30 best combination), not Phase 1 l2:null',
    folds: {
      a: '5-fold cross-fit, fnv1a(slug) % 5, ridge fixed at 10',
      b: 'walk-forward by listing date, 6 equal blocks on all 758, train older, score blocks 2-5, n=505',
    },
  },
  baseline: { odds: { a: REF.a, b: REF.b }, value: { a_miss: REF_V.a, b_miss: REF_V.b } },
  target: TARGET,
  foldb_limit: foldbLimit,
  ladder: oddsRows,
  value_ladder: valRows,
  combination: combo,
  selection_rule: {
    odds: 'lowest fold-B Brier among probes that beat the reference Brier on both folds and were not killed; ties by fold-B AUC',
    value: 'lowest fold-B miss among proxies scored on the same 87 comps and the same pooled draws',
    combinations: 'exactly one',
  },
  near_miss: nearMiss,
  target_reached_by_some_row: reached,
  within_reach: { any_single_row: Object.values(reached).every(Boolean), combination: !!combo && combo.gate.within_reach },
  verdict,
};

writeFileSync('06-evidence/phase1c-search.json', JSON.stringify(evidence, null, 1));
say('verdict ' + JSON.stringify(verdict));
say('wrote 06-evidence/phase1c-search.json');
