// Token Radar v33 · 12-bw90-fullpop — independent full-population numbers for the bw90 recipe.
//
// Cross-check only. FB3's v34 is being built on the Phase 1f bw90 row: smooth-age with a 90-day
// age bandwidth (ln(max(age,1) + 90)), a k-NN feature column at k = 50 and ridge logistic
// (λ10 fixed, Platt calibration on inner out-of-fold logits). This script recomputes that exact
// recipe on the full 758/505 population from the Phase 1f reference code (11-phase1f/common1f.ts,
// untouched, imported read-only), so Bounty can compare FB3's reported headline numbers against
// an independent run of the verified ladder.
//
// It reproduces the 518/363 teman sanity numbers first and refuses to report the full population
// if they do not come out bit-exact. It writes one evidence file and nothing else: no dashboard,
// no dossier, no bundle, no submission.
//
//   node 12-bw90-fullpop/compute.ts

import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import {
  CFG, GATE, baseDesign, designRows, foldA, foldB, knnExtra, loadSnap, perBlock, round,
  rowsOf, smoothAge, temanSet, type FoldOut, type Rows, type RowOf,
} from '../11-phase1f/common1f.ts';
import type { Snap } from '../lib/spec.ts';

/** The Phase 1f bw90 row: smooth-age bandwidth 90 days, k-NN column k = 50, ridge + Platt. */
const RECIPE = {
  id: 'bw90',
  label: 'smooth-age (age bandwidth 90d) + knn50 + ridge',
  age_column: 'ln(max(age_days, 1) + 90), undated imputed at 365 days then shifted',
  knn_column: 'training-row k-NN token rate, k = 50, v30 distance (z[ln tvl, age, change_7d], +1 off-category), Laplace (pos+1)/(seen+2)',
  model: 'ridge logistic, λ10 fixed, Platt calibration on inner 3-fold out-of-fold logits',
  folds: {
    a: '5-fold cross-fit, fold = fnv1a(slug) % 5, everything refitted inside each training set',
    b: 'walk-forward: 6 equal blocks by listing date (undated at Infinity), train older blocks, score blocks 2-5',
  },
} as const;

/** The Phase 1f published bw90 rows (token-radar-entry-v7, main 3bd92e1a). */
const PUBLISHED = {
  teman: {
    a: { brier: 0.14860869, auc: 0.853581, n: 518 },
    b: { brier: 0.19680189, auc: 0.767298, n: 363 },
  },
  full: {
    a: { brier: 0.17346311, auc: 0.815881, n: 758 },
    b: { brier: 0.20755629, auc: 0.73804, n: 505 },
  },
} as const;

/** The brief's sanity target, quoted to 4 dp: A 0.1486/0.8536, B 0.1968/0.7673. */
const SANITY = PUBLISHED.teman;

const SNAPSHOT_SHA = '42a71213519479f3a180cc5010cbbf6bd18a2447fa0ad29e4c5122b6c9184393';

const { s, sha, path } = loadSnap();
console.log(`snapshot ${sha.slice(0, 16)}  (${path})  as_of ${s.as_of}`);
if (sha !== SNAPSHOT_SHA) throw new Error(`snapshot sha changed: ${sha}`);

const teman = temanSet(s);
if (teman.size !== 518) throw new Error(`teman population changed: ${teman.size}`);
const full = rowsOf(s, () => true, 'full');
const tem = rowsOf(s, (p) => teman.has(p.slug), 'teman');
if (full.rows.length !== 758 || tem.rows.length !== 518) {
  throw new Error(`populations changed: full ${full.rows.length}, teman ${tem.rows.length}`);
}

/** The Phase 1f design builder, exactly as ladder1f.ts builds the bw90 candidate. */
function mkBw90(pop: Rows, snap: Snap): (tr: number[]) => RowOf {
  const d0 = baseDesign(snap, (p) => pop.rows.some((q) => q.slug === p.slug));
  const d = smoothAge(d0, pop.rows, snap, 90);
  return designRows(d, [knnExtra(pop, snap, 50)], []);
}

interface Eval { a: FoldOut; b: FoldOut }

function evalPop(pop: Rows): Eval {
  const mk = mkBw90(pop, s);
  return { a: foldA(pop, mk, CFG), b: foldB(pop, mk, s, CFG) };
}

/** 0.5-threshold confusion on a fold's honest out-of-fold predictions. */
function confusion(fo: FoldOut, t = 0.5) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  fo.score.ids.forEach((_, j) => {
    const p = fo.score.p[j], y = fo.score.y[j];
    if (p >= t && y === 1) tp++;
    else if (p >= t && y === 0) fp++;
    else if (p < t && y === 1) fn++;
    else tn++;
  });
  const n = tp + fp + fn + tn;
  return { threshold: t, n, tp, fp, fn, tn, missed: fp + fn, miss_rate: round((fp + fn) / Math.max(n, 1), 6) };
}

/** Digest of the predictions, so two runs of this file can be compared byte for byte. */
function digest(pop: Rows, fo: FoldOut) {
  const lines = [...fo.pred.keys()].sort((x, y) => x - y)
    .map((i) => `${pop.rows[i].slug}:${fo.pred.get(i)!.toFixed(12)}`);
  return createHash('sha256').update(lines.join('\n')).digest('hex');
}

interface FoldNumbers { n: number; pos: number; brier: number; auc: number; digest: string }

function numbers(pop: Rows, fo: FoldOut): FoldNumbers {
  return {
    n: fo.score.n,
    pos: fo.score.pos,
    brier: round(fo.score.brier, 8),
    auc: round(fo.score.auc, 6),
    digest: digest(pop, fo),
  };
}

const wf = (pop: Rows, out: Eval) => ({
  brier: round(out.b.score.brier, 8),
  auc: round(out.b.score.auc, 6),
  n: out.b.score.n,
  pos: out.b.score.pos,
});

// ------------------------------------------------------------------ teman sanity first
console.log('\n== sanity: teman 518/363, bw90 ==');
const temOut = evalPop(tem);
const temNum = { a: numbers(tem, temOut.a), b: numbers(tem, temOut.b) };
console.log(`  A ${temNum.a.brier.toFixed(8)}/${temNum.a.auc.toFixed(6)} (n=${temNum.a.n}, pos=${temNum.a.pos})`);
console.log(`  B ${temNum.b.brier.toFixed(8)}/${temNum.b.auc.toFixed(6)} (n=${temNum.b.n}, pos=${temNum.b.pos})`);

const eq = (x: number, y: number) => Math.abs(x - y) < 1e-9;
const repro = {
  a_brier: { got: temNum.a.brier, want: SANITY.a.brier, ok: eq(temNum.a.brier, SANITY.a.brier) },
  a_auc: { got: temNum.a.auc, want: SANITY.a.auc, ok: eq(temNum.a.auc, SANITY.a.auc) },
  b_brier: { got: temNum.b.brier, want: SANITY.b.brier, ok: eq(temNum.b.brier, SANITY.b.brier) },
  b_auc: { got: temNum.b.auc, want: SANITY.b.auc, ok: eq(temNum.b.auc, SANITY.b.auc) },
  a_n: { got: temNum.a.n, want: SANITY.a.n, ok: temNum.a.n === SANITY.a.n },
  b_n: { got: temNum.b.n, want: SANITY.b.n, ok: temNum.b.n === SANITY.b.n },
};
const sanityOk = Object.values(repro).every((x) => x.ok);
console.log(`  sanity: ${sanityOk ? 'REPRODUCED' : 'MISMATCH — STOP'}`);

if (!sanityOk) {
  const stopped = {
    phase: '1f-bw90-fullpop',
    purpose: 'independent cross-check of the bw90 headline numbers FB3 builds into v34',
    stopped: 'teman sanity numbers did not reproduce; full population not computed, as instructed',
    snapshot: { sha, path, as_of: s.as_of },
    recipe: RECIPE,
    populations: {
      teman: { rows: tem.rows.length, positives: tem.y.reduce((a, v) => a + v, 0) },
      full: { rows: full.rows.length, positives: full.y.reduce((a, v) => a + v, 0) },
    },
    sanity_check_teman: { expected: SANITY, got: temNum, checks: repro, reproduced: false },
    full_population: null,
    headline_numbers_for_v34: null,
  };
  writeFileSync('06-evidence/phase1f-bw90-fullpop.json', JSON.stringify(stopped, null, 2) + '\n');
  console.log('wrote 06-evidence/phase1f-bw90-fullpop.json (stopped)');
  process.exit(1);
}

// ------------------------------------------------------------------ full population
console.log('\n== full 758/505, bw90 ==');
const fullOut = evalPop(full);
const fullNum = { a: numbers(full, fullOut.a), b: numbers(full, fullOut.b) };
console.log(`  A ${fullNum.a.brier.toFixed(8)}/${fullNum.a.auc.toFixed(6)} (n=${fullNum.a.n}, pos=${fullNum.a.pos})`);
console.log(`  B ${fullNum.b.brier.toFixed(8)}/${fullNum.b.auc.toFixed(6)} (n=${fullNum.b.n}, pos=${fullNum.b.pos})`);

const fullRepro = {
  a_brier: { got: fullNum.a.brier, want: PUBLISHED.full.a.brier, ok: eq(fullNum.a.brier, PUBLISHED.full.a.brier) },
  a_auc: { got: fullNum.a.auc, want: PUBLISHED.full.a.auc, ok: eq(fullNum.a.auc, PUBLISHED.full.a.auc) },
  b_brier: { got: fullNum.b.brier, want: PUBLISHED.full.b.brier, ok: eq(fullNum.b.brier, PUBLISHED.full.b.brier) },
  b_auc: { got: fullNum.b.auc, want: PUBLISHED.full.b.auc, ok: eq(fullNum.b.auc, PUBLISHED.full.b.auc) },
  a_n: { got: fullNum.a.n, want: PUBLISHED.full.a.n, ok: fullNum.a.n === PUBLISHED.full.a.n },
  b_n: { got: fullNum.b.n, want: PUBLISHED.full.b.n, ok: fullNum.b.n === PUBLISHED.full.b.n },
};
const fullOk = Object.values(fullRepro).every((x) => x.ok);
console.log(`  matches Phase 1f published bw90 full row: ${fullOk ? 'yes' : 'NO'}`);

// ------------------------------------------------------------------ walk-forward detail
const wfFull = wf(full, fullOut);
const wfTem = wf(tem, temOut);
const conf = confusion(fullOut.b);
const blockFull = perBlock(full, fullOut.b, s);
const blockTem = perBlock(tem, temOut.b, s);
console.log(`  fold B miss @0.5: ${conf.missed}/${conf.n} (rate ${conf.miss_rate}; fp ${conf.fp}, fn ${conf.fn})`);
console.log('  fold B per block:', JSON.stringify(blockFull.per.map((b: any) => ({ b: b.block, n: b.n, brier: b.brier, auc: b.auc }))));

// ------------------------------------------------------------------ evidence
const headline = {
  population: 'full 758 (fold A) / 505 (fold B walk-forward)',
  fold_a_brier: fullNum.a.brier,
  fold_a_auc: fullNum.a.auc,
  walk_forward_brier: wfFull.brier,
  walk_forward_auc: wfFull.auc,
};

const evidence = {
  phase: '1f-bw90-fullpop',
  purpose: 'independent computation of the bw90 recipe\u2019s full-population numbers, so Bounty can cross-check FB3\u2019s v34 headline numbers before the gate/submit',
  not_a_review: 'FB3\u2019s repository token-radar-entry-v9 was not read, fetched or touched; this is an independent run of the Phase 1f reference recipe',
  recipe: RECIPE,
  snapshot: { sha, path, as_of: s.as_of, sealed: sha === SNAPSHOT_SHA, live_market_data_fetched: false },
  populations: {
    teman: { rows: tem.rows.length, positives: tem.y.reduce((a, v) => a + v, 0) },
    full: { rows: full.rows.length, positives: full.y.reduce((a, v) => a + v, 0) },
  },
  reference_implementation: {
    repo: 'token-radar-entry-v7',
    commit: '3bd92e1a',
    files: ['11-phase1f/common1f.ts', '11-phase1f/ladder1f.ts'],
    note: 'imported read-only; neither file was modified. The bw90 row is ladder1f.ts candidate id "bw90" (axis b bw=90, sm=true, k=50, w=null).',
  },
  sanity_check_teman: {
    expected: SANITY,
    got: {
      a: { brier: temNum.a.brier, auc: temNum.a.auc, n: temNum.a.n, pos: temNum.a.pos },
      b: { brier: temNum.b.brier, auc: temNum.b.auc, n: temNum.b.n, pos: temNum.b.pos },
    },
    checks: repro,
    reproduced: sanityOk,
    human_4dp: { a: '0.1486 / 0.8536', b: '0.1968 / 0.7673' },
  },
  full_population: {
    fold_a: {
      n: fullNum.a.n, pos: fullNum.a.pos,
      brier: fullNum.a.brier, auc: fullNum.a.auc, digest: fullNum.a.digest,
    },
    fold_b_walk_forward: {
      n: fullNum.b.n, pos: fullNum.b.pos,
      brier: fullNum.b.brier, auc: fullNum.b.auc, digest: fullNum.b.digest,
      per_block: blockFull.per,
      constant_brier_floor: blockFull.floor,
    },
  },
  walk_forward: {
    definition: 'fold B: six equal blocks by listing date (undated at Infinity), train on all older blocks, score blocks 2-5',
    brier: wfFull.brier,
    auc: wfFull.auc,
    n: wfFull.n,
    miss: {
      adopted_definition: 'the walk-forward Brier: honest time-ordered out-of-fold squared error on blocks 2-5',
      value: wfFull.brier,
      note: 'this repo has no separate classifier "miss" metric; the "miss" used in Phase 1e is the value curve\u2019s multiplicative factor (a different model). If FB3 prints a walk-forward miss on another scale, the threshold confusion and the bar gap below are the cross-checkable companions.',
      gap_to_phase1f_pass_bar: round(wfFull.brier - GATE.pass.b_brier, 8),
      phase1f_pass_bar: GATE.pass.b_brier,
      threshold_0_5: conf,
    },
    teman_for_reference: { brier: wfTem.brier, auc: wfTem.auc, n: wfTem.n, per_block: blockTem.per },
  },
  headline_numbers_for_v34: headline,
  verification: {
    snapshot_sha_ok: sha === SNAPSHOT_SHA,
    teman_sanity_reproduced_bit_exact: sanityOk,
    full_population_matches_phase1f_published_bw90_row: fullOk,
    full_population_checks: fullRepro,
    published_phase1f_rows: PUBLISHED,
    determinism: 'fold assignment, ridge grid, k-NN ordering and Platt fit are all fixed; rerunning this file rewrites the same bytes',
  },
  not_done: [
    'no submission, no kit-check',
    'no dashboard, dossier or bundle',
    'no live market data fetched; the sealed 2026-11-14 snapshot only',
    'FB3\u2019s token-radar-entry-v9 was not touched',
    '11-phase1f/, 09-phase1d/, 10-phase1e/, Phase 1 files and 07-newinfo/ are unchanged',
  ],
};

writeFileSync('06-evidence/phase1f-bw90-fullpop.json', JSON.stringify(evidence, null, 2) + '\n');
console.log('\nwrote 06-evidence/phase1f-bw90-fullpop.json');
console.log('\nheadline (full 758/505):');
console.log(`  fold A            Brier ${headline.fold_a_brier.toFixed(8)}  AUC ${headline.fold_a_auc.toFixed(6)}`);
console.log(`  walk-forward (B)  Brier ${headline.walk_forward_brier.toFixed(8)}  AUC ${headline.walk_forward_auc.toFixed(6)}`);
console.log(`  sanity (teman)    ${sanityOk ? 'reproduced' : 'FAILED'}`);
