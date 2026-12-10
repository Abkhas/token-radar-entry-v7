// Token Radar v32 · Phase 1f — the refinement ladder around smooth-age + knn50.
//
// Question: the Phase 1d carry-forward pair (ridge + knn50, smooth-age, teman population) clears
// three of four PASS bars and misses only fold-B Brier ≤ 0.19 by 0.0077. Can a tight refinement
// around that pair close the gap, or can it be shown not to close? Numbers only: no bundle, no
// dashboard, no dossier.
//
// The ladder is one axis at a time around the reproduced base pair, at most eight candidates:
//   (a) k ∈ {25, 50, 75, 100}           — feature-column k-NN rate
//   (b) smooth-age bandwidth c ∈ {0, 90} — ln(max(age,1) + c), c = 0 is the Phase 1d column
//   (c) blend weight w ∈ {1, 0.5, 0}    — p = w·p_ridge + (1−w)·p_knn (w = 1 pure ridge)
//   (d) two additions on the best pair so far: shrunk category slopes, off-list slope.
//       An addition is kept only if Brier falls AND AUC rises on BOTH folds.
//
// PASS/KILL bars are read on the 518-row teman population (as in Phase 1d); the full 758/505
// population is reported alongside for comparability.
//
//   node 11-phase1f/ladder1f.ts

import { writeFileSync } from 'node:fs';
import {
  baseDesign, catSlopeBlock, designRows, foldA, foldABlend, foldB, foldBBlend,
  knnExtra, loadSnap, offListBlock, perBlock, round, rowsOf, smoothAge, temanSet,
  CFG, GATE, PAIR, REF, REF_T, REF_BLK, REF_BLK_T, type Block, type FoldOut, type Rows, type RowOf,
} from './common1f.ts';

const { s, sha, path } = loadSnap();
console.log(`snapshot ${sha.slice(0, 16)}  (${path})`);
const teman = temanSet(s);
console.log(`teman population: ${teman.size}`);
if (teman.size !== 518) throw new Error('teman population changed: ' + teman.size);

const full = rowsOf(s, () => true, 'full');
const tem = rowsOf(s, (p) => teman.has(p.slug), 'teman');

// ------------------------------------------------------------------ candidate definition
type Add = 'cat' | 'off';

interface Cand {
  id: string;
  label: string;
  axis: string;
  sm: boolean;           // false = raw Phase 1c design (age quartiles), the reference guard only
  bw: number;            // smooth-age bandwidth in days
  k: number | null;      // null = no k-NN term at all
  w: number | null;      // null = feature-column family; number = blend weight on the ridge leg
  adds: Add[];
}

interface Out { label: string; pop: string; id: string; axis: string; a: FoldOut; b: FoldOut }

const rows: Array<{ row: string; id: string; axis: string; model: string; pop: string; a: any; b: any }> = [];
const outs = new Map<string, Out>();
const diag: Record<string, unknown> = {};

function record(o: Out) {
  outs.set(`${o.id}|${o.pop}`, o);
  rows.push({
    row: o.label, id: o.id, axis: o.axis, model: o.w === null ? 'ridge + knn col' : `blend w=${o.w}`, pop: o.pop,
    a: { brier: round(o.a.score.brier), auc: round(o.a.score.auc, 6), n: o.a.score.n },
    b: { brier: round(o.b.score.brier), auc: round(o.b.score.auc, 6), n: o.b.score.n },
  });
  console.log(
    `  ${o.label.padEnd(34)} ${o.pop.padEnd(6)} A ${round(o.a.score.brier).toFixed(6)}/${round(o.a.score.auc, 4).toFixed(4)}` +
    `  B ${round(o.b.score.brier).toFixed(6)}/${round(o.b.score.auc, 4).toFixed(4)}`,
  );
}

function mkOf(pop: Rows, c: Cand): (tr: number[]) => RowOf {
  const d0 = baseDesign(s, (p) => pop.rows.some((q) => q.slug === p.slug));
  const d = c.sm ? smoothAge(d0, pop.rows, s, c.bw) : d0;
  const extras = c.w === null && c.k !== null ? [knnExtra(pop, s, c.k)] : [];
  const blocks: Block[] = [];
  if (c.adds.includes('cat')) blocks.push(catSlopeBlock(pop));
  if (c.adds.includes('off')) blocks.push(offListBlock(pop, s));
  return designRows(d, extras, blocks);
}

/** Score one candidate on one population. */
function evalCand(pop: Rows, c: Cand): Out {
  const mk = mkOf(pop, c);
  if (c.w !== null) {
    const a = foldABlend(pop, mk, c.k ?? 50, s, [c.w])[0];
    const b = foldBBlend(pop, mk, c.k ?? 50, s, [c.w])[0];
    return { label: c.label, pop: pop.name, id: c.id, axis: c.axis, a, b };
  }
  return { label: c.label, pop: pop.name, id: c.id, axis: c.axis, a: foldA(pop, mk, CFG), b: foldB(pop, mk, s, CFG) };
}

function both(c: Cand): Out[] {
  const got = [tem, full].map((pop) => evalCand(pop, c));
  for (const o of got) record(o);
  return got;
}

// ------------------------------------------------------------------ step 0: reference guard
console.log('\n== step 0: reference guard (Phase 1c machinery, copied) ==');
const guardCand: Cand = { id: 'guard', label: 'reference (guard)', axis: 'guard', sm: false, bw: 0, k: null, w: null, adds: [] };
const guard: Record<string, { a: { brier: number; auc: number }; b: { brier: number; auc: number } }> = {};
for (const o of both(guardCand)) {
  guard[o.pop] = { a: { brier: round(o.a.score.brier), auc: round(o.a.score.auc) }, b: { brier: round(o.b.score.brier), auc: round(o.b.score.auc) } };
  const pb = perBlock(o.pop === 'teman' ? tem : full, o.b, s);
  diag['guard_' + o.pop] = pb;
  console.log('     per-block B:', JSON.stringify(pb.per));
}
const okRef = Math.abs(guard.full.a.brier - REF.a.brier) < 5e-5 && Math.abs(guard.full.b.brier - REF.b.brier) < 5e-5
  && Math.abs(guard.teman.a.brier - REF_T.a.brier) < 5e-5 && Math.abs(guard.teman.b.brier - REF_T.b.brier) < 5e-5;

// ------------------------------------------------------------------ step 1: base pair, bit-exact
console.log('\n== step 1: base pair reproduction (smooth-age + knn50, ridge + knn50) ==');
const baseCand: Cand = { id: 'base', label: 'base: smooth-age + knn50', axis: 'base', sm: true, bw: 0, k: 50, w: null, adds: [] };
both(baseCand);
const baseT = outs.get('base|teman')!, baseF = outs.get('base|full')!;
diag['base_teman'] = perBlock(tem, baseT.b, s);
diag['base_full'] = perBlock(full, baseF.b, s);

const dAbs = (x: number, y: number) => Math.abs(x - y);
const repro = {
  teman: {
    a_brier: { got: round(baseT.a.score.brier), want: PAIR.teman.a.brier, d: dAbs(baseT.a.score.brier, PAIR.teman.a.brier) },
    b_brier: { got: round(baseT.b.score.brier), want: PAIR.teman.b.brier, d: dAbs(baseT.b.score.brier, PAIR.teman.b.brier) },
    a_auc: { got: round(baseT.a.score.auc, 6), want: PAIR.teman.a.auc, d: dAbs(baseT.a.score.auc, PAIR.teman.a.auc) },
    b_auc: { got: round(baseT.b.score.auc, 6), want: PAIR.teman.b.auc, d: dAbs(baseT.b.score.auc, PAIR.teman.b.auc) },
  },
  full: {
    a_brier: { got: round(baseF.a.score.brier), want: PAIR.full.a.brier, d: dAbs(baseF.a.score.brier, PAIR.full.a.brier) },
    b_brier: { got: round(baseF.b.score.brier), want: PAIR.full.b.brier, d: dAbs(baseF.b.score.brier, PAIR.full.b.brier) },
  },
};
const worst = Math.max(...Object.values(repro).flatMap((v) => Object.values(v).map((x) => x.d)));
const reproduced = worst < 1e-6;
console.log(`  guard vs published: ${okRef ? 'REPRODUCED' : 'MISMATCH'}  (full ${REF.a.brier}/${REF.b.brier}, teman ${REF_T.a.brier}/${REF_T.b.brier})`);
console.log(`  base pair vs Phase 1d row 4: worst |Δ| = ${worst.toExponential(2)} → ${reproduced ? 'REPRODUCED' : 'MISMATCH — STOP'}`);
if (!okRef || !reproduced) {
  console.log('  !! cannot reproduce the base pair — stopping before any variation, as instructed');
  writeFileSync('06-evidence/phase1f-search.json', JSON.stringify({
    phase: '1f', stopped: 'base pair not reproduced', snapshot: { sha, path, as_of: s.as_of },
    populations: { teman: tem.rows.length, full: full.rows.length },
    guard, reproduction: repro, ladder: rows,
  }, null, 2) + '\n');
  throw new Error('base pair not reproduced: worst |Δ| = ' + worst);
}

// ------------------------------------------------------------------ steps 2-4: the ladder
const ladder: Cand[] = [
  { id: 'k25', label: 'smooth-age + knn25', axis: 'a k=25', sm: true, bw: 0, k: 25, w: null, adds: [] },
  { id: 'k75', label: 'smooth-age + knn75', axis: 'a k=75', sm: true, bw: 0, k: 75, w: null, adds: [] },
  { id: 'k100', label: 'smooth-age + knn100', axis: 'a k=100', sm: true, bw: 0, k: 100, w: null, adds: [] },
  { id: 'bw90', label: 'base + age bandwidth 90d', axis: 'b bw=90', sm: true, bw: 90, k: 50, w: null, adds: [] },
  { id: 'w1', label: 'blend w=1 (pure ridge)', axis: 'c w=1', sm: true, bw: 0, k: 50, w: 1, adds: [] },
  { id: 'w05', label: 'blend w=0.5', axis: 'c w=0.5', sm: true, bw: 0, k: 50, w: 0.5, adds: [] },
  { id: 'w0', label: 'blend w=0 (pure kNN)', axis: 'c w=0', sm: true, bw: 0, k: 50, w: 0, adds: [] },
];

console.log('\n== step 2: (a) k-NN k around 50 ==');
for (const c of ladder.slice(0, 3)) both(c);
console.log('\n== step 3: (b) smooth-age bandwidth (log shift, days) ==');
both(ladder[3]);
console.log('\n== step 4: (c) ridge/k-NN blend weight (k=50) ==');
for (const c of ladder.slice(4)) both(c);

// ------------------------------------------------------------------ step 5: additions
const candById = new Map<string, Cand>([[baseCand.id, baseCand], ...ladder.map((c) => [c.id, c] as [string, Cand])]);
const ranked = rows
  .filter((r) => r.pop === 'teman' && r.id !== 'guard' && r.id !== 'base')
  .map((r) => ({ id: r.id, row: r.row, axis: r.axis, b: r.b.brier, a: r.a.brier }))
  .sort((x, y) => x.b - y.b || x.a - y.a);
const best0 = ranked[0];
console.log(`\n== step 5: additions on the best pair so far (${best0.row}, B ${best0.b}) ==`);

const improves = (trial: Out, cur: { a: FoldOut; b: FoldOut }) =>
  trial.a.score.brier < cur.a.score.brier && trial.a.score.auc > cur.a.score.auc
  && trial.b.score.brier < cur.b.score.brier && trial.b.score.auc > cur.b.score.auc;

const additions: Array<{ add: Add; on: string; a: [number, number]; b: [number, number]; keep: boolean }> = [];

// The pure k-NN row has no ridge leg to add to; start from the best candidate that keeps one.
const ridgeRanked = ranked.filter((r) => r.id !== 'w0');
const startCand = candById.get((ridgeRanked[0] ?? best0).id)!;
let curCand: Cand = { ...startCand, adds: [...startCand.adds] };
let curOut: { id: string; a: FoldOut; b: FoldOut } = { id: startCand.id, a: outs.get(startCand.id + '|teman')!.a, b: outs.get(startCand.id + '|teman')!.b };
console.log(`  starting point: ${curCand.label}`);

for (const add of ['cat', 'off'] as Add[]) {
  const name = add === 'cat' ? 'shrunk cat slopes' : 'off-list term';
  const trial: Cand = {
    ...curCand,
    id: curCand.id + '+' + add,
    label: curCand.id === 'base' ? `base + ${name}` : `${curCand.label} + ${name}`,
    axis: 'd ' + add,
    adds: [...curCand.adds, add],
  };
  const o = evalCand(tem, trial);
  record(o);
  record(evalCand(full, trial));
  const keep = improves(o, curOut);
  additions.push({ add, on: curCand.id, a: [round(o.a.score.brier, 8), round(o.a.score.auc, 6)], b: [round(o.b.score.brier, 8), round(o.b.score.auc, 6)], keep });
  console.log(`  +${add.padEnd(4)} A ${o.a.score.brier.toFixed(6)}/${o.a.score.auc.toFixed(4)} B ${o.b.score.brier.toFixed(6)}/${o.b.score.auc.toFixed(4)}  ${keep ? 'KEEP' : 'drop'}`);
  if (keep) { candById.set(trial.id, trial); curCand = trial; curOut = { id: trial.id, a: o.a, b: o.b }; }
}

// ------------------------------------------------------------------ step 6: gate
console.log('\n== step 6: gate (teman) ==');
const all = rows
  .filter((r) => r.pop === 'teman' && r.id !== 'guard')
  .map((r) => ({ ...r, gapB: round(r.b.brier - GATE.pass.b_brier) }))
  .sort((x, y) => x.b.brier - y.b.brier || x.a.brier - y.a.brier);
const best = all[0];
const bt = outs.get(best.id + '|teman')!;
const passA = best.a.brier <= GATE.pass.a_brier && best.a.auc >= GATE.pass.a_auc;
const passB = best.b.brier <= GATE.pass.b_brier && best.b.auc >= GATE.pass.b_auc;
const killHit = best.b.brier >= GATE.kill.b_brier || best.b.auc <= GATE.kill.b_auc;
const degradeA = best.a.brier > GATE.pass.a_brier || best.a.auc < GATE.pass.a_auc;
const verdict = passA && passB ? 'PASS' : 'KILL';

const bars = {
  a_brier: { want: `<= ${GATE.pass.a_brier}`, got: best.a.brier, met: best.a.brier <= GATE.pass.a_brier },
  a_auc: { want: `>= ${GATE.pass.a_auc}`, got: best.a.auc, met: best.a.auc >= GATE.pass.a_auc },
  b_brier: { want: `<= ${GATE.pass.b_brier}`, got: best.b.brier, met: best.b.brier <= GATE.pass.b_brier },
  b_auc: { want: `>= ${GATE.pass.b_auc}`, got: best.b.auc, met: best.b.auc >= GATE.pass.b_auc },
};
console.log(`  best: ${best.row}  A ${best.a.brier}/${best.a.auc}  B ${best.b.brier}/${best.b.auc}`);
console.log(`  bars: ${Object.entries(bars).map(([k, v]) => `${k} ${v.met ? 'met' : 'MISSED'} (${v.got} ${v.want})`).join('; ')}`);
console.log(`  kill bar ${killHit ? 'HIT' : 'not hit'}; fold A ${degradeA ? 'DEGRADED' : 'holding'} (guard ${guard.teman.a.brier}/${guard.teman.a.auc})`);

// block 5: did anything beat the constant, or the base pair?
diag['best_teman'] = perBlock(tem, bt.b, s);
for (const r of rows.filter((x) => x.pop === 'teman' && x.id !== 'guard')) {
  diag['blk_' + r.id] = perBlock(tem, outs.get(r.id + '|teman')!.b, s);
}
const b5 = (id: string) => (diag['blk_' + id] as any)?.per.find((p: any) => p.block === 5);
const b5rows = rows.filter((x) => x.pop === 'teman' && x.id !== 'guard')
  .map((r) => ({ id: r.id, row: r.row, block5: b5(r.id) }))
  .sort((x, y) => (x.block5?.brier ?? 9) - (y.block5?.brier ?? 9));
const constB5 = b5('base').constant_brier as number;
const beatConstant = b5rows.filter((r) => r.block5 && r.block5.brier < r.block5.constant_brier);
console.log(`  block 5 (n=83, 72 undated, rate 0.8675, constant Brier ${constB5}):`);
for (const r of b5rows) {
  console.log(`    ${r.row.padEnd(34)} brier ${String(r.block5?.brier).padStart(9)}  mean_p ${r.block5?.mean_p}  ${r.block5 && r.block5.brier < r.block5.constant_brier ? 'BEATS CONSTANT' : 'above constant'}`);
}

const mechanism = {
  base_pair: `reproduced bit-exact (worst |Δ| = ${worst.toExponential(2)}): teman A ${round(baseT.a.score.brier)}/${round(baseT.a.score.auc, 6)}, B ${round(baseT.b.score.brier)}/${round(baseT.b.score.auc, 6)}`,
  gap_at_base: round(PAIR.teman.b.brier - GATE.pass.b_brier, 6),
  gap_at_best: round(best.b.brier - GATE.pass.b_brier, 6),
  closed: round(PAIR.teman.b.brier - best.b.brier, 6),
  block5: `block 5 sits at or above its own constant Brier (${constB5}) for ${b5rows.length - beatConstant.length} of ${b5rows.length} candidates; `
    + `72 of its 83 rows are undated, so they sit at Infinity in the fold-B ordering and no training block ever contains one. `
    + `Nothing in the pair's design can move them.`,
};
console.log(`\n  mechanism: ${mechanism.base_pair}; gap ${mechanism.gap_at_base} → ${mechanism.gap_at_best} (closed ${mechanism.closed})`);
console.log(`  block-5 verdict: ${mechanism.block5}`);

// ------------------------------------------------------------------ evidence
const evidence = {
  phase: '1f',
  question: 'can a tight refinement around smooth-age + knn50 close the 0.0077 fold-B Brier gap?',
  snapshot: { sha, path, as_of: s.as_of },
  populations: { teman: tem.rows.length, full: full.rows.length },
  protocol: {
    fold_a: '5-fold cross-fit fnv1a(slug)%5, ridge picked on inner fnv1a(slug+"#i")%3 over [0.1,0.3,1,3,10], λ10 fixed, Platt on inner OOF',
    fold_b: '6 equal blocks by listing date, undated at Infinity, train older, score blocks 2-5',
    axes: {
      k: 'k-NN rate column, v30 distance (z[ln tvl, age, change_7d], +1 off-category), Laplace (pos+1)/(seen+2), standardised on training rows',
      bandwidth: 'ln(max(age,1)+c); c=0 is the Phase 1d column, c is the log-shift bandwidth in days',
      blend: 'p = w·p_ridge + (1−w)·p_knn, ridge leg = smooth-age ridge without a k-NN column, kNN leg = rate through a Platt map fitted on inner out-of-fold rates',
      additions: 'kept only if Brier falls AND AUC rises on BOTH folds',
    },
  },
  gate: GATE,
  reference: {
    published_full: REF, published_teman: REF_T, guard_ok: okRef, guard_reproduced: guard,
    per_block_published_teman: REF_BLK_T, per_block_published_full: REF_BLK,
  },
  base_reproduction: {
    want: PAIR,
    got: {
      teman: {
        a: { brier: round(baseT.a.score.brier), auc: round(baseT.a.score.auc, 6) },
        b: { brier: round(baseT.b.score.brier), auc: round(baseT.b.score.auc, 6) },
      },
      full: {
        a: { brier: round(baseF.a.score.brier), auc: round(baseF.a.score.auc, 6) },
        b: { brier: round(baseF.b.score.brier), auc: round(baseF.b.score.auc, 6) },
      },
    },
    worst_delta: worst,
    bit_exact: reproduced,
  },
  candidates_evaluated: rows.filter((r) => r.pop === 'teman' && r.id !== 'guard' && r.id !== 'base').length,
  ladder: rows,
  ranking_fold_b: all.map((r) => ({ id: r.id, row: r.row, axis: r.axis, a: r.a, b: r.b, gap_to_bar: r.gapB })),
  additions,
  diagnostics: diag,
  block5: { constant_brier: constB5, rows: b5rows },
  mechanism,
  verdict: {
    best_row: best.row, best_id: best.id, axis: best.axis,
    best: { a: best.a, b: best.b },
    bars, passA, passB, killHit, degradeA, verdict,
    why: verdict === 'PASS'
      ? 'all four bars met on honest out-of-fold predictions on both folds'
      : `fold-B Brier ${best.b.brier} vs the ${GATE.pass.b_brier} bar (gap ${mechanism.gap_at_best}); no candidate meets all four bars`,
  },
};
writeFileSync('06-evidence/phase1f-search.json', JSON.stringify(evidence, null, 2) + '\n');
console.log('\nwrote 06-evidence/phase1f-search.json');

// ------------------------------------------------------------------ printed table
console.log('\n== ladder ==');
console.log('row                                    pop     A brier    A auc    B brier    B auc');
for (const r of rows) {
  console.log(`${r.row.padEnd(38)} ${r.pop.padEnd(6)} ${r.a.brier.toFixed(6)}  ${r.a.auc.toFixed(4)}  ${r.b.brier.toFixed(6)}  ${r.b.auc.toFixed(4)}`);
}
console.log(`\nVERDICT: ${verdict}`);
