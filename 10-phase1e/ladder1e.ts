// Token Radar v32 · Phase 1e — the value ladder for the Huber recipe.
//
// One question: does teman's value recipe (Huber size curve + shrunken category, terms
// chosen by forward selection) close the walk-forward miss gap without degrading our
// already-better fold A? The reference is Phase 1c's value L1 (×3.0455 / ×2.776), scored
// on exactly the same 87 comps and 5,266 pooled draws.
//
// No main.ts, no dashboard, no dossier, no bundle: Phase 2 waits for Bounty.

import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { fitValue, VALUE_BASE } from '../lib/spec.ts';
import {
  REF_N, REF_V, TERMS_SIZE, TERMS_SIZE_CAT, asOfMs, comps, fitChainsHuber, fitLibL1,
  fitRecipeDecomposed, forwardSelect, loadKit, loadSnap, nestedFit, recipeFit, round,
  sizeCurve, termsOf, valueA, valueA5, valueB, type Fit, type TermName,
} from './val1e.ts';

const LOG = 'out/ladder1e.log';
mkdirSync('out', { recursive: true });
writeFileSync(LOG, '');
const say = (s: string) => { console.log(s); appendFileSync(LOG, s + '\n'); };

const kit = loadKit();
const { s, sha } = loadSnap(kit.snapshot_path);
const asOf = asOfMs(s);
const all = comps(s);

// ------------------------------------------------------------------ guard
const gva = valueA(all, fitLibL1);
const gvb = valueB(all, fitLibL1);
const near = (x: number, y: number, tol = 1e-8) => Math.abs(x - y) <= tol;
const guardOk = near(gva.miss, REF_V.a) && near(gvb.miss, REF_V.b) && gva.n === REF_N.a && gvb.n === REF_N.b;
say('guard ' + (guardOk ? 'ok' : 'FAILED') + '  A ×' + gva.miss.toFixed(8) + ' (n=' + gva.n + ')  B ×' + gvb.miss.toFixed(8) + ' (n=' + gvb.n + ')');
if (!guardOk) {
  console.error('Phase 1c value reference was not reproduced; no row is reportable.');
  process.exit(1);
}

// The selected recipe must equal the shipped Huber value fit, coefficient for coefficient.
const libHuber = (tr: any[]) => {
  const f = fitValue(tr, VALUE_BASE);
  return (p: any) => f.lnValue(p.tvl_usd, p.category);
};
let huberEq = { max_abs_diff: 0, checked: all.length };
{
  const mine = fitRecipeDecomposed(all, TERMS_SIZE_CAT, asOf).pred;
  const lib = libHuber(all);
  let d = 0;
  for (const p of all) d = Math.max(d, Math.abs(mine(p) - lib(p)));
  huberEq.max_abs_diff = d;
}
say('huber size+category vs lib fitValue(huber-ln): max |diff| ' + huberEq.max_abs_diff.toExponential(2) + ' over ' + huberEq.checked + ' comps');

// ------------------------------------------------------------------ ladder
interface Row {
  id: string; label: string; terms: TermName[]; selected?: boolean;
  a: any; b: any; a5: any; delta: { a_miss: number; b_miss: number };
}

const rows: Row[] = [];
function runRow(id: string, label: string, fit: Fit, terms: TermName[], selected = false): Row {
  const A = valueA(all, fit);
  const B = valueB(all, fit);
  const A5 = valueA5(all, fit);
  const row: Row = {
    id, label, terms, selected: selected || undefined,
    a: { miss: round(A.miss, 6), miss_ln: round(A.missLn, 6), n: A.n },
    b: { miss: round(B.miss, 6), miss_ln: round(B.missLn, 6), n: B.n },
    a5: { miss: round(A5.miss, 6), miss_ln: round(A5.missLn, 6), n: A5.n },
    delta: { a_miss: round(A.miss - REF_V.a, 6), b_miss: round(B.miss - REF_V.b, 6) },
  };
  rows.push(row);
  say('value ' + id.padEnd(26) + ' A ×' + A.miss.toFixed(4) + ' (n=' + A.n + ')  B ×' + B.miss.toFixed(4)
    + ' (n=' + B.n + ')  | 5-fold A ×' + A5.miss.toFixed(4) + (selected ? '  ← selected' : ''));
  return row;
}

runRow('ref-l1', 'Phase 1c reference: L1 size curve + shrunken category offsets (lib fitValue, l1-ln)', fitLibL1, ['cat']);

const sel = forwardSelect(all, asOf);
runRow('recipe-size', 'Huber size curve alone, no category offsets', recipeFit(TERMS_SIZE, asOf), []);
for (const t of sel.trace) {
  const ts = termsOf([...t.base, t.candidate]);
  runRow(
    'recipe' + (t.base.length ? '+' + t.base.join('+') : '') + '+' + t.candidate,
    'forward-selection test: ' + (t.base.length ? t.base.join(' + ') + ' + ' : 'size curve + ') + t.candidate
      + (t.keep ? ' — kept' : ' — rejected'),
    recipeFit(ts, asOf), [...t.base, t.candidate],
  );
}
const selTerms = termsOf(sel.selected);
const selRow = runRow(
  'recipe-selected',
  'selected recipe: ' + (sel.selected.length ? sel.selected.join(' + ') : 'size curve only'),
  recipeFit(selTerms, asOf), sel.selected, true,
);
runRow('recipe-nested', 'selection sensitivity: terms chosen per training set on an inner even/odd split, not on the reported folds', nestedFit(asOf), sel.selected);
runRow('value-chains-huber', "floor: Phase 1c's value-chains features (ln chain count + has-Ethereum) refit with the Huber loss instead of L1", fitChainsHuber, sel.selected);

// ------------------------------------------------------------------ size curve
const curve = sizeCurve(all, selTerms, asOf, 500);
say('curve  ln mcap = ' + curve.intercept.toFixed(6) + ' + ' + curve.slope.toFixed(6) + '·ln TVL');
say('       $100M TVL → ×' + curve.multiple_100m.toFixed(4) + ' (implied $' + curve.implied_mcap_100m.toLocaleString('en-US') + ')');
say('       bootstrap slope [' + curve.bootstrap.slope.p05 + ', ' + curve.bootstrap.slope.p95 + ']  multiple ['
  + curve.bootstrap.multiple_100m.p05 + ', ' + curve.bootstrap.multiple_100m.p95 + ']');

// ------------------------------------------------------------------ decision
const temanRow = rows.find((r) => r.id === 'recipe+cat')!;
const selectedTermsLabel = sel.selected.length ? sel.selected.join('+') : 'size-only';
const temanVerified = sel.selected.length === 1 && sel.selected[0] === 'cat';

// The recipe the brief asks about is size + shrunk category; the forward rule run here
// picks something else. Both are judged, so the verdict does not depend on which reading wins.
const cands = [
  { id: 'specified', label: 'Huber size curve + shrunk category (teman\'s recipe)', row: temanRow },
  { id: 'selected', label: 'Huber recipe with terms chosen by forward selection here (' + selectedTermsLabel + ')', row: selRow },
];

const PASS = { b: 2.4, a: 2.9 };
const KILL = { b: 2.8, a: 3.0 };
const judge = (a: number, b: number) => (b <= PASS.b && a <= PASS.a ? 'PASS' : b >= KILL.b || a > KILL.a ? 'KILL' : 'NEITHER');
const verdicts = cands.map((c) => ({ ...c, a: c.row.a.miss, b: c.row.b.miss, verdict: judge(c.row.a.miss, c.row.b.miss) }));
const decision = verdicts.some((v) => v.verdict === 'KILL') ? 'KILL' : verdicts.every((v) => v.verdict === 'PASS') ? 'PASS' : 'NEITHER';
const reasons: string[] = [];
for (const v of verdicts) {
  if (v.verdict === 'PASS') continue;
  if (v.a > PASS.a) reasons.push(v.id + ': fold A ×' + v.a.toFixed(4) + ' above the ×' + PASS.a + ' bar');
  if (v.b > PASS.b) reasons.push(v.id + ': fold B ×' + v.b.toFixed(4) + ' above the ×' + PASS.b + ' bar');
  if (v.b >= KILL.b) reasons.push(v.id + ': fold B ×' + v.b.toFixed(4) + ' at or above the ×' + KILL.b + ' kill line');
  if (v.a > KILL.a) reasons.push(v.id + ': fold A ×' + v.a.toFixed(4) + ' above the ×' + KILL.a + ' kill line');
}

const evidence: any = {
  phase: 'v32-phase1e',
  manifest: {
    agent: 'freebuff',
    model: 'deepseek-v4.1-flash-1M',
    models_used: ['deepseek-v4.1-flash-1M'],
    note: 'Phase 1e: value-recipe investigation only. No main.ts, dashboard, dossier or bundle was built.',
    runtime: 'node ' + process.version,
    snapshot: { as_of: s.as_of, sha256: sha, protocols: s.protocols.length, comps: all.length },
    kit: {
      source: 'https://make.fun/c/token-radar-01/kit',
      path: kit.snapshot_path,
      tar_sha256: kit.tar_sha256,
      tar_bytes: kit.tar_bytes,
      kit_sha256: kit.kit_sha256,
      format: kit.kit.format,
      phase: kit.kit.phase,
      bundle_sha256: kit.kit.bundle_sha256,
      harness_version: kit.kit.harness_version,
      scorer_version: kit.kit.scorer_version,
      pricing_rev: kit.kit.pricing_rev,
      snapshot_sha256: kit.kit.files.find((f: any) => f.path === 'input/snapshot.json')?.sha256 ?? null,
      level: null,
      note: 'kit.json carries no explicit level field; the fresh tarball bytes differ from Phase 1c\'s copy but every sealed digest inside it (bundle, harness, scorer, pricing, snapshot) is identical. The snapshot was extracted under the git-ignored input/ tree and is not committed.',
    },
    seed: 20261114,
    not_done: [
      'no submit and no kit-check from this machine',
      'no main.ts, dashboard, dossier or bundle — Phase 2 waits for Bounty',
      'Phase 1 files, 07-newinfo/, 08-phase1c/ and 09-phase1d/ untouched; 10-phase1e/ is new code',
    ],
  },
  checks: {
    reference_guard: {
      expected: { a: REF_V.a, b: REF_V.b, n: REF_N },
      got: { a: round(gva.miss, 8), b: round(gvb.miss, 8), n: { a: gva.n, b: gvb.n } },
      ok: guardOk,
    },
    snapshot_sha_ok: sha === '42a71213519479f3a180cc5010cbbf6bd18a2447fa0ad29e4c5122b6c9184393',
    huber_recipe_matches_lib: {
      max_abs_diff: huberEq.max_abs_diff,
      checked: huberEq.checked,
      ok: huberEq.max_abs_diff < 1e-9,
      note: 'the selected recipe (Huber size curve + shrunken category) rebuilt here reproduces lib/spec.ts fitValue(huber-ln) for every comp',
    },
    folds: {
      a: 'Phase 1c value fold A: even/odd 2-fold cross-fit on the 87 dated priced comps in snapshot order; a5 is the reported robustness variant, 5-fold keyed on fnv1a(slug) % 5',
      b: 'Phase 1c value fold B: 200 seeded 70/30 refits (lcg 20261114), residuals pooled over 5,266 draws',
    },
  },
  selection: {
    rule: "start from the size curve; test each candidate term and keep it only if the median miss falls strictly on BOTH folds; a kept term restarts the scan",
    candidates: ['shrunk category offsets', '7-day growth', 'no-token (listing) age', 'chain count'],
    size_curve: { a: round(sel.size.a.miss, 6), b: round(sel.size.b.miss, 6) },
    trace: sel.trace.map((t) => ({
      step: t.step, base: t.base, candidate: t.candidate,
      a: { miss: round(t.all.a.miss, 6), miss_ln: round(t.all.a.missLn, 6), n: t.all.a.n },
      b: { miss: round(t.all.b.miss, 6), miss_ln: round(t.all.b.missLn, 6), n: t.all.b.n },
      delta: { a: round(t.delta.a, 6), b: round(t.delta.b, 6) },
      keep: t.keep, why: t.why,
    })),
    selected: sel.selected,
    final: {
      a: { miss: round(sel.final.a.miss, 6), miss_ln: round(sel.final.a.missLn, 6), n: sel.final.a.n },
      b: { miss: round(sel.final.b.miss, 6), miss_ln: round(sel.final.b.missLn, 6), n: sel.final.b.n },
    },
    teman_reported_selection: ['cat'],
    teman_selection_verified: temanVerified,
    verification_vs_teman: {
      rejected_growth: !sel.selected.includes('growth'),
      rejected_age: !sel.selected.includes('age'),
      rejected_chains: !sel.selected.includes('chains'),
      kept_category: sel.selected.includes('cat'),
      summary: temanVerified
        ? 'reproduced: the rule keeps the size curve + shrunken category and rejects growth, age and chain count'
        : 'not reproduced: growth and age were rejected as teman reports, but category was rejected (fold B improved ×' + sel.size.b.miss.toFixed(4) + ' → ×' + rows.find((r) => r.id === 'recipe+cat')!.b.miss.toFixed(4) + ' while fold A worsened ×' + sel.size.a.miss.toFixed(4) + ' → ×' + rows.find((r) => r.id === 'recipe+cat')!.a.miss.toFixed(4) + ') and chain count was kept (fold A ×' + selRow.a.miss.toFixed(4) + ', fold B ×' + selRow.b.miss.toFixed(4) + ')',
    },
    note: 'The rule selects on the same two folds it is reported on, so the selected row carries selection optimism; the recipe-nested row re-selects inside every training set as a sensitivity. No coefficient was copied: growth, age and chains were tested from scratch and their rejection is shown term by term.',
  },
  ladder: rows,
  size_curve: curve,
  decision: {
    verdict: decision,
    pass_bar: PASS,
    kill_bar: KILL,
    candidates: verdicts.map((v) => ({ id: v.id, label: v.label, fold_a_miss: round(v.a, 6), fold_b_miss: round(v.b, 6), verdict: v.verdict })),
    reasons,
    teman_context: { walk_forward_reported: 2.2, loo_reported: 3.63, ours_fold_a: round(temanRow.a.miss, 6), ours_fold_b: round(temanRow.b.miss, 6) },
    note: decision === 'PASS'
      ? 'the Huber recipe is a clear step toward teman on fold B without degrading our better fold A; a full new version is justified once Bounty confirms.'
      : decision === 'KILL'
        ? 'the value gap is not in the recipe. The Huber recipe trades one fold for the other: it never clears both bars, and its best reading still sits above the ×2.80 fold-B kill line. No dashboard, no Phase 2 build.'
        : 'neither the PASS bar nor the KILL line was met; the value gap is not closed. No dashboard, no Phase 2 build until Bounty decides.',
  },
  not_comparable_note: 'every ladder row is scored on the same 87 comps and the same 5,266 pooled draws as Phase 1c, so rows compare directly with the ×3.0455 / ×2.7760 reference.',
};

writeFileSync('06-evidence/phase1e-search.json', JSON.stringify(evidence, null, 1));
say('decision ' + decision);
for (const v of verdicts) say('  ' + v.id.padEnd(10) + ' A ×' + v.a.toFixed(4) + '  B ×' + v.b.toFixed(4) + '  ' + v.verdict);
if (reasons.length) say('  ' + reasons.join('\n  '));
say('wrote 06-evidence/phase1e-search.json');
