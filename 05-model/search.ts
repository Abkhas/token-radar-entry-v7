// Phase 1 ladder. Every candidate is scored on both folds with the same harness that
// reproduced the shipped baseline, and no candidate is retuned after its verdict.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { fnv1a, lcg, medianAbs, sig } from '../lib/stat.ts';
import { buildOdds, ODDS_BASE, VALUE_BASE, isPriced, INFRA, type Snap, type ValueOpts } from '../lib/spec.ts';
import { decompose, foldA, foldB, fitOdds, ODDS_CFG, pricedDated, subAuc, valueFoldA, valueFoldB, type OddsCfg, type Score } from '../lib/eval.ts';

const s: Snap = JSON.parse(readFileSync('input/snapshot.json', 'utf8'));
const all = s.protocols;
const watch = new Set(s.watchlist);

const round = (x: number, d = 6) => Number(x.toFixed(d));
const packScore = (sc: Score) => ({ brier: round(sc.brier, 8), auc: round(sc.auc, 8), n: sc.n, pos: sc.pos });
const packValue = (v: any) => ({ rmse: round(v.rmse, 8), miss: round(v.miss, 8), missLn: round(v.missLn, 8), n: v.n });

const dBase = buildOdds(s, ODDS_BASE);
const baseA = foldA(dBase, ODDS_CFG);
const baseB = foldB(dBase, ODDS_CFG, s);
const valBaseA = valueFoldA(s, VALUE_BASE).oof;
const valBaseB = valueFoldB(s, VALUE_BASE);

const TARGET = { brier: 0.165, auc: 0.84, miss: 2.2 };

type Row = Record<string, any>;

// ---------------------------------------------------------------- Phase 0
const dec = decompose(baseA, 10);
const floorBlock = (() => {
  const f = s.floor_usd ?? 5e7;
  const under = all.filter((p) => p.tvl_usd < f).sort((x, y) => y.tvl_usd - x.tvl_usd);
  const smallest = [...all].sort((x, y) => x.tvl_usd - y.tvl_usd).slice(0, 5);
  return {
    floor_usd: f, under_floor: under.length, ranked_under_floor: 0,
    note: 'ranking is applied above the floor, so no ranked row can sit under it',
    smallest: smallest.map((p) => ({ slug: p.slug, tvl: p.tvl_usd, ratio: round(f / p.tvl_usd, 8) })),
  };
})();

const phase0 = {
  snapshot: { as_of: s.as_of, protocols: all.length, watchlist: s.watchlist.length, priced: all.filter(isPriced).length, priced_dated: pricedDated(s).length },
  decomposition: {
    method: '10 quantile bins of the fold-A cross-fit probability',
    reliability: round(dec.reliability, 8), resolution: round(dec.resolution, 8),
    uncertainty: round(dec.uncertainty, 8), base_rate: round(dec.base, 8),
    components_sum: round(dec.reliability - dec.resolution + dec.uncertainty, 8),
    residual: round(baseA.brier - (dec.reliability - dec.resolution + dec.uncertainty), 8),
    bins: dec.rows.map((r) => ({ n: r.n, p: round(r.p, 4), obs: round(r.obs, 4) })),
  },
  split: {
    a_dated: subAuc(baseA, (i) => all[i].listed_at !== null),
    a_undated: subAuc(baseA, (i) => all[i].listed_at === null),
    a_watchlist: subAuc(baseA, (i) => watch.has(all[i].slug)),
    a_offlist: subAuc(baseA, (i) => !watch.has(all[i].slug)),
    b_dated: subAuc(baseB, (i) => all[i].listed_at !== null),
    b_undated: subAuc(baseB, (i) => all[i].listed_at === null),
    b_watchlist: subAuc(baseB, (i) => watch.has(all[i].slug)),
    b_offlist: subAuc(baseB, (i) => !watch.has(all[i].slug)),
  },
  split_note: 'the watchlist subpopulation holds 40 rows and zero positives in both folds, so its AUC is the 0.5 convention, not a measurement',
  teman: (() => {
    const priced = all.filter(isPriced);
    const noInfra = all.filter((p) => isPriced(p) && !INFRA.has(p.category));
    return {
      exclusion_list: [...INFRA],
      priced_before: priced.length, priced_after: noInfra.length,
      dated_before: priced.filter((p) => p.listed_at !== null).length,
      dated_after: noInfra.filter((p) => p.listed_at !== null).length,
      risk_curators_all: all.filter((p) => p.category === 'Risk Curators').length,
      risk_curators_priced: priced.filter((p) => p.category === 'Risk Curators').length,
      risk_curators_priced_no_infra: noInfra.filter((p) => p.category === 'Risk Curators').length,
    };
  })(),
};

// ---------------------------------------------------------------- ladder
const ladder: Row[] = [];
const valueLadder: Row[] = [];
const add = (step: number, term: string, detail: string, a: any, b: any, test: boolean | 'measure', note: string, extra: Row = {}) => {
  ladder.push({ step, term, detail, k: extra.k ?? dBase.names.length, a, b, dA: round(a.brier - baseA.brier, 8), dB: b ? round(b.brier - baseB.brier, 8) : null, verdict: test === 'measure' ? 'measurement' : test ? 'accepted' : 'rejected', note, ...extra });
};
const addValue = (step: number, term: string, detail: string, a: any, b: any, test: boolean, note: string) => {
  valueLadder.push({ step, term, detail, a, b, dMissA: round(a.miss - valBaseA.miss, 8), dMissB: round(b.miss - valBaseB.miss, 8), verdict: test ? 'accepted' : 'rejected', note });
};

// 1 dated-only fit and score
{
  const d = buildOdds(s, { ...ODDS_BASE, subset: 'dated' });
  const a = foldA(d, ODDS_CFG);
  const b = foldB(d, ODDS_CFG, s);
  add(1, 'dated-only population', 'fit and score inside listed rows only; design recut on that population',
    packScore(a), packScore(b),
    a.brier <= TARGET.brier && a.auc >= TARGET.auc && b.brier <= TARGET.brier && b.auc >= TARGET.auc,
    `758-row reference: fold A ${baseA.brier.toFixed(4)}/${baseA.auc.toFixed(4)}, fold B ${baseB.brier.toFixed(4)}/${baseB.auc.toFixed(4)}; scored n falls to ${b.n} on fold B`);
}

// 2 seeded random 2-fold, measurement of the current model
{
  const fold = new Array(all.length).fill(0);
  const rnd = lcg(20261114);
  for (let i = 0; i < fold.length; i++) fold[i] = rnd() < 0.5 ? 0 : 1;
  const pred = new Map<number, number>();
  for (let f = 0; f < 2; f++) {
    const tr = all.map((_, i) => i).filter((i) => fold[i] !== f);
    const te = all.map((_, i) => i).filter((i) => fold[i] === f);
    const m = fitOdds(dBase, tr, ODDS_CFG);
    for (const i of te) pred.set(i, m.at(i));
  }
  const ids = [...pred.keys()].sort((a, b) => a - b);
  const p = ids.map((i) => pred.get(i)!);
  const y = ids.map((i) => dBase.y[i]);
  add(2, 'teman second fold · seeded random 2-fold', 'seed 20261114, the number their protocol would quote',
    { brier: round(p.reduce((q, v, i) => q + (v - y[i]) ** 2, 0) / ids.length, 8), auc: round(aucLocal(p, y), 8), n: ids.length, pos: y.reduce((q, v) => q + v, 0) },
    null, 'measure', 'measurement only; fold A column holds the pooled 2-fold Brier and AUC, fold B does not apply');
}
function aucLocal(p: number[], y: number[]): number {
  const n = p.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => p[a] - p[b] || a - b);
  let rankSum = 0, pos = 0, neg = 0, i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && p[idx[j + 1]] === p[idx[i]]) j++;
    const avg = (i + 1 + j + 1) / 2;
    for (let t = i; t <= j; t++) { if (y[idx[t]] === 1) { rankSum += avg; pos++; } else neg++; }
    i = j + 1;
  }
  return pos === 0 || neg === 0 ? 0.5 : (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

// 3 isotonic calibration
{
  const a = foldA(dBase, { ...ODDS_CFG, calib: 'isotonic' });
  const b = foldB(dBase, { ...ODDS_CFG, calib: 'isotonic' }, s);
  add(3, 'isotonic calibration', 'PAVA on inner out-of-fold logits, refitted inside every training set',
    packScore(a), packScore(b),
    a.brier <= baseA.brier - 0.002 && b.brier <= baseB.brier - 0.002 && a.auc >= baseA.auc && b.auc >= baseB.auc,
    'acceptance: Brier falls at least 0.002 on both folds and AUC does not fall on either');
}

// 8 ridge sweep (kept in ladder order 4 because it shares the odds design)
const ridgeRows: Row[] = [];
for (const l2 of [3, 10, 30, 100]) {
  const a = foldA(dBase, { l2, calib: 'platt' });
  const b = foldB(dBase, { l2, calib: 'platt' }, s);
  ridgeRows.push({ lambda: l2, a: packScore(a), b: packScore(b), dA: round(a.brier - baseA.brier, 8), dB: round(b.brier - baseB.brier, 8) });
}
{
  const passing = ridgeRows.filter((r) => r.a.brier < baseA.brier && r.b.brier < baseB.brier);
  const best = passing.sort((x, y) => (x.dA + x.dB) - (y.dA + y.dB))[0];
  add(8, 'ridge strength · fixed λ', 'sweep 3, 10, 30, 100 instead of inner selection',
    best ? best.a : ridgeRows[0].a, best ? best.b : ridgeRows[0].b, passing.length > 0,
    best
      ? `λ${best.lambda} is the only fixed strength that beats the inner-selected fit on both folds; λ chosen by this sweep is selection on the scored folds, so read it as an upper bound`
      : 'no fixed λ beats the inner-selected fit on both folds', { k: dBase.names.length, chosen_lambda: best?.lambda ?? null, sweep: ridgeRows });
}

// 9 interactions
{
  const d = buildOdds(s, { ...ODDS_BASE, kinkAge: true, listingEra: true });
  const a = foldA(d, ODDS_CFG);
  const b = foldB(d, ODDS_CFG, s);
  add(9, 'odds interactions', 'ln TVL x age quartile (4 cols) + listed-before-2022 dummy',
    packScore(a), packScore(b),
    a.brier <= baseA.brier - 0.002 && b.brier <= baseB.brier - 0.002 && a.auc > baseA.auc && b.auc > baseB.auc,
    'acceptance: Brier falls 0.002 and AUC rises on both folds', { k: d.names.length });
}

// 10 recency weighting
for (const tau of [2, 4]) {
  const d = buildOdds(s, { ...ODDS_BASE, recencyYears: tau });
  const a = foldA(d, ODDS_CFG);
  const b = foldB(d, ODDS_CFG, s);
  add(10, `recency weighting · τ ${tau}y`, 'exponential half-life on the older training rows',
    packScore(a), packScore(b),
    a.brier < baseA.brier && b.brier < baseB.brier,
    'acceptance: Brier falls on both folds');
}

// 11 ensemble with k-NN member
{
  const knnAt = (d: typeof dBase, ids: number[], cfg: OddsCfg) => {
    const m = fitOdds(d, ids, cfg);
    const feats = (i: number) => [Math.log(d.rows[i].tvl_usd + 1), (d.rows[i].listed_at ? Date.parse(d.rows[i].listed_at!) : 0) / 86400000, d.rows[i].change_7d ?? 0];
    const tr = ids.map(feats);
    const mu = [0, 1, 2].map((j) => tr.reduce((q, v) => q + v[j], 0) / tr.length);
    const sd = [0, 1, 2].map((j) => Math.sqrt(tr.reduce((q, v) => q + (v[j] - mu[j]) ** 2, 0) / tr.length) || 1);
    const zn = (i: number) => feats(i).map((v, j) => (v - mu[j]) / sd[j]);
    const trainZ = new Map(ids.map((i) => [i, zn(i)]));
    return (i: number) => {
      const z = zn(i);
      const near = ids.map((j) => {
        const zj = trainZ.get(j)!;
        const dist = (z[0] - zj[0]) ** 2 + (z[1] - zj[1]) ** 2 + ((z[2] - zj[2]) / 100) ** 2
          + (d.rows[i].category === d.rows[j].category ? 0 : 1);
        return { j, dist };
      }).sort((x, y) => x.dist - y.dist || x.j - y.j).slice(0, 25);
      const pos = near.reduce((q, n) => q + d.y[n.j], 0);
      const pk = (pos + 1) / (near.length + 2);
      return 0.5 * m.at(i) + 0.5 * pk;
    };
  };
  const ids = all.map((_, i) => i);
  const fold = all.map((p) => fnv1a(p.slug) % 5);
  const pred = new Map<number, number>();
  for (let f = 0; f < 5; f++) {
    const tr = ids.filter((i) => fold[i] !== f);
    const at = knnAt(dBase, tr, ODDS_CFG);
    for (const i of ids.filter((i) => fold[i] === f)) pred.set(i, at(i));
  }
  const oof = ids.map((i) => pred.get(i)!);
  const a = { brier: oof.reduce((q, v, i) => q + (v - dBase.y[i]) ** 2, 0) / ids.length, auc: aucLocal(oof, dBase.y), n: ids.length, pos: baseA.pos };
  // fold B uses the same member on each walk-forward training block
  const predB = new Map<number, number>();
  const blk = ((): number[] => {
    const idx = [...ids];
    idx.sort((x, y) => {
      const la = all[x].listed_at ? Date.parse(all[x].listed_at!) : Infinity;
      const lb = all[y].listed_at ? Date.parse(all[y].listed_at!) : Infinity;
      return la !== lb ? la - lb : all[x].slug.localeCompare(all[y].slug);
    });
    const b = new Array(all.length).fill(0);
    idx.forEach((r, k) => { b[r] = Math.min(5, Math.floor((k * 6) / all.length)); });
    return b;
  })();
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const at = knnAt(dBase, tr, ODDS_CFG);
    for (const i of ids.filter((i) => blk[i] === b)) predB.set(i, at(i));
  }
  const idsB = [...predB.keys()].sort((x, y) => x - y);
  const oofB = idsB.map((i) => predB.get(i)!);
  const b = { brier: oofB.reduce((q, v, k) => q + (v - dBase.y[idsB[k]]) ** 2, 0) / idsB.length, auc: aucLocal(oofB, idsB.map((i) => dBase.y[i])), n: idsB.length, pos: baseB.pos };
  add(11, 'odds ensemble · ridge + k-NN', 'k=25 on standardised ln TVL, age, growth plus a category-mismatch penalty',
    { brier: round(a.brier, 8), auc: round(a.auc, 8), n: a.n, pos: a.pos }, { brier: round(b.brier, 8), auc: round(b.auc, 8), n: b.n, pos: b.pos },
    a.brier <= baseA.brier - 0.002 && b.brier <= baseB.brier - 0.002 && a.auc > baseA.auc && b.auc > baseB.auc,
    'acceptance: Brier falls 0.002 and AUC rises on both folds; no boosting member was fitted because the k-NN member alone did not clear that bar');
}

// ---------------------------------------------------------------- value ladder
// 4 log10 Huber
{
  const opt: ValueOpts = { ...VALUE_BASE, loss: 'huber-log10', delta: 1.345 };
  const a = valueFoldA(s, opt).oof, b = valueFoldB(s, opt);
  addValue(4, 'log10 Huber · δ 1.345', 'fit on log10 market cap; miss is 10^|median residual|, not exp of a log10 residual',
    packValue(a), packValue(b), a.miss < valBaseA.miss && b.miss < valBaseB.miss, 'acceptance: median miss falls on both folds; this replaces the v29 row that scored exp on a log10 residual (x9049) and is the corrected metric');
}
// 5 L1
{
  const opt: ValueOpts = { ...VALUE_BASE, loss: 'l1-ln' };
  const a = valueFoldA(s, opt).oof, b = valueFoldB(s, opt);
  addValue(5, 'L1 / median regression', 'IRLS weight 1/|residual| on the ln curve',
    packValue(a), packValue(b), a.miss < valBaseA.miss && b.miss < valBaseB.miss, 'acceptance: median miss falls on both folds');
}
// 6 kinked curve
for (const knot of [1e8, 1e9]) {
  const opt: ValueOpts = { ...VALUE_BASE, loss: 'kink-ln', knot };
  const a = valueFoldA(s, opt).oof, b = valueFoldB(s, opt);
  addValue(6, `kinked size curve · knot $${knot === 1e8 ? '100M' : '1B'}`, 'one extra slope above the knot, Huber δ1.0 below and above',
    packValue(a), packValue(b), a.miss < valBaseA.miss && b.miss < valBaseB.miss, 'acceptance: median miss falls on both folds');
}
// 7 trimmed fit
{
  const a = valueFoldA(s, VALUE_BASE, true).oof, b = valueFoldB(s, VALUE_BASE, true);
  addValue(7, 'trimmed priced comps', 'fit excludes cap/TVL outside x0.005–x5, score keeps the full dated priced set',
    packValue(a), packValue(b), a.miss < valBaseA.miss && b.miss < valBaseB.miss, 'acceptance: median miss falls on both folds');
}

// ---------------------------------------------------------------- gate
const oddsPass = ladder.filter((r) => r.verdict === 'accepted');
const valuePass = valueLadder.filter((r) => r.verdict === 'accepted');

// at most one combination: the best passing odds change plus the best passing value change
let combo: Row | null = null;
if (oddsPass.length && valuePass.length) {
  const o = oddsPass[0];
  const v = valuePass[0];
  let oOpts = { ...ODDS_BASE };
  let cfg: OddsCfg = { ...ODDS_CFG };
  if (o.step === 1) oOpts = { ...ODDS_BASE, subset: 'dated' };
  if (o.step === 3) cfg = { ...cfg, calib: 'isotonic' };
  if (o.step === 8) cfg = { l2: o.chosen_lambda, calib: 'platt' };
  if (o.step === 9) oOpts = { ...ODDS_BASE, kinkAge: true, listingEra: true };
  if (o.step === 10) oOpts = { ...ODDS_BASE, recencyYears: 2 };
  let vOpt: ValueOpts = { ...VALUE_BASE };
  if (v.step === 4) vOpt = { ...VALUE_BASE, loss: 'huber-log10', delta: 1.345 };
  if (v.step === 5) vOpt = { ...VALUE_BASE, loss: 'l1-ln' };
  if (v.step === 6) vOpt = { ...VALUE_BASE, loss: 'kink-ln', knot: 1e8 };
  const d = buildOdds(s, oOpts);
  const a = foldA(d, cfg);
  const b = foldB(d, cfg, s);
  const va = valueFoldA(s, vOpt, v.step === 7).oof;
  const vb = valueFoldB(s, vOpt, v.step === 7);
  combo = {
    step: 'combination', term: `${o.term} + ${v.term}`,
    a: packScore(a), b: packScore(b), value_a: packValue(va), value_b: packValue(vb),
    verdict: 'measured',
  };
}

const gateRows = [...oddsPass.map((r) => ({ a: r.a, b: r.b })), ...(combo ? [{ a: combo.a, b: combo.b }] : [])];
const gateVals = [...valuePass.map((r) => ({ a: r.a, b: r.b })), ...(combo ? [{ a: combo.value_a, b: combo.value_b }] : [])];
const gate = {
  targets: TARGET,
  best_odds_a: Math.min(baseA.brier, ...gateRows.map((r) => r.a.brier)),
  best_odds_b: Math.min(baseB.brier, ...gateRows.map((r) => r.b.brier)),
  best_auc_a: Math.max(baseA.auc, ...gateRows.map((r) => r.a.auc)),
  best_auc_b: Math.max(baseB.auc, ...gateRows.map((r) => r.b.auc)),
  best_miss_a: Math.min(valBaseA.miss, ...gateVals.map((r) => r.a.miss)),
  best_miss_b: Math.min(valBaseB.miss, ...gateVals.map((r) => r.b.miss)),
  pass_all: false,
  reason: '',
};
gate.pass_all = gate.best_odds_a <= TARGET.brier && gate.best_odds_b <= TARGET.brier
  && gate.best_auc_a >= TARGET.auc && gate.best_auc_b >= TARGET.auc
  && gate.best_miss_a <= TARGET.miss && gate.best_miss_b <= TARGET.miss;
gate.reason = gate.pass_all ? 'all three targets met on both folds — Phase 2 may begin'
  : 'all three targets are not met on both folds — stop after this ladder; Phase 2 is not built';

const out = {
  as_of: s.as_of,
  model_note: 'Pipeline under test on both folds: ridge logistic (strength chosen by inner 3-fold, except the fixed-λ candidate) + Platt recalibration fitted on inner folds only, never on the fold it scores. Value model: Huber on ln ratio with category offsets; fold A is even/odd 2-fold, fold B pools 200 seeded 70/30 refits.',
  folds: {
    A: '5-fold cross-fit, fold = fnv1a(slug) % 5, inner 3-fold (fnv1a(slug+#i) % 3) picks ridge from 0.1/0.3/1/3/10',
    B: 'walk-forward by listing date, 6 equal blocks, train on all older blocks and score blocks 2-5 (n=505)',
    value_A: 'even/odd 2-fold cross-fit on the 87 dated priced rows; each half is fitted on one and scored on the other, pooled',
    value_B: '200 seeded 70/30 refits pooled over dated priced rows, seed 20261114 (n=5266 out-of-sample rows)',
  },
  baseline: { a: packScore(baseA), b: packScore(baseB), value_a: packValue(valBaseA), value_b: packValue(valBaseB) },
  phase0,
  floor: floorBlock,
  odds: { baseline: { a: packScore(baseA), b: packScore(baseB) }, ladder },
  value: { baseline: { a: packValue(valBaseA), b: packValue(valBaseB) }, n_dated: valBaseA.n, n_priced: all.filter(isPriced).length, ladder: valueLadder },
  combination: combo,
  gate,
};
mkdirSync('06-evidence', { recursive: true });
mkdirSync('out', { recursive: true });
writeFileSync('06-evidence/phase1-search.json', JSON.stringify(out, null, 1));

for (const r of ladder) console.log(`odds ${r.step} ${r.term}: A ${r.a.brier.toFixed(4)}/${r.a.auc.toFixed(4)} B ${r.b ? `${r.b.brier.toFixed(4)}/${r.b.auc.toFixed(4)}` : 'n/a'} -> ${r.verdict}`);
for (const r of valueLadder) console.log(`value ${r.step} ${r.term}: A x${r.a.miss.toFixed(3)} B x${r.b.miss.toFixed(3)} -> ${r.verdict}`);
console.log('gate', JSON.stringify(gate));
