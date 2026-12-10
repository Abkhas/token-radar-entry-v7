// Token Radar v32 · Phase 1f — shared machinery for the refinement around the closest-to-passing pair.
//
// The fold, ridge, standardisation, k-NN and Platt protocol is the Phase 1d protocol, copied from
// 09-phase1d/common1d.ts so that 09-phase1d/, 10-phase1e/ and 08-phase1c/ stay frozen and this
// directory owns its own copy. Nothing here changes the fold definitions, the ridge grid or the
// calibration map; the only additions are the three axes Phase 1f is allowed to vary:
//
//   (b) smooth-age bandwidth  — the log-age column becomes ln(max(age,1) + c), with c = 0 exactly
//                               the Phase 1d column. c is the smoothing bandwidth in days: it
//                               flattens the age curve at short ages and shifts the imputed age of
//                               an undated row from 365 to 365 + c.
//   (c) ridge/k-NN blend      — p = w · p_ridge + (1 − w) · p_knn, where p_ridge is the calibrated
//                               smooth-age ridge (no k-NN column) and p_knn is the k-NN rate passed
//                               through a Platt map fitted on inner out-of-fold rates. w = 1 is
//                               pure ridge, w = 0 is pure k-NN.
//   (d) two additive terms    — shrunk per-category ln-TVL slopes, and an off-list ln-TVL slope.
//
// Everything is scored by the same folds as Phase 1c/1d: fold A is 5-fold cross-fit on
// fnv1a(slug) % 5, fold B is six listing-date blocks with undated rows at Infinity, training on
// older blocks and scoring blocks 2-5.

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { auc, brier, dot, fnv1a, logistic, sig } from '../lib/stat.ts';
import { AGE_UNKNOWN, ageDays, buildOdds, ODDS_BASE, type Proto, type Snap } from '../lib/spec.ts';
import { plattFit, scoreOf, walkBlocks, type Score } from '../lib/eval.ts';

/** Fixed λ10, Platt: the Phase 1c reference configuration, unchanged in Phase 1f. */
export const CFG = { l2: 10 as number | null, calib: 'platt' as 'platt' | 'isotonic' };

/** Reference, full 758 population (Phase 1c shipped numbers). */
export const REF = { a: { brier: 0.17305191, auc: 0.81634475 }, b: { brier: 0.22765725, auc: 0.67722797 } };

/** Phase 1c reference on the 518-row teman population: the brief's quoted 0.147/0.857 and 0.213/0.720. */
export const REF_T = { a: { brier: 0.14718041, auc: 0.85721348 }, b: { brier: 0.21312927, auc: 0.72048039 } };

/** Phase 1c reference per-block fold-B Brier, full 758: the brief's 3 and 5 numbers. */
export const REF_BLK = { 2: 0.20850054, 3: 0.26662316, 4: 0.18031085, 5: 0.25488521 };
/** Reproduced reference per-block fold-B Brier, teman 518. */
export const REF_BLK_T = { 2: 0.19293762, 3: 0.26582631, 4: 0.15072458, 5: 0.25056881 };

/** The Phase 1d PASS/KILL numbers, reproduced verbatim in Phase 1f. */
export const GATE = {
  pass: { a_brier: 0.155, a_auc: 0.85, b_brier: 0.19, b_auc: 0.76 },
  kill: { b_brier: 0.205, b_auc: 0.73 },
};

/** The carry-forward pair from Phase 1d's ladder row 4 — the number Phase 1f has to reproduce. */
export const PAIR = {
  teman: { a: { brier: 0.14848078, auc: 0.853659 }, b: { brier: 0.19774949, auc: 0.768605 } },
  full: { a: { brier: 0.17358293, auc: 0.815775 }, b: { brier: 0.20756457, auc: 0.739302 } },
};

export const RIDGES = [0.1, 0.3, 1, 3, 10];

export const INFRA = new Set(['CEX', 'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);

export const round = (x: number, d = 8) => Number(x.toFixed(d));

export interface Loaded { s: Snap; sha: string; path: string }

/** Fresh kit tarball extracted into the (gitignored) input/kit1d scratch folder at build time. */
export const SNAP_PATH = 'input/kit1d/token-radar-01-kit/input/snapshot.json';

export function loadSnap(path = SNAP_PATH): Loaded {
  const raw = readFileSync(path);
  const s: Snap = JSON.parse(raw.toString('utf8'));
  return { s, sha: createHash('sha256').update(raw).digest('hex'), path };
}

export const asOfMs = (s: Snap) => Date.parse(s.as_of + 'T00:00:00Z');

/**
 * The 518-row teman population: protocols in a non-infrastructure category that contains at
 * least one token-issuer. Reproduces 518 exactly, the brief's population.
 */
export function temanSet(s: Snap): Set<string> {
  const pos = new Map<string, number>();
  for (const p of s.protocols) if (p.symbol !== null) pos.set(p.category, (pos.get(p.category) ?? 0) + 1);
  return new Set(
    s.protocols
      .filter((p) => !INFRA.has(p.category) && (pos.get(p.category) ?? 0) > 0)
      .map((p) => p.slug),
  );
}

export interface Rows { rows: Proto[]; y: number[]; name: string }

export function rowsOf(s: Snap, keep: (p: Proto) => boolean, name: string): Rows {
  const rows = s.protocols.filter(keep);
  return { rows, y: rows.map((p) => (p.symbol !== null ? 1 : 0)), name };
}

/** A fixed feature matrix over a row set (the Phase 1c design family). */
export interface Design { X: number[][]; names: string[] }

/** Phase 1c base design, built on the full 758 and then restricted to the kept rows. */
export function baseDesign(s: Snap, keep: (p: Proto) => boolean = () => true): Design {
  const d = buildOdds(s, ODDS_BASE);
  const idx = d.rows.map((_, i) => i).filter((i) => keep(d.rows[i]));
  return { X: idx.map((i) => d.X[i]), names: d.names };
}

/**
 * Four age-quartile dummies replaced by one smooth ln(age days) column (Phase 1c step 4).
 * `shift` is the Phase 1f bandwidth in days: ln(max(age,1) + shift). shift = 0 is exactly the
 * Phase 1d column, byte for byte.
 */
export function smoothAge(d: Design, rows: Proto[], s: Snap, shift = 0): Design {
  const asOf = asOfMs(s);
  const drop = new Set(['age_q1', 'age_q2', 'age_q3', 'age_q4'].map((n) => {
    const i = d.names.indexOf(n);
    if (i < 0) throw new Error('no such column: ' + n);
    return i;
  }));
  const keep = d.names.map((_, i) => i).filter((i) => !drop.has(i));
  return {
    names: [...keep.map((i) => d.names[i]), 'ln_age_days'],
    X: d.X.map((row, i) => [
      ...keep.map((j) => row[j]),
      Math.log(Math.max(ageDays(rows[i], asOf) ?? AGE_UNKNOWN, 1) + shift),
    ]),
  };
}

// ------------------------------------------------------------------ ridge logistic folds
export type RowOf = (i: number) => number[];
export interface Fitted { at: (i: number) => number; l2: number; A: number; C: number }

export function fitOn(r: Rows, ids: number[], rowOf: RowOf, cfg = CFG): Fitted {
  const inner = (i: number) => fnv1a(r.rows[i].slug + '#i') % 3;
  const w = 1;
  let l2 = cfg.l2 ?? 3;
  if (cfg.l2 === null) {
    let best = Infinity;
    for (const cand of RIDGES) {
      const p = new Map<number, number>();
      for (let g = 0; g < 3; g++) {
        const tr = ids.filter((i) => inner(i) !== g);
        const te = ids.filter((i) => inner(i) === g);
        if (!tr.length || !te.length) continue;
        const bb = logistic(tr.map(rowOf), tr.map((i) => r.y[i]), cand, 60);
        for (const i of te) p.set(i, dot(bb, rowOf(i)));
      }
      const ks = [...p.keys()];
      if (!ks.length) continue;
      const sc = brier(ks.map((i) => sig(p.get(i)!)), ks.map((i) => r.y[i]));
      if (sc < best) { best = sc; l2 = cand; }
    }
  }
  const beta = logistic(ids.map(rowOf), ids.map((i) => r.y[i]), l2, 60);
  const oof = new Map<number, number>();
  for (let g = 0; g < 3; g++) {
    const tr = ids.filter((i) => inner(i) !== g);
    const te = ids.filter((i) => inner(i) === g);
    if (!te.length || tr.length < 30) continue;
    const bb = logistic(tr.map(rowOf), tr.map((i) => r.y[i]), l2, 60);
    for (const i of te) oof.set(i, dot(bb, rowOf(i)));
  }
  const { A, C } = plattFit(oof, r.y);
  return { at: (i: number) => sig(dot(beta, rowOf(i)) * A + C), l2, A, C };
}

export function blocksOf(s: Snap): Map<string, number> {
  const blk = walkBlocks(s);
  return new Map(s.protocols.map((p, i) => [p.slug, blk[i]]));
}

export interface FoldOut { score: Score; pred: Map<number, number> }

/** Fold A: 5-fold cross-fit on fnv1a(slug) % 5, everything rebuilt inside every training set. */
export function foldA(r: Rows, mk: (tr: number[]) => RowOf, cfg = CFG): FoldOut {
  const ids = r.rows.map((_, i) => i);
  const fold = r.rows.map((p) => fnv1a(p.slug) % 5);
  const pred = new Map<number, number>();
  for (let f = 0; f < 5; f++) {
    const tr = ids.filter((i) => fold[i] !== f);
    const te = ids.filter((i) => fold[i] === f);
    const m = fitOn(r, tr, mk(tr), cfg);
    for (const i of te) pred.set(i, m.at(i));
  }
  return { score: scoreOf(ids, (i) => pred.get(i)!, r.y), pred };
}

/** Fold B: six equal blocks by listing date, train older blocks, score blocks 2-5. */
export function foldB(r: Rows, mk: (tr: number[]) => RowOf, s: Snap, cfg = CFG): FoldOut {
  const bySlug = blocksOf(s);
  const blk = r.rows.map((p) => bySlug.get(p.slug) ?? 5);
  const ids = r.rows.map((_, i) => i);
  const pred = new Map<number, number>();
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const te = ids.filter((i) => blk[i] === b);
    if (!te.length) continue;
    const m = fitOn(r, tr, mk(tr), cfg);
    for (const i of te) pred.set(i, m.at(i));
  }
  const scored = [...pred.keys()].sort((a, b) => a - b);
  return { score: scoreOf(scored, (i) => pred.get(i)!, r.y), pred };
}

// ------------------------------------------------------------------ extra columns
export type FeatFn = (i: number) => number;
export interface Extra { name: string; make: (tr: number[]) => FeatFn }
/** A block of extra columns whose membership depends on the training set. */
export interface Block { name: string; cols: (tr: number[]) => { name: string; fn: FeatFn }[] }

/**
 * Columns: intercept + (optional fixed design columns) + standardised extra columns.
 * `blocks` extend this to column sets that are decided per training set (category slopes).
 */
export function designRows(d: Design | null, extras: Extra[] = [], blocks: Block[] = []): (tr: number[]) => RowOf {
  return (tr) => {
    const cols: FeatFn[] = [];
    const add = (raw: FeatFn) => {
      const vs = tr.map(raw);
      const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
      const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
      cols.push((i: number) => (raw(i) - mu) / sd);
    };
    for (const ex of extras) add(ex.make(tr));
    for (const b of blocks) for (const c of b.cols(tr)) add(c.fn);
    return (i: number) => {
      const row = d ? d.X[i].slice() : [1];
      for (const c of cols) row.push(c(i));
      return row;
    };
  };
}

/**
 * k-NN token rate, v30/Phase 1c distance: z-scores of [ln(tvl+1), age days, change_7d]
 * standardised on the training rows, +1 when the category differs. Laplace-smoothed rate,
 * and a training row never counts itself. Unchanged from Phase 1c/1d.
 */
const nbCache = new WeakMap<number[], { order: number[][]; y: number[] }>();

function neighbours(r: Rows, tr: number[], asOf: number) {
  const hit = nbCache.get(tr);
  if (hit) return hit;
  const lnT = r.rows.map((p) => Math.log(p.tvl_usd + 1));
  const age = r.rows.map((p) => ageDays(p, asOf) ?? AGE_UNKNOWN);
  const chg = r.rows.map((p) => p.change_7d ?? 0);
  const std = (v: number[]) => {
    const vs = tr.map((i) => v[i]);
    const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
    const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
    return v.map((x) => (x - mu) / sd);
  };
  const z0 = std(lnT), z1 = std(age), z2 = std(chg);
  const order = r.rows.map((a, i) =>
    tr
      .map((j) => ({
        j,
        d: (z0[i] - z0[j]) ** 2 + (z1[i] - z1[j]) ** 2 + ((z2[i] - z2[j]) / 100) ** 2
          + (a.category === r.rows[j].category ? 0 : 1),
      }))
      .sort((p, q) => p.d - q.d || p.j - q.j)
      .map((e) => e.j),
  );
  const out = { order, y: r.y };
  nbCache.set(tr, out);
  return out;
}

/** The raw k-NN rate function for a given training set and k. */
export function knnRate(r: Rows, tr: number[], s: Snap, k: number): FeatFn {
  const { order, y } = neighbours(r, tr, asOfMs(s));
  return (i: number) => {
    let pos = 0, seen = 0;
    for (const j of order[i]) {
      if (j === i) continue;
      pos += y[j];
      seen++;
      if (seen === k) break;
    }
    if (!seen) return 0.5;
    return (pos + 1) / (seen + 2);
  };
}

export function knnExtra(r: Rows, s: Snap, k: number): Extra {
  return {
    name: 'knn_rate_' + k,
    make: (tr) => knnRate(r, tr, s, k),
  };
}

// ------------------------------------------------------------------ additions (d)
/**
 * Shrunk per-category ln-TVL slopes: one column per category with at least `minN` training rows,
 * carrying (ln tvl − training mean) inside that category scaled by n/(n + kappa). The pre-shrink
 * is the empirical-Bayes part; λ10 then penalises whatever is left. A small category moves its
 * slope a little, a large one most of the way.
 */
export function catSlopeBlock(r: Rows, kappa = 10, minN = 4): Block {
  const lnT = r.rows.map((p) => Math.log(p.tvl_usd + 1));
  return {
    name: 'cat_slope_ln_tvl',
    cols: (tr) => {
      const mu = tr.reduce((a, i) => a + lnT[i], 0) / Math.max(tr.length, 1);
      const cnt = new Map<string, number>();
      for (const i of tr) cnt.set(r.rows[i].category, (cnt.get(r.rows[i].category) ?? 0) + 1);
      return [...cnt.entries()]
        .filter(([, n]) => n >= minN)
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
        .map(([cat, n]) => {
          const sh = n / (n + kappa);
          return { name: 'cat_slope:' + cat, fn: (i: number) => (r.rows[i].category === cat ? (lnT[i] - mu) * sh : 0) };
        });
    },
  };
}

/** Off-list ln-TVL slope: the size slope for protocols the watchlist never named. */
export function offListBlock(r: Rows, s: Snap): Block {
  const watch = new Set(s.watchlist);
  const lnT = r.rows.map((p) => Math.log(p.tvl_usd + 1));
  return {
    name: 'offlist_x_ln_tvl',
    cols: () => [{ name: 'offlist_x_ln_tvl', fn: (i: number) => (watch.has(r.rows[i].slug) ? 0 : lnT[i]) }],
  };
}

// ------------------------------------------------------------------ ridge / k-NN blend (c)
const clip = (p: number) => Math.min(1 - 1e-6, Math.max(1e-6, p));
export const logitOf = (p: number) => Math.log(clip(p) / (1 - clip(p)));

export interface BlendLegs { ridgeAt: (i: number) => number; knnP: (i: number) => number; l2: number }

/**
 * One training set, both legs: the calibrated smooth-age ridge (no k-NN column) and the k-NN
 * rate passed through a Platt map fitted on inner out-of-fold rates. Blend weights are applied
 * at prediction time, so a single pass supplies every w.
 */
export function blendOn(r: Rows, tr: number[], mk: (tr: number[]) => RowOf, k: number, s: Snap, cfg = CFG): BlendLegs {
  const ridge = fitOn(r, tr, mk(tr), cfg);
  const inner = (i: number) => fnv1a(r.rows[i].slug + '#i') % 3;
  const oof = new Map<number, number>();
  for (let g = 0; g < 3; g++) {
    const sub = tr.filter((i) => inner(i) !== g);
    if (sub.length < 30) continue;
    const rate = knnRate(r, sub, s, k);
    for (const i of tr) if (inner(i) === g) oof.set(i, logitOf(rate(i)));
  }
  const cal = plattFit(oof, r.y);
  const rate = knnRate(r, tr, s, k);
  return {
    ridgeAt: ridge.at,
    knnP: (i: number) => sig(logitOf(rate(i)) * cal.A + cal.C),
    l2: ridge.l2,
  };
}

/** Fold A for the blend family: same 5 folds, both legs refit inside every training set. */
export function foldABlend(r: Rows, mk: (tr: number[]) => RowOf, k: number, s: Snap, ws: number[], cfg = CFG): FoldOut[] {
  const ids = r.rows.map((_, i) => i);
  const fold = r.rows.map((p) => fnv1a(p.slug) % 5);
  const pred = ws.map(() => new Map<number, number>());
  for (let f = 0; f < 5; f++) {
    const tr = ids.filter((i) => fold[i] !== f);
    const te = ids.filter((i) => fold[i] === f);
    const m = blendOn(r, tr, mk, k, s, cfg);
    for (const i of te) ws.forEach((w, j) => pred[j].set(i, w * m.ridgeAt(i) + (1 - w) * m.knnP(i)));
  }
  return ws.map((w, j) => ({ score: scoreOf(ids, (i) => pred[j].get(i)!, r.y), pred: pred[j] }));
}

/** Fold B for the blend family. */
export function foldBBlend(r: Rows, mk: (tr: number[]) => RowOf, k: number, s: Snap, ws: number[], cfg = CFG): FoldOut[] {
  const bySlug = blocksOf(s);
  const blk = r.rows.map((p) => bySlug.get(p.slug) ?? 5);
  const ids = r.rows.map((_, i) => i);
  const pred = ws.map(() => new Map<number, number>());
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const te = ids.filter((i) => blk[i] === b);
    if (!te.length) continue;
    const m = blendOn(r, tr, mk, k, s, cfg);
    for (const i of te) ws.forEach((w, j) => pred[j].set(i, w * m.ridgeAt(i) + (1 - w) * m.knnP(i)));
  }
  const scored = [...pred[0].keys()].sort((a, b) => a - b);
  return ws.map((w, j) => ({ score: scoreOf(scored, (i) => pred[j].get(i)!, r.y), pred: pred[j] }));
}

// ------------------------------------------------------------------ diagnostics
export function perBlock(r: Rows, fo: FoldOut, s: Snap, keys: number[] = [2, 3, 4, 5]) {
  const bySlug = blocksOf(s);
  const total = [...fo.pred.keys()].length;
  const per = keys.map((b) => {
    const idx = r.rows.map((_, i) => i).filter((i) => (bySlug.get(r.rows[i].slug) ?? 5) === b && fo.pred.has(i));
    if (!idx.length) return { block: b, n: 0, undated: 0, rate: 0, brier: 0, constant_brier: 0, mean_p: 0, auc: 0 };
    const y = idx.map((i) => r.y[i]);
    const p = idx.map((i) => fo.pred.get(i)!);
    const rate = y.reduce((a, v) => a + v, 0) / idx.length;
    return {
      block: b, n: idx.length,
      undated: idx.filter((i) => r.rows[i].listed_at === null).length,
      rate: round(rate, 4),
      mean_p: round(p.reduce((a, v) => a + v, 0) / idx.length, 4),
      auc: round(auc(p, y), 4),
      brier: round(brier(p, y), 6),
      constant_brier: round(rate * (1 - rate), 6),
    };
  });
  const floor = per.reduce((a, c) => a + (c.constant_brier * c.n) / Math.max(total, 1), 0);
  return { per, floor: round(floor, 6) };
}

export { auc, brier };
