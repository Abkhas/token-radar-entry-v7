// Token Radar v32 · Phase 1c — shared machinery for the second fold-B hunt.
// Authored in this session against the sealed 2026-11-14 snapshot. lib/ is imported
// read-only and 07-newinfo/ is not touched at all: every helper Phase 1c needs is
// re-authored here so the Phase 1b tree and its evidence stay exactly as they were.
//
// The reference is the v30 best combination, fixed λ10 + L1, not the weaker Phase 1
// pipeline: fold A 0.17305191/0.81634475, fold B 0.22765725/0.67722797, value miss
// ×3.04550475/×2.77594632. The baseline assertion below must reproduce those bytes
// before any ladder row is trusted.

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { brier, dot, fnv1a, lcg, logistic, medianAbs, medianEven, ols, sig } from '../lib/stat.ts';
import {
  AGE_UNKNOWN, VALUE_BASE, ageDays, buildOdds, fitValue, isPriced,
  type OddsDesign, type Proto, type Snap,
} from '../lib/spec.ts';
import { plattFit, scoreOf, walkBlocks, type Score } from '../lib/eval.ts';

/** Fixed λ10, Platt: the reference configuration. */
export const CFG = { l2: 10 as number | null, calib: 'platt' as 'platt' | 'isotonic' };

/** v30 best combination, the number every candidate must beat on both folds. */
export const REF = { a: { brier: 0.17305191, auc: 0.81634475 }, b: { brier: 0.22765725, auc: 0.67722797 } };
export const REF_V = { a: 3.04550475, b: 2.77594632 };
export const TARGET = { brier: 0.165, auc: 0.84, miss: 2.2 };
export const RIDGES = [0.1, 0.3, 1, 3, 10];

export const INFRA = new Set(['CEX', 'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);

export const round = (x: number, d = 8) => Number(x.toFixed(d));
export const pack = (sc: Score) => ({ brier: round(sc.brier), auc: round(sc.auc), n: sc.n, pos: sc.pos });
export const packV = (v: { rmse: number; miss: number; missLn: number; n: number }) => ({
  rmse: round(v.rmse), miss: round(v.miss, 6), missLn: round(v.missLn, 6), n: v.n,
});

export interface Loaded { s: Snap; sha: string; path: string }
export function loadSnap(path = 'input/snapshot.json'): Loaded {
  const raw = readFileSync(path);
  const s: Snap = JSON.parse(raw.toString('utf8'));
  return { s, sha: createHash('sha256').update(raw).digest('hex'), path };
}

export const asOfMs = (s: Snap) => Date.parse(s.as_of + 'T00:00:00Z');

/**
 * The "teman" population the brief counts at 518: protocols in a non-infrastructure
 * category that contains at least one token-issuer. Reproduces 518 exactly, and its
 * dated priced slice is the n=71 the value step names. It is category metadata (which
 * categories ever mint a token), not a per-row label.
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

// ------------------------------------------------------------------ odds folds
export type RowOf = (i: number) => number[];
export interface Fitted { at: (i: number) => number; l2: number; A: number; C: number }

/**
 * Ridge logistic on one training set, with the ridge either fixed or selected on an
 * inner 3-fold, and Platt calibrated on inner out-of-fold logits only.
 */
export function fitOn(base: OddsDesign, ids: number[], rowOf: RowOf, cfg = CFG): Fitted {
  const inner = (i: number) => fnv1a(base.rows[i].slug + '#i') % 3;
  let l2 = cfg.l2 ?? 3;
  if (cfg.l2 === null) {
    let best = Infinity;
    for (const cand of RIDGES) {
      const p = new Map<number, number>();
      for (let g = 0; g < 3; g++) {
        const tr = ids.filter((i) => inner(i) !== g);
        const te = ids.filter((i) => inner(i) === g);
        if (!tr.length || !te.length) continue;
        const bb = logistic(tr.map(rowOf), tr.map((i) => base.y[i]), cand, 60, tr.map((i) => base.w[i]));
        for (const i of te) p.set(i, dot(bb, rowOf(i)));
      }
      const ks = [...p.keys()];
      if (!ks.length) continue;
      const sc = brier(ks.map((i) => sig(p.get(i)!)), ks.map((i) => base.y[i]));
      if (sc < best) { best = sc; l2 = cand; }
    }
  }
  const beta = logistic(ids.map(rowOf), ids.map((i) => base.y[i]), l2, 60, ids.map((i) => base.w[i]));
  const oof = new Map<number, number>();
  for (let g = 0; g < 3; g++) {
    const tr = ids.filter((i) => inner(i) !== g);
    const te = ids.filter((i) => inner(i) === g);
    if (!te.length || tr.length < 30) continue;
    const bb = logistic(tr.map(rowOf), tr.map((i) => base.y[i]), l2, 60, tr.map((i) => base.w[i]));
    for (const i of te) oof.set(i, dot(bb, rowOf(i)));
  }
  const { A, C } = plattFit(oof, base.y);
  return { at: (i: number) => sig(dot(beta, rowOf(i)) * A + C), l2, A, C };
}

export interface FoldOut { score: Score; pred: Map<number, number> }

/** Fold A: 5-fold cross-fit on fnv1a(slug) % 5, features rebuilt inside every training set. */
export function foldAOf(base: OddsDesign, rof: (tr: number[]) => RowOf, cfg = CFG): FoldOut {
  const ids = base.rows.map((_, i) => i);
  const fold = base.rows.map((p) => fnv1a(p.slug) % 5);
  const pred = new Map<number, number>();
  for (let f = 0; f < 5; f++) {
    const tr = ids.filter((i) => fold[i] !== f);
    const te = ids.filter((i) => fold[i] === f);
    const m = fitOn(base, tr, rof(tr), cfg);
    for (const i of te) pred.set(i, m.at(i));
  }
  return { score: scoreOf(ids, (i) => pred.get(i)!, base.y), pred };
}

export function blocksOf(s: Snap): Map<string, number> {
  const blk = walkBlocks(s);
  return new Map(s.protocols.map((p, i) => [p.slug, blk[i]]));
}

/** Fold B: six equal blocks by listing date, train older, score blocks 2-5. */
export function foldBOf(base: OddsDesign, rof: (tr: number[]) => RowOf, s: Snap, cfg = CFG): FoldOut {
  const bySlug = blocksOf(s);
  const blk = base.rows.map((p) => bySlug.get(p.slug) ?? 5);
  const ids = base.rows.map((_, i) => i);
  const pred = new Map<number, number>();
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const te = ids.filter((i) => blk[i] === b);
    if (!te.length) continue;
    const m = fitOn(base, tr, rof(tr), cfg);
    for (const i of te) pred.set(i, m.at(i));
  }
  const scored = [...pred.keys()].sort((a, b) => a - b);
  return { score: scoreOf(scored, (i) => pred.get(i)!, base.y), pred };
}

/** A whole model rather than a feature builder: some layers (stacking) emit probabilities. */
export type ScorerOf = (tr: number[]) => (i: number) => number;

export function foldASc(base: OddsDesign, mk: ScorerOf): FoldOut {
  const ids = base.rows.map((_, i) => i);
  const fold = base.rows.map((p) => fnv1a(p.slug) % 5);
  const pred = new Map<number, number>();
  for (let f = 0; f < 5; f++) {
    const tr = ids.filter((i) => fold[i] !== f);
    const te = ids.filter((i) => fold[i] === f);
    const sc = mk(tr);
    for (const i of te) pred.set(i, sc(i));
  }
  return { score: scoreOf(ids, (i) => pred.get(i)!, base.y), pred };
}

export function foldBSc(base: OddsDesign, mk: ScorerOf, s: Snap): FoldOut {
  const bySlug = blocksOf(s);
  const blk = base.rows.map((p) => bySlug.get(p.slug) ?? 5);
  const ids = base.rows.map((_, i) => i);
  const pred = new Map<number, number>();
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const te = ids.filter((i) => blk[i] === b);
    if (!te.length) continue;
    const sc = mk(tr);
    for (const i of te) pred.set(i, sc(i));
  }
  const scored = [...pred.keys()].sort((a, b) => a - b);
  return { score: scoreOf(scored, (i) => pred.get(i)!, base.y), pred };
}

/** The base design as a row function: no extra columns, features known without a training set. */
export const baseRows = (base: OddsDesign): (tr: number[]) => RowOf => () => (i: number) => base.X[i];

// ------------------------------------------------------------------ extra columns
export type FeatFn = (i: number) => number;
export interface Extra { name: string; make: (tr: number[]) => FeatFn }

const featCache = new WeakMap<Extra, WeakMap<number[], FeatFn>>();

/** Build each extra column on the training ids, then standardise it on those same rows. */
export function extraRows(base: OddsDesign, extras: Extra[]): (tr: number[]) => RowOf {
  return (tr) => {
    const zs = extras.map((ex) => {
      let per = featCache.get(ex);
      if (!per) { per = new WeakMap(); featCache.set(ex, per); }
      let raw = per.get(tr);
      if (!raw) { raw = ex.make(tr); per.set(tr, raw); }
      const vs = tr.map(raw);
      const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
      const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
      return (i: number) => (raw(i) - mu) / sd;
    });
    return (i: number) => {
      const row = base.X[i].slice();
      for (const z of zs) row.push(z(i));
      return row;
    };
  };
}

/** A stand-alone column that needs no training set (its value is a readable field). */
export const constantExtra = (name: string, fn: FeatFn): Extra => ({ name, make: () => fn });

// ------------------------------------------------------------------ design surgery
/**
 * Remove named columns and append new ones. Used to test the smooth-age and continuous-TVL
 * designs against the identical base, without re-deriving the whole design matrix.
 */
export function reshape(base: OddsDesign, drop: string[], add: { name: string; val: (i: number) => number }[]): OddsDesign {
  const dropIdx = new Set(drop.map((n) => {
    const i = base.names.indexOf(n);
    if (i < 0) throw new Error('no such column: ' + n);
    return i;
  }));
  const keep = base.names.map((_, i) => i).filter((i) => !dropIdx.has(i));
  return {
    ...base,
    names: [...keep.map((i) => base.names[i]), ...add.map((a) => a.name)],
    X: base.X.map((row, i) => [...keep.map((j) => row[j]), ...add.map((a) => a.val(i))]),
  };
}

/** Replace the four age-quartile dummies with one smooth log-age column. */
export function smoothAge(base: OddsDesign, s: Snap): OddsDesign {
  const asOf = asOfMs(s);
  return reshape(base, ['age_q1', 'age_q2', 'age_q3', 'age_q4'], [{
    name: 'ln_age_days',
    val: (i) => Math.log(Math.max(ageDays(base.rows[i], asOf) ?? AGE_UNKNOWN, 1)),
  }]);
}

/** Replace the five TVL-quantile dummies with continuous ln TVL. */
export function contTvl(base: OddsDesign): OddsDesign {
  return reshape(base, ['tvl_q1', 'tvl_q2', 'tvl_q3', 'tvl_q4', 'tvl_q5'], [{
    name: 'ln_tvl',
    val: (i) => Math.log(base.rows[i].tvl_usd + 1),
  }]);
}

export function restrict(base: OddsDesign, keep: (p: Proto) => boolean): OddsDesign {
  const idx = base.rows.map((_, i) => i).filter((i) => keep(base.rows[i]));
  return {
    rows: idx.map((i) => base.rows[i]),
    X: idx.map((i) => base.X[i]),
    y: idx.map((i) => base.y[i]),
    names: base.names,
    dated: idx.map((i) => base.dated[i]),
    w: idx.map((i) => base.w[i]),
  };
}

// ------------------------------------------------------------------ k-NN rate
/**
 * v30's distance, reused deliberately: z-scores of [ln(tvl+1), listing days, change_7d]
 * standardised on the training rows, dist = z0² + z1² + (z2/100)² + 1 when the category
 * differs. The rate is Laplace-smoothed, and a training row never counts itself.
 */
const nbCache = new WeakMap<number[], { order: number[][]; y: number[] }>();

function neighbours(base: OddsDesign, tr: number[], asOf: number) {
  const hit = nbCache.get(tr);
  if (hit) return hit;
  const lnT = base.rows.map((p) => Math.log(p.tvl_usd + 1));
  const age = base.rows.map((p) => ageDays(p, asOf) ?? AGE_UNKNOWN);
  const chg = base.rows.map((p) => p.change_7d ?? 0);
  const std = (v: number[]) => {
    const vs = tr.map((i) => v[i]);
    const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
    const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
    return v.map((x) => (x - mu) / sd);
  };
  const z0 = std(lnT), z1 = std(age), z2 = std(chg);
  const order = base.rows.map((a, i) =>
    tr
      .map((j) => ({
        j,
        d: (z0[i] - z0[j]) ** 2 + (z1[i] - z1[j]) ** 2 + ((z2[i] - z2[j]) / 100) ** 2
          + (a.category === base.rows[j].category ? 0 : 1),
      }))
      .sort((p, q) => p.d - q.d || p.j - q.j)
      .map((e) => e.j),
  );
  const out = { order, y: base.y };
  nbCache.set(tr, out);
  return out;
}

export function knnExtra(base: OddsDesign, s: Snap, k: number): Extra {
  return {
    name: 'knn_rate_' + k,
    make: (tr) => {
      const { order, y } = neighbours(base, tr, asOfMs(s));
      const inTr = new Set(tr);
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
    },
  };
}

// ------------------------------------------------------------------ shrunk cell rate
/** Shrunk token rate of the (category, age-quartile) cell, estimated on training rows. */
export function cellRateExtra(base: OddsDesign, s: Snap, kShrink = 10): Extra {
  return {
    name: 'cat_age_cell_rate',
    make: (tr) => {
      const asOf = asOfMs(s);
      const ages = tr.map((i) => ageDays(base.rows[i], asOf) ?? AGE_UNKNOWN);
      const sorted = [...ages].sort((a, b) => a - b);
      const cuts = [0.25, 0.5, 0.75].map((q) => sorted[Math.floor((sorted.length - 1) * q)]);
      const bin = (v: number) => cuts.reduce((b, c) => b + (v > c ? 1 : 0), 0);
      const key = (i: number) => base.rows[i].category + '|' + bin(ageDays(base.rows[i], asOf) ?? AGE_UNKNOWN);
      const cells = new Map<string, { n: number; p: number }>();
      let nAll = 0, pAll = 0;
      for (const i of tr) {
        const c = cells.get(key(i)) ?? { n: 0, p: 0 };
        c.n++; c.p += base.y[i];
        cells.set(key(i), c);
        nAll++; pAll += base.y[i];
      }
      const rate = pAll / Math.max(nAll, 1);
      return (i: number) => {
        const c = cells.get(key(i));
        if (!c) return rate;
        return (c.p + kShrink * rate) / (c.n + kShrink);
      };
    },
  };
}

// ------------------------------------------------------------------ watchlist adjacency
/** Share of the watchlist that sits in this row's category. */
export const watchCatShare = (base: OddsDesign, s: Snap): Extra => {
  const watch = new Set(s.watchlist);
  const total = watch.size;
  const byCat = new Map<string, number>();
  for (const p of s.protocols) if (watch.has(p.slug)) byCat.set(p.category, (byCat.get(p.category) ?? 0) + 1);
  return constantExtra('watch_cat_share', (i) => (byCat.get(base.rows[i].category) ?? 0) / Math.max(total, 1));
};

/** ln TVL gap to the nearest watchlist protocol. */
export const watchGap = (base: OddsDesign, s: Snap): Extra => {
  const watch = new Set(s.watchlist);
  const lnW = s.protocols.filter((p) => watch.has(p.slug)).map((p) => Math.log(p.tvl_usd + 1));
  return constantExtra('watch_ln_gap', (i) => {
    const v = Math.log(base.rows[i].tvl_usd + 1);
    return Math.min(...lnW.map((w) => Math.abs(w - v)));
  });
};

// ------------------------------------------------------------------ value folds
export type LnPred = (p: Proto) => number;
export const lnMcap = (p: Proto) => Math.log(Math.max(p.mcap_usd as number, 1));
export const lnTvl = (p: Proto) => Math.log(Math.max(p.tvl_usd, 1));

export function packRes(r: number[]) {
  return {
    rmse: Math.sqrt(r.reduce((a, v) => a + v * v, 0) / Math.max(r.length, 1)),
    miss: Math.exp(medianAbs(r)),
    missLn: medianAbs(r),
    n: r.length,
  };
}

export const pricedRows = (s: Snap): Proto[] => s.protocols.filter((p) => isPriced(p) && p.listed_at !== null);

/** Fold A for value: even/odd 2-fold on the dated priced rows, fold keyed on global index.
 *  `keep` decides which rows may enter a fit, `scoreKeep` which rows are scored; the shipped
 *  number uses the same set for both. */
export function valueA(all: Proto[], keep: (p: Proto) => boolean, fit: (tr: Proto[]) => LnPred, scoreKeep: (p: Proto) => boolean = keep) {
  const r: number[] = [];
  for (let f = 0; f < 2; f++) {
    const tr = all.filter((p, i) => i % 2 !== f && keep(p));
    const te = all.filter((p, i) => i % 2 === f && scoreKeep(p));
    if (!tr.length || !te.length) continue;
    const pred = fit(tr);
    for (const p of te) r.push(lnMcap(p) - pred(p));
  }
  return packRes(r);
}

/** Fold B for value: 200 seeded 70/30 refits, one draw per dated priced row in snapshot order. */
export function valueB(all: Proto[], keep: (p: Proto) => boolean, fit: (tr: Proto[]) => LnPred, scoreKeep: (p: Proto) => boolean = keep) {
  const rnd = lcg(20261114);
  const r: number[] = [];
  for (let t = 0; t < 200; t++) {
    const tr: Proto[] = [], te: Proto[] = [];
    for (const p of all) (rnd() < 0.7 ? tr : te).push(p);
    const trk = tr.filter(keep), tek = te.filter(scoreKeep);
    if (trk.length < 12 || tek.length < 3) continue;
    const pred = fit(trk);
    for (const p of tek) r.push(lnMcap(p) - pred(p));
  }
  return packRes(r);
}

/** The shipped value line: median (L1) regression on ln mcap = a + b·ln TVL, shrunk category offsets. */
export function fitLibL1(tr: Proto[]): LnPred {
  const fit = fitValue(tr, { ...VALUE_BASE, loss: 'l1-ln' });
  return (p) => fit.lnValue(p.tvl_usd, p.category);
}

function l1(X: number[][], y: number[], ridge = 1e-8): number[] {
  let beta = ols(X, y, ridge);
  for (let it = 0; it < 40; it++) {
    const res = X.map((xi, i) => y[i] - dot(beta, xi));
    const w = res.map((v) => Math.sqrt(1 / Math.max(Math.abs(v), 1e-3)));
    beta = ols(X.map((xi, i) => xi.map((v) => v * w[i])), y.map((v, i) => v * w[i]), ridge);
  }
  return beta;
}

const nChains = (p: Proto) => new Set(p.chains).size;

/** The L1 size curve with optional chain-count and Ethereum columns, same shrinkage. */
export function fitValueExt(tr: Proto[], extras: ('chain' | 'eth')[], kappa = 10, minCat = 4): LnPred {
  const design = (p: Proto) => {
    const row = [1, lnTvl(p)];
    if (extras.includes('chain')) row.push(Math.log1p(nChains(p)));
    if (extras.includes('eth')) row.push(p.chains.includes('Ethereum') ? 1 : 0);
    return row;
  };
  const X = tr.map(design);
  const y = tr.map(lnMcap);
  const base = l1(X, y);
  const res = tr.map((_, i) => y[i] - dot(base, X[i]));
  const groups = new Map<string, number[]>();
  tr.forEach((p, i) => {
    const a = groups.get(p.category);
    if (a) a.push(res[i]); else groups.set(p.category, [res[i]]);
  });
  const off = new Map<string, number>();
  for (const [cat, arr] of groups) {
    if (arr.length < minCat) continue;
    const mean = arr.reduce((a, v) => a + v, 0) / arr.length;
    off.set(cat, (mean * arr.length) / (arr.length + kappa));
  }
  const tuned = l1(X, tr.map((p, i) => y[i] - (off.get(p.category) ?? 0)));
  return (p) => dot(tuned, design(p)) + (off.get(p.category) ?? 0);
}

/**
 * L1 size curve plus a category-specific slope, shrunk by n/(n+10): a category with four
 * rows may tilt its line a little, a category with forty most of the way.
 */
export function fitValueCatSlope(tr: Proto[], kSlope = 10, kOffset = 10, minCat = 4): LnPred {
  const x = tr.map(lnTvl), y = tr.map(lnMcap);
  const beta = l1(x.map((v) => [1, v]), y);
  const res = tr.map((_, i) => y[i] - (beta[0] + beta[1] * x[i]));
  const xm = x.reduce((a, v) => a + v, 0) / Math.max(x.length, 1);
  const groups = new Map<string, number[]>();
  tr.forEach((p, i) => {
    const a = groups.get(p.category);
    if (a) a.push(i); else groups.set(p.category, [i]);
  });
  const slope = new Map<string, number>(), off = new Map<string, number>();
  for (const [cat, idx] of groups) {
    if (idx.length < minCat) continue;
    const w = idx.length / (idx.length + kSlope);
    let num = 0, den = 0;
    for (const i of idx) { num += (x[i] - xm) * res[i]; den += (x[i] - xm) ** 2; }
    const s = den > 1e-12 ? (num / den) * w : 0;
    slope.set(cat, s);
    const r2 = idx.map((i) => res[i] - s * (x[i] - xm));
    const mean = r2.reduce((a, v) => a + v, 0) / r2.length;
    off.set(cat, (mean * idx.length) / (idx.length + kOffset));
  }
  return (p) => {
    const xv = lnTvl(p);
    return beta[0] + beta[1] * xv + (slope.get(p.category) ?? 0) * (xv - xm) + (off.get(p.category) ?? 0);
  };
}

/** Kernel median over comps within h on the ln TVL axis; falls back to the pooled median. */
export function fitKernel(h: number, minNeighbours = 5): (tr: Proto[]) => LnPred {
  return (tr) => {
    const xs = tr.map(lnTvl), ys = tr.map(lnMcap);
    const pooled = medianEven(ys);
    return (p) => {
      const v = lnTvl(p);
      const near: number[] = [];
      for (let i = 0; i < xs.length; i++) if (Math.abs(xs[i] - v) <= h) near.push(ys[i]);
      return near.length >= minNeighbours ? medianEven(near) : pooled;
    };
  };
}
