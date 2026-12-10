// Token Radar v31 · Phase 1b — cohort-relative machinery, authored in this session.
// lib/ and 05-model/ are imported read-only and never modified here. Every statistic
// below is built from a supplied training set, so a feature or a curve never sees the
// rows it will later score. That is the v28 lesson made mechanical: no number can be
// computed on the fold it is measured against.

import { dot, huber, lcg, medianAbs, ols } from '../lib/stat.ts';
import { isPriced, type Proto, type Snap } from '../lib/spec.ts';
import { pricedDated } from '../lib/eval.ts';

/** Listing-month cohort key; undated rows form their own cohort rather than a hole. */
export const monthKey = (p: Proto): string => (p.listed_at ? p.listed_at.slice(0, 7) : 'undated');
/** Listing-year cohort key. */
export const yearKey = (p: Proto): string => (p.listed_at ? p.listed_at.slice(0, 4) : 'undated');

export type Era = 'pre2022' | '2022-2024' | '2025+' | 'undated';
export const eraOf = (p: Proto): Era => {
  if (!p.listed_at) return 'undated';
  const y = Number(p.listed_at.slice(0, 4));
  return y < 2022 ? 'pre2022' : y <= 2024 ? '2022-2024' : '2025+';
};

/**
 * Empirical CDF of a training sample. Returns lo/n, the share of training rows at or
 * below v, which is the percentile a row would have had inside its own cohort.
 */
export function ecdf(vals: number[]): (v: number) => number {
  const s = [...vals].sort((a, b) => a - b);
  return (v: number) => {
    let lo = 0, hi = s.length;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (s[m] <= v) lo = m + 1; else hi = m;
    }
    return s.length ? lo / s.length : 0.5;
  };
}

export type FeatFn = (i: number) => number;

/**
 * Percentile of `valOf(i)` inside the row's cohort, estimated on training rows only.
 * A cohort that the training set never contained falls back to the neutral 0.5.
 */
export function cohortPct(rows: Proto[], trainIds: number[], keyOf: (p: Proto) => string, valOf: FeatFn): FeatFn {
  const groups = new Map<string, number[]>();
  for (const i of trainIds) {
    const k = keyOf(rows[i]);
    groups.get(k)?.push(valOf(i)) ?? groups.set(k, [valOf(i)]);
  }
  const cdfs = new Map<string, (v: number) => number>();
  for (const [k, v] of groups) cdfs.set(k, ecdf(v));
  return (i: number) => cdfs.get(keyOf(rows[i]))?.(valOf(i)) ?? 0.5;
}

/**
 * Category saturation at listing time: the share of the row's listing-month cohort that
 * shares its category, counted on training rows. A launch into an already crowded niche
 * is a different proposition from the first mover in a new one.
 */
export function catShare(rows: Proto[], trainIds: number[], keyOf: (p: Proto) => string): FeatFn {
  const totals = new Map<string, number>();
  const cells = new Map<string, number>();
  for (const i of trainIds) {
    const k = keyOf(rows[i]);
    totals.set(k, (totals.get(k) ?? 0) + 1);
    const ck = k + '|' + rows[i].category;
    cells.set(ck, (cells.get(ck) ?? 0) + 1);
  }
  return (i: number) => {
    const k = keyOf(rows[i]);
    return (cells.get(k + '|' + rows[i].category) ?? 0) / Math.max(totals.get(k) ?? 0, 1);
  };
}

/** Median regression (L1) by IRLS on 1/|r| weights, re-authored here for the era curve. */
function l1(X: number[][], y: number[], ridge: number): number[] {
  let beta = ols(X, y, ridge);
  for (let it = 0; it < 40; it++) {
    const res = X.map((xi, i) => y[i] - dot(beta, xi));
    const w = res.map((v) => 1 / Math.max(Math.abs(v), 1e-3)).map((v) => Math.sqrt(v));
    beta = ols(X.map((xi, i) => xi.map((v) => v * w[i])), y.map((v, i) => v * w[i]), ridge);
  }
  return beta;
}

export interface ValueEraOpts {
  loss: 'huber-ln' | 'l1-ln';
  kEra: number;   // shrinkage of an era's own intercept/slope toward the pooled line
  kCat: number;   // shrinkage of a within-era category offset
  minCat: number; // a category needs this many rows inside the era to move the line
  eraSlope: boolean; // false = only the intercept is re-based, the pooled slope is kept
}

export const VALUE_ERA: ValueEraOpts = { loss: 'l1-ln', kEra: 8, kCat: 4, minCat: 4, eraSlope: true };

export interface ValueEra {
  n: number;
  a: number;
  b: number;
  eras: { era: string; n: number; a: number; b: number; weight: number }[];
  cats: { key: string; n: number; offset: number }[];
  /** Predicted ln market cap given TVL, category and listing era. */
  lnValue: (tvl: number, cat: string, era: string) => number;
}

/**
 * Size curve re-based on listing era: one pooled ln mcap = a + b·ln TVL line, then each
 * era is allowed its own intercept and slope, shrunk by n/(n+kEra) so a thin era moves a
 * little and a deep one moves most of the way. Category offsets are then read off the
 * within-era residuals, shrunk by n/(n+kCat). Rows come from one training fold only.
 */
export function fitValueEra(rows: Proto[], o: ValueEraOpts): ValueEra {
  const x = rows.map((p) => Math.log(Math.max(p.tvl_usd, 1)));
  const y = rows.map((p) => Math.log(Math.max(p.mcap_usd as number, 1)));
  const linear = (X: number[][], ys: number[]) =>
    o.loss === 'l1-ln' ? l1(X, ys, 1e-8) : huber(X, ys, 1e-8, 1.0);

  const G = linear(x.map((v) => [1, v]), y);
  const xm = x.reduce((s, v) => s + v, 0) / Math.max(x.length, 1);

  const groups = new Map<string, number[]>();
  rows.forEach((p, i) => {
    const k = eraOf(p);
    groups.get(k)?.push(i) ?? groups.set(k, [i]);
  });

  const eras: ValueEra['eras'] = [];
  const eraLine = new Map<string, { a: number; b: number }>();
  for (const [era, idx] of groups) {
    const w = idx.length / (idx.length + o.kEra);
    const d = ols(idx.map((i) => [1, x[i] - xm]), idx.map((i) => y[i] - (G[0] + G[1] * x[i])), 1e-6);
    const a = G[0] + w * d[0];
    // A per-era slope fitted on a dozen rows extrapolates wildly across a nine-decade
    // TVL range, so eraSlope:false keeps the pooled slope and re-bases only the level.
    const b = o.eraSlope ? G[1] + w * d[1] : G[1];
    eraLine.set(era, { a, b });
    eras.push({ era, n: idx.length, a, b, weight: w });
  }
  eras.sort((p, q) => p.era.localeCompare(q.era));

  const res = rows.map((p, i) => {
    const e = eraLine.get(eraOf(p))!;
    return y[i] - (e.a + e.b * x[i]);
  });
  const cells = new Map<string, number[]>();
  rows.forEach((p, i) => {
    const k = eraOf(p) + '|' + p.category;
    cells.get(k)?.push(res[i]) ?? cells.set(k, [res[i]]);
  });
  const cats: ValueEra['cats'] = [];
  const off = new Map<string, number>();
  for (const [k, arr] of cells) {
    const n = arr.length;
    const mean = arr.reduce((s, v) => s + v, 0) / n;
    const value = n >= o.minCat ? (mean * n) / (n + o.kCat) : 0;
    off.set(k, value);
    cats.push({ key: k, n, offset: value });
  }
  cats.sort((p, q) => q.n - p.n || p.key.localeCompare(q.key));

  return {
    n: rows.length,
    a: G[0],
    b: G[1],
    eras,
    cats,
    lnValue: (tvl: number, cat: string, era: string) => {
      const e = eraLine.get(era) ?? { a: G[0], b: G[1] };
      return e.a + e.b * Math.log(Math.max(tvl, 1)) + (off.get(era + '|' + cat) ?? 0);
    },
  };
}

export function residEra(fit: ValueEra, p: Proto): number {
  return Math.log(Math.max(p.mcap_usd as number, 1)) - fit.lnValue(p.tvl_usd, p.category, eraOf(p));
}

/** Value fold A, mirrored exactly: even/odd 2-fold over dated priced rows, pooled. */
export function valueEraA(s: Snap, o: ValueEraOpts) {
  const rows = pricedDated(s);
  const r: number[] = [];
  for (let f = 0; f < 2; f++) {
    const tr = rows.filter((_, i) => i % 2 !== f);
    const te = rows.filter((_, i) => i % 2 === f);
    const fit = fitValueEra(tr, o);
    for (const p of te) r.push(residEra(fit, p));
  }
  return { rmse: Math.sqrt(r.reduce((a, v) => a + v * v, 0) / Math.max(r.length, 1)), miss: Math.exp(medianAbs(r)), missLn: medianAbs(r), n: r.length };
}

/** Value fold B, mirrored exactly: 200 seeded 70/30 refits, seed 20261114, pooled. */
export function valueEraB(s: Snap, o: ValueEraOpts) {
  const rows = pricedDated(s);
  const rnd = lcg(20261114);
  const r: number[] = [];
  for (let t = 0; t < 200; t++) {
    const tr: Proto[] = [], te: Proto[] = [];
    for (const p of rows) (rnd() < 0.7 ? tr : te).push(p);
    if (tr.length < 12 || te.length < 3) continue;
    const fit = fitValueEra(tr, o);
    for (const p of te) r.push(residEra(fit, p));
  }
  return { rmse: Math.sqrt(r.reduce((a, v) => a + v * v, 0) / Math.max(r.length, 1)), miss: Math.exp(medianAbs(r)), missLn: medianAbs(r), n: r.length };
}

/** Priced dated rows, re-exported so the ladder reads from one place. */
export const pricedRows = (s: Snap): Proto[] => s.protocols.filter((p) => isPriced(p) && p.listed_at !== null);
