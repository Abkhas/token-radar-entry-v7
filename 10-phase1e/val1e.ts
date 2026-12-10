// Token Radar v32 · Phase 1e — value-only numbers investigation.
//
// New code for Phase 1e. lib/ is imported read-only. 07-newinfo/, 08-phase1c/ and
// 09-phase1d/ are neither edited nor imported: the value folds are re-authored here from
// the Phase 1c definitions, and the guard in ladder1e.ts must reproduce the Phase 1c
// reference bytes (value L1, fold A ×3.04550475 / fold B ×2.77594632) before any row is
// reported. Nothing here is selected on data it is reported on except where a row says so.
//
// The model under test is teman's recipe: Huber regression of ln market cap on ln TVL
// (the size curve) plus shrunken category offsets, with forward selection over five
// candidate terms. The coefficients are fitted here, not copied from anyone's print.

import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { fnv1a, huber, lcg, medianAbs } from '../lib/stat.ts';
import { ageDays, fitValue, isPriced, VALUE_BASE, type Proto, type Snap } from '../lib/spec.ts';

/** Phase 1c reference: value L1 on all comps, the number every row is compared against. */
export const REF_V = { a: 3.04550475, b: 2.77594632 };
export const REF_N = { a: 87, b: 5266 };
export const SNAP_SHA = '42a71213519479f3a180cc5010cbbf6bd18a2447fa0ad29e4c5122b6c9184393';
export const SEED = 20261114;

export const round = (x: number, d = 8) => Number(x.toFixed(d));

export interface Kit {
  path: string;
  snapshot_path: string;
  tar_sha256: string | null;
  tar_bytes: number | null;
  kit: any;
  kit_sha256: string;
}

/**
 * A fresh kit downloaded at build time, unpacked under the git-ignored input/ tree.
 * Refuses a snapshot whose sha is not the sealed one, so a stale or alien kit cannot
 * quietly change the population.
 */
export function loadKit(root = 'input/kit1e/token-radar-01-kit'): Kit {
  const tarPath = 'input/kit1e/kit.tgz';
  const kitPath = root + '/kit.json';
  const snapPath = root + '/input/snapshot.json';
  if (!existsSync(snapPath)) throw new Error('no fresh kit snapshot at ' + snapPath);
  const raw = readFileSync(snapPath);
  const sha = createHash('sha256').update(raw).digest('hex');
  if (sha !== SNAP_SHA) throw new Error('snapshot sha ' + sha + ' is not the sealed snapshot');
  const tarRaw = existsSync(tarPath) ? readFileSync(tarPath) : null;
  const kitRaw = readFileSync(kitPath);
  return {
    path: root,
    snapshot_path: snapPath,
    tar_sha256: tarRaw ? createHash('sha256').update(tarRaw).digest('hex') : null,
    tar_bytes: tarRaw ? tarRaw.length : null,
    kit: JSON.parse(kitRaw.toString('utf8')),
    kit_sha256: createHash('sha256').update(kitRaw).digest('hex'),
  };
}

export function loadSnap(path: string): { s: Snap; sha: string } {
  const raw = readFileSync(path);
  return { s: JSON.parse(raw.toString('utf8')) as Snap, sha: createHash('sha256').update(raw).digest('hex') };
}

export const asOfMs = (s: Snap) => Date.parse(s.as_of + 'T00:00:00Z');

export const lnMcap = (p: Proto) => Math.log(Math.max(p.mcap_usd as number, 1));
export const lnTvl = (p: Proto) => Math.log(Math.max(p.tvl_usd, 1));

/** The comparison set for every value fit: a market cap, not an exchange token, dated. */
export const comps = (s: Snap): Proto[] => s.protocols.filter((p) => isPriced(p) && p.listed_at !== null);

export function packRes(r: number[]) {
  return {
    rmse: Math.sqrt(r.reduce((a, v) => a + v * v, 0) / Math.max(r.length, 1)),
    miss: Math.exp(medianAbs(r)),
    missLn: medianAbs(r),
    n: r.length,
  };
}

export type LnPred = (p: Proto) => number;
export type Fit = (tr: Proto[]) => LnPred;

/** Phase 1c value fold A: even/odd 2-fold on the dated priced rows in snapshot order. */
export function valueA(all: Proto[], fit: Fit): ReturnType<typeof packRes> {
  const r: number[] = [];
  for (let f = 0; f < 2; f++) {
    const tr = all.filter((_, i) => i % 2 !== f);
    const te = all.filter((_, i) => i % 2 === f);
    if (!tr.length || !te.length) continue;
    const pred = fit(tr);
    for (const p of te) r.push(lnMcap(p) - pred(p));
  }
  return packRes(r);
}

/** Phase 1c value fold B: 200 seeded 70/30 refits, one draw per comp in snapshot order. */
export function valueB(all: Proto[], fit: Fit): ReturnType<typeof packRes> {
  const rnd = lcg(SEED);
  const r: number[] = [];
  for (let t = 0; t < 200; t++) {
    const tr: Proto[] = [], te: Proto[] = [];
    for (const p of all) (rnd() < 0.7 ? tr : te).push(p);
    if (tr.length < 12 || te.length < 3) continue;
    const pred = fit(tr);
    for (const p of te) r.push(lnMcap(p) - pred(p));
  }
  return packRes(r);
}

/**
 * A robustness variant of fold A only: 5-fold cross-fit keyed on fnv1a(slug) % 5, the
 * split the odds fold uses. Phase 1c's comparable value number is the even/odd split
 * above; this variant is reported beside it so both readings of "fold A" are covered.
 */
export function valueA5(all: Proto[], fit: Fit): ReturnType<typeof packRes> {
  const r: number[] = [];
  for (let f = 0; f < 5; f++) {
    const tr = all.filter((p) => fnv1a(p.slug) % 5 !== f);
    const te = all.filter((p) => fnv1a(p.slug) % 5 === f);
    if (!tr.length || !te.length) continue;
    const pred = fit(tr);
    for (const p of te) r.push(lnMcap(p) - pred(p));
  }
  return packRes(r);
}

// ------------------------------------------------------------------ the model
export interface Terms {
  cat: boolean;
  growth: boolean;
  age: boolean;
  chains: boolean;
}

export const TERM_ORDER = ['cat', 'growth', 'age', 'chains'] as const;
export type TermName = (typeof TERM_ORDER)[number];

export interface FitCfg {
  kappa: number;
  minCat: number;
  delta: number;
  ridge: number;
}

/** lib's shipped Huber value options: kappa 10, minCat 4, delta 1.0, ridge 1e-8. */
export const FIT_CFG: FitCfg = { kappa: 10, minCat: 4, delta: 1.0, ridge: 1e-8 };

const nChains = (p: Proto) => new Set(p.chains).size;

export interface Decomposed {
  pred: LnPred;
  a: number;
  b: number;
  offsets: Map<string, number>;
  design: (p: Proto) => number[];
}

/**
 * Huber regression of ln mcap on the size curve [1, ln TVL] plus optional terms, with
 * one pass of shrunken category offsets exactly as the shipped value fit does it:
 * offset = mean residual · n/(n + kappa) for categories with at least minCat rows.
 * Growth is the 7-day TVL change in per cent over 100; age is ln listing days; chains
 * is ln(1 + chain count). Optional columns are standardised on the training rows.
 */
export function fitRecipeDecomposed(tr: Proto[], terms: Terms, asOf: number, cfg = FIT_CFG): Decomposed {
  const rawCols: ((p: Proto) => number)[] = [];
  if (terms.growth) rawCols.push((p) => (p.change_7d === null ? 0 : p.change_7d / 100));
  if (terms.age) rawCols.push((p) => Math.log(Math.max(ageDays(p, asOf) ?? 1, 1)));
  if (terms.chains) rawCols.push((p) => Math.log1p(nChains(p)));

  // Standardise each optional column on the training rows; the size curve stays on ln TVL.
  const stats = rawCols.map((f) => {
    const vs = tr.map(f);
    const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
    const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
    return { f, mu, sd };
  });
  const design = (p: Proto) => [1, lnTvl(p), ...stats.map((st) => (st.f(p) - st.mu) / st.sd)];

  const X = tr.map(design);
  const y = tr.map(lnMcap);
  const base = huber(X, y, cfg.ridge, cfg.delta);

  const off = new Map<string, number>();
  if (terms.cat) {
    const groups = new Map<string, number[]>();
    tr.forEach((p, i) => {
      const r = y[i] - X[i].reduce((acc, v, k) => acc + v * base[k], 0);
      const arr = groups.get(p.category);
      if (arr) arr.push(r); else groups.set(p.category, [r]);
    });
    for (const [cat, arr] of groups) {
      if (arr.length < cfg.minCat) continue;
      const mean = arr.reduce((a, v) => a + v, 0) / arr.length;
      off.set(cat, (mean * arr.length) / (arr.length + cfg.kappa));
    }
  }

  const tuned = huber(X, tr.map((p, i) => y[i] - (off.get(p.category) ?? 0)), cfg.ridge, cfg.delta);
  const pred = (p: Proto) => {
    const d = design(p);
    return tuned.reduce((acc, v, k) => acc + v * d[k], 0) + (off.get(p.category) ?? 0);
  };
  return { pred, a: tuned[0], b: tuned[1], offsets: off, design };
}

export const fitRecipe = (tr: Proto[], terms: Terms, asOf: number, cfg = FIT_CFG): LnPred =>
  fitRecipeDecomposed(tr, terms, asOf, cfg).pred;

/** The exact recipe as a fit function for the fold scorers. */
export const recipeFit = (terms: Terms, asOf: number, cfg = FIT_CFG): Fit =>
  (tr) => fitRecipe(tr, terms, asOf, cfg);

export const TERMS_SIZE_CAT: Terms = { cat: true, growth: false, age: false, chains: false };
export const TERMS_SIZE: Terms = { cat: false, growth: false, age: false, chains: false };

/** Baseline: size curve + shrunken category offsets, no extra terms. */
export const sizeCat = (asOf: number): Fit => recipeFit(TERMS_SIZE_CAT, asOf);

/** Size curve alone, no category offsets. */
export const sizeOnly = (asOf: number): Fit => recipeFit(TERMS_SIZE, asOf);

/** lib's shipped L1 fit, the Phase 1c reference, re-used only to guard the folds. */
export const fitLibL1: Fit = (tr) => {
  const f = fitValue(tr, { ...VALUE_BASE, loss: 'l1-ln' });
  return (p) => f.lnValue(p.tvl_usd, p.category);
};

/**
 * Phase 1c's value-chains recipe (ln chain count + has-Ethereum, shrunk category
 * offsets) re-fitted with the Huber loss instead of L1: same features, different loss.
 */
export function fitChainsHuber(tr: Proto[], cfg = FIT_CFG): LnPred {
  const design = (p: Proto) => [1, lnTvl(p), Math.log1p(nChains(p)), p.chains.includes('Ethereum') ? 1 : 0];
  const X = tr.map(design);
  const y = tr.map(lnMcap);
  const base = huber(X, y, cfg.ridge, cfg.delta);
  const groups = new Map<string, number[]>(), off = new Map<string, number>();
  tr.forEach((p, i) => {
    const r = y[i] - base.reduce((acc, v, k) => acc + v * X[i][k], 0);
    const arr = groups.get(p.category);
    if (arr) arr.push(r); else groups.set(p.category, [r]);
  });
  for (const [cat, arr] of groups) {
    if (arr.length < cfg.minCat) continue;
    const mean = arr.reduce((a, v) => a + v, 0) / arr.length;
    off.set(cat, (mean * arr.length) / (arr.length + cfg.kappa));
  }
  const tuned = huber(X, tr.map((p, i) => y[i] - (off.get(p.category) ?? 0)), cfg.ridge, cfg.delta);
  return (p) => tuned.reduce((acc, v, k) => acc + v * design(p)[k], 0) + (off.get(p.category) ?? 0);
}

// ------------------------------------------------------------------ selection
export interface ValScore { miss: number; missLn: number; n: number }

export interface Trial {
  step: number;
  base: TermName[];
  candidate: TermName;
  all: { a: ValScore; b: ValScore };
  delta: { a: number; b: number };
  keep: boolean;
  why: string;
}

export interface Selection {
  trace: Trial[];
  selected: TermName[];
  size: { a: ValScore; b: ValScore };
  final: { a: ValScore; b: ValScore };
}

export const termsOf = (ts: TermName[]): Terms => ({
  cat: ts.includes('cat'),
  growth: ts.includes('growth'),
  age: ts.includes('age'),
  chains: ts.includes('chains'),
});

/**
 * teman's selection rule, applied honestly from scratch: start with the size curve,
 * test each candidate term, and keep it only when the median miss falls (strictly) on
 * both folds. A kept term restarts the scan over the terms not yet kept.
 */
export function forwardSelect(all: Proto[], asOf: number): Selection {
  const score = (ts: TermName[]) => ({
    a: valueA(all, recipeFit(termsOf(ts), asOf)),
    b: valueB(all, recipeFit(termsOf(ts), asOf)),
  });
  const keep: TermName[] = [];
  const pool: TermName[] = [...TERM_ORDER];
  const trace: Trial[] = [];
  const size = score([]);
  let current = size;
  let step = 0;
  for (;;) {
    let accepted = false;
    for (let k = 0; k < pool.length; k++) {
      const cand = pool[k];
      const withCand = score([...keep, cand]);
      const keepIt = withCand.a.miss < current.a.miss && withCand.b.miss < current.b.miss;
      trace.push({
        step: ++step,
        base: [...keep],
        candidate: cand,
        all: { a: withCand.a, b: withCand.b },
        delta: { a: withCand.a.miss - current.a.miss, b: withCand.b.miss - current.b.miss },
        keep: keepIt,
        why: keepIt
          ? 'median miss fell on both folds (A ×' + withCand.a.miss.toFixed(4) + ', B ×' + withCand.b.miss.toFixed(4) + ')'
          : 'rejected: miss did not fall on both folds'
            + (withCand.a.miss >= current.a.miss ? ' (A ×' + withCand.a.miss.toFixed(4) + ' vs ×' + current.a.miss.toFixed(4) + ')' : '')
            + (withCand.b.miss >= current.b.miss ? ' (B ×' + withCand.b.miss.toFixed(4) + ' vs ×' + current.b.miss.toFixed(4) + ')' : ''),
      });
      if (keepIt) {
        keep.push(cand);
        pool.splice(k, 1);
        current = withCand;
        accepted = true;
        break;
      }
    }
    if (!accepted) break;
  }
  return { trace, selected: [...keep], size, final: current };
}

/**
 * Selection sensitivity: run the same forward rule inside each training set on an inner
 * even/odd split of that set, then refit the selected terms on the whole training set.
 * This is not teman's rule (which selects on the reported folds); it measures how much
 * of the winner's margin could be selection noise.
 */
export function nestedFit(asOf: number, minTrain = 16): Fit {
  return (tr) => {
    if (tr.length < minTrain) return sizeCat(asOf)(tr);
    const evens = tr.filter((_, i) => i % 2 === 0);
    const odds = tr.filter((_, i) => i % 2 === 1);
    const inner = (ts: TermName[]) => {
      const terms = termsOf(ts);
      const f0 = evens.length >= 6 && odds.length >= 3
        ? packRes(odds.map((p) => lnMcap(p) - fitRecipe(evens, terms, asOf)(p)))
        : null;
      const f1 = odds.length >= 6 && evens.length >= 3
        ? packRes(evens.map((p) => lnMcap(p) - fitRecipe(odds, terms, asOf)(p)))
        : null;
      return { a: f0, b: f1 };
    };
    const base = inner([]);
    const keep: TermName[] = [];
    const pool: TermName[] = [...TERM_ORDER];
    let current = base;
    for (;;) {
      let accepted = false;
      for (let k = 0; k < pool.length; k++) {
        const cand = pool[k];
        const w = inner([...keep, cand]);
        const better = !!w.a && !!w.b && !!current.a && !!current.b
          && w.a.miss < current.a.miss && w.b.miss < current.b.miss;
        if (better) {
          keep.push(cand);
          pool.splice(k, 1);
          current = w;
          accepted = true;
          break;
        }
      }
      if (!accepted) break;
    }
    return fitRecipe(tr, termsOf(keep), asOf);
  };
}

// ------------------------------------------------------------------ size curve
export interface CurveReport {
  fitted_on: string;
  n: number;
  intercept: number;
  slope: number;
  multiple_100m: number;
  implied_mcap_100m: number;
  category_offsets: { cat: string; n: number; offset: number }[];
  bootstrap: {
    refits: number;
    seed: number;
    intercept: { p05: number; p50: number; p95: number };
    slope: { p05: number; p50: number; p95: number };
    multiple_100m: { p05: number; p50: number; p95: number };
  };
}

const multipleAt = (a: number, b: number, tvl: number) => Math.exp(a + b * Math.log(tvl)) / tvl;

/**
 * In-sample size curve plus a deterministic bootstrap of the same recipe. The reported
 * coefficients are our own refit on the 87 comps; the bootstrap resamples those comps
 * with replacement and refits, giving percentile bands for the intercept, slope and the
 * multiple at $100M TVL.
 */
export function sizeCurve(all: Proto[], asOf: number, terms: Terms, nBoot = 500): CurveReport {
  const fit0 = fitRecipeDecomposed(all, terms, asOf);
  const catN = new Map<string, number>();
  for (const p of all) catN.set(p.category, (catN.get(p.category) ?? 0) + 1);
  const cats = [...fit0.offsets.entries()]
    .filter(([cat]) => (catN.get(cat) ?? 0) >= 8)
    .map(([cat, offset]) => ({ cat, n: catN.get(cat) ?? 0, offset: round(offset, 6) }))
    .sort((x, y) => y.n - x.n || x.cat.localeCompare(y.cat));

  const rnd = lcg(20261211);
  const draws: { a: number; b: number; m: number }[] = [];
  for (let t = 0; t < nBoot; t++) {
    const boot: Proto[] = [];
    for (let i = 0; i < all.length; i++) boot.push(all[Math.floor(rnd() * all.length) % all.length]);
    const f = fitRecipeDecomposed(boot, terms, asOf);
    draws.push({ a: f.a, b: f.b, m: multipleAt(f.a, f.b, 1e8) });
  }
  const pct = (vals: number[], q: number) => {
    const s = [...vals].sort((x, y) => x - y);
    return s[Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))))];
  };
  const band = (vals: number[]) => ({
    p05: round(pct(vals, 0.05), 6), p50: round(pct(vals, 0.5), 6), p95: round(pct(vals, 0.95), 6),
  });
  return {
    fitted_on: 'all ' + all.length + ' comps (in sample)',
    n: all.length,
    intercept: round(fit0.a, 6),
    slope: round(fit0.b, 6),
    multiple_100m: round(multipleAt(fit0.a, fit0.b, 1e8), 6),
    implied_mcap_100m: Math.round(Math.exp(fit0.a + fit0.b * Math.log(1e8))),
    category_offsets: cats,
    bootstrap: {
      refits: nBoot,
      seed: 20261211,
      intercept: band(draws.map((d) => d.a)),
      slope: band(draws.map((d) => d.b)),
      multiple_100m: band(draws.map((d) => d.m)),
    },
  };
}
