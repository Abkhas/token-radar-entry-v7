// Token Radar v30 — snapshot shape, value curve and the odds design.
// Authored in this session against the sealed 2026-11-14 snapshot. No code carried over from v5/v6.

import { dot, huber, medianEven, ols, quantile } from './stat.ts';

export interface Proto {
  slug: string;
  name: string;
  category: string;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snap {
  as_of: string;
  source?: string;
  floor_usd?: number;
  protocols: Proto[];
  watchlist: string[];
}

/** Days imputed for a protocol whose listing date the snapshot never recorded. */
export const AGE_UNKNOWN = 365;
/** A category earns its own column at four protocols. */
export const MIN_CAT_N = 4;

export function ageDays(p: Proto, asOfMs: number): number | null {
  return p.listed_at ? Math.round((asOfMs - Date.parse(p.listed_at + 'T00:00:00Z')) / 86400000) : null;
}

/**
 * Venues that are infrastructure for a token that already exists rather than a launch case:
 * exchanges, bridges, liquid staking and restaking. A launch tracker's silence about them
 * is not a miss.
 */
export const INFRA = new Set(['CEX', 'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);

export const isVersionDeploy = (slug: string): boolean => /-v\d+$/.test(slug);
export const isStakingWrapper = (slug: string): boolean => /(^|-)staking(-|$)/.test(slug);

/** The comparison set for the size curve: a market cap, and not an exchange token. */
export const isPriced = (p: Proto): boolean => p.mcap_usd !== null && p.mcap_usd > 0 && p.category !== 'CEX';

export interface ValueOpts {
  kappa: number;
  minCat: number;
  loss: 'huber-ln' | 'ols-ln' | 'huber-log10' | 'l1-ln' | 'kink-ln';
  delta: number;
  ridge: number;
  rcOffset: boolean;
  knot?: number; // USD size where the kinked curve bends; only for kink-ln
}

export const VALUE_BASE: ValueOpts = { kappa: 10, minCat: 4, loss: 'huber-ln', delta: 1.0, ridge: 1e-8, rcOffset: false };

export interface ValueFit {
  n: number;
  a: number;
  b: number;
  scale: 'ln' | 'log10';
  kink: number | null;
  cats: { cat: string; n: number; mean: number; offset: number }[];
  offsets: Map<string, number>;
  /** Predicted ln market cap for a TVL and category. */
  lnValue: (tvl: number, cat: string) => number;
  valueUsd: (tvl: number, cat: string) => number;
}

/** Median-regression IRLS: weight 1/|r|, which drives the fit at the conditional median. */
function l1(X: number[][], y: number[], ridge: number): number[] {
  let beta = ols(X, y, ridge);
  for (let it = 0; it < 40; it++) {
    const res = X.map((xi, i) => y[i] - dot(beta, xi));
    const w = res.map((v) => 1 / Math.max(Math.abs(v), 1e-3));
    const sw = w.map((v) => Math.sqrt(v));
    beta = ols(X.map((xi, i) => xi.map((v) => v * sw[i])), y.map((v, i) => v * sw[i]), ridge);
  }
  return beta;
}

/**
 * Size curve: mcap = a + b·TVL on the log scale, with a shrunken category offset.
 * The offset is the category's mean residual times n/(n+kappa), so a category with four
 * rows moves the line a little and a category with forty moves it most of the way.
 */
export function fitValue(rows: Proto[], opt: ValueOpts): ValueFit {
  const log10 = opt.loss === 'huber-log10';
  const lg = log10 ? Math.log10 : Math.log;
  const x = rows.map((p) => lg(Math.max(p.tvl_usd, 1)));
  const y = rows.map((p) => lg(Math.max(p.mcap_usd as number, 1)));
  const kink = opt.loss === 'kink-ln' ? Math.log(opt.knot ?? 1e8) : null;
  const design = (xs: number[]) =>
    rows.map((_, i) => (kink === null ? [1, xs[i]] : [1, xs[i], Math.max(0, xs[i] - kink)]));

  const linear = (X: number[][], ys: number[]) => {
    if (opt.loss === 'ols-ln') return ols(X, ys, opt.ridge);
    if (opt.loss === 'l1-ln') return l1(X, ys, opt.ridge);
    return huber(X, ys, opt.ridge, opt.delta);
  };

  const base = linear(design(x), y);
  const res = rows.map((p, i) => y[i] - dot(base, design(x)[i]));

  const groups = new Map<string, number[]>();
  rows.forEach((p, i) => {
    const arr = groups.get(p.category) ?? [];
    arr.push(res[i]);
    groups.set(p.category, arr);
  });
  const cats: ValueFit['cats'] = [];
  for (const [cat, arr] of groups) {
    const n = arr.length;
    const mean = arr.reduce((s, v) => s + v, 0) / n;
    const use = n >= opt.minCat || (opt.rcOffset && cat === 'Risk Curators' && n >= 1);
    cats.push({ cat, n, mean, offset: use ? (mean * n) / (n + opt.kappa) : 0 });
  }
  cats.sort((a, b) => b.n - a.n || a.cat.localeCompare(b.cat));
  const offsets = new Map(cats.map((c) => [c.cat, c.offset]));

  const target = rows.map((p, i) => y[i] - (offsets.get(p.category) ?? 0));
  const tuned = linear(design(x), target);

  const lnOf = (v: number) => (log10 ? v * Math.LN10 : v);
  const lnValue = (tvl: number, cat: string) => {
    const xs = lg(Math.max(tvl, 1));
    const d = kink === null ? [1, xs] : [1, xs, Math.max(0, xs - kink)];
    return lnOf(dot(tuned, d) + (offsets.get(cat) ?? 0));
  };
  return {
    n: rows.length,
    a: tuned[0],
    b: tuned[1],
    scale: log10 ? 'log10' : 'ln',
    kink,
    cats,
    offsets,
    lnValue,
    // The face quotes a log-normal median, so the point estimate maps straight back through exp.
    valueUsd: (tvl: number, cat: string) => Math.exp(lnValue(tvl, cat)) - 1,
  };
}

/** Residual on the fit's own scale; the caller turns it into a multiplicative miss. */
export function valueResidual(fit: ValueFit, p: Proto): number {
  const actual = fit.scale === 'log10' ? Math.log10(Math.max(p.mcap_usd as number, 1)) : Math.log(Math.max(p.mcap_usd as number, 1));
  return actual - (fit.scale === 'log10' ? fit.lnValue(p.tvl_usd, p.category) / Math.LN10 : fit.lnValue(p.tvl_usd, p.category));
}

export interface OddsOpts {
  chainBlock: boolean;
  growth: 'sign' | 'cont' | 'bins';
  watchSlope: boolean;
  offListSlope: boolean;
  arithTrail: boolean;
  listingEra: boolean;   // listed before 2022
  kinkAge: boolean;      // ln TVL x age quartile
  recencyYears: number;  // 0 = every row weighted equally
  subset: 'all' | 'dated';
}

export const ODDS_BASE: OddsOpts = {
  chainBlock: true, growth: 'sign', watchSlope: true, offListSlope: false,
  arithTrail: true, listingEra: false, kinkAge: false, recencyYears: 0, subset: 'all',
};

export interface OddsDesign {
  rows: Proto[];
  X: number[][];
  y: number[];
  names: string[];
  dated: boolean[];
  w: number[];
}

export const ERA_CUT = Date.parse('2022-01-01T00:00:00Z');

export function buildOdds(s: Snap, o: OddsOpts): OddsDesign {
  const asOf = Date.parse(s.as_of + 'T00:00:00Z');
  const watch = new Set(s.watchlist);
  const P = o.subset === 'dated' ? s.protocols.filter((p) => p.listed_at !== null) : s.protocols;
  const lnT = P.map((p) => Math.log(p.tvl_usd + 1));
  const age = P.map((p) => ageDays(p, asOf));
  const ageImp = age.map((a) => (a === null ? AGE_UNKNOWN : a));
  const y = P.map((p) => (p.symbol !== null ? 1 : 0));

  const cuts = (vals: number[], qs: number[]) => {
    const sorted = [...vals].sort((a, b) => a - b);
    return qs.map((q) => sorted[Math.floor((sorted.length - 1) * q)]);
  };
  const tvlCuts = cuts(lnT, [0.2, 0.4, 0.6, 0.8]);
  const ageCuts = cuts(ageImp, [0.25, 0.5, 0.75]);
  const binOf = (v: number, cs: number[]) => cs.reduce((b, c) => b + (v > c ? 1 : 0), 0);
  const share = (arr: number[], v: number) => {
    let le = 0;
    for (const z of arr) if (z <= v) le++;
    return arr.length ? le / arr.length : 0;
  };

  const byChain = new Map<string, number[]>();
  const byCat = new Map<string, number[]>();
  const byCatAge = new Map<string, number[]>();
  const byCatChg = new Map<string, number[]>();
  P.forEach((p, i) => {
    for (const c of p.chains) {
      const a = byChain.get(c) ?? [];
      a.push(lnT[i]);
      byChain.set(c, a);
    }
    (byCat.get(p.category) ?? byCat.set(p.category, []).get(p.category)!).push(lnT[i]);
    (byCatAge.get(p.category) ?? byCatAge.set(p.category, []).get(p.category)!).push(ageImp[i]);
    if (p.change_7d !== null) (byCatChg.get(p.category) ?? byCatChg.set(p.category, []).get(p.category)!).push(p.change_7d);
  });

  const catCount = new Map<string, number>();
  for (const p of P) catCount.set(p.category, (catCount.get(p.category) ?? 0) + 1);
  const cats = [...catCount.entries()].filter(([, n]) => n >= MIN_CAT_N)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([c]) => c);
  const chCount = new Map<string, number>();
  for (const p of P) for (const c of new Set(p.chains)) chCount.set(c, (chCount.get(c) ?? 0) + 1);
  const chains = [...chCount.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 12).map(([c]) => c);

  const names: string[] = ['intercept', 'tvl_q1', 'tvl_q2', 'tvl_q3', 'tvl_q4', 'tvl_q5', 'watchlist', 'undated',
    'age_q1', 'age_q2', 'age_q3', 'age_q4'];
  if (o.growth === 'sign') names.push('growth_above_cat', 'growth_level');
  else if (o.growth === 'cont') names.push('growth_cont');
  else names.push('growth_q1', 'growth_q2', 'growth_q3', 'growth_q4', 'growth_q5');
  if (o.arithTrail) names.push('chain_pct', 'cat_pct', 'cat_age_pct');
  if (o.watchSlope) names.push('watch_x_ln_tvl');
  if (o.offListSlope) names.push('offlist_x_ln_tvl');
  if (o.listingEra) names.push('listed_pre_2022');
  if (o.kinkAge) for (let b = 1; b <= 4; b++) names.push('ln_tvl_x_age_q' + b);
  for (let i = 1; i < cats.length; i++) names.push('cat:' + cats[i]);
  if (o.chainBlock) for (let i = 1; i < chains.length; i++) names.push('chain:' + chains[i]);

  const chg = P.filter((p) => p.change_7d !== null).map((p) => p.change_7d as number);
  const chgSorted = [...chg].sort((a, b) => a - b);
  const gcut = (t: number) => chgSorted[Math.floor((chgSorted.length - 1) * t)];
  const growthCuts = [gcut(0.2), gcut(0.4), gcut(0.6), gcut(0.8)];

  const X: number[][] = P.map((p, i) => {
    const row: number[] = [1];
    const tb = binOf(lnT[i], tvlCuts);
    for (let b = 0; b < 5; b++) row.push(b === tb ? 1 : 0);
    row.push(watch.has(p.slug) ? 1 : 0);
    row.push(p.listed_at === null ? 1 : 0);
    const ab = binOf(ageImp[i], ageCuts);
    for (let b = 0; b < 4; b++) row.push(b === ab ? 1 : 0);
    if (o.growth === 'sign') {
      const med = medianEven(byCatChg.get(p.category) ?? []);
      row.push(p.change_7d !== null && p.change_7d > med ? 1 : 0);
      row.push(p.change_7d === null ? 0 : p.change_7d / 100);
    } else if (o.growth === 'cont') {
      row.push(p.change_7d === null ? 0 : Math.max(-50, Math.min(50, p.change_7d)) / 100);
    } else {
      const gb = p.change_7d === null ? 2 : binOf(p.change_7d, growthCuts);
      for (let b = 0; b < 5; b++) row.push(b === gb ? 1 : 0);
    }
    if (o.arithTrail) {
      row.push(share(byChain.get(p.chains[0]) ?? [lnT[i]], lnT[i]));
      row.push(share(byCat.get(p.category) ?? [lnT[i]], lnT[i]));
      row.push(share(byCatAge.get(p.category) ?? [ageImp[i]], ageImp[i]));
    }
    if (o.watchSlope) row.push(watch.has(p.slug) ? lnT[i] : 0);
    if (o.offListSlope) row.push(watch.has(p.slug) ? 0 : lnT[i]);
    if (o.listingEra) row.push(p.listed_at !== null && Date.parse(p.listed_at) < ERA_CUT ? 1 : 0);
    if (o.kinkAge) for (let b = 1; b <= 4; b++) row.push(lnT[i] * (ab === b - 1 ? 1 : 0));
    const ci = cats.indexOf(p.category);
    for (let c = 1; c < cats.length; c++) row.push(ci === c ? 1 : 0);
    if (o.chainBlock) for (let c = 1; c < chains.length; c++) row.push(p.chains.includes(chains[c]) ? 1 : 0);
    return row;
  });

  const w = P.map((p) => {
    if (!o.recencyYears) return 1;
    const days = ageDays(p, asOf);
    if (days === null) return 1;
    return Math.pow(0.5, Math.max(days, 0) / 365 / o.recencyYears);
  });

  return { rows: P, X, y, names, dated: P.map((p) => p.listed_at !== null), w };
}

/** Quantile helper shared by the diagnostics. */
export const q = quantile;
