// Token Radar v30 — honest out-of-fold evaluation. Fold assignment, the inner ridge
// selection and the calibration map are all refitted inside each training set.

import { auc, brier, dot, fnv1a, logistic, lcg, medianAbs, quantile, sig } from './stat.ts';
import { AGE_UNKNOWN, ageDays, fitValue, isPriced, valueResidual, type OddsDesign, type Proto, type Snap, type ValueFit, type ValueOpts } from './spec.ts';

export interface OddsCfg {
  l2: number | null;                     // null = pick on the inner 3-fold
  calib: 'platt' | 'isotonic';
}

export const ODDS_CFG: OddsCfg = { l2: null, calib: 'platt' };
export const RIDGE_GRID = [0.1, 0.3, 1, 3, 10];

/** Platt scaling on out-of-fold logits, Newton on the two parameters. */
export function plattFit(scores: Map<number, number>, y: number[], w?: Map<number, number>) {
  let A = 1, C = 0;
  for (let it = 0; it < 60; it++) {
    let g1 = 0, g2 = 0, h11 = 1e-6, h12 = 0, h22 = 1e-6;
    for (const [i, z0] of scores) {
      const sw = w?.get(i) ?? 1;
      const qq = sig(z0 * A + C);
      const e = (qq - y[i]) * sw;
      g1 += e * z0; g2 += e;
      const h = qq * (1 - qq) * sw;
      h11 += h * z0 * z0; h12 += h * z0; h22 += h;
    }
    const det = h11 * h22 - h12 * h12;
    if (Math.abs(det) < 1e-14) break;
    const d1 = (h22 * g1 - h12 * g2) / det;
    const d2 = (h11 * g2 - h12 * g1) / det;
    A -= d1; C -= d2;
    if (Math.abs(d1) + Math.abs(d2) < 1e-12) break;
  }
  return { A, C };
}

/** Pool-adjacent-violators, i.e. the least-squares monotone map. */
export function isotonicFit(points: { z: number; y: number }[]) {
  const sorted = [...points].sort((a, b) => a.z - b.z || a.y - b.y);
  const blocks: { z0: number; z1: number; sum: number; n: number }[] = [];
  for (const p of sorted) {
    blocks.push({ z0: p.z, z1: p.z, sum: p.y, n: 1 });
    while (blocks.length > 1) {
      const b2 = blocks[blocks.length - 1], b1 = blocks[blocks.length - 2];
      if (b1.sum / b1.n <= b2.sum / b2.n) break;
      blocks.splice(blocks.length - 2, 2, { z0: b1.z0, z1: b2.z1, sum: b1.sum + b2.sum, n: b1.n + b2.n });
    }
  }
  return (z: number): number => {
    if (z <= blocks[0].z0) return blocks[0].sum / blocks[0].n;
    for (const b of blocks) if (z <= b.z1) return b.sum / b.n;
    return blocks[blocks.length - 1].sum / blocks[blocks.length - 1].n;
  };
}

export interface FittedOdds {
  at: (i: number) => number;
  l2: number;
  A: number;
  C: number;
}

/**
 * Fit on one set of row ids: choose the ridge on 3 inner folds of those rows, refit,
 * then fit the calibration map on the inner out-of-fold logits only.
 */
export function fitOdds(d: OddsDesign, ids: number[], cfg: OddsCfg): FittedOdds {
  const inner = (i: number) => fnv1a(d.rows[i].slug + '#i') % 3;
  const group = (src: number[], g: number) => src.filter((i) => inner(i) === g);

  let l2 = cfg.l2 ?? 3;
  if (cfg.l2 === null) {
    let best = Infinity;
    for (const cand of RIDGE_GRID) {
      const p = new Map<number, number>();
      for (let g = 0; g < 3; g++) {
        const tr = ids.filter((i) => inner(i) !== g);
        const te = group(ids, g);
        if (!tr.length || !te.length) continue;
        const bb = logistic(tr.map((i) => d.X[i]), tr.map((i) => d.y[i]), cand, 60, tr.map((i) => d.w[i]));
        for (const i of te) p.set(i, dot(bb, d.X[i]));
      }
      const ks = [...p.keys()];
      const s = brier(ks.map((i) => sig(p.get(i)!)), ks.map((i) => d.y[i]));
      if (s < best) { best = s; l2 = cand; }
    }
  }

  const beta = logistic(ids.map((i) => d.X[i]), ids.map((i) => d.y[i]), l2, 60, ids.map((i) => d.w[i]));
  const oof = new Map<number, number>();
  for (let g = 0; g < 3; g++) {
    const tr = ids.filter((i) => inner(i) !== g);
    const te = group(ids, g);
    if (!te.length || tr.length < 30) continue;
    const bb = logistic(tr.map((i) => d.X[i]), tr.map((i) => d.y[i]), l2, 60, tr.map((i) => d.w[i]));
    for (const i of te) oof.set(i, dot(bb, d.X[i]));
  }

  if (cfg.calib === 'isotonic') {
    const map = isotonicFit([...oof.entries()].map(([i, z]) => ({ z, y: d.y[i] })));
    return { at: (i: number) => map(dot(beta, d.X[i])), l2, A: 1, C: 0 };
  }
  const { A, C } = plattFit(oof, d.y);
  return { at: (i: number) => sig(dot(beta, d.X[i]) * A + C), l2, A, C };
}

export interface Score {
  brier: number;
  auc: number;
  n: number;
  pos: number;
  ids: number[];
  p: number[];
  y: number[];
}

export function scoreOf(ids: number[], pred: (i: number) => number, y: number[]): Score {
  const p = ids.map(pred);
  const yy = ids.map((i) => y[i]);
  return { brier: brier(p, yy), auc: auc(p, yy), n: ids.length, pos: yy.reduce((s, v) => s + v, 0), ids, p, y: yy };
}

/** Fold A: 5-fold cross-fit over the design's rows, keyed on the slug hash. */
export function foldA(d: OddsDesign, cfg: OddsCfg): Score {
  const ids = d.rows.map((_, i) => i);
  const fold = d.rows.map((p) => fnv1a(p.slug) % 5);
  const pred = new Map<number, number>();
  for (let f = 0; f < 5; f++) {
    const tr = ids.filter((i) => fold[i] !== f);
    const te = ids.filter((i) => fold[i] === f);
    const m = fitOdds(d, tr, cfg);
    for (const i of te) pred.set(i, m.at(i));
  }
  return scoreOf(ids, (i) => pred.get(i)!, d.y);
}

/** Fold B: six equal blocks by listing date; train older, score blocks 2 through 5. */
export function walkBlocks(s: Snap): number[] {
  const idx = s.protocols.map((_, i) => i);
  idx.sort((a, b) => {
    const la = s.protocols[a].listed_at ? Date.parse(s.protocols[a].listed_at!) : Infinity;
    const lb = s.protocols[b].listed_at ? Date.parse(s.protocols[b].listed_at!) : Infinity;
    if (la !== lb) return la - lb;
    return s.protocols[a].slug.localeCompare(s.protocols[b].slug);
  });
  const blk = new Array(s.protocols.length).fill(0);
  idx.forEach((r, k) => { blk[r] = Math.min(5, Math.floor((k * 6) / s.protocols.length)); });
  return blk;
}

export function foldB(d: OddsDesign, cfg: OddsCfg, full?: Snap): Score {
  // Blocks are defined on the full 758; a dated-only design inherits the same cut for each slug.
  const s = full ?? { as_of: '', protocols: d.rows, watchlist: [] };
  const blkFull = walkBlocks(s);
  const bySlug = new Map(s.protocols.map((p, i) => [p.slug, blkFull[i]]));
  const blk = d.rows.map((p) => bySlug.get(p.slug) ?? 5);
  const ids = d.rows.map((_, i) => i);
  const pred = new Map<number, number>();
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const te = ids.filter((i) => blk[i] === b);
    if (!te.length) continue;
    const m = fitOdds(d, tr, cfg);
    for (const i of te) pred.set(i, m.at(i));
  }
  const scored = [...pred.keys()].sort((a, b) => a - b);
  return scoreOf(scored, (i) => pred.get(i)!, d.y);
}

/** Murphy decomposition on quantile bins: Brier = reliability − resolution + uncertainty. */
export function decompose(sc: Score, bins = 10) {
  const order = sc.p.map((_, i) => i).sort((a, b) => sc.p[a] - sc.p[b] || a - b);
  const base = sc.y.reduce((s, v) => s + v, 0) / sc.n;
  let rel = 0, res = 0;
  const rows: { n: number; p: number; obs: number; lo: number; hi: number }[] = [];
  for (let k = 0; k < bins; k++) {
    const seg = order.slice(Math.floor((k * sc.n) / bins), Math.floor(((k + 1) * sc.n) / bins));
    if (!seg.length) continue;
    const p = seg.reduce((s, i) => s + sc.p[i], 0) / seg.length;
    const obs = seg.reduce((s, i) => s + sc.y[i], 0) / seg.length;
    rel += (seg.length / sc.n) * (p - obs) ** 2;
    res += (seg.length / sc.n) * (obs - base) ** 2;
    rows.push({ n: seg.length, p, obs, lo: sc.p[seg[0]], hi: sc.p[seg[seg.length - 1]] });
  }
  return { reliability: rel, resolution: res, uncertainty: base * (1 - base), base, rows };
}

export function subAuc(sc: Score, keep: (i: number) => boolean): { n: number; pos: number; auc: number; brier: number } {
  const k = sc.ids.map((_, j) => j).filter((j) => keep(sc.ids[j]));
  const p = k.map((j) => sc.p[j]);
  const y = k.map((j) => sc.y[j]);
  return { n: k.length, pos: y.reduce((s, v) => s + v, 0), auc: auc(p, y), brier: brier(p, y) };
}

/** Multiplicative miss on the fit's own scale: median prediction/actual factor. */
export function missOf(fit: ValueFit, rows: Proto[]): number {
  const r = rows.map((p) => valueResidual(fit, p));
  return fit.scale === 'log10' ? Math.pow(10, medianAbs(r)) : Math.exp(medianAbs(r));
}

export function valueScore(fit: ValueFit, rows: Proto[]) {
  const r = rows.map((p) => valueResidual(fit, p));
  const rmse = Math.sqrt(r.reduce((s, v) => s + v * v, 0) / Math.max(r.length, 1));
  return { rmse, miss: missOf(fit, rows), missLn: medianAbs(r), n: rows.length };
}

/** Dated priced rows, the comparison set for every value fit. */
export function pricedDated(s: Snap): Proto[] {
  return s.protocols.filter((p) => isPriced(p) && p.listed_at !== null);
}

/**
 * Fold A for value: the even/odd 2-fold cross-fit the shipped number was measured on.
 * Two interleaved halves, each scored by a fit that never saw it. The in-sample figure
 * is kept alongside only as a reference.
 */
export function valueFoldA(s: Snap, opt: ValueOpts, trim = false): { oof: any; insample: any; n: number } {
  const rows = pricedDated(s);
  const fitRows = (rs: Proto[]) => (trim ? rs.filter((p) => {
    const ratio = (p.mcap_usd as number) / Math.max(p.tvl_usd, 1);
    return ratio >= 0.005 && ratio <= 5;
  }) : rs);
  const res: number[] = [];
  for (let f = 0; f < 2; f++) {
    const tr = fitRows(rows.filter((_, i) => i % 2 !== f));
    const te = rows.filter((_, i) => i % 2 === f);
    const fit = fitValue(tr, opt);
    for (const p of te) res.push(valueResidual(fit, p));
  }
  const all = fitValue(fitRows(rows), opt);
  const inRes = rows.map((p) => valueResidual(all, p));
  const pack = (r: number[]) => ({
    rmse: Math.sqrt(r.reduce((s, v) => s + v * v, 0) / Math.max(r.length, 1)),
    miss: opt.loss === 'huber-log10' ? Math.pow(10, medianAbs(r)) : Math.exp(medianAbs(r)),
    missLn: medianAbs(r), n: r.length,
  });
  return { oof: pack(res), insample: pack(inRes), n: rows.length };
}

/**
 * Fold B for value: 200 seeded 70/30 refits over the dated priced rows, residuals pooled.
 * A refit is skipped when either side is too small to mean anything.
 */
export function valueFoldB(s: Snap, opt: ValueOpts, trim = false): any {
  const rows = pricedDated(s);
  const fitRows = (rs: Proto[]) => (trim ? rs.filter((p) => {
    const ratio = (p.mcap_usd as number) / Math.max(p.tvl_usd, 1);
    return ratio >= 0.005 && ratio <= 5;
  }) : rs);
  const rnd = lcg(20261114);
  const res: number[] = [];
  for (let t = 0; t < 200; t++) {
    const tr: Proto[] = [], te: Proto[] = [];
    for (const p of rows) (rnd() < 0.7 ? tr : te).push(p);
    if (tr.length < 12 || te.length < 3) continue;
    const fit = fitValue(fitRows(tr), opt);
    for (const p of te) res.push(valueResidual(fit, p));
  }
  return {
    rmse: Math.sqrt(res.reduce((s, v) => s + v * v, 0) / Math.max(res.length, 1)),
    miss: opt.loss === 'huber-log10' ? Math.pow(10, medianAbs(res)) : Math.exp(medianAbs(res)),
    missLn: medianAbs(res), n: res.length,
  };
}

export const ageOf = (p: Proto, asOf: string) => ageDays(p, Date.parse(asOf + 'T00:00:00Z')) ?? AGE_UNKNOWN;
export const qtl = quantile;
