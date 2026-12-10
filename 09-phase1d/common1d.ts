// Token Radar v32 · Phase 1d — shared machinery for the hazard (model-class) investigation.
//
// The fold, ridge, standardisation and Platt protocol is the Phase 1c protocol, copied from
// 08-phase1c/common.ts so that 08-phase1c/ stays frozen and this directory owns its own copy.
// The value leg is dropped: Phase 1d is about the token odds only, because Phase 1c already
// established the value miss is not the gap (LOO ×2.81 beats teman's ×3.63).
//
// Two kinds of model live here: a "design" model (a fixed feature matrix plus a ridge logistic,
// the Phase 1c reference and its smooth-age / k-NN rows) and a "hazard" model (a scorer that
// emits cumulative incidence directly, see hazard.ts). Both are scored by the same folds.

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { auc, brier, dot, fnv1a, logistic, sig } from '../lib/stat.ts';
import { AGE_UNKNOWN, ageDays, buildOdds, ODDS_BASE, type Proto, type Snap } from '../lib/spec.ts';
import { plattFit, scoreOf, walkBlocks, type Score } from '../lib/eval.ts';

/** Fixed λ10, Platt: the Phase 1c reference configuration. */
export const CFG = { l2: 10 as number | null, calib: 'platt' as 'platt' | 'isotonic' };

/** Reference, full 758 population (Phase 1c shipped numbers). */
export const REF = { a: { brier: 0.17305191, auc: 0.81634475 }, b: { brier: 0.22765725, auc: 0.67722797 } };

/** Phase 1c reference on the 518-row teman population: the brief's quoted 0.147/0.857 and 0.213/0.720. */
export const REF_T = { a: { brier: 0.14718041, auc: 0.85721348 }, b: { brier: 0.21312927, auc: 0.72048039 } };

/** Phase 1c reference per-block fold-B Brier, full 758: the brief's 3 and 5 numbers. */
export const REF_BLK = { 2: 0.20850054, 3: 0.26662316, 4: 0.18031085, 5: 0.25488521 };
/** Reproduced reference per-block fold-B Brier, teman 518. */
export const REF_BLK_T = { 2: 0.19293762, 3: 0.26582631, 4: 0.15072458, 5: 0.25056881 };

/** Phase 1d PASS/KILL numbers from the working order. */
export const GATE = {
  pass: { a_brier: 0.155, a_auc: 0.85, b_brier: 0.19, b_auc: 0.76 },
  kill: { b_brier: 0.205, b_auc: 0.73 },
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

/** Four age-quartile dummies replaced by one smooth ln(age days) column (Phase 1c step 4). */
export function smoothAge(d: Design, rows: Proto[], s: Snap): Design {
  const asOf = asOfMs(s);
  const drop = new Set(['age_q1', 'age_q2', 'age_q3', 'age_q4'].map((n) => {
    const i = d.names.indexOf(n);
    if (i < 0) throw new Error('no such column: ' + n);
    return i;
  }));
  const keep = d.names.map((_, i) => i).filter((i) => !drop.has(i));
  return {
    names: [...keep.map((i) => d.names[i]), 'ln_age_days'],
    X: d.X.map((row, i) => [...keep.map((j) => row[j]), Math.log(Math.max(ageDays(rows[i], asOf) ?? AGE_UNKNOWN, 1))]),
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

/**
 * Damped-Newton Platt scaling, used only for the hazard's cumulative-incidence logits.
 * The hazard can emit logits near ±20 (it clips probabilities at 1e-9), where an undamped
 * Newton step jumps past the optimum, the Hessian collapses and the map flies to 1e8. This
 * keeps the same two-parameter logistic map but backtracks until the likelihood improves.
 */
export function plattFitSafe(scores: Map<number, number>, y: number[]): { A: number; C: number } {
  const zs = [...scores.entries()];
  const ll = (A: number, C: number) => {
    let out = 0;
    for (const [i, z] of zs) {
      const q = sig(z * A + C);
      out += y[i] * Math.log(Math.max(q, 1e-12)) + (1 - y[i]) * Math.log(Math.max(1 - q, 1e-12));
    }
    return out;
  };
  let A = 1, C = 0, cur = ll(A, C);
  for (let it = 0; it < 200; it++) {
    let g1 = 0, g2 = 0, h11 = 0, h12 = 0, h22 = 0;
    for (const [i, z] of zs) {
      const q = sig(z * A + C);
      const e = y[i] - q;
      const h = Math.max(q * (1 - q), 1e-12);
      g1 += e * z; g2 += e; h11 += h * z * z; h12 += h * z; h22 += h;
    }
    const det = h11 * h22 - h12 * h12;
    if (!(Math.abs(det) > 1e-12)) break;
    let dA = (h22 * g1 - h12 * g2) / det;
    let dC = (h11 * g2 - h12 * g1) / det;
    const big = Math.max(Math.abs(dA), Math.abs(dC));
    if (big > 10) { dA *= 10 / big; dC *= 10 / big; }
    let t = 1, moved = false;
    for (let b = 0; b < 40; b++) {
      const nA = A + t * dA, nC = C + t * dC;
      const v = ll(nA, nC);
      if (Number.isFinite(v) && v >= cur - 1e-12) { A = nA; C = nC; cur = v; moved = true; break; }
      t /= 2;
    }
    if (!moved || Math.abs(t * dA) + Math.abs(t * dC) < 1e-12) break;
  }
  return { A, C };
}

export function blocksOf(s: Snap): Map<string, number> {
  const blk = walkBlocks(s);
  return new Map(s.protocols.map((p, i) => [p.slug, blk[i]]));
}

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

/** Model-level folds, for scorers that emit probabilities directly (the hazard model). */
export type ScorerOf = (tr: number[]) => (i: number) => number;

export function foldASc(r: Rows, mk: ScorerOf): FoldOut {
  const ids = r.rows.map((_, i) => i);
  const fold = r.rows.map((p) => fnv1a(p.slug) % 5);
  const pred = new Map<number, number>();
  for (let f = 0; f < 5; f++) {
    const tr = ids.filter((i) => fold[i] !== f);
    const te = ids.filter((i) => fold[i] === f);
    const sc = mk(tr);
    for (const i of te) pred.set(i, sc(i));
  }
  return { score: scoreOf(ids, (i) => pred.get(i)!, r.y), pred };
}

export function foldBSc(r: Rows, mk: ScorerOf, s: Snap): FoldOut {
  const bySlug = blocksOf(s);
  const blk = r.rows.map((p) => bySlug.get(p.slug) ?? 5);
  const ids = r.rows.map((_, i) => i);
  const pred = new Map<number, number>();
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const te = ids.filter((i) => blk[i] === b);
    if (!te.length) continue;
    const sc = mk(tr);
    for (const i of te) pred.set(i, sc(i));
  }
  const scored = [...pred.keys()].sort((a, b) => a - b);
  return { score: scoreOf(scored, (i) => pred.get(i)!, r.y), pred };
}

/** Columns: intercept + (optional fixed design columns) + standardised extra columns. */
export function designRows(d: Design | null, extra: Extra[] = []): (tr: number[]) => RowOf {
  return (tr) => {
    const zs = extra.map((ex) => {
      const raw = ex.make(tr);
      const vs = tr.map(raw);
      const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
      const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
      return (i: number) => (raw(i) - mu) / sd;
    });
    return (i: number) => {
      const row = d ? d.X[i].slice() : [1];
      for (const z of zs) row.push(z(i));
      return row;
    };
  };
}

// ------------------------------------------------------------------ extra columns
export type FeatFn = (i: number) => number;
export interface Extra { name: string; make: (tr: number[]) => FeatFn }

/**
 * k-NN token rate, v30/Phase 1c distance: z-scores of [ln(tvl+1), age days, change_7d]
 * standardised on the training rows, +1 when the category differs. Laplace-smoothed rate,
 * and a training row never counts itself.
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

export function knnExtra(r: Rows, s: Snap, k: number): Extra {
  return {
    name: 'knn_rate_' + k,
    make: (tr) => {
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
    },
  };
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
