// Token Radar v31 · Phase 1b — the extended harness.
// A candidate is the Phase 1 base design plus a named set of extra columns. The extra
// columns are closures built from the training ids of whatever fold is being fitted, so
// a cohort percentile or a value residual can never be computed on the rows it scores.
// With an empty extra set this reproduces lib/eval.ts fitOdds exactly; the ladder asserts
// that before it trusts any other number.

import { brier, dot, fnv1a, logistic, sig } from '../lib/stat.ts';
import { RIDGE_GRID, plattFit, scoreOf, walkBlocks, type OddsCfg, type Score } from '../lib/eval.ts';
import type { FeatFn } from './cohort.ts';
import type { OddsDesign, Proto, Snap } from '../lib/spec.ts';

export interface ExtraSpec {
  name: string;
  /** Build the raw column from a training set, then close over it for any row. */
  make: (trainIds: number[]) => FeatFn;
}

const cache = new WeakMap<ExtraSpec, WeakMap<number[], FeatFn>>();

function madeOf(spec: ExtraSpec, ids: number[]): FeatFn {
  let per = cache.get(spec);
  if (!per) { per = new WeakMap(); cache.set(spec, per); }
  let fn = per.get(ids);
  if (!fn) { fn = spec.make(ids); per.set(ids, fn); }
  return fn;
}

/** Standardise each extra column on the training rows that built it. */
export function buildRows(base: OddsDesign, ids: number[], specs: ExtraSpec[]): (i: number) => number[] {
  const zs = specs.map((s) => {
    const raw = madeOf(s, ids);
    const vs = ids.map(raw);
    const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
    const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
    return (i: number) => (raw(i) - mu) / sd;
  });
  return (i: number) => [...base.X[i], ...zs.map((z) => z(i))];
}

export interface Fitted {
  at: (i: number) => number;
  l2: number;
  A: number;
  C: number;
}

/** The Phase 1 fit, unchanged, but reading rows from an arbitrary design closure. */
export function fitCore(base: OddsDesign, ids: number[], rowOf: (i: number) => number[], cfg: OddsCfg): Fitted {
  const inner = (i: number) => fnv1a(base.rows[i].slug + '#i') % 3;
  let l2 = cfg.l2 ?? 3;
  if (cfg.l2 === null) {
    let best = Infinity;
    for (const cand of RIDGE_GRID) {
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
      const s = brier(ks.map((i) => sig(p.get(i)!)), ks.map((i) => base.y[i]));
      if (s < best) { best = s; l2 = cand; }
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

/**
 * Step 6, walk-forward-first selection. Features are chosen by a forward search that
 * only ever scores the inner validation slice (`valOf(i) === 1`) with a model fitted on
 * the inner training slice. The outer fold then fits the chosen set from scratch. The
 * selection therefore never sees an outer test row, which is the only version of
 * "select by fold-B performance" that can be reported honestly.
 */
function selectSpecs(base: OddsDesign, ids: number[], pool: ExtraSpec[], cfg: OddsCfg, valOf: (i: number) => number): ExtraSpec[] {
  const tr = ids.filter((i) => valOf(i) === 0);
  const va = ids.filter((i) => valOf(i) === 1);
  if (tr.length < 30 || va.length < 5) return [];
  const evalSet = (set: ExtraSpec[]) => {
    const rowOf = buildRows(base, tr, set);
    const b = logistic(tr.map(rowOf), tr.map((i) => base.y[i]), cfg.l2 ?? 3, 60, tr.map((i) => base.w[i]));
    return brier(va.map((i) => sig(dot(b, rowOf(i)))), va.map((i) => base.y[i]));
  };
  const chosen: ExtraSpec[] = [];
  let best = evalSet(chosen);
  for (let step = 0; step < 4; step++) {
    let pick: ExtraSpec | null = null;
    let pickScore = best - 1e-5;
    for (const s of pool) {
      if (chosen.includes(s)) continue;
      const sc = evalSet([...chosen, s]);
      if (sc < pickScore) { pickScore = sc; pick = s; }
    }
    if (!pick) break;
    chosen.push(pick);
    best = pickScore;
  }
  return chosen;
}

export interface FoldOut {
  score: Score;
  chosen: string[][];
  lambdas: number[];
}

/** Fold A: 5-fold cross-fit, fold = fnv1a(slug) % 5. Selection, if any, is nested per fold. */
export function foldAExt(base: OddsDesign, specs: ExtraSpec[], cfg: OddsCfg, select = false): FoldOut {
  const ids = base.rows.map((_, i) => i);
  const fold = base.rows.map((p) => fnv1a(p.slug) % 5);
  const pred = new Map<number, number>();
  const chosen: string[][] = [];
  const lambdas: number[] = [];
  for (let f = 0; f < 5; f++) {
    const tr = ids.filter((i) => fold[i] !== f);
    const te = ids.filter((i) => fold[i] === f);
    const use = select
      ? selectSpecs(base, tr, specs, cfg, (i) => (fnv1a(base.rows[i].slug + '#s') % 3 === 2 ? 1 : 0))
      : specs;
    const m = fitCore(base, tr, buildRows(base, tr, use), cfg);
    chosen.push(use.map((s) => s.name));
    lambdas.push(m.l2);
    for (const i of te) pred.set(i, m.at(i));
  }
  return { score: scoreOf(ids, (i) => pred.get(i)!, base.y), chosen, lambdas };
}

/**
 * Fold B: six equal blocks by listing date, train on all older blocks, score blocks 2-5.
 * With selection on, block b's feature set is chosen on blocks older than b-1 and scored
 * on block b-1, so the walk-forward is preserved inside the selection too.
 */
export function foldBExt(base: OddsDesign, specs: ExtraSpec[], cfg: OddsCfg, snap: Snap, select = false): FoldOut {
  const blkFull = walkBlocks(snap);
  const bySlug = new Map(snap.protocols.map((p: Proto, i: number) => [p.slug, blkFull[i]]));
  const blk = base.rows.map((p) => bySlug.get(p.slug) ?? 5);
  const ids = base.rows.map((_, i) => i);
  const pred = new Map<number, number>();
  const chosen: string[][] = [];
  const lambdas: number[] = [];
  for (let b = 2; b < 6; b++) {
    const tr = ids.filter((i) => blk[i] < b);
    const te = ids.filter((i) => blk[i] === b);
    if (!te.length) continue;
    const use = select
      ? selectSpecs(base, tr, specs, cfg, (i) => (blk[i] === b - 1 ? 1 : 0))
      : specs;
    const m = fitCore(base, tr, buildRows(base, tr, use), cfg);
    chosen.push(use.map((s) => s.name));
    lambdas.push(m.l2);
    for (const i of te) pred.set(i, m.at(i));
  }
  const scored = [...pred.keys()].sort((a, b) => a - b);
  return { score: scoreOf(scored, (i) => pred.get(i)!, base.y), chosen, lambdas };
}
