// Token Radar v32 · Phase 1c — Phase 0 diagnostics, numbers first.
// D0  : the fixed λ10 baseline, read per walk-forward block and per listing era.
// D0b : its Murphy decomposition on both folds (reliability / resolution / uncertainty).
// D0c : the same walk-forward table restricted to the teman population, to see whether
//       the transport failure is a population-mix problem or a slope problem.

import { brier, auc } from '../lib/stat.ts';
import { decompose, type Score } from '../lib/eval.ts';
import { ageDays, type OddsDesign, type Proto, type Snap } from '../lib/spec.ts';
import { blocksOf, round, temanSet, type FoldOut } from './common.ts';

const eraOf = (p: Proto): string => {
  if (!p.listed_at) return 'undated';
  const y = Number(p.listed_at.slice(0, 4));
  return y < 2022 ? 'pre2022' : y <= 2024 ? '2022-2024' : '2025+';
};

interface Cell { n: number; pos: number; rate: number; brier: number; auc: number; mean_p: number }

function cellsOf(base: OddsDesign, fo: FoldOut, keyOf: (p: Proto) => string | number, keys: (string | number)[]): Record<string, Cell> {
  const out: Record<string, Cell> = {};
  for (const k of keys) {
    const hits: number[] = [];
    base.rows.forEach((p, i) => { if (keyOf(p) === k && fo.pred.has(i)) hits.push(i); });
    if (!hits.length) continue;
    const p = hits.map((i) => fo.pred.get(i)!);
    const y = hits.map((i) => base.y[i]);
    const pos = y.reduce((a, b) => a + b, 0);
    out[String(k)] = {
      n: hits.length, pos, rate: round(pos / hits.length, 4),
      brier: round(brier(p, y)), auc: round(auc(p, y)),
      mean_p: round(p.reduce((a, b) => a + b, 0) / p.length, 4),
    };
  }
  return out;
}

/**
 * What a perfectly level-calibrated model would still score on fold B: predicting each block
 * at its own observed rate wipes out every level error but keeps the within-block spread at
 * zero. If that floor is above the Brier target, no amount of calibration work can reach it.
 */
export function foldBLimit(base: OddsDesign, fb: FoldOut, s: Snap) {
  const blocks = blocksOf(s);
  const total = fb.pred.size;
  const per: any[] = [];
  for (let b = 2; b < 6; b++) {
    const idx = base.rows.map((_, i) => i).filter((i) => blocks.get(base.rows[i].slug) === b && fb.pred.has(i));
    if (!idx.length) continue;
    const y = idx.map((i) => base.y[i]);
    const rate = y.reduce((a, v) => a + v, 0) / idx.length;
    const cur = brier(idx.map((i) => fb.pred.get(i)!), y);
    const undated = idx.filter((i) => base.rows[i].listed_at === null).length;
    per.push({
      block: b, n: idx.length, undated, rate: round(rate, 4),
      brier: round(cur, 6), contribution: round((cur * idx.length) / total, 6),
      constant_brier: round(rate * (1 - rate), 6),
    });
  }
  const floor = per.reduce((a, c) => a + (c.constant_brier * c.n) / total, 0);
  return {
    note: 'per-block Brier and its share of the pooled 505; constant_brier is the score of predicting the block at its own observed rate, i.e. the floor left by any level-only correction',
    per, pooled_brier: round(fb.score.brier, 6), pooled_constant_floor: round(floor, 6),
  };
}

export function phase0(s: Snap, base: OddsDesign, fa: FoldOut, fb: FoldOut) {
  const blocks = blocksOf(s);
  const teman = temanSet(s);
  const keyBlock = (p: Proto) => blocks.get(p.slug) ?? 5;

  // D0c reads the same out-of-fold predictions, restricted to teman rows.
  const fbTeman: FoldOut = {
    score: fb.score,
    pred: new Map([...fb.pred].filter(([i]) => teman.has(base.rows[i].slug))),
  };
  const faTeman: FoldOut = {
    score: fa.score,
    pred: new Map([...fa.pred].filter(([i]) => teman.has(base.rows[i].slug))),
  };

  const overall = (fo: FoldOut) => {
    const ids = [...fo.pred.keys()];
    const p = ids.map((i) => fo.pred.get(i)!);
    const y = ids.map((i) => base.y[i]);
    return { n: ids.length, brier: round(brier(p, y)), auc: round(auc(p, y)) };
  };

  const d0 = {
    note: 'fixed λ10 + Platt baseline, out-of-fold predictions; fold B predictions exist for blocks 2-5 only because blocks 0-1 are always training',
    by_block: cellsOf(base, fb, keyBlock, [0, 1, 2, 3, 4, 5]),
    by_era: cellsOf(base, fa, eraOf, ['pre2022', '2022-2024', '2025+', 'undated']),
    by_era_b: cellsOf(base, fb, eraOf, ['pre2022', '2022-2024', '2025+', 'undated']),
    scored: { a: overall(fa), b: overall(fb) },
  };

  const dec = (sc: Score) => {
    const d = decompose(sc, 10);
    return {
      brier: round(sc.brier, 6), base_rate: round(d.base, 4),
      reliability: round(d.reliability, 6), resolution: round(d.resolution, 6),
      uncertainty: round(d.uncertainty, 6),
      identity: round(d.reliability - d.resolution + d.uncertainty, 6),
      bins: d.rows.map((r) => ({ n: r.n, p: round(r.p, 4), obs: round(r.obs, 4) })),
    };
  };

  const d0b = {
    note: 'Murphy decomposition on ten equal-count bins of the out-of-fold score; Brier = reliability - resolution + uncertainty',
    a: dec(fa.score), b: dec(fb.score),
  };

  const d0c = {
    note: 'the same fixed λ10 predictions, restricted to protocols in a non-infrastructure category that contains a token-issuer (teman, 518 rows in the snapshot)',
    population: {
      teman: teman.size,
      teman_dated: s.protocols.filter((p) => teman.has(p.slug) && p.listed_at).length,
      scored_a: faTeman.pred.size,
      scored_b: fbTeman.pred.size,
    },
    overall_a: overall(faTeman), overall_b: overall(fbTeman),
    by_block: cellsOf(base, fbTeman, keyBlock, [2, 3, 4, 5]),
  };

  return { d0, d0b, d0c };
}
