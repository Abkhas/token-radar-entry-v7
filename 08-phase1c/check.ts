// Guard rail: prove the Phase 1c machinery reproduces the shipped reference before the
// ladder is allowed to report anything. Fails loudly rather than rounding into luck.

import { pathToFileURL } from 'node:url';
import { buildOdds, ODDS_BASE } from '../lib/spec.ts';
import {
  CFG, REF, REF_V, baseRows, fitLibL1, foldAOf, foldBOf, loadSnap, pricedRows, round, valueA, valueB,
} from './common.ts';

export function checkRef(): { ok: boolean; got: any } {
  const { s, sha } = loadSnap();
  const base = buildOdds(s, ODDS_BASE);
  const fa = foldAOf(base, baseRows(base), CFG);
  const fb = foldBOf(base, baseRows(base), s, CFG);
  const all = pricedRows(s);
  const va = valueA(all, () => true, fitLibL1);
  const vb = valueB(all, () => true, fitLibL1);

  const got = {
    a: { brier: round(fa.score.brier), auc: round(fa.score.auc), n: fa.score.n, pos: fa.score.pos },
    b: { brier: round(fb.score.brier), auc: round(fb.score.auc), n: fb.score.n, pos: fb.score.pos },
    va: { miss: round(va.miss), n: va.n },
    vb: { miss: round(vb.miss), n: vb.n },
  };
  const near = (x: number, y: number) => Math.abs(x - y) <= 1e-8;
  const ok = near(fa.score.brier, REF.a.brier) && near(fa.score.auc, REF.a.auc)
    && near(fb.score.brier, REF.b.brier) && near(fb.score.auc, REF.b.auc)
    && near(va.miss, REF_V.a) && near(vb.miss, REF_V.b);
  return { ok, got };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { ok, got } = checkRef();
  console.log(JSON.stringify({ ok, sha: loadSnap().sha, got }));
  if (!ok) process.exit(1);
}
