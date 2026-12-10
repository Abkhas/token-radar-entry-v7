// Phase 0 runner: reproduce the reference, then emit the D0 / D0b / D0c tables.

import { mkdirSync, writeFileSync } from 'node:fs';
import { buildOdds, ODDS_BASE } from '../lib/spec.ts';
import { checkRef } from './check.ts';
import { CFG, baseRows, foldAOf, foldBOf, loadSnap } from './common.ts';
import { phase0 } from './diag.ts';

const guard = checkRef();
if (!guard.ok) {
  console.error('reference guard failed', JSON.stringify(guard.got));
  process.exit(1);
}

const { s, sha } = loadSnap();
const base = buildOdds(s, ODDS_BASE);
const fa = foldAOf(base, baseRows(base), CFG);
const fb = foldBOf(base, baseRows(base), s, CFG);
const out = {
  phase: 'v32-phase1c',
  snapshot: { as_of: s.as_of, sha256: sha, protocols: s.protocols.length },
  reference_guard: guard.got,
  ...phase0(s, base, fa, fb),
};

mkdirSync('out', { recursive: true });
writeFileSync('out/phase0c-diag.json', JSON.stringify(out, null, 1));
console.log(JSON.stringify({
  d0: out.d0, d0b: { a: { ...out.d0b.a, bins: out.d0b.a.bins.length }, b: { ...out.d0b.b, bins: out.d0b.b.bins.length } }, d0c: out.d0c,
}, null, 1));
