// Token Radar v32 · Phase 1d — discrete-time hazard model.
//
// The model teman-rehanja's rank-1 entry is said to use: a hazard for "how long peers ran
// before recording a token". A snapshot is current-status data — each protocol is known only
// to have a token now or not to have one yet — so the honest discrete-time construction is
// the person-period one:
//
//   protocol i has an age a_i (days; 365 imputed when the snapshot carries no listing date)
//   and is expanded into one row per interval it survived: j = 0 .. k_i - 1.
//   In that row the event is 1 only in the last interval, and only if the protocol has a token.
//   A shared β on time-constant covariates plus interval-specific baseline hazards α_j,
//   fitted as a penalised GLM with either the logit link (proportional odds on the hazard) or
//   the complementary log-log link (grouped-time proportional hazards).
//
// What is scored is not the hazard row but the cumulative incidence at the protocol's age:
//   logit   P = 1 - Π_j (1 - h_ij),  h_ij = sigmoid(α_j + x_i'β)
//   cloglog P = 1 - exp(-Σ_j exp(α_j + x_i'β))
// which is a different functional form from a flat logistic on the same population: the age
// profile is a nonparametric baseline hazard and a protocol's probability is built from its
// own path, not from the composition of the training population's age bins.

import { dot, fnv1a, sig } from '../lib/stat.ts';
import { AGE_UNKNOWN, ageDays, type Snap } from '../lib/spec.ts';
import { RIDGES, asOfMs, plattFitSafe, type Extra, type Rows, type ScorerOf } from './common1d.ts';

export type CovKey =
  | 'ln_tvl' | 'growth' | 'growth_missing' | 'offlist' | 'undated'
  | 'category' | 'tvl_x_undated' | 'era_pre2022';

/** Forward-selection order; also the order teman's feature list names them. */
export const COV_ORDER: CovKey[] = [
  'ln_tvl', 'growth', 'category', 'offlist', 'undated', 'growth_missing', 'tvl_x_undated', 'era_pre2022',
];

export interface HSpec {
  id: string;
  link: 'logit' | 'cloglog';
  cuts: number[];
  cov: CovKey[];
  l2: number | null;
  perProtocolWeight: boolean;
  undatedStratum: boolean;
  /** penalise the interval baseline too, so a zero-event interval cannot send α to -inf */
  penalBaseline?: boolean;
  extra?: Extra[];
}

/** Default baseline grid: 0-90, 90-180, 180-365, 365-730, 730-1095, 1095-1825, 1825+ days. */
export const CUTS = [90, 180, 365, 730, 1095, 1825];

const clip = (z: number) => Math.max(-30, Math.min(30, z));
const logitOf = (p: number) => Math.log(p / (1 - p));

/** Gauss-Jordan with partial pivoting. */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (p !== c) { const t = M[c]; M[c] = M[p]; M[p] = t; }
    if (!Number.isFinite(M[c][c]) || Math.abs(M[c][c]) < 1e-14) M[c][c] += 1e-10;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      if (f === 0) continue;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

/** Penalised Newton for a binary GLM; columns flagged false are baseline and unpenalised. */
function newton(X: number[][], y: number[], w: number[], l2: number, penal: boolean[], link: 'logit' | 'cloglog'): number[] {
  const k = X[0].length;
  let beta = new Array(k).fill(0);
  for (let it = 0; it < 50; it++) {
    const A: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
    const b = new Array(k).fill(0);
    for (let r = 0; r < k; r++) if (penal[r]) A[r][r] += l2;
    for (let i = 0; i < X.length; i++) {
      const xi = X[i];
      let eta = 0;
      for (let j = 0; j < k; j++) eta += xi[j] * beta[j];
      eta = clip(eta);
      let mu: number, wgt: number;
      if (link === 'logit') {
        const h = sig(eta);
        mu = h;
        wgt = Math.max(h * (1 - h), 1e-9);
      } else {
        mu = Math.exp(eta);
        wgt = mu;
      }
      const g = (y[i] - mu) * w[i];
      const ww = wgt * w[i];
      for (let a = 0; a < k; a++) {
        b[a] += xi[a] * g;
        for (let c = a; c < k; c++) A[a][c] += xi[a] * xi[c] * ww;
      }
    }
    for (let a = 0; a < k; a++) for (let c = 0; c < a; c++) A[a][c] = A[c][a];
    for (let a = 0; a < k; a++) if (A[a][a] < 1e-12) A[a][a] = 1e-12;
    const step = solve(A, b);
    let d = 0;
    for (let j = 0; j < k; j++) {
      beta[j] += step[j];
      d = Math.max(d, Math.abs(step[j]));
    }
    if (!Number.isFinite(d)) return new Array(k).fill(0);
    if (d < 1e-9) break;
  }
  return beta;
}

/** One protocol as the hazard sees it: baseline columns, covariate columns, intervals survived. */
interface HazRow { base: number[]; cov: number[]; k: number }

/**
 * Covariates are built and standardised on the training rows only, so a test row's column
 * values never depend on its own label. Category dummies keep categories with at least four
 * training rows, the most common category being the reference.
 */
function prepare(r: Rows, s: Snap, spec: HSpec) {
  const asOf = asOfMs(s);
  const watch = new Set(s.watchlist);
  const age = r.rows.map((p) => ageDays(p, asOf) ?? AGE_UNKNOWN);
  const undated = r.rows.map((p) => (p.listed_at === null ? 1 : 0));
  const k = age.map((a, i) => {
    if (spec.undatedStratum && undated[i] === 1) return 1;
    let n = 1;
    for (const c of spec.cuts) if (a > c) n++;
    return n;
  });
  const J = spec.cuts.length + 1;
  const baseCols = 1 + (J - 1) + (spec.undatedStratum ? 1 : 0);

  const build = (tr: number[]) => {
    const lnT = r.rows.map((p) => Math.log(p.tvl_usd + 1));
    const gr = r.rows.map((p) => (p.change_7d === null ? 0 : Math.max(-50, Math.min(50, p.change_7d)) / 100));
    const st = (v: number[]) => {
      const vs = tr.map((i) => v[i]);
      const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
      const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
      return (i: number) => (v[i] - mu) / sd;
    };
    const zT = st(lnT), zG = st(gr);

    const cnt = new Map<string, number>();
    for (const i of tr) cnt.set(r.rows[i].category, (cnt.get(r.rows[i].category) ?? 0) + 1);
    const cats = [...cnt.entries()].filter(([, n]) => n >= 4)
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([c]) => c);
    const catsUse = cats.slice(1); // cats[0] is the reference category
    const catIdx = new Map(catsUse.map((c, i) => [c, i]));

    const ex = (spec.extra ?? []).map((e) => {
      const raw = e.make(tr);
      const vs = tr.map(raw);
      const mu = vs.reduce((a, b) => a + b, 0) / Math.max(vs.length, 1);
      const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(vs.length, 1)) || 1;
      return (i: number) => (raw(i) - mu) / sd;
    });

    return (i: number): HazRow => {
      const p = r.rows[i];
      const base = new Array(baseCols).fill(0);
      base[0] = 1;
      if (spec.undatedStratum) base[baseCols - 1] = undated[i];
      const cov: number[] = [];
      for (const key of spec.cov) {
        if (key === 'ln_tvl') cov.push(zT(i));
        else if (key === 'growth') cov.push(zG(i));
        else if (key === 'growth_missing') cov.push(p.change_7d === null ? 1 : 0);
        else if (key === 'offlist') cov.push(watch.has(p.slug) ? 0 : 1);
        else if (key === 'undated') cov.push(undated[i]);
        else if (key === 'tvl_x_undated') cov.push(zT(i) * undated[i]);
        else if (key === 'era_pre2022') cov.push(p.listed_at !== null && Date.parse(p.listed_at) < Date.parse('2022-01-01T00:00:00Z') ? 1 : 0);
      }
      if (spec.cov.includes('category')) {
        const at = cov.length;
        for (let c = 0; c < catsUse.length; c++) cov.push(0);
        const ci = catIdx.get(p.category);
        if (ci !== undefined) cov[at + ci] = 1;
      }
      for (const e of ex) cov.push(e(i));
      return { base, cov, k: k[i] };
    };
  };
  return { build, baseCols, J };
}

/** Cumulative incidence at the protocol's own age. */
function cumIncidence(beta: number[], row: HazRow, spec: HSpec): number {
  if (spec.link === 'logit') {
    let prod = 1;
    for (let j = 0; j < row.k; j++) {
      const b = row.base.slice();
      if (j >= 1) b[j] = 1;
      prod *= 1 - sig(clip(dot(beta, [...b, ...row.cov])));
    }
    return Math.min(Math.max(1 - prod, 1e-9), 1 - 1e-9);
  }
  let sum = 0;
  for (let j = 0; j < row.k; j++) {
    const b = row.base.slice();
    if (j >= 1) b[j] = 1;
    sum += Math.exp(clip(dot(beta, [...b, ...row.cov])));
  }
  return Math.min(Math.max(1 - Math.exp(-sum), 1e-9), 1 - 1e-9);
}

export interface HazardFit { at: (i: number) => number; l2: number; A: number; C: number; beta: number[]; penal: boolean[]; cum: (i: number) => number; X: number[][]; y: number[]; w: number[]; probed: (i: number) => HazRow; oofZ: Map<number, number> }

/** Fit one hazard model on the training ids; returns a calibrated cumulative-incidence scorer. */
export function fitHazard(r: Rows, s: Snap, spec: HSpec, tr: number[]): HazardFit {
  const prep = prepare(r, s, spec);
  const probed = prep.build(tr);
  const sample = probed(tr[0]);
  const nCols = prep.baseCols + sample.cov.length;
  const penal = new Array(nCols).fill(false);
  for (let i = prep.baseCols; i < nCols; i++) penal[i] = true;
  if (spec.penalBaseline) { penal.fill(true); penal[0] = false; }

  const expand = (ids: number[]) => {
    const X: number[][] = [], y: number[] = [], w: number[] = [];
    for (const i of ids) {
      const row = probed(i);
      const pw = spec.perProtocolWeight ? 1 / Math.max(row.k, 1) : 1;
      for (let j = 0; j < row.k; j++) {
        const b = row.base.slice();
        if (j >= 1) b[j] = 1;
        X.push([...b, ...row.cov]);
        y.push(j === row.k - 1 && r.y[i] === 1 ? 1 : 0);
        w.push(pw);
      }
    }
    return { X, y, w };
  };

  const inner = (i: number) => fnv1a(r.rows[i].slug + '#h') % 3;
  let l2 = spec.l2 ?? 3;
  if (spec.l2 === null) {
    let best = Infinity;
    for (const cand of RIDGES) {
      let ss = 0, nn = 0;
      for (let g = 0; g < 3; g++) {
        const trg = tr.filter((i) => inner(i) !== g);
        const teg = tr.filter((i) => inner(i) === g);
        if (!trg.length || !teg.length) continue;
        const d = expand(trg);
        const beta = newton(d.X, d.y, d.w, cand, penal, spec.link);
        for (const i of teg) { ss += (cumIncidence(beta, probed(i), spec) - r.y[i]) ** 2; nn++; }
      }
      const sc = nn ? ss / nn : Infinity;
      if (sc < best) { best = sc; l2 = cand; }
    }
  }

  const oof = new Map<number, number>();
  for (let g = 0; g < 3; g++) {
    const trg = tr.filter((i) => inner(i) !== g);
    const teg = tr.filter((i) => inner(i) === g);
    if (trg.length < 30 || !teg.length) continue;
    const d = expand(trg);
    const beta = newton(d.X, d.y, d.w, l2, penal, spec.link);
    for (const i of teg) oof.set(i, cumIncidence(beta, probed(i), spec));
  }

  const d = expand(tr);
  const beta = newton(d.X, d.y, d.w, l2, penal, spec.link);
  const logits = new Map<number, number>();
  for (const [i, p] of oof) logits.set(i, logitOf(p));
  const { A, C } = plattFitSafe(logits, r.y);

  return {
    at: (i: number) => sig(logitOf(cumIncidence(beta, probed(i), spec)) * A + C),
    cum: (i: number) => cumIncidence(beta, probed(i), spec),
    beta, penal, l2, A, C, X: d.X, y: d.y, w: d.w, probed, oofZ: logits,
  };
}

/** Binary GLM log-likelihood with the same penalty the fit used (diagnostics only). */
export function logLikGLM(f: HazardFit, link: 'logit' | 'cloglog'): number {
  let ll = 0;
  for (let i = 0; i < f.X.length; i++) {
    const eta = clip(dot(f.beta, f.X[i]));
    if (link === 'logit') {
      const p = sig(eta);
      ll += f.w[i] * (f.y[i] * Math.log(Math.max(p, 1e-12)) + (1 - f.y[i]) * Math.log(Math.max(1 - p, 1e-12)));
    } else {
      const mu = Math.exp(eta);
      ll += f.w[i] * (f.y[i] * Math.log(Math.max(mu, 1e-12)) - mu);
    }
  }
  return ll;
}

/** A hazard model as a scorer for the fold machinery. */
export function hazardScorer(r: Rows, s: Snap, spec: HSpec): ScorerOf {
  return (tr) => {
    const fit = fitHazard(r, s, spec, tr);
    return (i: number) => fit.at(i);
  };
}
