// Token Radar v30 — numeric core, authored in this session. Node stdlib only, deterministic.
// Every fold, seed and tie rule is fixed here so two runs of the same snapshot write the same bytes.

/** FNV-1a 32-bit: fold assignment for both cross-fit and the placebo column. */
export function fnv1a(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** Numerical Recipes LCG; the only randomness in the build. */
export function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Gauss-Jordan with partial pivoting. Returns A^-1 b without touching A. */
export function solve(A: number[][], b: number[]): number[] {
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

export const sig = (z: number): number => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));

export type Mat = number[][];

/**
 * L2 logistic regression by IRLS. Column 0 is the intercept and is not penalised.
 * Max 60 Newton steps, stop when no coefficient moves more than 1e-10.
 */
export function logistic(X: Mat, y: number[], l2: number, maxIt = 60, wts?: number[]): number[] {
  const k = X[0].length;
  let beta = new Array(k).fill(0);
  for (let it = 0; it < maxIt; it++) {
    const A: number[][] = Array.from({ length: k }, (_, r) => Array.from({ length: k }, (_, c) => (r === c && r > 0 ? l2 : 0)));
    const b = new Array(k).fill(0);
    for (let i = 0; i < X.length; i++) {
      const xi = X[i];
      const sw = wts ? wts[i] : 1;
      let z = 0;
      for (let j = 0; j < k; j++) z += xi[j] * beta[j];
      const p = sig(z);
      const w = Math.max(p * (1 - p), 1e-9) * sw;
      const r = (y[i] - p) * sw;
      for (let a = 0; a < k; a++) {
        b[a] += xi[a] * r;
        for (let c = a; c < k; c++) A[a][c] += xi[a] * xi[c] * w;
      }
    }
    for (let a = 0; a < k; a++) for (let c = 0; c < a; c++) A[a][c] = A[c][a];
    const nb = solve(A, b);
    let d = 0;
    for (let j = 0; j < k; j++) d = Math.max(d, Math.abs(nb[j] - beta[j]));
    beta = nb;
    if (d < 1e-10) break;
  }
  return beta;
}

export function dot(beta: number[], x: number[]): number {
  let z = 0;
  for (let j = 0; j < beta.length; j++) z += beta[j] * x[j];
  return z;
}

export function brier(p: number[], y: number[]): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) s += (p[i] - y[i]) ** 2;
  return y.length ? s / y.length : 0;
}

/** Mann-Whitney AUC, ties averaged. */
export function auc(p: number[], y: number[]): number {
  const n = p.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => p[a] - p[b] || a - b);
  let rankSum = 0, pos = 0, neg = 0, i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && p[idx[j + 1]] === p[idx[i]]) j++;
    const avg = (i + 1 + j + 1) / 2;
    for (let t = i; t <= j; t++) {
      if (y[idx[t]] === 1) { rankSum += avg; pos++; } else neg++;
    }
    i = j + 1;
  }
  if (pos === 0 || neg === 0) return 0.5;
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

export function quantile(a: number[], t: number): number {
  const s = [...a].sort((x, z) => x - z);
  if (!s.length) return 0;
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(t * (s.length - 1))))];
}

export const rmse = (r: number[]): number => (r.length ? Math.sqrt(r.reduce((s, v) => s + v * v, 0) / r.length) : 0);
export const mean = (r: number[]): number => (r.length ? r.reduce((s, v) => s + v, 0) / r.length : 0);
/** Multiplicative-style miss on a natural-log residual: exp of the median absolute residual. */
export const medianAbs = (r: number[]): number => quantile(r.map((v) => Math.abs(v)), 0.5);
/** Middle-of-two average, used only where the value fit has always used it. */
export function medianEven(a: number[]): number {
  const s = [...a].sort((x, z) => x - z);
  if (!s.length) return 0;
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Ridge OLS on a design matrix; every column past the intercept is penalised. */
export function ols(X: Mat, y: number[], ridge: number): number[] {
  const k = X[0].length;
  const A: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
  const b = new Array(k).fill(0);
  for (let i = 0; i < X.length; i++) {
    const xi = X[i];
    for (let r = 0; r < k; r++) {
      b[r] += xi[r] * y[i];
      for (let c = 0; c < k; c++) A[r][c] += xi[r] * xi[c];
    }
  }
  for (let r = 1; r < k; r++) A[r][r] += ridge;
  if (A[0][0] === 0) A[0][0] = 1e-9;
  return solve(A, b);
}

/**
 * Huber IRLS on a linear design. cut = delta * 1.4826 * MAD, weights cut/|r| past the cut.
 * Fixed 40 iterations so the result never depends on a convergence accident.
 */
export function huber(X: Mat, y: number[], ridge: number, delta: number): number[] {
  let beta = ols(X, y, ridge);
  for (let it = 0; it < 40; it++) {
    const res = X.map((xi, i) => y[i] - dot(beta, xi));
    const centre = medianEven(res);
    const scale = Math.max(1.4826 * medianEven(res.map((v) => Math.abs(v - centre))), 1e-6);
    const cut = delta * scale;
    const w = res.map((v) => (Math.abs(v) <= cut ? 1 : cut / Math.abs(v)));
    const Xw = X.map((xi, i) => xi.map((v) => v * Math.sqrt(w[i])));
    const yw = y.map((v, i) => v * Math.sqrt(w[i]));
    beta = ols(Xw, yw, ridge);
  }
  return beta;
}
