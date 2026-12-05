#!/usr/bin/env python3
"""Stratified permutation null for the genome-wide maximum of a kinship mixed-model scan.

Model: y = C a + x b + u + e, u ~ N(0, sg2 K), fitted in the eigen-basis of K with the variance ratio estimated once
per phenotype under the null (REML; the EMMAX / P3D approximation), then a generalised-least-squares Wald (F) test per SNP.
The observed phenotype and every permuted phenotype go through exactly the same code, so the threshold is internally
consistent; GEMMA's exact test is reported beside it by run_gwas.sh. Phenotype labels are permuted within strata
(e.g. admixture group, or group x country where the cell is large enough); covariates and genotypes stay fixed.

Usage: gwas_perm.py --dir <run_gwas outdir> --bfile P --kinship K --name NAME [--perm 200] [--min-stratum 10] [--maf 0.05]
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from scipy import stats, optimize

ap = argparse.ArgumentParser()
ap.add_argument('--dir', required=True)
ap.add_argument('--bfile', required=True)
ap.add_argument('--kinship', required=True)
ap.add_argument('--name', required=True)
ap.add_argument('--perm', type=int, default=200)
ap.add_argument('--min-stratum', type=int, default=10)
ap.add_argument('--maf', type=float, default=0.05)
ap.add_argument('--seed', type=int, default=20261116)
ap.add_argument('--chunk', type=int, default=20000)
a = ap.parse_args()
t0 = time.time()

fam = pd.read_csv(f'{a.dir}/in/g.fam', sep=r'\s+', header=None, dtype=str, keep_default_na=False)
cov = pd.read_csv(f'{a.dir}/in/covar.txt', sep=r'\s+', header=None, dtype=str, keep_default_na=False)
use = (fam[5] != 'NA').values
idx = np.where(use)[0]
y = fam.loc[use, 5].astype(float).values
C = cov[use].astype(float).values
n, q = C.shape
N = len(fam)
used = pd.read_csv(f'{a.dir}/phenotype_used.tsv', sep='\t', dtype=str).set_index('ecotype_id').loc[fam.loc[use, 1]]
scol = [c for c in used.columns if c.startswith('strata:')]

# strata: first column alone, refined by further columns where the refined cell has >= min_stratum members
if scol:
    s = used[scol[0]].values.astype(object)
    for c in scol[1:]:
        fine = np.array([f'{x}|{z}' for x, z in zip(s, used[c].values)], dtype=object)
        cnt = pd.Series(fine).value_counts()
        small = np.array([cnt[f] < a.min_stratum for f in fine])
        s = np.where(small, np.array([f'{x}|other' for x in s], dtype=object), fine)
    strata = pd.Series(s).astype(str).values
else:
    strata = np.array(['all'] * n)
sizes = pd.Series(strata).value_counts()
rng = np.random.RandomState(a.seed)
Y = np.empty((n, a.perm + 1))
Y[:, 0] = y
for j in range(1, a.perm + 1):
    yp = y.copy()
    for st in sizes.index:
        m = np.where(strata == st)[0]
        yp[m] = y[rng.permutation(m)]
    Y[:, j] = yp

K = np.loadtxt(a.kinship)[np.ix_(idx, idx)]
S, U = np.linalg.eigh(K)
S = np.maximum(S, 0)
Cr = U.T @ C
Yr = U.T @ Y


def reml(yr):
    def nll(ld):
        w = 1.0 / (S + np.exp(ld))
        A = Cr.T @ (w[:, None] * Cr)
        b = np.linalg.solve(A, Cr.T @ (w * yr))
        r = yr - Cr @ b
        return 0.5 * ((n - q) * np.log((w * r * r).sum()) - np.log(w).sum() + np.linalg.slogdet(A)[1])
    grid = np.linspace(-10, 10, 41)
    v = [nll(g) for g in grid]
    i = int(np.argmin(v))
    o = optimize.minimize_scalar(nll, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 40)]), method='bounded')
    return float(np.exp(o.x))


P = a.perm + 1
delta = np.array([reml(Yr[:, j]) for j in range(P)])
W = 1.0 / (S[:, None] + delta[None, :])                    # n x P
Ainv = np.empty((P, q, q)); CWy = np.empty((P, q)); yPy = np.empty(P)
for j in range(P):
    A = Cr.T @ (W[:, j:j + 1] * Cr)
    Ainv[j] = np.linalg.inv(A)
    CWy[j] = Cr.T @ (W[:, j] * Yr[:, j])
    yPy[j] = (W[:, j] * Yr[:, j] ** 2).sum() - CWy[j] @ Ainv[j] @ CWy[j]
WY = (W * Yr).astype(np.float32)
W32 = W.astype(np.float32)
WC = [(W * Cr[:, k:k + 1]).astype(np.float32) for k in range(q)]
U32 = U.astype(np.float32)

bim = pd.read_csv(a.bfile + '.bim', sep='\t', header=None, usecols=[0, 1, 3], names=['chr', 'rs', 'ps'])
M = len(bim)
bpl = (N + 3) // 4
lut = np.array([2, np.nan, 1, 0], dtype=np.float32)          # A1 allele count; 01 = missing
df2 = n - q - 1
maxF = np.zeros(P)
obsF = np.full(M, np.nan, dtype=np.float32)
ntest = 0
with open(a.bfile + '.bed', 'rb') as fh:
    assert fh.read(3) == b'\x6c\x1b\x01'
    for s0 in range(0, M, a.chunk):
        m = min(a.chunk, M - s0)
        raw = np.frombuffer(fh.read(m * bpl), dtype=np.uint8).reshape(m, bpl)
        g = np.stack([(raw >> sh) & 3 for sh in (0, 2, 4, 6)], axis=2).reshape(m, bpl * 4)[:, :N][:, idx]
        X = lut[g]                                            # m x n
        mu = np.nanmean(X, axis=1)
        af = mu / 2
        miss = np.isnan(X)
        if miss.any():
            X = np.where(miss, mu[:, None], X)
        ok = (np.minimum(af, 1 - af) >= a.maf) & (X.std(axis=1) > 0)
        if not ok.any():
            continue
        X = X[ok] - mu[ok, None]
        Xr = (X @ U32).T                                      # n x m'  (= U' x for each SNP)
        XWy = (Xr.T @ WY).astype(np.float64)                  # m' x P
        XWX = ((Xr * Xr).T @ W32).astype(np.float64)
        XWC = np.stack([(Xr.T @ WC[k]) for k in range(q)], axis=2).astype(np.float64)   # m' x P x q
        T1 = np.einsum('mpk,pkl->mpl', XWC, Ainv)
        xPx = XWX - np.einsum('mpl,mpl->mp', T1, XWC)
        xPy = XWy - np.einsum('mpl,pl->mp', T1, CWy)
        xPx = np.maximum(xPx, 1e-12)
        ss = xPy ** 2 / xPx
        F = ss / np.maximum((yPy[None, :] - ss) / df2, 1e-300)
        F[xPx < 1e-6 * XWX] = 0                               # SNP collinear with covariates
        maxF = np.maximum(maxF, F.max(axis=0))
        o = np.full(m, np.nan, dtype=np.float32)
        o[ok] = F[:, 0]
        obsF[s0:s0 + m] = o
        ntest += int(ok.sum())

logp = lambda F: -stats.f.logsf(F, 1, df2) / np.log(10)
mx = logp(maxF)
perm_max = np.sort(mx[1:])
thr = float(np.quantile(perm_max, 0.95))
obs = logp(obsF.astype(np.float64))
bim['neglog10p_p3d'] = obs
bim = bim[np.isfinite(obs)]
bim.to_csv(f'{a.dir}/{a.name}.p3d_observed.tsv.gz', sep='\t', index=False, float_format='%.4f')
pobs = 10 ** -bim.neglog10p_p3d.values
lam = float(np.median(stats.chi2.isf(pobs, 1)) / stats.chi2.ppf(0.5, 1))
res = {'n': int(n), 'n_covariate_columns_incl_intercept': int(q), 'snps_tested': ntest, 'permutations': a.perm,
       'strata_columns': [c[7:] for c in scol], 'min_stratum': a.min_stratum, 'n_strata': int(len(sizes)),
       'stratum_sizes': {str(k): int(v) for k, v in sizes.items()},
       'observed_max_neglog10p_p3d': float(mx[0]), 'lambda_gc_p3d': lam,
       'perm_max_neglog10p_quantiles': {k: float(np.quantile(perm_max, v)) for k, v in (('q50', .5), ('q90', .9), ('q95', .95), ('q99', .99))},
       'perm_threshold_neglog10p_0.05': thr, 'perm_threshold_p_0.05': float(10 ** -thr),
       'bonferroni_neglog10p_0.05': float(-np.log10(0.05 / ntest)),
       'empirical_genomewide_p_of_observed_max': float((1 + (mx[1:] >= mx[0]).sum()) / (a.perm + 1)),
       'n_snps_above_perm_threshold_p3d': int((bim.neglog10p_p3d >= thr).sum()),
       'null_delta_observed': float(delta[0]), 'seconds': round(time.time() - t0, 1),
       'model': 'P3D/EMMAX-type GLS F test in the kinship eigen-basis; labels permuted within strata'}
np.savetxt(f'{a.dir}/{a.name}.perm_max_neglog10p.txt', mx[1:], fmt='%.4f')
json.dump(res, open(f'{a.dir}/{a.name}.perm.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
