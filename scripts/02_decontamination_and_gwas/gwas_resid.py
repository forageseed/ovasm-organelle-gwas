#!/usr/bin/env python3
# gwas_resid.py (claude-main 11-17): residualise the phenotype in a PLINK .fam on GEMMA covariates (OLS), write a new .fam.
import sys, numpy as np
fam, cov, out = sys.argv[1:4]
rows = [l.split() for l in open(fam)]
C = []
for l in open(cov):
    C.append([float(x) if x not in ("NA", "-9", "nan") else np.nan for x in l.split()])
C = np.array(C)
y = np.array([np.nan if r[5] in ("NA", "-9") else float(r[5]) for r in rows])
ok = ~np.isnan(y) & ~np.isnan(C).any(axis=1)
beta, *_ = np.linalg.lstsq(C[ok], y[ok], rcond=None)
res = np.full(len(y), np.nan); res[ok] = y[ok] - C[ok] @ beta
r2 = 1 - res[ok].var() / y[ok].var()
with open(out, "w") as f:
    for r, v in zip(rows, res):
        f.write(" ".join(r[:5] + ["NA" if np.isnan(v) else f"{v:.6g}"]) + "\n")
print(f"n={ok.sum()} covariates={C.shape[1]} rank={np.linalg.matrix_rank(C[ok])} R2_covariates={r2:.3f}")
