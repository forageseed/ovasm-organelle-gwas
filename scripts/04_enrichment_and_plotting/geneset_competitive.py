#!/usr/bin/env python3
"""Competitive gene-set test (geneset-enrich-v1, step 2): set mean of gene -log10(min p) against
random gene sets of the same size drawn from all protein-coding genes, matched on deciles of the
number of tested SNPs in the +-10 kb window (min p depends on SNP count). 10,000 draws per test.
Reuses geneset_enrich.py helpers; writes enrichment_competitive.win10000.tsv."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geneset_enrich as ge
OUT = ge.OUT; NDRAW = 10000
P = np.load(OUT + "/pvals.npy"); snp = np.load(OUT + "/snps.npz"); ch, pos = snp["chr"], snp["pos"]
traits = [l.split("\t")[0] for l in open(OUT + "/traits.tsv")][1:]
G = ge.genes(); S = ge.sets(set(G))
blocks = {c: (np.where(ch == c)[0][0], np.where(ch == c)[0][-1] + 1) for c in range(1, 6)}
gl, lo, hi = [], [], []
for g, (c, a, b) in G.items():
    s0, e0 = blocks[c]; p = pos[s0:e0]
    i = np.searchsorted(p, a - ge.WIN); j = np.searchsorted(p, b + ge.WIN, "right")
    if j > i: gl.append(g); lo.append(s0 + i); hi.append(s0 + j)
lo, hi = np.array(lo), np.array(hi); gi = {g: k for k, g in enumerate(gl)}
rng = np.random.default_rng(20261125)
out = open(OUT + "/enrichment_competitive.win10000.tsv", "w")
out.write("trait\tgene_set\tn_genes\tT_obs\tT_rand_mean\tT_rand_sd\tz\tp_comp\n")
rows = []
for ti, tr in enumerate(traits):
    v = np.where(np.isnan(P[ti]), 1.0, P[ti])
    tested = ~np.isnan(P[ti])
    cs = np.concatenate([[0], np.cumsum(tested)])
    nsnp = cs[hi] - cs[lo]
    gmin = np.array([v[a:b].min() for a, b in zip(lo, hi)])
    score = -np.log10(np.clip(gmin, 1e-300, 1))
    ok = nsnp > 0
    dec = np.full(len(gl), -1); dec[ok] = np.digitize(nsnp[ok], np.quantile(nsnp[ok], np.linspace(0, 1, 11)[1:-1]))
    pools = {d: np.where(dec == d)[0] for d in range(10)}
    for k, members in S.items():
        ix = np.array([gi[g] for g in members if g in gi and ok[gi[g]]])
        T = score[ix].mean()
        cnt = np.bincount(dec[ix], minlength=10)
        draws = np.zeros(NDRAW)
        for d in range(10):
            if cnt[d]:
                pick = rng.choice(pools[d], size=(NDRAW, cnt[d]), replace=True)
                draws += score[pick].sum(1)
        draws /= len(ix)
        p = (1 + (draws >= T).sum()) / (1 + NDRAW)
        rows.append((tr, k, len(ix), T, draws.mean(), draws.std(), (T - draws.mean()) / draws.std(), p))
pv = np.array([r[-1] for r in rows]); o = np.argsort(pv); q = np.empty_like(pv)
q[o] = np.minimum.accumulate((pv[o] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
out.write("")
for r, qq in zip(rows, q):
    out.write("%s\t%s\t%d\t%.4f\t%.4f\t%.4f\t%.2f\t%.4g\t%.4g\n" % (*r, min(qq, 1)))
out.close()
print("DONE", len(rows))
