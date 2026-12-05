#!/usr/bin/env python3
"""Competitive gene-set enrichment with a circular-shift null (geneset-enrich-v1).

Gene score = minimum p of tested SNPs within +-WIN of a protein-coding gene (Araport11).
Set statistic T = mean over set genes of -log10(min p); count C = set genes with min p <= 1e-4.
Null: the per-SNP p vector of each chromosome is rotated by an independent random offset
(at least 5% of the chromosome), genes stay fixed, so window sizes, SNP density at each
gene and the LD structure of p values are kept while gene position and signal decouple.
Empirical p = (1 + #null >= observed) / (1 + NPERM). Writes enrichment.tsv and null_T.npz.
"""
import csv, os, re, sys, time
import numpy as np

OUT = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas/results/geneset-enrich-v1"
GFF = "/home/jiazc/data24t/projects/import24/jiazc/At_genome/Araport11_GFF3_genes_transposons.20250813.gff"
ATMITO = "/home/jiazc/work/data-disk-import/data/16t/NF/mutant_web/data/atmitocarta/atmitocarta_all_genes.tsv"
CAND = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas/candidates_organelle_maintenance.tsv"
WIN = int(os.environ.get("WIN", "10000"))
NPERM = int(os.environ.get("NPERM", "1000"))
SEED = 20261124
TOP = 1e-4


def genes():
    g = {}
    with open(GFF) as f:
        for line in f:
            t = line.split("\t")
            if len(t) < 9 or t[2] != "gene" or "locus_type=protein_coding" not in t[8]:
                continue
            m = re.match(r"Chr([1-5])$", t[0])
            gid = re.search(r"ID=(AT[1-5]G\d+)", t[8])
            if m and gid:
                g[gid.group(1)] = (int(m.group(1)), int(t[3]), int(t[4]))
    return g


def sets(gene_ids):
    mito, plastid = set(), set()
    with open(ATMITO) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            gid = r["GeneID"].strip()
            if gid not in gene_ids:
                continue
            if r.get("AtMitoCarta", "0").strip() == "1":
                mito.add(gid)
            suba = r.get("SUBA5", "")
            if "plastid" in suba and "mitochondrion" not in suba:
                plastid.add(gid)
    plastid -= mito
    maint = set()
    with open(CAND) as f:
        for line in f:
            s = line.rstrip("\n").split("\t")
            if len(s) >= 7 and s[6] == "resolved" and s[2] == "gene" and s[1] in gene_ids:
                maint.add(s[1])
    return {"AtMitoCarta": mito, "plastid_SUBA5_only": plastid, "maintenance_apriori": maint}


def main():
    t0 = time.time()
    P = np.load(OUT + "/pvals.npy")
    snp = np.load(OUT + "/snps.npz")
    ch, pos = snp["chr"], snp["pos"]
    traits = [l.split("\t")[0] for l in open(OUT + "/traits.tsv")][1:]
    G = genes()
    S = sets(set(G))
    print({k: len(v) for k, v in S.items()}, flush=True)

    # chromosome blocks (bim is sorted by chr, pos)
    blocks = {}
    for c in range(1, 6):
        idx = np.where(ch == c)[0]
        blocks[c] = (idx[0], idx[-1] + 1)
    # windows of every gene as index ranges within its chromosome block
    gid_list, lo, hi, gch = [], [], [], []
    for gid, (c, a, b) in G.items():
        s0, e0 = blocks[c]
        p = pos[s0:e0]
        i = np.searchsorted(p, a - WIN, "left")
        j = np.searchsorted(p, b + WIN, "right")
        if j > i:
            gid_list.append(gid); lo.append(i); hi.append(j); gch.append(c)
    lo, hi, gch = np.array(lo), np.array(hi), np.array(gch)
    gidx = {g: k for k, g in enumerate(gid_list)}
    print(f"genes with SNPs in +-{WIN}: {len(gid_list)}", flush=True)

    # gather layout per chromosome: concatenated window indices (local), with reduceat offsets
    lay = {}
    for c in range(1, 6):
        ks = np.where(gch == c)[0]
        lens = hi[ks] - lo[ks]
        flat = np.concatenate([np.arange(lo[k], hi[k]) for k in ks])
        off = np.concatenate([[0], np.cumsum(lens)[:-1]])
        lay[c] = (ks, flat, off)

    def gene_minp(Pt, shifts):
        out = np.ones(len(gid_list))
        for c in range(1, 6):
            s0, e0 = blocks[c]
            L = e0 - s0
            v = Pt[s0:e0]
            if shifts[c]:
                v = np.roll(v, shifts[c])
            ks, flat, off = lay[c]
            out[ks] = np.minimum.reduceat(v[flat], off)
        return out

    set_idx = {k: np.array([gidx[g] for g in v if g in gidx]) for k, v in S.items()}
    rng = np.random.default_rng(SEED)
    rows, nullT = [], {}
    for ti, tr in enumerate(traits):
        Pt = np.where(np.isnan(P[ti]), 1.0, P[ti]).astype(np.float64)
        obs = -np.log10(np.clip(gene_minp(Pt, {c: 0 for c in range(1, 6)}), 1e-300, 1))
        allT = obs.mean()
        nulls = {k: np.empty(NPERM) for k in S}
        nullsC = {k: np.empty(NPERM) for k in S}
        for b in range(NPERM):
            sh = {}
            for c in range(1, 6):
                L = blocks[c][1] - blocks[c][0]
                sh[c] = int(rng.integers(int(0.05 * L), int(0.95 * L)))
            g = -np.log10(np.clip(gene_minp(Pt, sh), 1e-300, 1))
            for k, ix in set_idx.items():
                nulls[k][b] = g[ix].mean()
                nullsC[k][b] = (g[ix] >= -np.log10(TOP)).sum()
        for k, ix in set_idx.items():
            T = obs[ix].mean(); C = int((obs[ix] >= -np.log10(TOP)).sum())
            p_T = (1 + (nulls[k] >= T).sum()) / (1 + NPERM)
            p_C = (1 + (nullsC[k] >= C).sum()) / (1 + NPERM)
            top = sorted(((obs[i], gid_list[i]) for i in ix), reverse=True)[:5]
            rows.append([tr, k, len(ix), f"{T:.4f}", f"{nulls[k].mean():.4f}", f"{nulls[k].std():.4f}",
                         f"{allT:.4f}", f"{p_T:.4g}", C, f"{nullsC[k].mean():.2f}", f"{p_C:.4g}",
                         ";".join(f"{g}:{s:.2f}" for s, g in top)])
            nullT[f"{tr}|{k}"] = nulls[k]
        print(f"{tr} done {time.time()-t0:.0f}s", flush=True)

    # Benjamini-Hochberg over all trait x set tests, for p_T
    pv = np.array([float(r[7]) for r in rows])
    o = np.argsort(pv); q = np.empty_like(pv)
    q[o] = np.minimum.accumulate((pv[o] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
    with open(OUT + f"/enrichment.win{WIN}.tsv", "w") as f:
        f.write("trait\tgene_set\tn_genes\tT_obs_mean_mlog10minp\tT_null_mean\tT_null_sd\tT_all_genes\t"
                "p_T\tq_T_BH\tC_obs_minp_le_1e-4\tC_null_mean\tp_C\ttop5_genes\n")
        for r, qq in zip(rows, q):
            f.write("\t".join(map(str, r[:8] + [f"{min(qq,1):.4g}"] + r[8:])) + "\n")
    np.savez_compressed(OUT + f"/null_T.win{WIN}.npz", **nullT)
    print(f"DONE {len(rows)} tests, NPERM={NPERM}, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
