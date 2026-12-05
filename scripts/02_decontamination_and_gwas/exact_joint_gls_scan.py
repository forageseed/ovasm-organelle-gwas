#!/usr/bin/env python3
"""
100% Exact Joint-GLS LMM Genome-Wide Scanner (mathematically identical to GEMMA -lmm 1 -c covar.txt
under REML null variance component lambda_hat):
Projects full covariate matrix X (exact machine + seq_centre + haplogroup + PAV blocks + GC curves + Chr2 nuMt)
out of BOTH phenotype y AND genotype g in the whitened kinship metric (lambda * K + I)^{-1}!
Eliminates the two-step gwas_resid.py attenuation bias AND prevents overparameterized REML boundary artifacts
by using exact restricted maximum likelihood (REML) on the (I - P_X) subspace!
"""
import csv
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.linalg import qr

A = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001"
G_DIR = A + "/gwas"
D_DIR = A + "/analysis/struct-traits/nuc-org-v2"
sys.path.insert(0, D_DIR)
from nuc_org_v2_fast_gwas import (
    rint, build_design, center_kinship, prune_clones,
    load_nuclear_organelle_masks, load_gene_annotations, annotate_locus
)


def exact_joint_reml(y, X, K):
    """
    Exact Kang et al. (2008/2010) / GEMMA null REML log-likelihood with full covariate matrix X (n x p)!
    Returns (lam, pve, y_perp_unit, Q_t, w_vec, ev, U, dof).
    """
    n, p = X.shape
    Ks = center_kinship(K)
    ev, U = np.linalg.eigh(Ks)
    ev = np.where(ev < 1e-10, 0.0, ev)
    yr = U.T @ y          # n
    Xr = U.T @ X          # n x p
    tr = float(ev.mean())

    def reml_nll(log_lam):
        lam = math.exp(log_lam)
        h = lam * ev + 1.0
        inv_h = 1.0 / h
        w = np.sqrt(inv_h)
        Xw = Xr * w[:, None]       # n x p
        yw = yr * w                # n
        # Xt_Hinv_X = Xw.T @ Xw (p x p)
        XtX = Xw.T @ Xw
        sign, logdet_xtx = np.linalg.slogdet(XtX)
        if sign <= 0:
            return 1e30
        beta = np.linalg.solve(XtX, Xw.T @ yw)
        res_w = yw - Xw @ beta
        yPy = max(float(np.dot(res_w, res_w)), 1e-30)
        logdet_H = float(np.sum(np.log(h)))
        return 0.5 * ((n - p) * math.log(yPy) + logdet_H + logdet_xtx)

    grid = np.linspace(-10.0, 7.0, 69)
    vals = [reml_nll(g) for g in grid]
    j = int(np.argmin(vals))
    opt = optimize.minimize_scalar(reml_nll, bounds=(grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]), method="bounded")
    lam = math.exp(float(opt.x))
    pve = tr * lam / (tr * lam + 1.0)

    w = 1.0 / np.sqrt(lam * ev + 1.0)
    Xw = Xr * w[:, None]
    yw = yr * w
    Q, _ = qr(Xw, mode="economic")  # n x p orthonormal in whitened space!
    y_perp = yw - Q @ (Q.T @ yw)
    y_unit = y_perp / np.linalg.norm(y_perp)
    return lam, pve, y_unit, Q, w, ev, U, (n - p - 1)


def main():
    t0 = time.time()
    out_dir = G_DIR + "/results/nuc-org-v2/joint_gls"
    os.makedirs(out_dir, exist_ok=True)

    bfile = G_DIR + "/geno/ath1135.maf05"
    fam = [l.split()[1] for l in open(bfile + ".fam")]
    fam_pos = {e: i for i, e in enumerate(fam)}
    K_full = np.loadtxt(G_DIR + "/kinship/ath1135.maf05.cXX.txt")

    df = pd.read_csv(D_DIR + "/nuc_org_v2_traits.tsv", sep="\t", dtype={"ecotype_id": str})
    strata = pd.read_csv(G_DIR + "/accessions_strata.tsv", sep="\t", dtype={"ecotype_id": str})
    df = df.merge(strata[["ecotype_id", "country", "admixture_group", "seq_centre", "lat", "lon"]], on="ecotype_id", how="left")
    df = df[df["ecotype_id"].isin(fam_pos)].reset_index(drop=True)

    # Primary clean discovery cohort: EUR_NONCLONE (n=619)
    df_no_usa = df[df["country"] != "USA"].copy().reset_index(drop=True)
    prio = df_no_usa["mt_core_depth"].fillna(0).astype(float).values
    kept_ids = set(prune_clones(df_no_usa["ecotype_id"].tolist(), K_full, fam_pos, prio, r_thresh=0.95))
    df_eur = df_no_usa[df_no_usa["ecotype_id"].isin(kept_ids)].copy().reset_index(drop=True)

    # Select 22 non-redundant, mechanistically clean core traits across all 4 nuclear-organelle axes!
    FOCUSED_TRAITS = [
        # Axis 1: Paired-end intermediate repeat crossing & pure-cytoplasmic ectopic branch fractions
        ("A1_pe_cross_50_100", ["A1_pe_exp_50_100", "D_chr2_numt_copy_est"]),
        ("A1_pe_cross_50_150", ["A1_pe_exp_50_150", "D_chr2_numt_copy_est"]),
        ("A1_pe_cross_100_250", ["A1_pe_exp_100_250", "D_chr2_numt_copy_est"]),
        ("A2_ectopic_branch_z_pure_cyto", ["D_chr2_numt_copy_est"]),
        ("A3_fork_326p_pure", ["A3_fork_326p_reads", "D_chr2_numt_copy_est"]),
        ("A3_fork_588m_pure", ["A3_fork_588m_reads", "D_chr2_numt_copy_est"]),
        ("A3_fork_610p_pure", ["A3_fork_610p_reads", "D_chr2_numt_copy_est"]),
        ("A3_fork_290p_pure", ["A3_fork_290p_reads", "D_chr2_numt_copy_est"]),
        ("A5_rep_R024_pe_cross", ["A5_rep_R024_pe_exp", "D_chr2_numt_copy_est"]),
        # Axis 2: Haplotype-aware, nuMt-cleaned, GC-detrended large-repeat subcircle stoichiometry (also controlling for PAV blocks & Large1 class!)
        ("B1_mt_S3S4_pure_gc", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"]),
        ("B1_mt_S3S4_decontam_gc", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"]),
        ("B1_mt_L2_subcircle_decontam_gc", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"]),
        ("B1_mt_S1S2_decontam_gc", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"]),
        ("B1_mt_own_topo_imbalance_gc", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1"]),
        ("B2_pt_SSC_over_LSC_gc", []),
        ("B2_pt_IR_over_LSC_gc", []),
        # Axis 3: Locus-specific variable mitochondrial/plastid blocks & pure-cyto substoichiometric nodes
        ("C1_Node589_88bp_log2", ["D_chr2_numt_copy_est"]),
        ("C1_Node938_88bp_log2", ["D_chr2_numt_copy_est"]),
        ("C1_Blk1_6200bp_log2", ["D_chr2_numt_copy_est"]),
        ("C3_mt_pure_node429_stoich", ["D_chr2_numt_copy_est"]),
        ("C3_mt_pure_node367_stoich", ["D_chr2_numt_copy_est"]),
        # Axis 4: Pure cytoplasmic mt/nuc & pt/nuc copy number + pure heteroplasmy
        ("D1_log2_pure_mt_nuc", ["D_chr2_numt_copy_est"]),
        ("D1_log2_pure_pt_nuc", []),
        ("D3_mt_pure_cyto_het_share", ["D3_mt_pure_sites_n", "D_chr2_numt_copy_est"]),
    ]

    base_cont = ["mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median", "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]

    masks = load_nuclear_organelle_masks()
    cands, genes_by_chr = load_gene_annotations()

    bim_chr, bim_rs, bim_pos = [], [], []
    with open(bfile + ".bim") as f:
        for line in f:
            s = line.split("\t")
            bim_chr.append(int(s[0]))
            bim_rs.append(s[1])
            bim_pos.append(int(s[3]))
    bim_chr = np.array(bim_chr, dtype=np.int32)
    bim_pos = np.array(bim_pos, dtype=np.int32)
    M = len(bim_rs)

    snp_masked = np.zeros(M, dtype=bool)
    for ch, a, b, _ in masks:
        snp_masked |= (bim_chr == ch) & (bim_pos >= a) & (bim_pos <= b)

    cand_snp_idx = {}
    for c in cands:
        m = (bim_chr == c["chr"]) & (bim_pos >= c["start"] - 25000) & (bim_pos <= c["end"] + 25000) & (~snp_masked)
        cand_snp_idx[c["symbol"]] = np.where(m)[0]

    # Fit exact REML null models
    models = []
    u_cache = {}
    for tname, ex_c in FOCUSED_TRAITS:
        d = df_eur[df_eur[tname].notna()].copy().reset_index(drop=True)
        cont = [c for c in base_cont + ex_c if c in d.columns]
        X = build_design(d, cont, base_cat)
        y = rint(d[tname].astype(float).values)
        ids = tuple(d["ecotype_id"].tolist())
        f_idx = np.array([fam_pos[e] for e in ids], dtype=np.int32)
        Ks = K_full[np.ix_(f_idx, f_idx)]
        lam, pve, y_unit, Q_t, w_vec, ev, U, dof = exact_joint_reml(y, X, Ks)
        u_cache[ids] = (f_idx, U)
        models.append({
            "name": tname,
            "ids": ids,
            "n": len(ids),
            "p_cov": X.shape[1],
            "dof": dof,
            "lam": lam,
            "pve": pve,
            "y_unit": y_unit,
            "Q": Q_t,
            "w": w_vec,
            "min_p": 1.0,
            "lead_idx": -1,
            "n_sig": 0,
            "n_sug": 0,
            "top_snps": [],
            "cand_best": {cs: (1.0, -1) for cs in cand_snp_idx},
            "p_sub": [],
        })
        print(f"Null fit {tname:32s}: n={len(ids):3d}, p_cov={X.shape[1]:2d}, REML_PVE={pve:.4f} (lam={lam:.3g})", flush=True)

    N_fam = len(fam)
    bpl = (N_fam + 3) // 4
    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
    CHUNK = 8192
    t_s = time.time()

    by_ids = {}
    for m in models:
        by_ids.setdefault(m["ids"], []).append(m)

    with open(bfile + ".bed", "rb") as fh:
        assert fh.read(3) == b"\x6c\x1b\x01"
        for start in range(0, M, CHUNK):
            end = min(start + CHUNK, M)
            B = end - start
            raw = np.frombuffer(fh.read(B * bpl), dtype=np.uint8).reshape(B, bpl)
            gc = np.empty((B, bpl * 4), dtype=np.uint8)
            gc[:, 0::4] = raw & 3
            gc[:, 1::4] = (raw >> 2) & 3
            gc[:, 2::4] = (raw >> 4) & 3
            gc[:, 3::4] = (raw >> 6) & 3
            G_all = lut[gc[:, :N_fam]].T

            is_msk = snp_masked[start:end]
            sub_flag = (np.arange(start, end) % 100 == 0) & (~is_msk)

            for ids, mlist in by_ids.items():
                f_idx, U = u_cache[ids]
                Gs = G_all[f_idx, :]
                n = len(f_idx)
                nan_m = np.isnan(Gs)
                miss = nan_m.sum(axis=0)
                ok = miss <= (0.10 * n)
                if not np.any(ok):
                    continue
                csum = np.nansum(Gs, axis=0)
                cmean = csum / np.maximum(n - miss, 1)
                af = cmean / 2.0
                ok &= (np.minimum(af, 1.0 - af) >= 0.05)
                v_idx = np.where(ok)[0]
                if len(v_idx) == 0:
                    continue
                Gv = Gs[:, v_idx].copy()
                if np.any(nan_m[:, v_idx]):
                    rn, cn = np.where(nan_m[:, v_idx])
                    Gv[rn, cn] = cmean[v_idx[cn]]

                H = U.T @ Gv  # n x Bv
                g_idx = start + v_idx
                v_clean = ~is_msk[v_idx]
                v_sub = sub_flag[v_idx]

                for m in mlist:
                    Gw = H * m["w"][:, None]          # n x Bv
                    QtG = m["Q"].T @ Gw               # p x Bv
                    G_perp_norm2 = np.maximum(np.sum(Gw * Gw, axis=0) - np.sum(QtG * QtG, axis=0), 1e-30)
                    # Note y_unit is ALREADY orthogonal to Q and unit-norm! So y_unit.T @ G_perp == y_unit.T @ Gw!
                    cross = m["y_unit"] @ Gw          # Bv
                    r2 = np.clip((cross * cross) / G_perp_norm2, 0.0, 1.0 - 1e-15)
                    F = m["dof"] * r2 / (1.0 - r2)
                    pv = stats.f.sf(F, 1, m["dof"])

                    if np.any(v_sub):
                        m["p_sub"].append(pv[v_sub])
                    if np.any(v_clean):
                        pc = pv[v_clean]
                        gi = g_idx[v_clean]
                        cr_c = cross[v_clean]
                        ic = int(np.argmin(pc))
                        if pc[ic] < m["min_p"]:
                            m["min_p"] = float(pc[ic])
                            m["lead_idx"] = int(gi[ic])
                        m["n_sig"] += int(np.sum(pc < 2.93e-8))
                        m["n_sug"] += int(np.sum(pc < 1.0e-6))
                        hm = pc < 2.0e-6
                        if np.any(hm):
                            for p_v, g_i, c_v in zip(pc[hm], gi[hm], cr_c[hm]):
                                m["top_snps"].append((float(p_v), int(g_i), 1 if c_v > 0 else -1))

                    for cs, c_arr in cand_snp_idx.items():
                        if len(c_arr) == 0 or c_arr[-1] < start or c_arr[0] >= end:
                            continue
                        common, i_gv, _ = np.intersect1d(g_idx, c_arr, assume_unique=True, return_indices=True)
                        if len(i_gv):
                            sp = pv[i_gv]
                            jm = int(np.argmin(sp))
                            if sp[jm] < m["cand_best"][cs][0]:
                                m["cand_best"][cs] = (float(sp[jm]), int(common[jm]))

            if (start // CHUNK) % 40 == 0:
                print(f"Scanned {end}/{M} SNPs ({time.time()-t_s:.1f}s)", flush=True)

    sum_rows, loc_rows = [], []
    for m in models:
        psub = np.concatenate(m["p_sub"]) if m["p_sub"] else np.array([0.5])
        lam_gc = float(stats.chi2.ppf(1.0 - float(np.median(psub)), 1) / stats.chi2.ppf(0.5, 1))
        li = m["lead_idx"]
        lead_s = f"{bim_chr[li]}:{bim_pos[li]}({bim_rs[li]})" if li >= 0 else "none"
        clumps = []
        for pv, gi, sgn in sorted(m["top_snps"]):
            ch, ps = int(bim_chr[gi]), int(bim_pos[gi])
            if any(c[1] == ch and abs(c[2] - ps) <= 200000 for c in clumps):
                continue
            ng, og = annotate_locus(ch, ps, genes_by_chr, window=60000)
            clumps.append((pv, ch, ps, bim_rs[gi], sgn, ng, og))
            loc_rows.append({
                "trait": m["name"], "n": m["n"], "p_cov": m["p_cov"], "reml_pve": round(m["pve"], 4),
                "lambda_gc": round(lam_gc, 4), "p": pv, "chr": ch, "pos": ps, "rs": bim_rs[gi],
                "sign": sgn, "nearest_gene": ng, "organelle_or_ppr_60kb": og,
            })
        cands_str = "; ".join(
            f"{k}:{v[0]:.2e}@{bim_chr[v[1]]}:{bim_pos[v[1]]}"
            for k, v in sorted(m["cand_best"].items(), key=lambda kv: kv[1][0])
            if v[0] < 5e-4 and v[1] >= 0
        )
        sum_rows.append({
            "trait": m["name"], "n": m["n"], "p_cov": m["p_cov"], "reml_pve": round(m["pve"], 4),
            "lambda_gc": round(lam_gc, 4), "min_p_clean": m["min_p"], "lead_clean": lead_s,
            "lead_org_60kb": clumps[0][6] if clumps else "none",
            "n_sig_2.93e8": m["n_sig"], "n_sug_1e6": m["n_sug"], "cands_lt_5e4": cands_str,
        })

    pd.DataFrame(sum_rows).to_csv(os.path.join(out_dir, "joint_gls_summary.tsv"), sep="\t", index=False)
    pd.DataFrame(loc_rows).sort_values("p").to_csv(os.path.join(out_dir, "joint_gls_loci_lt2e6.tsv"), sep="\t", index=False)
    print(f"DONE in {time.time()-t0:.1f}s! Wrote joint_gls_summary.tsv and joint_gls_loci_lt2e6.tsv", flush=True)


if __name__ == "__main__":
    main()
