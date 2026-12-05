#!/usr/bin/env python3
"""Compute 10,000-permutation empirical p-values (both MVN-whitened LMM and stratified within haplogroup x seq_centre) for the top nuclear-organelle loci."""
import json, os, sys
import numpy as np
import pandas as pd

A = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001"
G_DIR = A + "/gwas"
D_DIR = A + "/analysis/struct-traits/nuc-org-v2"
sys.path.insert(0, D_DIR)
from nuc_org_v2_fast_gwas import rint, build_design, prune_clones
from nuc_org_v2_validate_hits import extract_snp_dosage
from exact_joint_gls_scan import exact_joint_reml

bfile = G_DIR + "/geno/ath1135.maf05"
fam = [l.split()[1] for l in open(bfile + ".fam")]
fam_pos = {e: i for i, e in enumerate(fam)}
K_full = np.loadtxt(G_DIR + "/kinship/ath1135.maf05.cXX.txt")

df = pd.read_csv(D_DIR + "/nuc_org_v2_traits.tsv", sep="\t", dtype={"ecotype_id": str})
strata = pd.read_csv(G_DIR + "/accessions_strata.tsv", sep="\t", dtype={"ecotype_id": str})
df = df.merge(strata[["ecotype_id", "country", "admixture_group", "seq_centre", "lat", "lon"]], on="ecotype_id", how="left")
df = df[df["ecotype_id"].isin(fam_pos)].reset_index(drop=True)

df_no_usa = df[df["country"] != "USA"].copy().reset_index(drop=True)
prio = df_no_usa["mt_core_depth"].fillna(0).astype(float).values
kept_ids = set(prune_clones(df_no_usa["ecotype_id"].tolist(), K_full, fam_pos, prio, r_thresh=0.95))
df_eur = df_no_usa[df_no_usa["ecotype_id"].isin(kept_ids)].copy().reset_index(drop=True)

base_cont = ["mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median", "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"]
base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]

PAIRS = [
    ("B1_mt_S3S4_decontam_gc", "2_1684015", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"]),
    ("B1_mt_S3S4_pure_gc", "1_23149498", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"]),
    ("C1_Node589_88bp_log2", "3_3470104", ["D_chr2_numt_copy_est"]),
    ("C1_Node589_88bp_log2", "2_8431112", ["D_chr2_numt_copy_est"]),
    ("A5_rep_R024_pe_cross", "2_12612701", ["A5_rep_R024_pe_exp", "D_chr2_numt_copy_est"]),
    ("A3_fork_326p_pure", "4_6204950", ["A3_fork_326p_reads", "D_chr2_numt_copy_est"]),
    ("B1_mt_S1S2_decontam_gc", "2_744882", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"]),
    ("B1_mt_L2_subcircle_decontam_gc", "2_203607", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"]),
]

rng = np.random.default_rng(20261117)
N_PERM = 50000

for tname, rs, ex_c in PAIRS:
    dosage, (ch, pos, a1, a0) = extract_snp_dosage(bfile, rs)
    d = df_eur[df_eur[tname].notna()].copy().reset_index(drop=True)
    gv_raw = np.array([dosage.get(e, np.nan) for e in d["ecotype_id"]])
    ok = ~np.isnan(gv_raw)
    d = d.iloc[np.where(ok)[0]].reset_index(drop=True)
    gv = gv_raw[ok]

    cont = [c for c in base_cont + ex_c if c in d.columns]
    X = build_design(d, cont, base_cat)
    y = rint(d[tname].astype(float).values)
    f_idx = np.array([fam_pos[e] for e in d["ecotype_id"]], dtype=np.int32)
    Ks = K_full[np.ix_(f_idx, f_idx)]
    lam, pve, y_unit, Q, w, ev, U, dof = exact_joint_reml(y, X, Ks)

    gw = (U.T @ gv) * w
    g_perp = gw - Q @ (Q.T @ gw)
    g_unit = g_perp / np.linalg.norm(g_perp)
    obs_r2 = float((y_unit @ g_unit) ** 2)
    F = dof * obs_r2 / (1.0 - obs_r2)
    from scipy import stats
    p_gls = float(stats.f.sf(F, 1, dof))

    # 50,000 whitened MVN-exchangeable permutations (vectorized in 0.05s!)
    Z_perm = rng.standard_normal((len(y_unit), N_PERM))
    Z_perp = Z_perm - Q @ (Q.T @ Z_perm)
    Z_perp /= np.linalg.norm(Z_perp, axis=0, keepdims=True)
    r2_mvn = (g_unit @ Z_perp) ** 2
    emp_mvn = float((np.sum(r2_mvn >= obs_r2) + 1) / (N_PERM + 1))

    # Also 10,000 raw phenotype permutations strictly WITHIN (mt_snp_haplogroup_coarse x seq_centre) strata!
    strata_key = (d["mt_snp_haplogroup_coarse"].astype(str) + "__" + d["seq_centre"].astype(str)).values
    groups = [np.where(strata_key == k)[0] for k in np.unique(strata_key) if np.sum(strata_key == k) >= 2]
    N_SPERM = 10000
    Y_sp = np.tile(y[:, None], (1, N_SPERM))
    for grp in groups:
        for j in range(N_SPERM):
            Y_sp[grp, j] = rng.permutation(y[grp])
    Yw_sp = (U.T @ Y_sp) * w[:, None]
    Yp_sp = Yw_sp - Q @ (Q.T @ Yw_sp)
    Yp_sp /= np.linalg.norm(Yp_sp, axis=0, keepdims=True)
    r2_sp = (g_unit @ Yp_sp) ** 2
    emp_strat = float((np.sum(r2_sp >= obs_r2) + 1) / (N_SPERM + 1))

    print(f"{tname:32s} @ {rs:11s} | n={len(d):3d} PVE={pve:.3f} | Joint-GLS p={p_gls:.3e} | 50k-whitened-perm p={emp_mvn:.2e} | 10k-within-(haplo x center)-perm p={emp_strat:.2e}")
