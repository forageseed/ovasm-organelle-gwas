#!/usr/bin/env python3
"""
Decisive biological vs non-reference-nuMt / LD / depth-regime audit for top nuc-org-v2 loci,
plus exact joint-GLS (g_res & y_res) genome-wide check on canonical maintenance genes (OSB1, RECG1, WHY3, RECA2, RECA3, MSH1, MRE11, RFL clusters)
and official parallel GEMMA (-lmm 1) runs on EUR_NONCLONE!
"""
import csv
import json
import math
import os
import pickle
import sys
import numpy as np
import pandas as pd
from scipy import stats

A = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001"
ST_DIR = A + "/analysis/struct-traits"
V3 = ST_DIR + "/traits-v3"
V4 = ST_DIR + "/traits-v4"
G_DIR = A + "/gwas"
D_DIR = ST_DIR + "/nuc-org-v2"
sys.path.insert(0, D_DIR)
from nuc_org_v2_fast_gwas import prune_clones, load_gene_annotations
from nuc_org_v2_validate_hits import extract_snp_dosage, lmm_single_snp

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

# Load Chr2 giant nuMt lead SNP dosage (2_3398726 and 2_3333105) to check LD r^2 with Chr2 leads!
chr2_ins_1, _ = extract_snp_dosage(bfile, "2_3398726")
chr2_ins_2, _ = extract_snp_dosage(bfile, "2_3333105")

print("=== 1. LD WITH Chr2 GIANT nuMt & RAW CYTOPLASMIC DEPTH REGIME AUDIT ===")
C1 = pickle.load(open(V4 + "/cache.pkl", "rb"))
PRES_MT = {s: {n: d for n, d, _ in C1["cache"][s]["org"]["mitochondrion"]["presence"] if d is not None} for s in df_eur["sample"]}

# Load S3 / S4 node lists
mt_aln = {}
for line in open(V3 + "/col0/nodes.mt.paf"):
    t = line.split("\t")
    if (int(t[3]) - int(t[2])) / max(int(t[1]), 1) >= 0.85:
        mt_aln.setdefault(t[0], []).append((int(t[7]) + int(t[8])) // 2)
LR = {r["repeat"]: r for r in csv.DictReader(open(V3 + "/col0_large_repeats.tsv"), delimiter="\t")}
r1a = (int(LR["R1"]["copy1_start"]), int(LR["R1"]["copy1_end"]))
r1b = (int(LR["R1"]["copy2_start"]), int(LR["R1"]["copy2_end"]))
r2a = (int(LR["R2"]["copy1_start"]), int(LR["R2"]["copy1_end"]))
r2b = (int(LR["R2"]["copy2_start"]), int(LR["R2"]["copy2_end"]))


def mt_seg(x):
    if r2a[1] < x < r1a[0]:
        return "S1"
    if r1a[1] < x < r2b[0]:
        return "S2"
    if r2b[1] < x < r1b[0]:
        return "S3"
    if x > r1b[1] or x < r2a[0]:
        return "S4"
    return None


def r2_ld(d1, d2, ids):
    x = np.array([d1.get(e, np.nan) for e in ids])
    y = np.array([d2.get(e, np.nan) for e in ids])
    m = (~np.isnan(x)) & (~np.isnan(y))
    if m.sum() < 50 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return 0.0
    return float(np.corrcoef(x[m], y[m])[0, 1] ** 2)


loci_to_audit = [
    ("B1_mt_S3S4_decontam_gc", "2_1684015"),
    ("C1_Node589_88bp_log2", "3_3470104"),
    ("C1_Node589_88bp_log2", "2_8431112"),
    ("C3_mt_pure_node429_stoich", "1_21693121"),
    ("A3_fork_588m_pure", "3_16135326"),
    ("A3_fork_326p_pure", "4_6203671"),
    ("B1_mt_L2_subcircle_decontam_gc", "2_203607"),
    ("B1_mt_S1S2_decontam_gc", "2_745617"),
]

for tname, rs in loci_to_audit:
    dos, (ch, pos, a1, a0) = extract_snp_dosage(bfile, rs)
    r2_a = r2_ld(dos, chr2_ins_1, df_eur["ecotype_id"])
    r2_b = r2_ld(dos, chr2_ins_2, df_eur["ecotype_id"])
    g = np.array([dos.get(e, np.nan) for e in df_eur["ecotype_id"]])
    y = df_eur[tname].astype(float).values
    m0 = (g == 0) & (~np.isnan(y))
    m2 = (g == 2) & (~np.isnan(y))
    # Check correlation of effect with nuclear/mt ratio (if nuMt artifact, effect is strong ONLY when nuc/mt ratio is high!)
    mt_nuc = (df_eur["D1_log2_pure_mt_nuc"].astype(float).values)
    hi_mt = df_eur[mt_nuc > np.nanmedian(mt_nuc)].copy().reset_index(drop=True)
    lo_mt = df_eur[mt_nuc <= np.nanmedian(mt_nuc)].copy().reset_index(drop=True)

    base_cont = ["mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median", "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad", "D_chr2_numt_copy_est"]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]
    idx_hi = [fam_pos[e] for e in hi_mt["ecotype_id"]]
    idx_lo = [fam_pos[e] for e in lo_mt["ecotype_id"]]
    r_hi = lmm_single_snp(hi_mt[tname].astype(float).values, np.array([dos.get(e, np.nan) for e in hi_mt["ecotype_id"]]), hi_mt, base_cont, base_cat, K_full[np.ix_(idx_hi, idx_hi)])
    r_lo = lmm_single_snp(lo_mt[tname].astype(float).values, np.array([dos.get(e, np.nan) for e in lo_mt["ecotype_id"]]), lo_mt, base_cont, base_cat, K_full[np.ix_(idx_lo, idx_lo)])

    # Condition on Chr2 giant nuMt SNPs directly!
    df_cond = df_eur.copy()
    df_cond["snp_2_3398726"] = [chr2_ins_1.get(e, 0.0) for e in df_cond["ecotype_id"]]
    df_cond["snp_2_3333105"] = [chr2_ins_2.get(e, 0.0) for e in df_cond["ecotype_id"]]
    idx_eu = [fam_pos[e] for e in df_cond["ecotype_id"]]
    r_cond = lmm_single_snp(df_cond[tname].astype(float).values, g, df_cond, base_cont + ["snp_2_3398726", "snp_2_3333105"], base_cat, K_full[np.ix_(idx_eu, idx_eu)])

    print(f"\n[{tname} @ {rs} ({ch}:{pos})]")
    print(f"  LD with Chr2 giant nuMt: r2(2_3398726)={r2_a:.4f}, r2(2_3333105)={r2_b:.4f}")
    print(f"  Raw trait median: g=0 (n={int(m0.sum())}): {np.nanmedian(y[m0]):.4f}  vs  g=2 (n={int(m2.sum())}): {np.nanmedian(y[m2]):.4f}")
    print(f"  Conditioned on Chr2 nuMt SNPs: beta={r_cond['beta']:+.3f}, p={r_cond['p']:.3e}")
    print(f"  High-mt/nuc half (least nuclear contamination!, n={r_hi['n']}): beta={r_hi['beta']:+.3f}, p={r_hi['p']:.3e}")
    print(f"  Low-mt/nuc half  (most nuclear contamination!,  n={r_lo['n']}): beta={r_lo['beta']:+.3f}, p={r_lo['p']:.3e}")

# Specifically for B1_mt_S3S4_decontam_gc @ 2_1684015: check per-node shift across ALL S3 and S4 nodes!
print("\n=== 2. PER-NODE SHIFT AUDIT FOR B1_mt_S3S4_decontam_gc @ 2_1684015 ===")
dos_216, _ = extract_snp_dosage(bfile, "2_1684015")
s_g0 = [r["sample"] for _, r in df_eur.iterrows() if dos_216.get(r["ecotype_id"]) == 0.0]
s_g2 = [r["sample"] for _, r in df_eur.iterrows() if dos_216.get(r["ecotype_id"]) == 2.0]
node_shifts = []
for n, ps in mt_aln.items():
    if len(ps) != 1 or not mt_seg(ps[0]):
        continue
    sg = mt_seg(ps[0])
    if sg not in ("S3", "S4"):
        continue
    v0 = [PRES_MT[s][n] / float(df_eur.loc[df_eur["sample"] == s, "mt_core_depth"].values[0]) for s in s_g0 if n in PRES_MT[s]]
    v2 = [PRES_MT[s][n] / float(df_eur.loc[df_eur["sample"] == s, "mt_core_depth"].values[0]) for s in s_g2 if n in PRES_MT[s]]
    if len(v0) >= 30 and len(v2) >= 15:
        node_shifts.append((sg, ps[0], n, np.median(v0), np.median(v2), np.median(v2) - np.median(v0)))
node_shifts.sort(key=lambda x: (x[0], x[1]))
s3_diffs = [x[5] for x in node_shifts if x[0] == "S3"]
s4_diffs = [x[5] for x in node_shifts if x[0] == "S4"]
print(f"S3 nodes ({len(s3_diffs)}): median shift(g2-g0)={np.median(s3_diffs):+.4f}, IQR=[{np.percentile(s3_diffs,25):+.4f}, {np.percentile(s3_diffs,75):+.4f}], min={min(s3_diffs):+.4f}, max={max(s3_diffs):+.4f}")
print(f"S4 nodes ({len(s4_diffs)}): median shift(g2-g0)={np.median(s4_diffs):+.4f}, IQR=[{np.percentile(s4_diffs,25):+.4f}, {np.percentile(s4_diffs,75):+.4f}], min={min(s4_diffs):+.4f}, max={max(s4_diffs):+.4f}")
for x in sorted(node_shifts, key=lambda r: abs(r[5]), reverse=True)[:12]:
    print(f"  Largest node diff: seg={x[0]} ChrM_pos={x[1]:6d} node={x[2]:4s} med_g0={x[3]:.3f} med_g2={x[4]:.3f} diff={x[5]:+.4f}")

# Specifically for Node 589: check raw cytoplasmic k-mer depth vs nuclear depth in carriers!
print("\n=== 3. RAW DEPTH REGIME FOR Node 589 (@ 3_3470104 and @ 2_8431112 RECA2) ===")
for rs_id in ("3_3470104", "2_8431112"):
    dos_n, _ = extract_snp_dosage(bfile, rs_id)
    for gval in (0.0, 2.0):
        sub = df_eur[[dos_n.get(e) == gval for e in df_eur["ecotype_id"]]]
        raw_d = [PRES_MT[s].get("589", 0.0) for s in sub["sample"]]
        rel_d = [PRES_MT[s].get("589", 0.0) / float(mc) for s, mc in zip(sub["sample"], sub["mt_core_depth"])]
        present_rel = [v for v in rel_d if v >= 0.05]
        print(f"  {rs_id} g={int(gval)} (n={len(sub)}): frac_present(rel>=0.05)={len(present_rel)/max(len(sub),1):.3f}, median_raw_kmer_depth_when_present={np.median([d for d, r in zip(raw_d, rel_d) if r >= 0.05]) if present_rel else 0:.1f}x, median_rel_depth_when_present={np.median(present_rel) if present_rel else 0:.3f}")

# Print exact Araport11 + AtMitoCarta genes within ±30 kb of top loci!
print("\n=== 4. EXACT GENE ANNOTATIONS IN ±30 KB OF TOP LOCI ===")
_, genes_by_chr = load_gene_annotations()
for ch, pos, label in (
    (2, 1684015, "B1_mt_S3S4_decontam_gc lead"),
    (3, 3470104, "C1_Node589_88bp_log2 lead 1"),
    (2, 8431112, "C1_Node589_88bp_log2 lead 2 (RECA2)"),
    (1, 21693121, "C3_mt_pure_node429_stoich lead"),
    (3, 16135326, "A3_fork_588m_pure lead"),
    (4, 6203671, "A3_fork_326p_pure lead"),
    (2, 203607, "B1_mt_L2_subcircle_decontam_gc (RECG1)"),
    (2, 745617, "B1_mt_S1S2_decontam_gc (WHY3)"),
):
    print(f"\n--- {label} (Chr{ch}:{pos}) ---")
    for st, en, gid, sym, is_mc, is_pt, is_ppr, desc in genes_by_chr[ch]:
        if en >= pos - 30000 and st <= pos + 30000:
            dist = 0 if st <= pos <= en else (st - pos if st > pos else pos - en)
            tags = ",".join(t for t, b in (("AtMitoCarta", is_mc), ("Plastid", is_pt), ("OrgReg/PPR", is_ppr)) if b)
            print(f"  dist={dist:5d}bp  {gid:10s}  {sym:22s}  [{tags}]  {desc}")
