#!/usr/bin/env python3
"""
Track 1: New GFA/FASTA-derived Organelle Phenotypes in 1001G EUR_NONCLONE (n<=619).
Read-only on existing nuc-org-v2 & pan-graph caches; writes strictly to results/new-pheno-gwas-v1/track1_1001g/.
"""
import collections
import csv
import math
import os
import pickle
import sys
import time
import numpy as np
import pandas as pd

PAN = "/home/jiazc/data24t/projects/ovasm-paper-pan"
A = PAN + "/ath1001"
G_DIR = A + "/gwas"
D_DIR = A + "/analysis/struct-traits/nuc-org-v2"
ST_DIR = A + "/analysis/struct-traits"
OUT_ROOT = G_DIR + "/results/new-pheno-gwas-v1"
OUT_DIR = OUT_ROOT + "/track1_1001g"
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, OUT_ROOT)
from shared_tiered_gwas import (
    load_augmented_cands_and_genes, run_tiered_lmm_scan,
    prune_clones, load_nuclear_organelle_masks,
)


def bin_shannon(p):
    if p is None or np.isnan(p):
        return np.nan
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def zscore_series(s):
    v = s.astype(float).values
    ok = np.isfinite(v)
    if np.sum(ok) < 10 or np.nanstd(v) < 1e-12:
        return pd.Series(np.nan, index=s.index)
    mu = float(np.mean(v[ok]))
    sd = float(np.std(v[ok]))
    return pd.Series((v - mu) / sd, index=s.index)


def compute_pc1(df, cols, min_nonmiss=3, pos_anchor_col=None):
    """Compute standardized PC1 via SVD after z-scoring each column and mean-imputing missing entries."""
    Z = pd.DataFrame({c: zscore_series(df[c]) for c in cols}, index=df.index)
    cnt = Z.notna().sum(axis=1)
    M = Z.fillna(0.0).values
    if M.shape[0] < 20:
        return pd.Series(np.nan, index=df.index)
    _, _, vt = np.linalg.svd(M, full_matrices=False)
    w = vt[0]
    if pos_anchor_col and pos_anchor_col in cols:
        if w[cols.index(pos_anchor_col)] < 0:
            w = -w
    elif np.sum(w) < 0:
        w = -w
    sc = M @ w
    sc[cnt < min_nonmiss] = np.nan
    return pd.Series(sc, index=df.index)


def parse_blast_nodes(path, min_aln=31, min_id=90.0):
    s = set()
    with open(path) as f:
        for line in f:
            t = line.rstrip("\n").split("\t")
            if len(t) >= 8 and int(t[6]) >= min_aln and float(t[7]) >= min_id:
                s.add(t[0])
    return s


def load_gfa_seqs(path):
    seqs = {}
    with open(path) as f:
        for line in f:
            if line.startswith("S\t"):
                t = line.rstrip("\n").split("\t")
                seqs[t[1]] = t[2].upper()
    return seqs


RC_TRANS = str.maketrans("ACGT", "TGCA")


def allele_seq(al, seqs):
    if al == "-":
        return ""
    seq = seqs.get(al[:-1], "")
    return seq if al[-1] == "+" else seq.translate(RC_TRANS)[::-1]


def classify_allele_pair(ms, xs):
    if len(ms) != len(xs):
        return "indel"
    if len(ms) == 1:
        if ms in "ACGT" and xs in "ACGT" and ms != xs:
            if (ms, xs) in (("C", "T"), ("G", "A")):
                return "cg_to_ta"
            if (ms, xs) in (("A", "G"), ("T", "C")):
                return "at_to_gc"
            if (ms, xs) in (("G", "T"), ("C", "A")):
                return "ox_gc_to_ta"
            return "other_tv"
        return None
    diffs = [(a, b) for a, b in zip(ms, xs) if a != b]
    if len(diffs) == 1 and diffs[0][0] in "ACGT" and diffs[0][1] in "ACGT":
        return classify_allele_pair(diffs[0][0], diffs[0][1])
    return None


def compute_spectrum_phenotypes(df_sub):
    t0 = time.time()
    stt = pickle.load(open(ST_DIR + "/traits-v4/state.pkl", "rb"))
    shared = stt["shared_nodes"]
    nuc_sets = {
        "mitochondrion": parse_blast_nodes(ST_DIR + "/recomb-v1/verify/nodes.mt.vs_nuclear.raw.tsv"),
        "plastid": parse_blast_nodes(ST_DIR + "/recomb-v1/verify/nodes.pt.vs_nuclear.raw.tsv"),
    }
    gfa_seqs = {
        "mitochondrion": load_gfa_seqs(PAN + "/graphs/ath-mitochondrion.gfa"),
        "plastid": load_gfa_seqs(PAN + "/graphs/ath-plastid.gfa"),
    }

    pure_sites = {}
    for org in ("mitochondrion", "plastid"):
        sh = shared[org]
        nuc = nuc_sets[org]
        gp = None
        for s in df_sub["sample"]:
            cand = f"{A}/runs/m-ab83f1c/{s}/out/pan/{org}/genotypes.tsv"
            if os.path.exists(cand):
                gp = cand
                break
        by_site = collections.defaultdict(list)
        with open(gp) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                by_site[int(r["site"])].append(r)
        pure_sites[org] = {
            i for i, rows in by_site.items()
            if rows[0]["left"][:-1] not in sh and rows[0]["left"][:-1] not in nuc
            and rows[0]["right"][:-1] not in sh and rows[0]["right"][:-1] not in nuc
            and all(x["allele"] == "-" or (x["allele"][:-1] not in sh and x["allele"][:-1] not in nuc) for x in rows)
        }
        print(f"Spectrum pure_sites [{org}]: {len(pure_sites[org])} of {len(by_site)}", flush=True)

    cats = ("cg_to_ta", "at_to_gc", "ox_gc_to_ta", "other_tv", "indel")
    out_rows = []
    for _, row in df_sub.iterrows():
        samp = str(row["sample"])
        rec = {"ecotype_id": row["ecotype_id"]}
        for org, pfx in (("mitochondrion", "mt"), ("plastid", "pt")):
            seqs = gfa_seqs[org]
            psites = pure_sites[org]
            gp = f"{A}/runs/m-ab83f1c/{samp}/out/pan/{org}/genotypes.tsv"
            dn = {c: 0 for c in cats}
            dm = {c: 0 for c in cats}
            cnt = {c: 0 for c in cats}
            if os.path.exists(gp):
                by_site = collections.defaultdict(list)
                with open(gp) as f:
                    for r in csv.DictReader(f, delimiter="\t"):
                        si = int(r["site"])
                        if si in psites:
                            by_site[si].append(r)
                for si, al in by_site.items():
                    mj = [x for x in al if x["call"] == "major" and x["depth"] != "-"]
                    if not mj:
                        continue
                    md = int(mj[0]["depth"])
                    ms = allele_seq(mj[0]["allele"], seqs)
                    for x in al:
                        if x["call"] == "major" or x["depth"] == "-" or int(x["kmers"]) < 2:
                            continue
                        xd = int(x["depth"])
                        xs = allele_seq(x["allele"], seqs)
                        cat = classify_allele_pair(ms, xs)
                        if cat is None:
                            continue
                        cnt[cat] += 1
                        dn[cat] += xd
                        dm[cat] += xd + md

            for c in cats:
                rec[f"N5_{pfx}_{c}_tested"] = cnt[c]
            min_snp = 5
            if cnt["cg_to_ta"] >= min_snp and dm["cg_to_ta"] > 0:
                rec[f"N5_{pfx}_CG_to_TA_het_share"] = dn["cg_to_ta"] / dm["cg_to_ta"]
            else:
                rec[f"N5_{pfx}_CG_to_TA_het_share"] = np.nan

            tv_cnt = cnt["ox_gc_to_ta"] + cnt["other_tv"]
            tv_dn = dn["ox_gc_to_ta"] + dn["other_tv"]
            tv_dm = dm["ox_gc_to_ta"] + dm["other_tv"]
            if pfx == "mt":
                if cnt["ox_gc_to_ta"] >= min_snp and dm["ox_gc_to_ta"] > 0:
                    rec["N5_mt_oxidative_GC_to_TA_het_share"] = dn["ox_gc_to_ta"] / dm["ox_gc_to_ta"]
                else:
                    rec["N5_mt_oxidative_GC_to_TA_het_share"] = np.nan
            if tv_cnt >= min_snp and tv_dm > 0:
                rec[f"N5_{pfx}_transversion_het_share"] = tv_dn / tv_dm
            else:
                rec[f"N5_{pfx}_transversion_het_share"] = np.nan

            ts_cnt = cnt["cg_to_ta"] + cnt["at_to_gc"]
            ts_dn = dn["cg_to_ta"] + dn["at_to_gc"]
            ts_dm = dm["cg_to_ta"] + dm["at_to_gc"]
            if ts_cnt >= min_snp and tv_cnt >= min_snp and ts_dm > 0 and tv_dm > 0:
                rec[f"N5_{pfx}_Ts_over_Tv_log2ratio"] = math.log2(((ts_dn / ts_dm) + 1e-4) / ((tv_dn / tv_dm) + 1e-4))
            else:
                rec[f"N5_{pfx}_Ts_over_Tv_log2ratio"] = np.nan

            if cnt["indel"] >= 2 and dm["indel"] > 0:
                rec[f"N5_{pfx}_indel_het_share"] = dn["indel"] / dm["indel"]
            else:
                rec[f"N5_{pfx}_indel_het_share"] = np.nan

        out_rows.append(rec)

    spec_df = pd.DataFrame(out_rows)
    print(f"Computed spectrum phenotypes across {len(spec_df)} accessions in {time.time()-t0:.1f}s", flush=True)
    return spec_df


def main():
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
    print(f"Track 1 cohort EUR_NONCLONE: n={len(df_eur)}", flush=True)

    # N1: DR vs IR repeat recombination split
    ir_reps = ["R011", "R014", "R015", "R030"]
    dr_reps = ["R019", "R021", "R024"]
    ir_cross = [f"A5_rep_{r}_pe_cross" for r in ir_reps]
    ir_exp = [f"A5_rep_{r}_pe_exp" for r in ir_reps]
    dr_cross = [f"A5_rep_{r}_pe_cross" for r in dr_reps]
    dr_exp = [f"A5_rep_{r}_pe_exp" for r in dr_reps]

    ir_z = pd.DataFrame({c: zscore_series(df_eur[c]) for c in ir_cross})
    dr_z = pd.DataFrame({c: zscore_series(df_eur[c]) for c in dr_cross})
    df_eur["N1_mt_IR_pe_cross"] = np.where(ir_z.notna().sum(axis=1) >= 3, ir_z.mean(axis=1), np.nan)
    df_eur["N1_mt_DR_pe_cross"] = np.where(dr_z.notna().sum(axis=1) >= 2, dr_z.mean(axis=1), np.nan)
    df_eur["N1_mt_IR_log_exp"] = pd.DataFrame({c: np.log1p(df_eur[c].astype(float)) for c in ir_exp}).mean(axis=1)
    df_eur["N1_mt_DR_log_exp"] = pd.DataFrame({c: np.log1p(df_eur[c].astype(float)) for c in dr_exp}).mean(axis=1)
    df_eur["N1_mt_DR_vs_IR_diff"] = zscore_series(df_eur["N1_mt_DR_pe_cross"]) - zscore_series(df_eur["N1_mt_IR_pe_cross"])

    # N2: Polymorphic fork Shannon conformation entropy & composite branching instability
    pure_forks = [
        "A3_fork_777m_pure", "A3_fork_173m_pure", "A3_fork_588m_pure",
        "A3_fork_610p_pure", "A3_fork_515p_pure", "A3_fork_359m_pure",
        "A3_fork_91p_pure", "A3_fork_290p_pure", "A3_fork_657m_pure", "A3_fork_326p_pure",
    ]
    dec_forks = ["A3_fork_125p_dec", "A3_fork_296m_dec"]
    all_forks = pure_forks + dec_forks
    pure_reads = [c.replace("_pure", "_reads") for c in pure_forks]
    all_reads = pure_reads + [c.replace("_dec", "_reads") for c in dec_forks]

    h_pure = pd.DataFrame({c: df_eur[c].map(bin_shannon) for c in pure_forks})
    h_all = pd.DataFrame({c: df_eur[c].map(bin_shannon) for c in all_forks})
    df_eur["N2_mt_fork_entropy_pure"] = np.where(h_pure.notna().sum(axis=1) >= 6, h_pure.mean(axis=1), np.nan)
    df_eur["N2_mt_fork_entropy_all12"] = np.where(h_all.notna().sum(axis=1) >= 7, h_all.mean(axis=1), np.nan)
    df_eur["N2_fork_pure_mean_reads"] = df_eur[pure_reads].mean(axis=1)
    df_eur["N2_fork_all12_mean_reads"] = df_eur[all_reads].mean(axis=1)
    df_eur["N2_mt_branch_instab_pc1"] = compute_pc1(
        df_eur,
        ["A1_pe_cross_pure_50_250", "A2_ectopic_branch_z_pure_cyto", "N2_mt_fork_entropy_pure", "B1_mt_pure_core_rcv_gc"],
        min_nonmiss=3,
        pos_anchor_col="A1_pe_cross_pure_50_250",
    )

    # N3: Dual-organelle joint instability
    df_eur["N3_joint_mt_pt_het_pc1"] = zscore_series(df_eur["D3_mt_pure_cyto_het_share"]) + zscore_series(df_eur["D3_pt_pure_cyto_het_share"])
    df_eur["N3_mt_vs_pt_het_log2ratio"] = np.log2((df_eur["D3_mt_pure_cyto_het_share"] + 1e-4) / (df_eur["D3_pt_pure_cyto_het_share"] + 1e-4))
    df_eur["N3_joint_mt_pt_core_rcv_pc1"] = zscore_series(df_eur["B1_mt_pure_core_rcv_gc"]) + zscore_series(df_eur["B2_pt_pure_core_rcv_gc"])
    df_eur["N3_mt_vs_pt_core_rcv_diff"] = zscore_series(df_eur["B1_mt_pure_core_rcv_gc"]) - zscore_series(df_eur["B2_pt_pure_core_rcv_gc"])

    # N4: Plastid quadripartite architecture stoichiometry
    df_eur["N4_pt_IR_vs_SSC_log2ratio"] = df_eur["B2_pt_IR_over_LSC_gc"] - df_eur["B2_pt_SSC_over_LSC_gc"]
    ir_med = float(df_eur["B2_pt_IR_over_LSC_gc"].median())
    ssc_med = float(df_eur["B2_pt_SSC_over_LSC_gc"].median())
    df_eur["N4_pt_quadripartite_dev"] = (
        (df_eur["B2_pt_IR_over_LSC_gc"] - ir_med).abs()
        + (df_eur["B2_pt_SSC_over_LSC_gc"] - ssc_med).abs()
    )

    # N5: Pure-cytoplasmic heteroplasmy mutation spectrum from genotypes.tsv + GFA sequences
    spec_df = compute_spectrum_phenotypes(df_eur)
    df_eur = df_eur.merge(spec_df, on="ecotype_id", how="left")
    df_eur["N5_joint_CG_to_TA_het_share"] = (
        zscore_series(df_eur["N5_mt_CG_to_TA_het_share"])
        + zscore_series(df_eur["N5_pt_CG_to_TA_het_share"])
    )

    df_eur.to_csv(OUT_DIR + "/track1_phenotypes.tsv", sep="\t", index=False)

    new_cols = [c for c in df_eur.columns if c.startswith(("N1_", "N2_", "N3_", "N4_", "N5_")) and not c.endswith(("_tested", "_reads", "_log_exp"))]
    print("\n=== Track 1 New Phenotype Summary ===", flush=True)
    for c in new_cols:
        s = df_eur[c].dropna()
        if len(s):
            print(f"  {c:36s}: n={len(s):3d}, med={s.median():.4g}, sd={s.std():.4g}, range=[{s.min():.4g}, {s.max():.4g}]", flush=True)
        else:
            print(f"  {c:36s}: n=0", flush=True)

    trait_specs = [
        ("N1_mt_IR_pe_cross", ["N1_mt_IR_log_exp", "D_chr2_numt_copy_est"], True),
        ("N1_mt_DR_pe_cross", ["N1_mt_DR_log_exp", "D_chr2_numt_copy_est"], True),
        ("N1_mt_DR_vs_IR_diff", ["N1_mt_DR_log_exp", "N1_mt_IR_log_exp", "D_chr2_numt_copy_est"], True),
        ("N2_mt_fork_entropy_pure", ["N2_fork_pure_mean_reads", "D_chr2_numt_copy_est"], True),
        ("N2_mt_fork_entropy_all12", ["N2_fork_all12_mean_reads", "D_chr2_numt_copy_est"], True),
        ("N2_mt_branch_instab_pc1", ["D_chr2_numt_copy_est"], True),
        ("N3_joint_mt_pt_het_pc1", ["D3_mt_pure_sites_n", "D3_pt_pure_sites_n", "D_chr2_numt_copy_est"], True),
        ("N3_mt_vs_pt_het_log2ratio", ["D3_mt_pure_sites_n", "D3_pt_pure_sites_n", "D_chr2_numt_copy_est"], True),
        ("N3_joint_mt_pt_core_rcv_pc1", ["D_chr2_numt_copy_est"], True),
        ("N3_mt_vs_pt_core_rcv_diff", ["D_chr2_numt_copy_est"], True),
        ("N4_pt_IR_vs_SSC_log2ratio", [], True),
        ("N4_pt_quadripartite_dev", [], True),
        ("N5_mt_CG_to_TA_het_share", ["N5_mt_cg_to_ta_tested", "D_chr2_numt_copy_est"], True),
        ("N5_mt_oxidative_GC_to_TA_het_share", ["N5_mt_ox_gc_to_ta_tested", "D_chr2_numt_copy_est"], True),
        ("N5_mt_indel_het_share", ["N5_mt_indel_tested", "D_chr2_numt_copy_est"], True),
        ("N5_pt_CG_to_TA_het_share", ["N5_pt_cg_to_ta_tested"], True),
        ("N5_pt_transversion_het_share", ["N5_pt_ox_gc_to_ta_tested", "N5_pt_other_tv_tested"], True),
        ("N5_pt_Ts_over_Tv_log2ratio", ["N5_pt_cg_to_ta_tested", "N5_pt_other_tv_tested"], True),
        ("N5_pt_indel_het_share", ["N5_pt_indel_tested"], True),
        ("N5_joint_CG_to_TA_het_share", ["N5_mt_cg_to_ta_tested", "N5_pt_cg_to_ta_tested", "D_chr2_numt_copy_est"], True),
    ]

    base_cont = [
        "mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median",
        "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad",
    ]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]

    masks = load_nuclear_organelle_masks()
    cands, genes_by_chr = load_augmented_cands_and_genes()

    run_tiered_lmm_scan(
        df=df_eur,
        trait_specs=trait_specs,
        base_cont=base_cont,
        base_cat=base_cat,
        fam=fam,
        fam_pos=fam_pos,
        K_full=K_full,
        bfile=bfile,
        masks=masks,
        cands=cands,
        genes_by_chr=genes_by_chr,
        out_prefix=OUT_DIR + "/track1",
        maf_min=0.05,
        miss_max=0.10,
        min_n=200,
    )


if __name__ == "__main__":
    main()
