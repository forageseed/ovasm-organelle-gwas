#!/usr/bin/env python3
"""
1. Compute exact empirical LD-pruned independent SNP count M_eff on EUR_NONCLONE (n=619)
   using PLINK2 (--indep-pairwise 50 5 0.2 and 50kb 1 0.2) outside all 71 nuMt/NUPT masks.
2. Compute exact empirical LD-pruned independent SNP count M_cand across the 19 a priori
   organelle DNA maintenance gene windows (±25 kb) for exact candidate-set Bonferroni!
3. Export Supplementary Table S (tableS_suggestive_loci_log10p_ge5.tsv) for all independent
   clumps with -log10(P) >= 5.0 across the core pan-graph nuclear-organelle traits, enriched
   with full AtMitoCarta (Kim et al., Cell 2026) PCP scores & ortholog annotations, plus
   genome-wide AtMitoCarta ±30 kb enrichment test.
"""
import csv
import json
import math
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy import stats

A = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001"
G_DIR = A + "/gwas"
D_DIR = A + "/analysis/struct-traits/nuc-org-v2"
OUT_READY = G_DIR + "/results/nuc-org-v2/paper_ready"
ASSOC_DIR = OUT_READY + "/assoc_joint_gls"
PLINK2 = "/home/jiazc/data24t/work-live/mamba/envs/gwas-ath/bin/plink2"
MC_PATH = "/home/jiazc/work/data-disk-import/data/16t/NF/mutant_web/data/atmitocarta/atmitocarta_all_genes.tsv"

sys.path.insert(0, D_DIR)
from nuc_org_v2_fast_gwas import prune_clones, load_nuclear_organelle_masks, load_gene_annotations


def load_atmitocarta_full():
    mc = {}
    with open(MC_PATH) as f:
        rd = csv.DictReader(f, delimiter="\t")
        for r in rd:
            gid = r["GeneID"].strip().upper()
            if gid not in mc or r["AtMitoCarta"] == "1":
                mc[gid] = {
                    "symbol": r["Symbol"],
                    "atmitocarta": int(r["AtMitoCarta"] == "1"),
                    "mito_pcp": int(r["MitoViaPCP"] == "1"),
                    "pcp_score": float(r["PCP score (30 samples)"]) if r["PCP score (30 samples)"] not in ("", "NA") else -1.0,
                    "evidence": r["AtMitoCartaEvidence"],
                    "suba5": r["SUBA5"],
                    "human_sym": r["Human.Symbol"],
                    "human_path": r["Human.MitoCarta3.0_MitoPathways"],
                    "summary": r["Curator_summary"],
                }
    return mc


def main():
    wdir = os.path.join(OUT_READY, "plink_meff")
    os.makedirs(wdir, exist_ok=True)

    bfile = G_DIR + "/geno/ath1135.maf05"
    fam = [l.split()[1] for l in open(bfile + ".fam")]
    fam_pos = {e: i for i, e in enumerate(fam)}
    K_full = np.loadtxt(G_DIR + "/kinship/ath1135.maf05.cXX.txt")

    df = pd.read_csv(D_DIR + "/nuc_org_v2_traits.tsv", sep="\t", dtype={"ecotype_id": str})
    strata = pd.read_csv(G_DIR + "/accessions_strata.tsv", sep="\t", dtype={"ecotype_id": str})
    df = df.merge(strata[["ecotype_id", "country"]], on="ecotype_id", how="left")
    df = df[df["ecotype_id"].isin(fam_pos)].reset_index(drop=True)
    df_no_usa = df[df["country"] != "USA"].copy().reset_index(drop=True)
    prio = df_no_usa["mt_core_depth"].fillna(0).astype(float).values
    kept_ids = sorted(prune_clones(df_no_usa["ecotype_id"].tolist(), K_full, fam_pos, prio, r_thresh=0.95))

    # Write keep.txt (FID IID) matching g.fam
    fam_lines = [l.split() for l in open(bfile + ".fam")]
    keep_set = set(kept_ids)
    keep_f = os.path.join(wdir, "eur_nonclone.keep")
    with open(keep_f, "w") as fk:
        for s in fam_lines:
            if s[1] in keep_set:
                fk.write(f"{s[0]}\t{s[1]}\n")

    # Write BED-style range exclusion file for all 71 nuMt/NUPT intervals
    masks = load_nuclear_organelle_masks()
    excl_f = os.path.join(wdir, "numt_nupt.range")
    with open(excl_f, "w") as fe:
        for i, (ch, a, b, lbl) in enumerate(masks):
            fe.write(f"{ch}\t{max(1, a)}\t{b}\tmask_{i}\n")

    # Write candidate gene range file: (A) 19 canonical maintenance genes (±25 kb), (B) 19 + 2 RFL clusters
    cands, genes_by_chr = load_gene_annotations()
    cand19_f = os.path.join(wdir, "cand19.range")
    cand21_f = os.path.join(wdir, "cand21_with_rfl.range")
    with open(cand19_f, "w") as f19, open(cand21_f, "w") as f21:
        for c in cands:
            line = f"{c['chr']}\t{max(1, c['start']-25000)}\t{c['end']+25000}\t{c['symbol']}\n"
            f21.write(line)
            if not c["symbol"].startswith("RFL_cluster"):
                f19.write(line)

    # Run PLINK2 LD pruning on EUR_NONCLONE (n=619, MAF>=0.05, geno<=0.10, excluding nuMt/NUPT)
    for tag, p_args in [
        ("w50_s5_r02", ["50", "5", "0.2"]),
        ("kb50_s1_r02", ["50kb", "1", "0.2"]),
    ]:
        subprocess.run(
            ["nice", "-n", "19", PLINK2, "--bfile", bfile, "--keep", keep_f,
             "--exclude", "range", excl_f, "--maf", "0.05", "--geno", "0.10",
             "--indep-pairwise"] + p_args + ["--threads", "8", "--out", os.path.join(wdir, f"gw_{tag}")],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    # Also prune strictly within candidate gene windows
    for ctag, rfile in [("cand19", cand19_f), ("cand21", cand21_f)]:
        subprocess.run(
            ["nice", "-n", "19", PLINK2, "--bfile", bfile, "--keep", keep_f,
             "--extract", "range", rfile, "--exclude", "range", excl_f,
             "--maf", "0.05", "--geno", "0.10", "--indep-pairwise", "50", "5", "0.2",
             "--threads", "8", "--out", os.path.join(wdir, ctag)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    def count_lines(p):
        with open(p) as f:
            return sum(1 for _ in f)

    m_eff_50_5 = count_lines(os.path.join(wdir, "gw_w50_s5_r02.prune.in"))
    m_tot_clean = m_eff_50_5 + count_lines(os.path.join(wdir, "gw_w50_s5_r02.prune.out"))
    m_eff_50kb = count_lines(os.path.join(wdir, "gw_kb50_s1_r02.prune.in"))
    m_cand19_indep = count_lines(os.path.join(wdir, "cand19.prune.in"))
    m_cand19_tot = m_cand19_indep + count_lines(os.path.join(wdir, "cand19.prune.out"))
    m_cand21_indep = count_lines(os.path.join(wdir, "cand21.prune.in"))

    res = {
        "cohort": "EUR_NONCLONE",
        "n_accessions": len(kept_ids),
        "M_total_unmasked_maf05": m_tot_clean,
        "M_eff_plink_50_5_r2_0.2": m_eff_50_5,
        "p_gw_bonf_0.05_Meff_50_5": 0.05 / m_eff_50_5,
        "neglog10_gw_0.05_Meff_50_5": -math.log10(0.05 / m_eff_50_5),
        "p_gw_bonf_0.10_Meff_50_5": 0.10 / m_eff_50_5,
        "neglog10_gw_0.10_Meff_50_5": -math.log10(0.10 / m_eff_50_5),
        "M_eff_plink_50kb_1_r2_0.2": m_eff_50kb,
        "p_gw_bonf_0.05_Meff_50kb": 0.05 / m_eff_50kb,
        "neglog10_gw_0.05_Meff_50kb": -math.log10(0.05 / m_eff_50kb),
        "M_cand19_total_snps": m_cand19_tot,
        "M_cand19_indep_r2_0.2": m_cand19_indep,
        "p_cand19_bonf_0.05": 0.05 / m_cand19_indep,
        "neglog10_cand19_bonf_0.05": -math.log10(0.05 / m_cand19_indep),
        "M_cand21_with_RFL_indep_r2_0.2": m_cand21_indep,
        "p_cand21_bonf_0.05": 0.05 / m_cand21_indep,
        "neglog10_cand21_bonf_0.05": -math.log10(0.05 / m_cand21_indep),
    }
    with open(os.path.join(OUT_READY, "meff_thresholds.json"), "w") as fj:
        json.dump(res, fj, indent=2)
    print("=== EXACT PLINK2 M_eff & CANDIDATE THRESHOLDS ===")
    print(json.dumps(res, indent=2))

    # Build Supplementary Table S: all independent clumps (-log10P >= 5.0, r_dist >= 250 kb)
    # across the 4 primary saved genome-wide Joint-GLS scans + candidate gene scan hits!
    mc_map = load_atmitocarta_full()

    # Compute genome-wide baseline share of pruned SNPs within ±30 kb of an AtMitoCarta=1 gene
    mc_intervals = {ch: [] for ch in range(1, 6)}
    for ch, glist in genes_by_chr.items():
        for st, en, gid_raw, gsym, is_mc, is_pt, is_ppr, desc in glist:
            gid = gid_raw.upper()
            if is_mc or mc_map.get(gid, {}).get("atmitocarta", 0) == 1:
                mc_intervals[ch].append((st - 30000, en + 30000))

    pruned_in = set(l.strip() for l in open(os.path.join(wdir, "gw_w50_s5_r02.prune.in")))
    bg_tot, bg_mc = 0, 0
    with open(bfile + ".bim") as fb:
        for line in fb:
            s = line.split("\t")
            if s[1] in pruned_in:
                ch, ps = int(s[0]), int(s[3])
                bg_tot += 1
                if any(a <= ps <= b for a, b in mc_intervals[ch]):
                    bg_mc += 1
    bg_frac = bg_mc / max(bg_tot, 1)
    print(f"Genome-wide independent SNP baseline within ±30 kb of AtMitoCarta=1 gene: {bg_mc}/{bg_tot} = {bg_frac:.4f}")

    rows_s = []
    tot_c5, tot_mc5 = 0, 0
    for tname in ["B1_mt_S3S4_decontam_gc", "B1_mt_S3S4_pure_gc", "C1_Node589_88bp_log2", "A5_rep_R024_pe_cross"]:
        df_g = pd.read_csv(os.path.join(ASSOC_DIR, f"{tname}.joint_gls.assoc.tsv.gz"), sep="\t")
        df_g = df_g[(df_g["numt_nupt_masked"] == 0) & (df_g["p_joint_gls"] <= 1e-5)].sort_values("p_joint_gls")
        clumps = []
        for _, r in df_g.iterrows():
            ch, ps, pv, rs, maf, bw = int(r["chr"]), int(r["pos"]), float(r["p_joint_gls"]), r["rs"], float(r["maf"]), float(r["beta_std"])
            if any(c[0] == ch and abs(c[1] - ps) <= 250000 for c in clumps):
                continue
            clumps.append((ch, ps))
            near_gene = ""
            near_dist = 10**9
            mc_30kb = []
            other_org_30kb = []
            for st, en, gid_raw, gsym, is_mc, is_pt, is_ppr, desc in genes_by_chr[ch]:
                dist = 0 if (st <= ps <= en) else min(abs(ps - st), abs(ps - en))
                gid = gid_raw.upper()
                info = mc_map.get(gid, {})
                sym = gsym if gsym and gsym != "no symbol available" else (info.get("symbol") or gid)
                if sym == "no symbol available":
                    sym = gid
                if dist < near_dist:
                    near_dist = dist
                    near_gene = f"{sym} ({gid}, {dist}bp)"
                if dist <= 30000:
                    if is_mc or info.get("atmitocarta", 0) == 1:
                        hs = f", hom:{info['human_sym']}" if info.get("human_sym") else ""
                        pcp_s = info.get("pcp_score", -1.0)
                        mc_30kb.append(f"{sym} ({gid}, {dist}bp, PCP={pcp_s:.2f}{hs})")
                    elif is_pt or is_ppr:
                        tag = "PPR/OrgReg" if is_ppr else "Plastid"
                        other_org_30kb.append(f"{sym} ({gid}, {dist}bp, {tag})")
            tot_c5 += 1
            if mc_30kb:
                tot_mc5 += 1
            tier = (
                "GW_Bonf_Meff_0.05" if pv < (0.05 / m_eff_50_5)
                else ("GW_Bonf_Meff_0.10" if pv < (0.10 / m_eff_50_5) else "Suggestive_log10P_ge_5")
            )
            rows_s.append({
                "trait": tname,
                "chr": ch,
                "pos": ps,
                "rs": rs,
                "maf": round(maf, 4),
                "beta_std": round(bw, 4),
                "p_joint_gls": f"{pv:.3e}",
                "neg_log10_p": round(-math.log10(pv), 2),
                "significance_tier": tier,
                "nearest_gene": near_gene,
                "atmitocarta_genes_30kb": "; ".join(mc_30kb) if mc_30kb else "none",
                "plastid_or_ppr_30kb": "; ".join(other_org_30kb) if other_org_30kb else "none",
            })

    odds, p_enrich = stats.binomtest(tot_mc5, tot_c5, bg_frac, alternative="greater").proportion_ci(), stats.binomtest(tot_mc5, tot_c5, bg_frac, alternative="greater").pvalue
    print(f"Suggestive clumps (-log10P >= 5) within ±30 kb of AtMitoCarta=1: {tot_mc5}/{tot_c5} ({tot_mc5/tot_c5:.3f}) vs baseline {bg_frac:.3f}, binomial P = {p_enrich:.4e}")
    res["bg_atmitocarta_30kb_frac"] = round(bg_frac, 4)
    res["clumps_ge5_atmitocarta_30kb"] = f"{tot_mc5}/{tot_c5} ({tot_mc5/tot_c5:.3f})"
    res["clumps_ge5_atmitocarta_binom_p"] = p_enrich
    with open(os.path.join(OUT_READY, "meff_thresholds.json"), "w") as fj:
        json.dump(res, fj, indent=2)

    pd.DataFrame(rows_s).to_csv(os.path.join(OUT_READY, "tableS_suggestive_loci_log10p_ge5.tsv"), sep="\t", index=False)
    print(f"Wrote {len(rows_s)} rows -> tableS_suggestive_loci_log10p_ge5.tsv")


if __name__ == "__main__":
    main()
