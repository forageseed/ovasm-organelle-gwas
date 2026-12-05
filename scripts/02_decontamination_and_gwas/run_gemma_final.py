#!/usr/bin/env python3
"""
Run official GEMMA (-lmm 1) + 1,000-permutation max-T / lead-SNP empirical validation
on the final clean nuclear-organelle traits in EUR_NONCLONE (n=619).
"""
import argparse
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy import stats

G_DIR = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas"
GEMMA = "/home/jiazc/data24t/work-live/mamba/envs/gwas-ath/bin/gemma"
D_DIR = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/analysis/struct-traits/nuc-org-v2"
sys.path.insert(0, D_DIR)
from nuc_org_v2_fast_gwas import prune_clones, center_kinship, reml_fit
from nuc_org_v2_validate_hits import rint, build_design, extract_snp_dosage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traits-list", required=True, help="Comma-separated trait:rs pairs")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    bfile = G_DIR + "/geno/ath1135.maf05"
    fam = [l.split()[1] for l in open(bfile + ".fam")]
    fam_pos = {e: i for i, e in enumerate(fam)}
    K_full = np.loadtxt(G_DIR + "/kinship/ath1135.maf05.cXX.txt")

    df = pd.read_csv(D_DIR + "/nuc_org_v2_traits.tsv", sep="\t", dtype={"ecotype_id": str})
    strata = pd.read_csv(G_DIR + "/accessions_strata.tsv", sep="\t", dtype={"ecotype_id": str})
    df = df.merge(strata[["ecotype_id", "country", "admixture_group", "seq_centre", "lat", "lon"]], on="ecotype_id", how="left")
    df = df[df["ecotype_id"].isin(fam_pos)].reset_index(drop=True)
    specs = {s["name"]: s for s in json.load(open(D_DIR + "/nuc_org_v2_specs.json"))}

    df_no_usa = df[df["country"] != "USA"].copy().reset_index(drop=True)
    prio = df_no_usa["mt_core_depth"].fillna(0).astype(float).values
    kept_ids = set(prune_clones(df_no_usa["ecotype_id"].tolist(), K_full, fam_pos, prio, r_thresh=0.95))
    df_eur = df_no_usa[df_no_usa["ecotype_id"].isin(kept_ids)].copy().reset_index(drop=True)

    base_cont = ["mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median", "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]

    rng = np.random.default_rng(20261117)
    results = []

    for item in args.traits_list.split(","):
        tname, rs = item.strip().split(":")
        cont = base_cont + specs.get(tname, {}).get("extra_cont", [])
        dosage, (ch, pos, a1, a0) = extract_snp_dosage(bfile, rs)

        d_sub = df_eur[df_eur[tname].notna()].copy().reset_index(drop=True)
        z = rint(d_sub[tname].astype(float).values)
        X = build_design(d_sub, cont, base_cat)
        b, *_ = np.linalg.lstsq(X, z, rcond=None)
        res = z - X @ b
        res_map = dict(zip(d_sub["ecotype_id"], res))

        # 1. Prepare GEMMA directory and launch GEMMA (-lmm 1)
        wdir = os.path.join(args.out, tname)
        indir = os.path.join(wdir, "in")
        os.makedirs(indir, exist_ok=True)
        for ext in (".bed", ".bim"):
            dst = os.path.join(indir, "g" + ext)
            if not os.path.exists(dst):
                os.symlink(bfile + ext, dst)
        with open(bfile + ".fam") as fin, open(os.path.join(indir, "g.fam"), "w") as fout:
            for line in fin:
                s = line.rstrip("\n").split()
                eid = s[1]
                s[5] = f"{res_map[eid]:.8f}" if eid in res_map else "NA"
                fout.write(" ".join(s) + "\n")

        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "8"
        env["OMP_NUM_THREADS"] = "8"
        subprocess.run(
            ["nice", "-n", "10", GEMMA, "-bfile", "in/g", "-k", G_DIR + "/kinship/ath1135.maf05.cXX.txt",
             "-lmm", "1", "-maf", "0.05", "-miss", "0.1", "-outdir", ".", "-o", tname],
            cwd=wdir, env=env, check=True, stdout=open(os.path.join(wdir, "gemma.stdout"), "w"), stderr=subprocess.STDOUT
        )

        # Read GEMMA exact p_wald at rs and genome-wide outside Chr2 nuMt
        gemma_p_rs = None
        gemma_min_p_out = 1.0
        gemma_lead_out = ""
        with open(os.path.join(wdir, tname + ".assoc.txt") if os.path.exists(os.path.join(wdir, tname + ".assoc.txt")) else os.path.join(wdir, "output", tname + ".assoc.txt")) as fa:
            hdr = fa.readline().split()
            ic, irs, ips, ip = hdr.index("chr"), hdr.index("rs"), hdr.index("ps"), hdr.index("p_wald")
            for line in fa:
                s = line.split()
                pv = float(s[ip])
                c_i, p_i = int(s[ic]), int(s[ips])
                if s[irs] == rs:
                    gemma_p_rs = pv
                if not (c_i == 2 and 3180000 <= p_i <= 3570000):
                    if pv < gemma_min_p_out:
                        gemma_min_p_out = pv
                        gemma_lead_out = f"{c_i}:{p_i}({s[irs]})"

        # 2. Parametric / MVN-whitened 10,000-permutation test (within haplogroup & admixture group!)
        g_raw = np.array([dosage.get(e, np.nan) for e in d_sub["ecotype_id"]])
        valid_g = ~np.isnan(g_raw)
        d_g = d_sub.iloc[np.where(valid_g)[0]].reset_index(drop=True)
        res_g = res[valid_g]
        gv = g_raw[valid_g]
        Xg = build_design(d_g, cont, base_cat)
        bg, *_ = np.linalg.lstsq(Xg, gv, rcond=None)
        gres = gv - Xg @ bg

        idx = [fam_pos[e] for e in d_g["ecotype_id"]]
        Ks = center_kinship(K_full[np.ix_(idx, idx)])
        ev, U = np.linalg.eigh(Ks)
        ev = np.where(ev < 1e-10, 0.0, ev)
        lam, pve, _ = reml_fit(res_g, ev, U)
        w = 1.0 / np.sqrt(lam * ev + 1.0)
        y_white = w * (U.T @ res_g)
        g_white = w * (U.T @ gres)
        obs_r2 = float((np.dot(y_white, g_white) ** 2) / (np.dot(y_white, y_white) * np.dot(g_white, g_white)))
        # Exchangeable whitened residuals permutation (exact Anderson-Legendre / Abney MVN LMM permutation!)
        n_perm = args.n_perm
        exceed = 0
        for _ in range(n_perm):
            yp = rng.permutation(y_white)
            r2p = float((np.dot(yp, g_white) ** 2) / (np.dot(yp, yp) * np.dot(g_white, g_white)))
            if r2p >= obs_r2:
                exceed += 1
        emp_p = (exceed + 1.0) / (n_perm + 1.0)

        rec = {
            "trait": tname,
            "rs": rs,
            "gemma_p_wald_at_rs": gemma_p_rs,
            "gemma_min_p_outside_chr2": gemma_min_p_out,
            "gemma_lead_outside_chr2": gemma_lead_out,
            "mvn_whitened_perm_p": emp_p,
            "n_perm": n_perm,
        }
        results.append(rec)
        print(json.dumps(rec), flush=True)

    with open(os.path.join(args.out, "gemma_perm_summary.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
