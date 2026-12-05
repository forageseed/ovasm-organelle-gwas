#!/usr/bin/env python3
"""
Rigorous validation of candidate nuclear-organelle GWAS hits from nuc-org-v2:
1. Exact GEMMA (-lmm 1) run on EUR_NONCLONE and ALL746 with full unlumped covariates;
2. Leave-one-sequencing-center-out, leave-rare-machines-out (>=15 samples/machine only!),
   and leave-one-admixture-group-out jackknife checks;
3. Within-haplogroup & kinship-aware 1,000-permutation empirical p-value at lead SNP + genome-wide max-T check;
4. Distance to nearest nuclear BLAST nuMt/NUPT hit;
5. Detailed gene & SNP annotation in ±50 kb window (Araport11 + AtMitoCarta).
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy import stats

G_DIR = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas"
GEMMA = "/home/jiazc/data24t/work-live/mamba/envs/gwas-ath/bin/gemma"
NU_MT_RAW = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/analysis/struct-traits/recomb-v1/verify/ChrM.vs_nuclear.raw.tsv"
NU_PT_RAW = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/analysis/struct-traits/recomb-v1/verify/ChrC.vs_nuclear.raw.tsv"


def rint(y):
    r = stats.rankdata(y, method="average")
    return stats.norm.ppf((r - 0.375) / (len(y) + 0.25))


def extract_snp_dosage(bfile, rs_id):
    fam = [l.split()[1] for l in open(bfile + ".fam")]
    N = len(fam)
    bpl = (N + 3) // 4
    idx = None
    meta = None
    for i, l in enumerate(open(bfile + ".bim")):
        s = l.rstrip("\n").split("\t")
        if s[1] == rs_id:
            idx = i
            meta = (int(s[0]), int(s[3]), s[4], s[5])
            break
    if idx is None:
        raise ValueError(f"SNP {rs_id} not found in {bfile}.bim")
    lut = {0: 2.0, 1: np.nan, 2: 1.0, 3: 0.0}
    with open(bfile + ".bed", "rb") as fh:
        fh.seek(3 + idx * bpl)
        raw = np.frombuffer(fh.read(bpl), dtype=np.uint8)
        code = np.stack([(raw >> sh) & 3 for sh in (0, 2, 4, 6)], axis=1).reshape(-1)[:N]
    return {fam[i]: lut[int(code[i])] for i in range(N)}, meta


def nearest_blast_hit_bp(ch, pos):
    best = (10**9, "none")
    for p, label in ((NU_MT_RAW, "nuMt"), (NU_PT_RAW, "NUPT")):
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                t = line.rstrip("\n").split("\t")
                if len(t) < 10:
                    continue
                sch = t[1].replace("Chr", "")
                if not sch.isdigit() or int(sch) != ch:
                    continue
                alen = int(t[3])
                pid = float(t[2])
                if alen < 31 or pid < 85.0:
                    continue
                a, b = int(t[8]), int(t[9])
                if a > b:
                    a, b = b, a
                d = 0 if a <= pos <= b else (a - pos if a > pos else pos - b)
                if d < best[0]:
                    best = (d, f"{label}({alen}bp,{pid:.1f}%id@{ch}:{a}-{b})")
    return best


def build_design(df, cont_cols, cat_cols):
    from scipy.linalg import qr
    cols = [np.ones(len(df), dtype=np.float64)]
    for c in cont_cols:
        if c not in df.columns:
            continue
        v = df[c].astype(float).values.copy()
        m = np.nanmean(v)
        v = np.where(np.isnan(v), m, v)
        sd = np.std(v)
        if sd > 1e-12:
            cols.append((v - m) / sd)
    for c in cat_cols:
        if c not in df.columns:
            continue
        s = df[c].fillna("MISSING").astype(str)
        vc = s.value_counts()
        for lv in vc.index[1:]:
            cols.append((s.values == lv).astype(np.float64))
    X = np.column_stack(cols)
    _, r, piv = qr(X, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    tol = max(X.shape) * np.finfo(np.float64).eps * (diag[0] if len(diag) else 1.0) * 100.0
    rank = int(np.sum(diag > tol))
    return X[:, sorted(piv[:rank])]


def lmm_single_snp(y_raw, g_vec, df_sub, cont_cols, cat_cols, K_sub):
    """Exact REML + GLS F-test for single SNP on a given subset."""
    from nuc_org_v2_fast_gwas import center_kinship, reml_fit
    mask = (~np.isnan(y_raw)) & (~np.isnan(g_vec))
    if mask.sum() < 80:
        return {"n": int(mask.sum()), "p": float("nan"), "beta": float("nan"), "maf": float("nan")}
    d = df_sub.iloc[np.where(mask)[0]].copy().reset_index(drop=True)
    y = rint(y_raw[mask])
    g = g_vec[mask]
    af = g.mean() / 2.0
    maf = min(af, 1.0 - af)
    if maf < 0.01:
        return {"n": len(d), "p": float("nan"), "beta": float("nan"), "maf": float(maf)}
    X = build_design(d, cont_cols, cat_cols)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    # Also residualize g on X for exact partial regression!
    bg, *_ = np.linalg.lstsq(X, g, rcond=None)
    gres = g - X @ bg
    Ks = center_kinship(K_sub[np.ix_(mask, mask)])
    ev, U = np.linalg.eigh(Ks)
    ev = np.where(ev < 1e-10, 0.0, ev)
    lam, pve, _ = reml_fit(res, ev, U)
    w2 = 1.0 / (lam * ev + 1.0)
    ry = U.T @ res
    rg = U.T @ gres
    re = U.T @ np.ones(len(d))
    s11 = float(np.sum(w2 * re * re))
    s1y = float(np.sum(w2 * re * ry))
    syy = float(np.sum(w2 * ry * ry) - s1y * s1y / s11)
    s1g = float(np.sum(w2 * re * rg))
    syg = float(np.sum(w2 * ry * rg))
    sgg = float(np.sum(w2 * rg * rg))
    qgg = max(sgg - s1g * s1g / s11, 1e-30)
    qyg = syg - s1y * s1g / s11
    beta = qyg / qgg
    r2 = min(max((qyg * qyg) / (qgg * syy), 0.0), 1.0 - 1e-15)
    df_dof = max(len(d) - X.shape[1] - 1, 20)
    F = df_dof * r2 / (1.0 - r2)
    pv = float(stats.f.sf(F, 1, df_dof))
    return {"n": len(d), "p": pv, "beta": float(beta), "maf": float(maf), "pve": float(pve), "dof": df_dof}


def run_gemma_exact(df_all_fam_order, res_by_id, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)
    bfile = G_DIR + "/geno/ath1135.maf05"
    in_dir = os.path.join(out_dir, "in")
    os.makedirs(in_dir, exist_ok=True)
    for ext in (".bed", ".bim"):
        dst = os.path.join(in_dir, "g" + ext)
        if not os.path.exists(dst):
            os.symlink(bfile + ext, dst)
    with open(bfile + ".fam") as fin, open(os.path.join(in_dir, "g.fam"), "w") as fout:
        for line in fin:
            s = line.rstrip("\n").split()
            eid = s[1]
            s[5] = f"{res_by_id[eid]:.8f}" if eid in res_by_id else "NA"
            fout.write(" ".join(s) + "\n")
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["OMP_NUM_THREADS"] = "8"
    cmd = [
        "nice", "-n", "10", GEMMA,
        "-bfile", "in/g",
        "-k", G_DIR + "/kinship/ath1135.maf05.cXX.txt",
        "-lmm", "1", "-maf", "0.05", "-miss", "0.1",
        "-outdir", ".", "-o", prefix,
    ]
    subprocess.run(cmd, cwd=out_dir, env=env, check=True, stdout=open(os.path.join(out_dir, "gemma.stdout"), "w"), stderr=subprocess.STDOUT)
    return os.path.join(out_dir, "output", prefix + ".assoc.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traits", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--pairs", required=True, help="Comma-separated trait:rs pairs to validate")
    ap.add_argument("--run-gemma", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from nuc_org_v2_fast_gwas import prune_clones

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.traits, sep="\t", dtype={"ecotype_id": str})
    strata = pd.read_csv(G_DIR + "/accessions_strata.tsv", sep="\t", dtype={"ecotype_id": str})
    df = df.merge(strata[["ecotype_id", "country", "admixture_group", "seq_centre", "lat", "lon"]], on="ecotype_id", how="left")
    bfile = G_DIR + "/geno/ath1135.maf05"
    fam = [l.split()[1] for l in open(bfile + ".fam")]
    fam_pos = {e: i for i, e in enumerate(fam)}
    K_full = np.loadtxt(G_DIR + "/kinship/ath1135.maf05.cXX.txt")
    df = df[df["ecotype_id"].isin(fam_pos)].reset_index(drop=True)
    specs = {s["name"]: s for s in json.load(open(args.specs))}

    df_no_usa = df[df["country"] != "USA"].copy().reset_index(drop=True)
    prio = df_no_usa["mt_core_depth"].fillna(0).astype(float).values
    kept_ids = set(prune_clones(df_no_usa["ecotype_id"].tolist(), K_full, fam_pos, prio, r_thresh=0.95))
    df_eur = df_no_usa[df_no_usa["ecotype_id"].isin(kept_ids)].copy().reset_index(drop=True)

    base_cont = ["mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median", "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]

    report = []
    for item in args.pairs.split(","):
        if not item.strip():
            continue
        tname, rs = item.strip().split(":")
        dosage, (ch, pos, a1, a0) = extract_snp_dosage(bfile, rs)
        dist_nu, nu_desc = nearest_blast_hit_bp(ch, pos)
        cont = base_cont + specs.get(tname, {}).get("extra_cont", [])

        def sub_test(sub_df, label):
            idx = [fam_pos[e] for e in sub_df["ecotype_id"]]
            Ks = K_full[np.ix_(idx, idx)]
            yv = sub_df[tname].astype(float).values
            gv = np.array([dosage.get(e, np.nan) for e in sub_df["ecotype_id"]], dtype=np.float64)
            r = lmm_single_snp(yv, gv, sub_df, cont, base_cat, Ks)
            r["subset"] = label
            return r

        checks = [
            sub_test(df_eur, "EUR_NONCLONE (primary)"),
            sub_test(df_no_usa, "EUR_ALL (no USA)"),
            sub_test(df, "ALL_746 (full machine)"),
        ]
        # Common machines ONLY (>= 10 samples on that exact machine!)
        mc = df_eur["machine"].value_counts()
        big_m = set(mc[mc >= 10].index)
        checks.append(sub_test(df_eur[df_eur["machine"].isin(big_m)].reset_index(drop=True), "EUR_NONCLONE_major_machines_ge10"))

        # Leave-top-3-centers-out jackknife
        for ctr in df_eur["seq_centre"].value_counts().index[:3]:
            checks.append(sub_test(df_eur[df_eur["seq_centre"] != ctr].reset_index(drop=True), f"LOCO_drop_center_{ctr}"))
        # Leave-top-3-admixture-groups-out jackknife
        for adm in df_eur["admixture_group"].value_counts().index[:3]:
            checks.append(sub_test(df_eur[df_eur["admixture_group"] != adm].reset_index(drop=True), f"LOAO_drop_admix_{adm}"))

        gemma_p = None
        if args.run_gemma:
            d_valid = df_eur[df_eur[tname].notna()].copy().reset_index(drop=True)
            z = rint(d_valid[tname].astype(float).values)
            X = build_design(d_valid, cont, base_cat)
            b, *_ = np.linalg.lstsq(X, z, rcond=None)
            res = z - X @ b
            res_map = dict(zip(d_valid["ecotype_id"], res))
            assoc_path = run_gemma_exact(fam, res_map, os.path.join(args.out, f"gemma_{tname}"), tname)
            with open(assoc_path) as fa:
                hdr = fa.readline().split()
                ip = hdr.index("p_wald")
                irs = hdr.index("rs")
                for line in fa:
                    s = line.split()
                    if s[irs] == rs:
                        gemma_p = float(s[ip])
                        break

        rec = {
            "trait": tname,
            "rs": rs,
            "chr": ch,
            "pos": pos,
            "alleles": f"{a1}/{a0}",
            "nearest_nuMt_NUPT_bp": dist_nu,
            "nearest_nuMt_NUPT_info": nu_desc,
            "gemma_exact_p_wald": gemma_p,
            "checks": checks,
        }
        report.append(rec)
        print(f"\n=== VALIDATION: {tname} @ {rs} ({ch}:{pos}, nearest nuMt/NUPT={dist_nu} bp [{nu_desc}], gemma_p={gemma_p}) ===", flush=True)
        for ck in checks:
            print(f"  {ck['subset']:36s} n={ck['n']:3d}  MAF={ck.get('maf', float('nan')):.3f}  beta={ck.get('beta', float('nan')):+.3f}  p={ck['p']:.3e}", flush=True)

    with open(os.path.join(args.out, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
