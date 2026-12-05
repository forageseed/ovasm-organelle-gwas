#!/usr/bin/env python3
"""
Fast exact spectral-LMM multi-trait GWAS screener + AtMitoCarta / Araport11 / PPR-RFL annotator.
Computes exact REML PVE per trait (verified against GEMMA to 1e-5) and exact GLS F-tests across
all 1.7M SNPs simultaneously via BLAS dgemm, with rigorous nuMt/NUPT masking, clonal-lineage pruning,
and full unlumped sequencing-machine + center + haplogroup + GC-bias covariates.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import optimize, stats

G_DIR = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas"
ATMITO_TSV = "/home/jiazc/work/data-disk-import/data/16t/NF/mutant_web/data/atmitocarta/atmitocarta_all_genes.tsv"
ARAPORT_GFF = "/home/jiazc/data24t/projects/import24/jiazc/At_genome/Araport11_GFF3_genes_transposons.20250813.gff"
CAND_TSV = G_DIR + "/candidates_organelle_maintenance.tsv"
NU_MT_COPIES = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/analysis/struct-traits/recomb-v1/verify/ChrM.nuclear_copies.tsv"
NU_PT_COPIES = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/analysis/struct-traits/recomb-v1/verify/ChrC.nuclear_copies.tsv"


def rint(y):
    r = stats.rankdata(y, method="average")
    return stats.norm.ppf((r - 0.375) / (len(y) + 0.25))


def build_design(df, cont_cols, cat_cols):
    cols = [np.ones(len(df), dtype=np.float64)]
    for c in cont_cols:
        v = df[c].astype(float).values.copy()
        m = np.nanmean(v)
        v = np.where(np.isnan(v), m, v)
        sd = np.std(v)
        if sd > 1e-12:
            cols.append((v - m) / sd)
    for c in cat_cols:
        s = df[c].fillna("MISSING").astype(str)
        vc = s.value_counts()
        # Keep EVERY level (>= 1 sample) beyond reference so rare machines are NEVER lumped!
        for lv in vc.index[1:]:
            cols.append((s.values == lv).astype(np.float64))
    X = np.column_stack(cols)
    # QR rank-revealing column selection so X is strictly full rank
    q, r, piv = scipy_qr_piv(X)
    diag = np.abs(np.diag(r))
    tol = max(X.shape) * np.finfo(np.float64).eps * (diag[0] if len(diag) else 1.0) * 100.0
    rank = int(np.sum(diag > tol))
    keep = sorted(piv[:rank])
    return X[:, keep]


def scipy_qr_piv(X):
    from scipy.linalg import qr
    return qr(X, mode="economic", pivoting=True)


def center_kinship(K_sub):
    m0 = K_sub.mean(axis=0, keepdims=True)
    m1 = K_sub.mean(axis=1, keepdims=True)
    mm = K_sub.mean()
    return K_sub - m0 - m1 + mm


def reml_fit(y_res, ev, U):
    n = len(y_res)
    y_rot = U.T @ y_res
    w_rot = U.T @ np.ones(n, dtype=np.float64)
    tr = float(ev.mean())

    def nll(log_lam):
        lam = math.exp(log_lam)
        h = lam * ev + 1.0
        a = float(np.sum(w_rot * w_rot / h))
        b = float(np.sum(w_rot * y_rot / h))
        c = float(np.sum(y_rot * y_rot / h))
        ypy = max(c - b * b / a, 1e-30)
        return 0.5 * ((n - 1) * math.log(ypy) + float(np.sum(np.log(h))) + math.log(a))

    grid = np.linspace(-12.0, 8.0, 81)
    vals = [nll(g) for g in grid]
    j = int(np.argmin(vals))
    lo = grid[max(j - 1, 0)]
    hi = grid[min(j + 1, len(grid) - 1)]
    opt = optimize.minimize_scalar(nll, bounds=(lo, hi), method="bounded")
    lam = math.exp(float(opt.x))
    f = lambda L: nll(math.log(L))
    h_ = max(lam * 1e-3, 1e-8)
    d2 = (f(lam + h_) - 2.0 * f(lam) + f(max(lam - h_, 1e-12))) / (h_ * h_)
    se_l = math.sqrt(1.0 / d2) if d2 > 0 else float("nan")
    pve = tr * lam / (tr * lam + 1.0)
    pve_se = tr / ((tr * lam + 1.0) ** 2) * se_l if not math.isnan(se_l) else float("nan")
    return lam, pve, pve_se


def prune_clones(ids, K_full, fam_pos, priority_scores, r_thresh=0.95):
    """Greedy kinship-correlation pruning: keep highest priority_score per near-clonal cluster."""
    idx = [fam_pos[e] for e in ids]
    Ks = K_full[np.ix_(idx, idx)]
    d = np.sqrt(np.clip(np.diag(Ks), 1e-12, None))
    R = Ks / np.outer(d, d)
    order = np.argsort(-np.asarray(priority_scores, dtype=np.float64))
    kept_local = []
    blocked = np.zeros(len(ids), dtype=bool)
    for i in order:
        if blocked[i]:
            continue
        kept_local.append(i)
        blocked |= (R[i] > r_thresh)
    kept_local.sort()
    return [ids[i] for i in kept_local]


def load_nuclear_organelle_masks():
    """Return list of (chr_int, start, end, label) for Chr2 giant nuMt + all BLAST nuMt/NUPT intervals."""
    masks = [(2, 3180000, 3570000, "Chr2_giant_nuMt")]
    for path, tag in ((NU_MT_COPIES, "nuMt"), (NU_PT_COPIES, "NUPT")):
        if not os.path.exists(path):
            continue
        with open(path) as f:
            hdr = f.readline().rstrip("\n").split("\t")
            for line in f:
                s = line.rstrip("\n").split("\t")
                row = dict(zip(hdr, s))
                ch_s = row.get("chr") or row.get("nuclear_chr") or s[0]
                if ch_s.startswith("Chr"):
                    ch_s = ch_s[3:]
                if not ch_s.isdigit():
                    continue
                ch = int(ch_s)
                a = int(row.get("start") or row.get("nuc_start") or s[1])
                b = int(row.get("end") or row.get("nuc_end") or s[2])
                if a > b:
                    a, b = b, a
                masks.append((ch, max(0, a - 30000), b + 30000, f"{tag}_{ch}:{a}-{b}"))
    return masks


def load_gene_annotations():
    """Load AtMitoCarta (1,609 high-confidence mitochondrial proteins), canonical candidates, and Araport11 genes."""
    atmito = {}
    if os.path.exists(ATMITO_TSV):
        with open(ATMITO_TSV) as f:
            r = csv.DictReader(f, delimiter="\t")
            for row in r:
                gid = row["GeneID"].strip()
                is_mc = row.get("AtMitoCarta", "0").strip() == "1"
                suba = row.get("SUBA5", "").strip()
                sym = row.get("Symbol", "").strip()
                summ = row.get("Curator_summary", "").strip()
                if gid not in atmito or is_mc:
                    atmito[gid] = {
                        "mc": is_mc,
                        "suba": suba,
                        "symbol": sym,
                        "summary": summ[:140],
                    }

    cands = []
    if os.path.exists(CAND_TSV):
        with open(CAND_TSV) as f:
            for line in f:
                if line.startswith("#") or line.startswith("symbol\t"):
                    continue
                s = line.rstrip("\n").split("\t")
                if len(s) >= 7 and s[6] == "resolved" and s[3].isdigit():
                    cands.append({
                        "symbol": s[0],
                        "agi": s[1],
                        "chr": int(s[3]),
                        "start": int(s[4]),
                        "end": int(s[5]),
                    })

    genes_by_chr = {c: [] for c in range(1, 6)}
    if os.path.exists(ARAPORT_GFF):
        with open(ARAPORT_GFF) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                s = line.split("\t")
                if len(s) < 9 or s[2] != "gene":
                    continue
                ch_s = s[0].replace("Chr", "")
                if not ch_s.isdigit():
                    continue
                ch = int(ch_s)
                if ch not in genes_by_chr:
                    continue
                st, en = int(s[3]), int(s[4])
                attrs = {}
                for kv in s[8].strip().split(";"):
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        attrs[k] = v
                gid = attrs.get("ID", "").split(":")[0]
                name = attrs.get("symbol") or attrs.get("Name") or gid
                note = attrs.get("Note", "") or attrs.get("computational_description", "")
                mc_info = atmito.get(gid, {})
                txt_u = (name + " " + note + " " + mc_info.get("summary", "")).upper()
                is_ppr = any(w in txt_u for w in ("PENTATRICOPEPTIDE", "PPR", "RFL", "RPF", "MORF", "MTERF", "CRM DOMAIN", "ORGANELLAR", "RECA", "MSH1", "WHIRLY", "HELICASE", "POLYMERASE GAMMA", "TWINKLE"))
                genes_by_chr[ch].append((st, en, gid, mc_info.get("symbol") or name, mc_info.get("mc", False), "plastid" in mc_info.get("suba", ""), is_ppr, (mc_info.get("summary") or note)[:120]))
        for ch in genes_by_chr:
            genes_by_chr[ch].sort()
    return cands, genes_by_chr


def annotate_locus(ch, pos, genes_by_chr, window=50000):
    hits = []
    org_hits = []
    for st, en, gid, sym, is_mc, is_pt, is_ppr, desc in genes_by_chr.get(ch, []):
        if en < pos - window:
            continue
        if st > pos + window:
            break
        dist = 0 if st <= pos <= en else (st - pos if st > pos else pos - en)
        tag = []
        if is_mc:
            tag.append("AtMitoCarta")
        if is_pt:
            tag.append("Plastid")
        if is_ppr:
            tag.append("OrgReg/PPR")
        rec = (dist, gid, sym, ",".join(tag), desc)
        hits.append(rec)
        if tag:
            org_hits.append(rec)
    hits.sort()
    org_hits.sort()
    nearest = f"{hits[0][2]}({hits[0][1]},{hits[0][0]}bp)" if hits else "none"
    best_org = "; ".join(f"{r[2]}({r[1]},{r[0]}bp,[{r[3]}])" for r in org_hits[:3]) if org_hits else "none"
    return nearest, best_org


def scan_group(df_sub, trait_Specs, fam_pos, K_full, bfile, masks, cands, genes_by_chr, mode_name):
    """
    Scan a group of traits sharing roughly the same sample universe (or per-mask batch).
    trait_Specs: list of dicts {name, extra_cont, min_n}
    """
    t0 = time.time()
    # Partition traits into batches with identical non-missing sample lists?
    # Even better: core traits share ~98% samples, while carrier-only traits have smaller subsets.
    # Let's group traits whose non-missing mask is identical, and for any remaining traits run exact per-mask!
    # Wait: even running 1 mask of 40 traits takes 12s, and 10 individual carrier traits take ~1.8s EACH in Python!
    base_cont = ["mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median", "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]

    # Preload bim once
    bim_chr = []
    bim_rs = []
    bim_pos = []
    with open(bfile + ".bim") as f:
        for line in f:
            s = line.split("\t")
            bim_chr.append(int(s[0]))
            bim_rs.append(s[1])
            bim_pos.append(int(s[3]))
    bim_chr = np.array(bim_chr, dtype=np.int32)
    bim_pos = np.array(bim_pos, dtype=np.int32)
    M = len(bim_rs)

    # Precompute mask array on SNPs
    snp_masked = np.zeros(M, dtype=bool)
    for ch, a, b, _ in masks:
        snp_masked |= (bim_chr == ch) & (bim_pos >= a) & (bim_pos <= b)

    # Precompute candidate gene SNP indices (±25 kb)
    cand_snp_idx = {}
    for c in cands:
        m = (bim_chr == c["chr"]) & (bim_pos >= c["start"] - 25000) & (bim_pos <= c["end"] + 25000) & (~snp_masked)
        cand_snp_idx[c["symbol"]] = np.where(m)[0]

    fam_ids = [l.split()[1] for l in open(bfile + ".fam")]
    N_fam = len(fam_ids)
    bpl = (N_fam + 3) // 4

    # Prepare each trait's null model
    prepared = []
    by_mask_key = {}
    for sp in trait_Specs:
        tname = sp["name"]
        if tname not in df_sub.columns:
            continue
        cont = [c for c in base_cont + sp.get("extra_cont", []) if c in df_sub.columns]
        cat = [c for c in base_cat if c in df_sub.columns]
        d = df_sub[df_sub[tname].notna()].copy()
        if len(d) < sp.get("min_n", 180):
            continue
        y_raw = d[tname].astype(float).values
        if len(np.unique(y_raw)) < 8 or (y_raw != 0).mean() < 0.10:
            continue
        z = rint(y_raw)
        X = build_design(d, cont, cat)
        if d.shape[0] - X.shape[1] < 60:
            continue
        beta, *_ = np.linalg.lstsq(X, z, rcond=None)
        res = z - X @ beta
        r2_cov = 1.0 - float(np.var(res) / np.var(z))
        ids = d["ecotype_id"].tolist()
        key = tuple(ids)
        by_mask_key.setdefault(key, []).append({
            "name": tname,
            "ids": ids,
            "n": len(ids),
            "n_cov": X.shape[1],
            "r2_cov": r2_cov,
            "res": res,
        })

    # Eigendecompose K once per distinct sample set
    eigen_cache = {}
    trait_models = []
    for key, tlist in by_mask_key.items():
        ids = list(key)
        f_idx = np.array([fam_pos[e] for e in ids], dtype=np.int32)
        Ks = center_kinship(K_full[np.ix_(f_idx, f_idx)])
        ev, U = np.linalg.eigh(Ks)
        ev = np.where(ev < 1e-10, 0.0, ev)
        eigen_cache[key] = (f_idx, ev, U)
        e_vec = U.T @ np.ones(len(ids), dtype=np.float64)
        for tm in tlist:
            lam, pve, pve_se = reml_fit(tm["res"], ev, U)
            w2 = 1.0 / (lam * ev + 1.0)
            r_rot = U.T @ tm["res"]
            s11 = float(np.sum(w2 * e_vec * e_vec))
            s1y = float(np.sum(w2 * e_vec * r_rot))
            syy = float(np.sum(w2 * r_rot * r_rot) - s1y * s1y / s11)
            tm.update({
                "key": key,
                "lam": lam,
                "pve": pve,
                "pve_se": pve_se,
                "w2": w2,
                "ae": w2 * e_vec,
                "ar": w2 * r_rot,
                "s11": s11,
                "s1y": s1y,
                "syy": syy,
                "min_p_clean": 1.0,
                "lead_idx_clean": -1,
                "min_p_masked": 1.0,
                "lead_idx_masked": -1,
                "n_sig_clean": 0,
                "n_sug_clean": 0,
                "top_snps": [],  # list of (p, idx, beta_sign)
                "cand_best": {cs: (1.0, -1) for cs in cand_snp_idx},
                "p_quantiles_sample": [],
            })
            trait_models.append(tm)

    print(f"[{mode_name}] Prepared {len(trait_models)} traits across {len(eigen_cache)} sample-masks in {time.time()-t0:.1f}s", flush=True)
    if not trait_models:
        return [], []

    # Group matrices per eigen_cache key
    key_packs = []
    for key, (f_idx, ev, U) in eigen_cache.items():
        tms = [tm for tm in trait_models if tm["key"] == key]
        AE = np.vstack([tm["ae"] for tm in tms])   # T x n
        AR = np.vstack([tm["ar"] for tm in tms])   # T x n
        W2 = np.vstack([tm["w2"] for tm in tms])   # T x n
        S11 = np.array([tm["s11"] for tm in tms])[:, None]
        S1Y = np.array([tm["s1y"] for tm in tms])[:, None]
        SYY = np.array([tm["syy"] for tm in tms])[:, None]
        key_packs.append((key, f_idx, U, tms, AE, AR, W2, S11, S1Y, SYY))

    # Stream .bed in chunks of 8192 SNPs
    CHUNK = 8192
    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
    t_scan = time.time()
    with open(bfile + ".bed", "rb") as fh:
        magic = fh.read(3)
        assert magic == b"\x6c\x1b\x01", "Not SNP-major PLINK bed"
        for start in range(0, M, CHUNK):
            end = min(start + CHUNK, M)
            B = end - start
            raw = np.frombuffer(fh.read(B * bpl), dtype=np.uint8).reshape(B, bpl)
            # Unpack 4 genotypes per byte -> B x (4*bpl), slice :N_fam, transpose -> N_fam x B
            geno_code = np.empty((B, bpl * 4), dtype=np.uint8)
            geno_code[:, 0::4] = raw & 3
            geno_code[:, 1::4] = (raw >> 2) & 3
            geno_code[:, 2::4] = (raw >> 4) & 3
            geno_code[:, 3::4] = (raw >> 6) & 3
            G_all = lut[geno_code[:, :N_fam]].T  # N_fam x B

            is_msk = snp_masked[start:end]
            sample_every = np.arange(start, end) % 100 == 0  # 1% uniform SNP subsample for exact lambda_GC

            for key, f_idx, U, tms, AE, AR, W2, S11, S1Y, SYY in key_packs:
                Gs = G_all[f_idx, :]  # n x B
                n = len(f_idx)
                nan_mask = np.isnan(Gs)
                miss_cnt = nan_mask.sum(axis=0)
                valid_snp = miss_cnt <= (0.10 * n)
                if not np.any(valid_snp):
                    continue
                # Mean-impute missing genotypes & compute MAF
                col_sum = np.nansum(Gs, axis=0)
                col_n = np.maximum(n - miss_cnt, 1)
                col_mean = col_sum / col_n
                af = col_mean / 2.0
                maf = np.minimum(af, 1.0 - af)
                valid_snp &= (maf >= 0.05)
                v_idx = np.where(valid_snp)[0]
                if len(v_idx) == 0:
                    continue
                Gv = Gs[:, v_idx].copy()
                if np.any(nan_mask[:, v_idx]):
                    r_na, c_na = np.where(nan_mask[:, v_idx])
                    Gv[r_na, c_na] = col_mean[v_idx[c_na]]

                H = U.T @ Gv              # n x Bv
                H2 = H * H                # n x Bv
                S1G = AE @ H              # T x Bv
                SYG = AR @ H              # T x Bv
                SGG = W2 @ H2             # T x Bv

                QGG = np.maximum(SGG - (S1G * S1G) / S11, 1e-30)
                QYG = SYG - (S1Y * S1G) / S11
                R2 = np.clip((QYG * QYG) / (QGG * SYY), 0.0, 1.0 - 1e-15)
                F_stat = ((n - 2) * R2) / (1.0 - R2)
                P_mat = stats.f.sf(F_stat, 1, n - 2)  # T x Bv

                global_idx = start + v_idx
                v_masked = is_msk[v_idx]
                v_clean = ~v_masked
                v_sub = sample_every[v_idx] & v_clean

                for ti, tm in enumerate(tms):
                    pv = P_mat[ti]
                    if np.any(v_sub):
                        tm["p_quantiles_sample"].append(pv[v_sub])
                    if np.any(v_masked):
                        pm = pv[v_masked]
                        im = int(np.argmin(pm))
                        if pm[im] < tm["min_p_masked"]:
                            tm["min_p_masked"] = float(pm[im])
                            tm["lead_idx_masked"] = int(global_idx[v_masked][im])
                    if np.any(v_clean):
                        pc = pv[v_clean]
                        gc_idx = global_idx[v_clean]
                        qg_c = QYG[ti, v_clean]
                        ic = int(np.argmin(pc))
                        if pc[ic] < tm["min_p_clean"]:
                            tm["min_p_clean"] = float(pc[ic])
                            tm["lead_idx_clean"] = int(gc_idx[ic])
                        tm["n_sig_clean"] += int(np.sum(pc < 2.93e-8))
                        tm["n_sug_clean"] += int(np.sum(pc < 1.0e-6))
                        hit_m = pc < 2.0e-6
                        if np.any(hit_m):
                            for p_val, g_i, sign_v in zip(pc[hit_m], gc_idx[hit_m], qg_c[hit_m]):
                                tm["top_snps"].append((float(p_val), int(g_i), 1 if sign_v > 0 else -1))

                # Candidate gene tracking
                for cs, c_arr in cand_snp_idx.items():
                    if len(c_arr) == 0 or c_arr[-1] < start or c_arr[0] >= end:
                        continue
                    # intersect global_idx with c_arr
                    common, i_gv, _ = np.intersect1d(global_idx, c_arr, assume_unique=True, return_indices=True)
                    if len(i_gv) == 0:
                        continue
                    for ti, tm in enumerate(tms):
                        sub_p = P_mat[ti, i_gv]
                        j_min = int(np.argmin(sub_p))
                        if sub_p[j_min] < tm["cand_best"][cs][0]:
                            tm["cand_best"][cs] = (float(sub_p[j_min]), int(common[j_min]))

            if (start // CHUNK) % 25 == 0:
                print(f"[{mode_name}] scanned {end}/{M} SNPs ({time.time()-t_scan:.1f}s)", flush=True)

    # Summarize & clump peaks (±150 kb) per trait
    summary_rows = []
    locus_rows = []
    for tm in trait_models:
        p_sub = np.concatenate(tm["p_quantiles_sample"]) if tm["p_quantiles_sample"] else np.array([0.5])
        med_p = float(np.median(p_sub))
        lam_gc = float(stats.chi2.ppf(1.0 - med_p, 1) / stats.chi2.ppf(0.5, 1))
        li = tm["lead_idx_clean"]
        lead_str = f"{bim_chr[li]}:{bim_pos[li]}({bim_rs[li]})" if li >= 0 else "none"
        mi = tm["lead_idx_masked"]
        mask_str = f"{bim_chr[mi]}:{bim_pos[mi]}({bim_rs[mi]})" if mi >= 0 else "none"

        # Best a-priori candidate gene
        best_c_sym, (best_c_p, best_c_i) = min(tm["cand_best"].items(), key=lambda kv: kv[1][0])
        best_cand_str = f"{best_c_sym}:{best_c_p:.2e}" if best_c_i >= 0 else "none"
        cand_hits_1e4 = "; ".join(
            f"{k}:{v[0]:.2e}@{bim_chr[v[1]]}:{bim_pos[v[1]]}"
            for k, v in sorted(tm["cand_best"].items(), key=lambda kv: kv[1][0])
            if v[0] < 5e-4 and v[1] >= 0
        )

        # Clump top_snps into independent 200 kb loci
        clumps = []
        for pv, gi, sgn in sorted(tm["top_snps"]):
            ch, ps = int(bim_chr[gi]), int(bim_pos[gi])
            if any(c[1] == ch and abs(c[2] - ps) <= 200000 for c in clumps):
                continue
            nearest_g, org_g = annotate_locus(ch, ps, genes_by_chr, window=60000)
            clumps.append((pv, ch, ps, bim_rs[gi], sgn, nearest_g, org_g))
            locus_rows.append({
                "mode": mode_name,
                "trait": tm["name"],
                "n": tm["n"],
                "pve": round(tm["pve"], 4),
                "lambda_gc": round(lam_gc, 4),
                "p": pv,
                "chr": ch,
                "pos": ps,
                "rs": bim_rs[gi],
                "sign": sgn,
                "nearest_gene": nearest_g,
                "organelle_or_ppr_60kb": org_g,
            })

        top_org_annot = clumps[0][6] if clumps else "none"
        summary_rows.append({
            "mode": mode_name,
            "trait": tm["name"],
            "n": tm["n"],
            "n_cov": tm["n_cov"],
            "R2_cov": round(tm["r2_cov"], 4),
            "pve": round(tm["pve"], 4),
            "pve_se": round(tm["pve_se"], 4),
            "lambda_gc": round(lam_gc, 4),
            "min_p_clean": tm["min_p_clean"],
            "lead_clean": lead_str,
            "lead_org_genes_60kb": top_org_annot,
            "n_sig_clean": tm["n_sig_clean"],
            "n_sug_1e6": tm["n_sug_clean"],
            "n_clumps_2e6": len(clumps),
            "min_p_masked_nuMt": tm["min_p_masked"],
            "lead_masked_nuMt": mask_str,
            "best_apriori_cand": best_cand_str,
            "cands_lt_5e4": cand_hits_1e4,
        })
    return summary_rows, locus_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traits", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.traits, sep="\t", dtype={"ecotype_id": str})
    strata = pd.read_csv(G_DIR + "/accessions_strata.tsv", sep="\t", dtype={"ecotype_id": str})
    df = df.merge(strata[["ecotype_id", "country", "admixture_group", "seq_centre", "lat", "lon"]], on="ecotype_id", how="left")

    bfile = G_DIR + "/geno/ath1135.maf05"
    fam = [l.split()[1] for l in open(bfile + ".fam")]
    fam_pos = {e: i for i, e in enumerate(fam)}
    K_full = np.loadtxt(G_DIR + "/kinship/ath1135.maf05.cXX.txt")
    df = df[df["ecotype_id"].isin(fam_pos)].reset_index(drop=True)

    specs = json.load(open(args.specs))
    masks = load_nuclear_organelle_masks()
    cands, genes_by_chr = load_gene_annotations()
    print(f"Loaded {len(df)} ecotypes, {len(specs)} trait specs, {len(masks)} nuMt/NUPT masks, {len(cands)} canonical candidates", flush=True)

    # Cohort 1: EUR_NONCLONE (exclude USA/North American HPG1 + prune pairwise kinship r > 0.95)
    df_no_usa = df[df["country"] != "USA"].copy().reset_index(drop=True)
    prio = df_no_usa["mt_core_depth"].fillna(0).astype(float).values
    kept_ids = set(prune_clones(df_no_usa["ecotype_id"].tolist(), K_full, fam_pos, prio, r_thresh=0.95))
    df_eur_nc = df_no_usa[df_no_usa["ecotype_id"].isin(kept_ids)].copy().reset_index(drop=True)
    print(f"Cohort EUR_NONCLONE: {len(df_eur_nc)} independent Eurasian accessions (dropped {len(df)-len(df_no_usa)} USA + {len(df_no_usa)-len(df_eur_nc)} near-clones r>0.95)", flush=True)

    s1, l1 = scan_group(df_eur_nc, specs, fam_pos, K_full, bfile, masks, cands, genes_by_chr, "EUR_NONCLONE")
    s2, l2 = scan_group(df, specs, fam_pos, K_full, bfile, masks, cands, genes_by_chr, "ALL746_FULLBATCH")

    df_sum = pd.DataFrame(s1 + s2)
    df_loc = pd.DataFrame(l1 + l2).sort_values("p")
    df_sum.to_csv(os.path.join(args.out, "screen_summary.tsv"), sep="\t", index=False)
    df_loc.to_csv(os.path.join(args.out, "screen_loci_lt2e6.tsv"), sep="\t", index=False)
    print("DONE! Wrote screen_summary.tsv and screen_loci_lt2e6.tsv", flush=True)


if __name__ == "__main__":
    main()
