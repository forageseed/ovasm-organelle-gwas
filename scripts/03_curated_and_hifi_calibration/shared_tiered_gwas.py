#!/usr/bin/env python3
"""
Shared exact REML Joint-GLS GWAS engine with tiered clumped reporting
(-log10 P >= 5, >= 4, >= 3) and a priori maintenance candidate lookup.
"""
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

NUC_V2 = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/analysis/struct-traits/nuc-org-v2"
sys.path.insert(0, NUC_V2)

from nuc_org_v2_fast_gwas import (
    rint, build_design, center_kinship, prune_clones,
    load_nuclear_organelle_masks, load_gene_annotations, annotate_locus,
)
from exact_joint_gls_scan import exact_joint_reml


def load_augmented_cands_and_genes():
    cands, genes_by_chr = load_gene_annotations()
    has_osb2 = any(c["symbol"] == "OSB2" for c in cands)
    if not has_osb2:
        for st, en, gid, sym, is_mc, is_pt, is_ppr, desc in genes_by_chr.get(4, []):
            if gid == "AT4G20010":
                cands.append({
                    "symbol": "OSB2",
                    "agi": "AT4G20010",
                    "chr": 4,
                    "start": st,
                    "end": en,
                })
                break
    return cands, genes_by_chr


def load_bim_and_masks(bfile, masks):
    bim_ch, bim_pos, bim_id = [], [], []
    with open(bfile + ".bim") as f:
        for line in f:
            s = line.split()
            bim_ch.append(int(s[0]))
            bim_pos.append(int(s[3]))
            bim_id.append(s[1])
    bim_ch = np.array(bim_ch, dtype=np.int32)
    bim_pos = np.array(bim_pos, dtype=np.int32)
    bim_id = np.array(bim_id, dtype=object)

    snp_masked = np.zeros(len(bim_ch), dtype=bool)
    for ch, a, b, _ in masks:
        snp_masked |= (bim_ch == ch) & (bim_pos >= a) & (bim_pos <= b)
    return bim_ch, bim_pos, bim_id, snp_masked


def clump_hits(snps_rows, bim_ch, bim_pos, bim_id, genes_by_chr, cands, clump_bp=250000):
    """
    Greedy positional clumping across clean SNPs with -log10 P >= 3.0.
    snps_rows: list of (pv, g_idx, sign, af)
    Returns list of clump dicts sorted by best P ascending.
    """
    if not snps_rows:
        return []
    snps_rows.sort(key=lambda x: x[0])
    taken = np.zeros(len(snps_rows), dtype=bool)
    clumps = []
    idxs = np.array([x[1] for x in snps_rows], dtype=np.int64)
    chs = bim_ch[idxs]
    poss = bim_pos[idxs]
    pvs = np.array([x[0] for x in snps_rows], dtype=np.float64)

    for i in range(len(snps_rows)):
        if taken[i]:
            continue
        pv, gi, sgn, af = snps_rows[i]
        ch = int(chs[i])
        pos = int(poss[i])
        in_win = (chs == ch) & (np.abs(poss - pos) <= clump_bp)
        supporters = int(np.sum(in_win & (~taken)))
        n_ge4 = int(np.sum(in_win & (~taken) & (pvs <= 1e-4)))
        n_ge5 = int(np.sum(in_win & (~taken) & (pvs <= 1e-5)))
        taken |= in_win

        mlog10p = -math.log10(max(pv, 1e-300))
        tier = "ge5" if mlog10p >= 5.0 else ("ge4" if mlog10p >= 4.0 else "ge3")
        nearest_g, org_g = annotate_locus(ch, pos, genes_by_chr, window=50000)
        cand_hits = []
        for c in cands:
            if c["chr"] == ch and (c["start"] - 25000) <= pos <= (c["end"] + 25000):
                cand_hits.append(f"{c['symbol']}({c['agi'] or 'cluster'})")
        clumps.append({
            "tier": tier,
            "lead_snp": str(bim_id[gi]),
            "chr": ch,
            "pos": pos,
            "p": float(pv),
            "mlog10p": round(mlog10p, 4),
            "effect_sign": int(sgn),
            "af": round(float(af), 4),
            "n_snps_in_clump_ge3": supporters,
            "n_snps_in_clump_ge4": n_ge4,
            "n_snps_in_clump_ge5": n_ge5,
            "nearest_gene_50kb": nearest_g,
            "org_genes_50kb": org_g,
            "apriori_cand_25kb": ";".join(cand_hits) if cand_hits else "none",
        })
    return clumps


def run_tiered_lmm_scan(
    df,
    trait_specs,
    base_cont,
    base_cat,
    fam,
    fam_pos,
    K_full,
    bfile,
    masks,
    cands,
    genes_by_chr,
    out_prefix,
    maf_min=0.05,
    miss_max=0.10,
    min_n=200,
    clump_bp=250000,
    target_snps=None,
    thin_mod=20,
):
    """
    Vectorized exact REML Joint-GLS scan reporting tiered hits (-log10 P >= 5, 4, 3).
    trait_specs: list of (trait_name, extra_cont_cols, use_rint)
    target_snps: optional list of BIM SNP IDs for replication lookup.
    """
    t0 = time.time()
    bim_ch, bim_pos, bim_id, snp_masked = load_bim_and_masks(bfile, masks)
    M = len(bim_id)

    cand_snp_idx = {}
    cand_meta = {}
    for c in cands:
        key = c["symbol"] if not c["agi"] else f"{c['symbol']}_{c['agi']}"
        cand_meta[key] = c
        arr = np.where(
            (~snp_masked)
            & (bim_ch == c["chr"])
            & (bim_pos >= c["start"] - 25000)
            & (bim_pos <= c["end"] + 25000)
        )[0]
        cand_snp_idx[key] = arr

    target_idx = {}
    if target_snps:
        id_to_idx = {str(s): i for i, s in enumerate(bim_id)}
        for rs in target_snps:
            if rs in id_to_idx:
                target_idx[rs] = id_to_idx[rs]

    u_cache = {}
    models = []
    avail_base_cont = [c for c in base_cont if c in df.columns]
    avail_base_cat = [c for c in base_cat if c in df.columns]

    for tname, extra_cont, use_rint in trait_specs:
        if tname not in df.columns:
            print(f"SKIP {tname}: missing column", flush=True)
            continue
        extra = [c for c in (extra_cont or []) if c in df.columns]
        req = ["ecotype_id", tname] + avail_base_cont + extra
        sub = df.dropna(subset=req).copy().reset_index(drop=True)
        if len(sub) < min_n:
            print(f"SKIP {tname}: n={len(sub)} < {min_n}", flush=True)
            continue
        raw_y = sub[tname].astype(float).values
        n_uniq = len(np.unique(raw_y))
        if np.std(raw_y) < 1e-8 or n_uniq < 5:
            print(f"SKIP {tname}: low variance/unique (std={np.std(raw_y):.3g}, uniq={n_uniq})", flush=True)
            continue
        y = rint(raw_y) if (use_rint and n_uniq >= 8) else (raw_y - np.mean(raw_y)) / max(np.std(raw_y), 1e-12)
        X = build_design(sub, avail_base_cont + extra, avail_base_cat)
        if len(sub) - X.shape[1] < 20:
            print(f"SKIP {tname}: dof={len(sub) - X.shape[1]} < 20", flush=True)
            continue

        ids = tuple(sub["ecotype_id"].tolist())
        f_idx = np.array([fam_pos[e] for e in ids], dtype=np.int64)
        K_sub = K_full[np.ix_(f_idx, f_idx)]
        try:
            lam, pve, y_unit, Q, w_vec, ev, U, dof = exact_joint_reml(y, X, K_sub)
        except Exception as exc:
            print(f"ERROR null REML {tname}: {exc}", flush=True)
            continue
        if ids not in u_cache:
            u_cache[ids] = (f_idx, U)

        models.append({
            "trait": tname,
            "n": len(ids),
            "p_cov": int(X.shape[1]),
            "ids": ids,
            "lam": float(lam),
            "pve": float(pve),
            "y_unit": y_unit,
            "Q": Q,
            "w": w_vec,
            "dof": int(dof),
            "n_tested": 0,
            "min_p": 1.0,
            "lead_idx": -1,
            "lead_af": np.nan,
            "lead_sign": 0,
            "n_snps_ge5": 0,
            "n_snps_ge4": 0,
            "n_snps_ge3": 0,
            "hits_ge3": [],
            "f_sub": [],
            "cand_best": {ck: [1.0, -1, 0, np.nan] for ck in cand_snp_idx},
            "cand_ge3_cnt": {ck: 0 for ck in cand_snp_idx},
            "target_res": {},
        })
        print(f"Null fit {tname:36s}: n={len(ids):3d}, p_cov={X.shape[1]:2d}, lam={lam:.3g}, PVE={pve:.4f}", flush=True)

    if not models:
        raise RuntimeError("No valid models prepared for GWAS scan.")

    N_fam = len(fam)
    bpl = (N_fam + 3) // 4
    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
    CHUNK = 8192

    by_ids = {}
    for m in models:
        by_ids.setdefault(m["ids"], []).append(m)

    target_pos_set = set(target_idx.values())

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
            sub_flag = ((np.arange(start, end) % thin_mod) == 0) & (~is_msk)

            for ids, mlist in by_ids.items():
                f_idx, U = u_cache[ids]
                Gs = G_all[f_idx, :]
                n = len(f_idx)
                nan_m = np.isnan(Gs)
                miss = nan_m.sum(axis=0)
                ok = miss <= (miss_max * n)
                if not np.any(ok):
                    continue
                csum = np.nansum(Gs, axis=0)
                cmean = csum / np.maximum(n - miss, 1)
                af = cmean / 2.0
                ok &= (np.minimum(af, 1.0 - af) >= maf_min)
                v_idx = np.where(ok)[0]
                if len(v_idx) == 0:
                    continue
                Gv = Gs[:, v_idx].copy()
                if np.any(nan_m[:, v_idx]):
                    rn, cn = np.where(nan_m[:, v_idx])
                    Gv[rn, cn] = cmean[v_idx[cn]]

                H = U.T @ Gv
                g_idx = start + v_idx
                v_clean = ~is_msk[v_idx]
                v_sub = sub_flag[v_idx]
                v_af = af[v_idx]

                for m in mlist:
                    Gw = H * m["w"][:, None]
                    QtG = m["Q"].T @ Gw
                    G_perp_norm2 = np.maximum(np.sum(Gw * Gw, axis=0) - np.sum(QtG * QtG, axis=0), 1e-30)
                    cross = m["y_unit"] @ Gw
                    r2 = np.clip((cross * cross) / G_perp_norm2, 0.0, 1.0 - 1e-15)
                    F = m["dof"] * r2 / (1.0 - r2)
                    pv = stats.f.sf(F, 1, m["dof"])

                    if np.any(v_sub):
                        m["f_sub"].append(F[v_sub])

                    if np.any(v_clean):
                        pc = pv[v_clean]
                        gi = g_idx[v_clean]
                        cr_c = cross[v_clean]
                        af_c = v_af[v_clean]
                        m["n_tested"] += int(len(pc))

                        ic = int(np.argmin(pc))
                        if pc[ic] < m["min_p"]:
                            m["min_p"] = float(pc[ic])
                            m["lead_idx"] = int(gi[ic])
                            m["lead_af"] = float(af_c[ic])
                            m["lead_sign"] = 1 if cr_c[ic] > 0 else -1

                        m["n_snps_ge5"] += int(np.sum(pc <= 1e-5))
                        m["n_snps_ge4"] += int(np.sum(pc <= 1e-4))
                        hm = pc <= 1e-3
                        n3 = int(np.sum(hm))
                        m["n_snps_ge3"] += n3
                        if n3 and len(m["hits_ge3"]) < 120000:
                            for p_v, g_i, c_v, a_v in zip(pc[hm], gi[hm], cr_c[hm], af_c[hm]):
                                m["hits_ge3"].append((float(p_v), int(g_i), 1 if c_v > 0 else -1, float(a_v)))

                    for ck, c_arr in cand_snp_idx.items():
                        if len(c_arr) == 0 or c_arr[-1] < start or c_arr[0] >= end:
                            continue
                        common, i_gv, _ = np.intersect1d(g_idx, c_arr, assume_unique=True, return_indices=True)
                        if len(i_gv):
                            sp = pv[i_gv]
                            sc = cross[i_gv]
                            sa = v_af[i_gv]
                            m["cand_ge3_cnt"][ck] += int(np.sum(sp <= 1e-3))
                            jm = int(np.argmin(sp))
                            if sp[jm] < m["cand_best"][ck][0]:
                                m["cand_best"][ck] = [float(sp[jm]), int(common[jm]), 1 if sc[jm] > 0 else -1, float(sa[jm])]

                    if target_pos_set and g_idx[-1] >= min(target_pos_set) and g_idx[0] <= max(target_pos_set):
                        for rs, tidx in target_idx.items():
                            if start <= tidx < end:
                                hit = np.where(g_idx == tidx)[0]
                                if len(hit):
                                    j = int(hit[0])
                                    m["target_res"][rs] = (float(pv[j]), 1 if cross[j] > 0 else -1, float(v_af[j]))

            if (start // CHUNK) % 40 == 0:
                print(f"  chunk {end}/{M} ({100.0*end/M:.0f}%) elapsed {time.time()-t0:.1f}s", flush=True)

    summary_rows = []
    clump_rows = []
    cand_rows = []
    repl_rows = []

    for m in models:
        f_sub = np.concatenate(m["f_sub"]) if m["f_sub"] else np.array([1.0])
        lam_gc = float(np.median(f_sub) / stats.f.ppf(0.5, 1, m["dof"]))

        clumps = clump_hits(m["hits_ge3"], bim_ch, bim_pos, bim_id, genes_by_chr, cands, clump_bp=clump_bp)
        n_c5 = sum(1 for c in clumps if c["mlog10p"] >= 5.0)
        n_c4 = sum(1 for c in clumps if c["mlog10p"] >= 4.0)
        n_c3 = len(clumps)

        li = m["lead_idx"]
        if li >= 0:
            lch, lpos, lrs = int(bim_ch[li]), int(bim_pos[li]), str(bim_id[li])
            lng, log = annotate_locus(lch, lpos, genes_by_chr, window=50000)
        else:
            lch, lpos, lrs, lng, log = 0, 0, "none", "none", "none"

        cand_ge3_list = []
        for ck, (cp, cgi, csgn, caf) in m["cand_best"].items():
            ml = -math.log10(max(cp, 1e-300))
            if ml >= 3.0 and cgi >= 0:
                cm = cand_meta[ck]
                cand_ge3_list.append(f"{cm['symbol']}({ml:.2f})")
                cand_rows.append({
                    "trait": m["trait"],
                    "n": m["n"],
                    "symbol": cm["symbol"],
                    "agi": cm["agi"],
                    "cand_chr": cm["chr"],
                    "cand_start": cm["start"],
                    "cand_end": cm["end"],
                    "best_snp": str(bim_id[cgi]),
                    "best_pos": int(bim_pos[cgi]),
                    "p": cp,
                    "mlog10p": round(ml, 4),
                    "effect_sign": int(csgn),
                    "af": round(caf, 4),
                    "n_snps_ge3": m["cand_ge3_cnt"][ck],
                })

        summary_rows.append({
            "trait": m["trait"],
            "n": m["n"],
            "p_cov": m["p_cov"],
            "n_snps_tested": m["n_tested"],
            "reml_lam": round(m["lam"], 4),
            "reml_pve": round(m["pve"], 4),
            "lambda_gc": round(lam_gc, 4),
            "min_p": m["min_p"],
            "max_mlog10p": round(-math.log10(max(m["min_p"], 1e-300)), 4),
            "lead_snp": lrs,
            "lead_chr": lch,
            "lead_pos": lpos,
            "lead_af": round(m["lead_af"], 4) if not math.isnan(m["lead_af"]) else "",
            "lead_sign": m["lead_sign"],
            "lead_nearest_gene_50kb": lng,
            "lead_org_genes_50kb": log,
            "n_clumps_ge5": n_c5,
            "n_clumps_ge4": n_c4,
            "n_clumps_ge3": n_c3,
            "n_snps_ge5": m["n_snps_ge5"],
            "n_snps_ge4": m["n_snps_ge4"],
            "n_snps_ge3": m["n_snps_ge3"],
            "apriori_candidates_ge3": "; ".join(sorted(cand_ge3_list, key=lambda s: -float(s.split("(")[1][:-1]))) if cand_ge3_list else "none",
        })

        kept_ge3_other = 0
        for c in clumps:
            keep = False
            if c["mlog10p"] >= 4.0:
                keep = True
            elif c["org_genes_50kb"] != "none" or c["apriori_cand_25kb"] != "none":
                keep = True
            elif kept_ge3_other < 15:
                keep = True
                kept_ge3_other += 1
            if keep:
                row = {"trait": m["trait"], "n": m["n"], "lambda_gc": round(lam_gc, 4)}
                row.update(c)
                clump_rows.append(row)

        if target_snps:
            for rs in target_snps:
                if rs in m["target_res"]:
                    pv, sgn, afv = m["target_res"][rs]
                    ml = -math.log10(max(pv, 1e-300))
                    repl_rows.append({
                        "trait": m["trait"],
                        "n": m["n"],
                        "target_snp": rs,
                        "p": pv,
                        "mlog10p": round(ml, 4),
                        "effect_sign": sgn,
                        "af": round(afv, 4),
                    })

    pd.DataFrame(summary_rows).to_csv(out_prefix + "_summary.tsv", sep="\t", index=False)
    pd.DataFrame(clump_rows).to_csv(out_prefix + "_tiered_clumps.tsv", sep="\t", index=False)
    if cand_rows:
        pd.DataFrame(cand_rows).sort_values(["mlog10p", "trait"], ascending=[False, True]).to_csv(
            out_prefix + "_apriori_candidates_ge3.tsv", sep="\t", index=False
        )
    else:
        pd.DataFrame(columns=["trait", "n", "symbol", "agi", "cand_chr", "cand_start", "cand_end", "best_snp", "best_pos", "p", "mlog10p", "effect_sign", "af", "n_snps_ge3"]).to_csv(
            out_prefix + "_apriori_candidates_ge3.tsv", sep="\t", index=False
        )
    if target_snps:
        pd.DataFrame(repl_rows).to_csv(out_prefix + "_replication_1001g_leads.tsv", sep="\t", index=False)

    print(f"DONE scan -> {out_prefix}_*.tsv in {time.time()-t0:.1f}s", flush=True)
    return summary_rows
