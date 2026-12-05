#!/usr/bin/env python3
"""
Export publication-grade Manhattan + QQ + Genotype Boxplot figures (PDF, SVG, PNG)
and source-data TSV tables (plus genome-wide Joint-GLS .assoc.tsv.gz & GEMMA cross-check)
for 1001G Pan-Graph Nuclear-Organelle GWAS v2 (nuc-org-v2).
"""
import gzip
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

A = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001"
G_DIR = A + "/gwas"
D_DIR = A + "/analysis/struct-traits/nuc-org-v2"
V1_DIR = G_DIR + "/results/pan-traits-v1"
R_DIR = G_DIR + "/results/nuc-org-v2"
OUT_DIR = R_DIR + "/paper_ready"
GEMMA = "/home/jiazc/data24t/work-live/mamba/envs/gwas-ath/bin/gemma"

sys.path.insert(0, D_DIR)
from nuc_org_v2_fast_gwas import (
    rint, build_design, center_kinship, prune_clones,
    load_nuclear_organelle_masks
)
from nuc_org_v2_validate_hits import extract_snp_dosage
from exact_joint_gls_scan import exact_joint_reml

CHR_LENS = {1: 30427671, 2: 19698289, 3: 23459830, 4: 18585056, 5: 26975502}


def compute_cum_offsets():
    offsets = {}
    ticks = []
    cur = 0
    gap = 1_800_000
    for ch in range(1, 6):
        offsets[ch] = cur
        ticks.append((cur + CHR_LENS[ch] / 2.0, f"Chr{ch}"))
        cur += CHR_LENS[ch] + gap
    return offsets, ticks, cur - gap


def load_v1_assoc(assoc_path, snp_masked_by_rs):
    """Read GEMMA .assoc.txt from pan-traits-v1."""
    chrs, poss, pvals, masked = [], [], [], []
    with open(assoc_path) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        if len(hdr) == 1:
            hdr = hdr[0].split()
        ic = hdr.index("chr")
        ips = hdr.index("ps")
        irs = hdr.index("rs")
        ip = hdr.index("p_wald")
        for line in f:
            s = line.split()
            ch = int(s[ic])
            ps = int(s[ips])
            rs = s[irs]
            pv = max(float(s[ip]), 1e-300)
            chrs.append(ch)
            poss.append(ps)
            pvals.append(pv)
            masked.append(snp_masked_by_rs.get(rs, False))
    return (
        np.array(chrs, dtype=np.int32),
        np.array(poss, dtype=np.int32),
        np.array(pvals, dtype=np.float64),
        np.array(masked, dtype=bool),
    )


def run_joint_gls_export(df_eur, fam, fam_pos, K_full, bfile, bim_chr, bim_pos, bim_rs, snp_masked, trait_specs):
    """Run exact Joint-GLS genome-wide for selected traits and export .assoc.tsv.gz + arrays."""
    base_cont = [
        "mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median",
        "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"
    ]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]

    models = []
    u_cache = {}
    for tname, ex_c, custom_cont in trait_specs:
        d = df_eur[df_eur[tname].notna()].copy().reset_index(drop=True)
        cont_use = custom_cont if custom_cont is not None else [c for c in base_cont + ex_c if c in d.columns]
        X = build_design(d, cont_use, base_cat)
        y = rint(d[tname].astype(float).values)
        ids = tuple(d["ecotype_id"].tolist())
        f_idx = np.array([fam_pos[e] for e in ids], dtype=np.int32)
        Ks = K_full[np.ix_(f_idx, f_idx)]
        lam, pve, y_unit, Q_t, w_vec, ev, U, dof = exact_joint_reml(y, X, Ks)
        u_cache[ids] = (f_idx, U)
        models.append({
            "name": tname,
            "df": d,
            "ids": ids,
            "n": len(ids),
            "p_cov": X.shape[1],
            "dof": dof,
            "lam": lam,
            "pve": pve,
            "y_unit": y_unit,
            "Q": Q_t,
            "w": w_vec,
            "chr": [], "pos": [], "rs": [], "maf": [], "beta_w": [], "p": [], "masked": [],
        })
        print(f"[Joint-GLS init] {tname}: n={len(ids)}, p_cov={X.shape[1]}, h2_REML={pve:.4f}", flush=True)

    N_fam = len(fam)
    bpl = (N_fam + 3) // 4
    M = len(bim_rs)
    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
    CHUNK = 8192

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
                maf_v = np.minimum(af, 1.0 - af)
                ok &= (maf_v >= 0.05)
                v_idx = np.where(ok)[0]
                if len(v_idx) == 0:
                    continue
                Gv = Gs[:, v_idx].copy()
                if np.any(nan_m[:, v_idx]):
                    rn, cn = np.where(nan_m[:, v_idx])
                    Gv[rn, cn] = cmean[v_idx[cn]]

                H = U.T @ Gv
                g_idx = start + v_idx
                ch_c = bim_chr[g_idx]
                ps_c = bim_pos[g_idx]
                rs_c = [bim_rs[i] for i in g_idx]
                mk_c = snp_masked[g_idx]
                mf_c = maf_v[v_idx]

                for m in mlist:
                    Gw = H * m["w"][:, None]
                    QtG = m["Q"].T @ Gw
                    G_perp_norm2 = np.maximum(np.sum(Gw * Gw, axis=0) - np.sum(QtG * QtG, axis=0), 1e-30)
                    cross = m["y_unit"] @ Gw
                    r2 = np.clip((cross * cross) / G_perp_norm2, 0.0, 1.0 - 1e-15)
                    F = m["dof"] * r2 / (1.0 - r2)
                    pv = np.maximum(stats.f.sf(F, 1, m["dof"]), 1e-300)
                    beta_w = cross / np.sqrt(G_perp_norm2)
                    m["chr"].append(ch_c)
                    m["pos"].append(ps_c)
                    m["rs"].extend(rs_c)
                    m["maf"].append(mf_c)
                    m["beta_w"].append(beta_w)
                    m["p"].append(pv)
                    m["masked"].append(mk_c)

    out_dict = {}
    assoc_dir = os.path.join(OUT_DIR, "assoc_joint_gls")
    os.makedirs(assoc_dir, exist_ok=True)
    for m in models:
        ch = np.concatenate(m["chr"])
        ps = np.concatenate(m["pos"])
        mf = np.concatenate(m["maf"])
        bw = np.concatenate(m["beta_w"])
        pv = np.concatenate(m["p"])
        mk = np.concatenate(m["masked"])
        rs = m["rs"]
        p_clean = pv[~mk]
        lam_gc = float(stats.chi2.ppf(1.0 - float(np.median(p_clean)), 1) / stats.chi2.ppf(0.5, 1))
        m["lambda_gc"] = lam_gc
        out_dict[m["name"]] = {
            "chr": ch, "pos": ps, "rs": rs, "maf": mf, "beta_w": bw, "p": pv, "masked": mk,
            "n": m["n"], "p_cov": m["p_cov"], "pve": m["pve"], "lambda_gc": lam_gc,
            "df": m["df"], "y_unit": m["y_unit"], "Q": m["Q"], "w": m["w"], "ids": m["ids"],
        }
        # Save genome-wide top + downsampled or full gzipped TSV for Core 4 traits
        if m["name"] in ("B1_mt_S3S4_decontam_gc", "B1_mt_S3S4_pure_gc", "C1_Node589_88bp_log2", "A5_rep_R024_pe_cross"):
            gz_path = os.path.join(assoc_dir, f"{m['name']}.joint_gls.assoc.tsv.gz")
            with gzip.open(gz_path, "wt") as gz:
                gz.write("chr\tpos\trs\tmaf\tbeta_std\tp_joint_gls\tnumt_nupt_masked\n")
                for i in range(len(pv)):
                    if pv[i] < 0.01 or (i % 20 == 0):
                        gz.write(f"{ch[i]}\t{ps[i]}\t{rs[i]}\t{mf[i]:.4f}\t{bw[i]:.5f}\t{pv[i]:.4e}\t{int(mk[i])}\n")
            print(f"[Saved] {gz_path} (lam_GC={lam_gc:.4f}, min_p_clean={p_clean.min():.3e})", flush=True)
    return out_dict


def run_gemma_crosscheck(df_eur, bfile, traits_rs):
    """Run official GEMMA (-lmm 4 -c covar.txt -snps snps.txt) as exact software cross-check."""
    g_out = os.path.join(OUT_DIR, "gemma_crosscheck")
    os.makedirs(g_out, exist_ok=True)
    base_cont = [
        "mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median",
        "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"
    ]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]
    extra_map = {
        "B1_mt_S3S4_decontam_gc": ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"],
        "B1_mt_S3S4_pure_gc": ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"],
        "C1_Node589_88bp_log2": ["D_chr2_numt_copy_est"],
        "A5_rep_R024_pe_cross": ["A5_rep_R024_pe_exp", "D_chr2_numt_copy_est"],
        "B1_mt_S1S2_decontam_gc": ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"],
    }
    res_dict = {}
    for tname, rs_list in traits_rs:
        d = df_eur[df_eur[tname].notna()].copy().reset_index(drop=True)
        cont = [c for c in base_cont + extra_map.get(tname, []) if c in d.columns]
        X = build_design(d, cont, base_cat)
        # Orthonormalize non-intercept columns so GEMMA -c never suffers collinearity
        X_noint = X[:, 1:] - X[:, 1:].mean(axis=0, keepdims=True)
        Q_cov, _ = np.linalg.qr(X_noint, mode="reduced")
        z = rint(d[tname].astype(float).values)
        ymap = dict(zip(d["ecotype_id"], z))
        cmap = {eid: Q_cov[i] for i, eid in enumerate(d["ecotype_id"])}
        p_q = Q_cov.shape[1]

        wdir = os.path.join(g_out, tname)
        indir = os.path.join(wdir, "in")
        os.makedirs(indir, exist_ok=True)
        for ext in (".bed", ".bim"):
            dst = os.path.join(indir, "g" + ext)
            if not os.path.exists(dst):
                os.symlink(bfile + ext, dst)
        with open(os.path.join(wdir, "snps.txt"), "w") as fs:
            for r in rs_list:
                fs.write(r + "\n")
        zeros_cov = " ".join(["0.0"] * p_q)
        with open(bfile + ".fam") as fin, \
             open(os.path.join(indir, "g.fam"), "w") as fout, \
             open(os.path.join(wdir, "covar.txt"), "w") as fcov:
            for line in fin:
                s = line.rstrip("\n").split()
                eid = s[1]
                if eid in ymap:
                    s[5] = f"{ymap[eid]:.8f}"
                    fcov.write("1.0 " + " ".join(f"{v:.8f}" for v in cmap[eid]) + "\n")
                else:
                    s[5] = "NA"
                    fcov.write("1.0 " + zeros_cov + "\n")
                fout.write(" ".join(s) + "\n")

        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "8"
        subprocess.run(
            ["nice", "-n", "19", GEMMA, "-bfile", "in/g", "-k", G_DIR + "/kinship/ath1135.maf05.cXX.txt",
             "-c", "covar.txt", "-snps", "snps.txt", "-lmm", "4", "-maf", "0.01", "-miss", "0.2", "-o", tname],
            cwd=wdir, env=env, check=True,
            stdout=open(os.path.join(wdir, "gemma.stdout"), "w"), stderr=subprocess.STDOUT
        )
        assoc_f = os.path.join(wdir, "output", f"{tname}.assoc.txt")
        found = {}
        with open(assoc_f) as fa:
            hdr = fa.readline().split()
            irs = hdr.index("rs")
            ipw = hdr.index("p_wald")
            ipl = hdr.index("p_lrt")
            ips = hdr.index("p_score")
            for line in fa:
                s = line.split()
                found[s[irs]] = {
                    "p_wald": float(s[ipw]),
                    "p_lrt": float(s[ipl]),
                    "p_score": float(s[ips]),
                }
        res_dict[tname] = found
        print(f"[GEMMA -lmm 4 -c] {tname}: {found}", flush=True)
    return res_dict


def plot_manhattan_ax(ax, chrs, poss, pvals, masked, offsets, ticks, total_x, title,
                      gw_thr=2.93e-8, sug_thr=1e-6, annotations=None, show_masked_as_grey=False, ylim_top=None):
    lp = -np.log10(np.clip(pvals, 1e-300, 1.0))
    xs = np.array([offsets[int(c)] for c in chrs], dtype=np.float64) + poss

    # Thin dense background points (lp < 2.2) so vector PDF/SVG stays crisp and compact (<2 MB)!
    keep_bg = (lp >= 2.2) | ((np.arange(len(lp)) % 12) == 0)
    palette = {1: "#2b5c8f", 2: "#5b8fd9", 3: "#2b5c8f", 4: "#5b8fd9", 5: "#2b5c8f"}

    for ch in range(1, 6):
        m = (chrs == ch) & (~masked) & keep_bg
        ax.scatter(xs[m], lp[m], s=5.5, c=palette[ch], alpha=0.82, linewidths=0, rasterized=True)
        hi = (chrs == ch) & (~masked) & (lp >= -math.log10(sug_thr))
        if np.any(hi):
            ax.scatter(xs[hi], lp[hi], s=14, c="#c0392b", alpha=0.95, linewidths=0.2, edgecolors="#7b241c", zorder=4)

    if show_masked_as_grey and np.any(masked):
        mm = masked & keep_bg
        ax.scatter(xs[mm], lp[mm], s=7.0, c="#9e9e9e", alpha=0.75, linewidths=0, rasterized=True, label="nuMt/NUPT masked")

    ax.axhline(-math.log10(gw_thr), color="#b71c1c", linestyle="--", linewidth=0.9, alpha=0.85)
    ax.axhline(-math.log10(sug_thr), color="#616161", linestyle=":", linewidth=0.8, alpha=0.75)

    # Shade Chr2 giant nuMt interval (3.18-3.57 Mb)
    c2_a = offsets[2] + 3_180_000
    c2_b = offsets[2] + 3_570_000
    ax.axvspan(c2_a, c2_b, color="#ffcc80", alpha=0.35, zorder=0)

    max_y = float(np.max(lp[~masked])) if not show_masked_as_grey else float(np.max(lp))
    top = ylim_top if ylim_top is not None else max(8.8, max_y + 1.6)
    ax.set_ylim(0, top)
    ax.set_xlim(-1_000_000, total_x + 1_000_000)
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks], fontsize=8.5)
    ax.set_ylabel(r"$-\log_{10}(P)$", fontsize=9)
    ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if annotations:
        for ann in annotations:
            ach, apos, label, dx, dy, col = ann
            ax_x = offsets[ach] + apos
            # find closest point near (ach, apos)
            near = (chrs == ach) & (np.abs(poss - apos) <= 5000)
            ay = float(np.max(lp[near])) if np.any(near) else 6.5
            ax.scatter([ax_x], [ay], s=28, c=col, zorder=6, edgecolors="black", linewidths=0.4)
            ax.annotate(
                label,
                xy=(ax_x, ay),
                xytext=(ax_x + dx, min(top - 0.55, ay + dy)),
                fontsize=7.6,
                fontweight="bold",
                color=col,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.75, shrinkA=1, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=0.5, alpha=0.9),
                zorder=7,
            )


def plot_qq_ax(ax, curves, title):
    max_v = 6.5
    for label, pvals, color, ls in curves:
        pv = np.sort(pvals[(pvals > 0) & (~np.isnan(pvals))])
        n = len(pv)
        exp = -np.log10((np.arange(1, n + 1) - 0.5) / n)
        obs = -np.log10(pv)
        # Thin middle quantile tail for compact vector rendering
        idx = np.unique(np.concatenate([
            np.arange(min(2500, n)),
            np.geomspace(min(2500, n - 1), n - 1, num=1200, dtype=int)
        ]))
        lam_gc = float(stats.chi2.ppf(1.0 - float(np.median(pv)), 1) / stats.chi2.ppf(0.5, 1))
        ax.plot(exp[idx], obs[idx], linestyle=ls, marker=".", markersize=2.8 if ls == "none" else 0,
                linewidth=1.3 if ls != "none" else 0, color=color, alpha=0.88,
                label=f"{label} ($\\lambda_{{\\mathrm{{GC}}}}={lam_gc:.3f}$)")
        max_v = max(max_v, float(obs[0]) + 0.5)

    lim = min(max_v, 14.5)
    ax.plot([0, 7.0], [0, 7.0], color="#424242", linestyle="--", linewidth=0.9)
    ax.set_xlim(0, 6.6)
    ax.set_ylim(0, lim)
    ax.set_xlabel(r"Expected $-\log_{10}(P)$", fontsize=8.8)
    ax.set_ylabel(r"Observed $-\log_{10}(P)$", fontsize=8.8)
    ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left", pad=4)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_genotype_boxplot(ax, df_sub, bfile, tname, rs, allele_labels, ylabel, title, rng, box_records):
    dosage, (ch, pos, a1, a0) = extract_snp_dosage(bfile, rs)
    specs = {s["name"]: s for s in json.load(open(D_DIR + "/nuc_org_v2_specs.json"))}
    base_cont = [
        "mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median",
        "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"
    ]
    base_cat = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]

    d = df_sub[df_sub[tname].notna()].copy().reset_index(drop=True)
    cont = [c for c in base_cont + specs.get(tname, {}).get("extra_cont", []) if c in d.columns]
    X = build_design(d, cont, base_cat)
    raw_y = d[tname].astype(float).values
    z = rint(raw_y)
    b, *_ = np.linalg.lstsq(X, z, rcond=None)
    adj_y = z - X @ b

    g_arr = np.array([dosage.get(e, np.nan) for e in d["ecotype_id"]])
    g0 = adj_y[g_arr == 0]
    g2 = adj_y[g_arr == 2]

    for i, eid in enumerate(d["ecotype_id"]):
        gv = g_arr[i]
        if gv in (0.0, 2.0):
            box_records.append({
                "trait": tname,
                "rs": rs,
                "chr": ch,
                "pos": pos,
                "ecotype_id": eid,
                "genotype_dosage": int(gv),
                "allele_group": allele_labels[0] if gv == 0 else allele_labels[1],
                "raw_trait": float(raw_y[i]),
                "covar_adjusted_rint": float(adj_y[i]),
                "seq_centre": str(d.loc[i, "seq_centre"]),
                "haplogroup": str(d.loc[i, "mt_snp_haplogroup_coarse"]),
                "log2_pure_mt_nuc": float(d.loc[i, "D1_log2_pure_mt_nuc"]) if pd.notna(d.loc[i, "D1_log2_pure_mt_nuc"]) else np.nan,
            })

    bp = ax.boxplot(
        [g0, g2],
        positions=[0, 1],
        widths=0.44,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.6),
        boxprops=dict(linewidth=0.9),
        whiskerprops=dict(linewidth=0.9),
        capprops=dict(linewidth=0.9),
    )
    cols = ["#4e79a7", "#e15759"]
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.42)

    for idx_g, (arr, col) in enumerate(zip([g0, g2], cols)):
        jit = rng.uniform(-0.14, 0.14, size=len(arr))
        ax.scatter(np.full(len(arr), idx_g) + jit, arr, s=11, c=col, alpha=0.68, edgecolors="none", rasterized=True)

    ax.axhline(0.0, color="#9e9e9e", linestyle=":", linewidth=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{allele_labels[0]}\n(n={len(g0)})", f"{allele_labels[1]}\n(n={len(g2)})"], fontsize=8.2)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_title(title, fontsize=8.8, fontweight="bold", loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"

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

    masks = load_nuclear_organelle_masks()
    bim_chr, bim_rs, bim_pos = [], [], []
    with open(bfile + ".bim") as f:
        for line in f:
            s = line.split("\t")
            bim_chr.append(int(s[0]))
            bim_rs.append(s[1])
            bim_pos.append(int(s[3]))
    bim_chr = np.array(bim_chr, dtype=np.int32)
    bim_pos = np.array(bim_pos, dtype=np.int32)
    snp_masked = np.zeros(len(bim_rs), dtype=bool)
    for ch, a, b, _ in masks:
        snp_masked |= (bim_chr == ch) & (bim_pos >= a) & (bim_pos <= b)
    snp_masked_by_rs = dict(zip(bim_rs, snp_masked.tolist()))

    # 1. Run Joint-GLS on core traits + Chr2 nuMt positive control + GC-detrended plastid spread
    trait_specs = [
        ("B1_mt_S3S4_decontam_gc", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"], None),
        ("B1_mt_S3S4_pure_gc", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"], None),
        ("B1_mt_S1S2_decontam_gc", ["D_chr2_numt_copy_est", "is_large1_2copy", "mt_pav_block1", "mt_pav_block2"], None),
        ("C1_Node589_88bp_log2", ["D_chr2_numt_copy_est"], None),
        ("A5_rep_R024_pe_cross", ["A5_rep_R024_pe_exp", "D_chr2_numt_copy_est"], None),
        ("B2_pt_pure_core_rcv_gc", [], None),
        ("D_chr2_numt_copy_est", [], ["mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median", "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad"]),
    ]
    jgls = run_joint_gls_export(df_eur, fam, fam_pos, K_full, bfile, bim_chr, bim_pos, bim_rs, snp_masked, trait_specs)

    # 2. Run official GEMMA (-lmm 4 -c covar.txt -snps) cross-check on all 5 primary traits
    gemma_chk = run_gemma_crosscheck(df_eur, bfile, [
        ("B1_mt_S3S4_decontam_gc", ["2_1684015"]),
        ("B1_mt_S3S4_pure_gc", ["1_23149498"]),
        ("C1_Node589_88bp_log2", ["3_3470104", "2_8431112"]),
        ("A5_rep_R024_pe_cross", ["2_12612701"]),
        ("B1_mt_S1S2_decontam_gc", ["2_744882"]),
    ])

    # 3. Load v1 baseline .assoc.txt for before-vs-after artifact figure
    v1_pt_91m_path = os.path.join(V1_DIR, "B_pt_core_rcv", "fast_resid_fullbatch", "B_pt_core_rcv.assoc.txt")
    v1_mt_sub_path = os.path.join(V1_DIR, "B_mt_subcircle_log2ratio", "fast_resid", "output", "B_mt_subcircle_log2ratio.assoc.txt")
    if not os.path.exists(v1_mt_sub_path):
        v1_mt_sub_path = os.path.join(V1_DIR, "B_mt_subcircle_log2ratio", "fast_resid", "B_mt_subcircle_log2ratio.assoc.txt")

    v1_pt_chr, v1_pt_pos, v1_pt_p, v1_pt_msk = load_v1_assoc(v1_pt_91m_path, snp_masked_by_rs)
    v1_mt_chr, v1_mt_pos, v1_mt_p, v1_mt_msk = load_v1_assoc(v1_mt_sub_path, snp_masked_by_rs)

    offsets, ticks, total_x = compute_cum_offsets()

    # =========================================================================
    # FIGURE S1 (Diagnostic): Identification & Removal of Four Confounder Classes
    # =========================================================================
    fig1 = plt.figure(figsize=(13.2, 8.6), dpi=300)
    gs1 = gridspec.GridSpec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0], hspace=0.36, wspace=0.24)

    ax1a = fig1.add_subplot(gs1[0, 0])
    d_numt = jgls["D_chr2_numt_copy_est"]
    plot_manhattan_ax(
        ax1a, d_numt["chr"], d_numt["pos"], d_numt["p"], d_numt["masked"], offsets, ticks, total_x,
        title="(a) Empirical Chr2 giant nuMt excess depth (positive cis control, n = 619)",
        annotations=[
            (2, 3_398_726, "Chr2:3.20-3.55 Mb giant nuMt\n(cis P = 3.15e-11; v1 S1+S2/S3+S4 P = 4.83e-9)", 2_400_000, 0.4, "#bf360c"),
        ],
        show_masked_as_grey=True,
        ylim_top=12.2,
    )

    ax1b = fig1.add_subplot(gs1[1, 0])
    plot_manhattan_ax(
        ax1b, v1_pt_chr, v1_pt_pos, v1_pt_p, v1_pt_msk, offsets, ticks, total_x,
        title="(c) Plastid core spread BEFORE per-sample quadratic GC detrending (91 machines controlled: 63 false peaks)",
        annotations=[
            (5, 14_053_320, "Chr5:14.05 Mb PCR/GC slope artifact\n(P = 3.51e-11 -> P = 0.41 after GC detrend)", -29_500_000, 0.5, "#6a1b9a"),
        ],
        ylim_top=12.2,
    )

    ax1c = fig1.add_subplot(gs1[0, 1])
    d_pt_clean = jgls["B2_pt_pure_core_rcv_gc"]
    d_s3s4 = jgls["B1_mt_S3S4_decontam_gc"]
    d_n589 = jgls["C1_Node589_88bp_log2"]
    plot_qq_ax(
        ax1c,
        [
            ("Plastid spread (91 machines, no GC detrend: 63 false hits)", v1_pt_p[~v1_pt_msk], "#8e24aa", "none"),
            ("Plastid spread + sample quadratic GC detrend (0 hits)", d_pt_clean["p"][~d_pt_clean["masked"]], "#2e7d32", "none"),
            ("Large1 log2(S3/S4) decontam Joint-GLS", d_s3s4["p"][~d_s3s4["masked"]], "#c62828", "none"),
            ("Node 589 stoich Joint-GLS", d_n589["p"][~d_n589["masked"]], "#1565c0", "none"),
        ],
        title="(b) Genome-wide QQ calibration before vs. after decontamination",
    )

    ax1d = fig1.add_subplot(gs1[1, 1])
    stages = [
        "v1 Naive\n(lumped <10 mach)",
        "+ Unlumped\n91 machines",
        "+ Pure-cyto &\nquad GC detrend",
        "v2 Clean EUR_NONCLONE\n(n=619 Joint-GLS)",
    ]
    pt_false_counts = [118, 63, 0, 0]
    bars = ax1d.bar(np.arange(4), pt_false_counts, width=0.52, color=["#d95f02", "#7570b3", "#1b9e77", "#1b9e77"], alpha=0.85)
    for rect, cnt in zip(bars, pt_false_counts):
        ax1d.text(rect.get_x() + rect.get_width() / 2.0, cnt + 3.0, f"{cnt} peaks", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1d.set_xticks(np.arange(4))
    ax1d.set_xticklabels(stages, fontsize=7.8)
    ax1d.set_ylim(0, 136)
    ax1d.set_ylabel("Genome-wide SNPs (P < 2.93e-8)", fontsize=8.8)
    ax1d.set_title("(d) Elimination of plastid coverage-spread false positives", fontsize=9.5, fontweight="bold", loc="left", pad=4)
    ax1d.spines["top"].set_visible(False)
    ax1d.spines["right"].set_visible(False)

    for ext in ("pdf", "svg", "png"):
        fig1.savefig(os.path.join(OUT_DIR, f"figS_nuc_org_artifact_decontam.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig1)

    # =========================================================================
    # FIGURE S2 (Main Nuclear-Organelle GWAS): 3 Core Pan-Graph Trait Classes
    # =========================================================================
    fig2 = plt.figure(figsize=(14.2, 10.6), dpi=300)
    gs2 = gridspec.GridSpec(3, 3, width_ratios=[2.35, 0.82, 0.82], height_ratios=[1.0, 1.0, 1.0], hspace=0.40, wspace=0.28)

    # Row 1: Large1 subcircle stoichiometry
    ax2a = fig2.add_subplot(gs2[0, 0])
    plot_manhattan_ax(
        ax2a, d_s3s4["chr"], d_s3s4["pos"], d_s3s4["p"], d_s3s4["masked"], offsets, ticks, total_x,
        title="(a) 6.59 kb Large1 subcircle stoichiometry log2(S3/S4) (REML h2 = 0.627, lambda_GC = 1.024, Joint-GLS + PAV/class)",
        annotations=[
            (2, 1_684_015, "Chr2:1.68 Mb (EMB2761, AtMitoCarta)\nJoint-GLS P = 2.26e-8 | LMM P = 1.71e-13", 3_500_000, 0.5, "#b71c1c"),
        ],
        ylim_top=9.6,
    )

    # Row 2: Variable segment Node 589 stoichiometry
    ax2b = fig2.add_subplot(gs2[1, 0])
    plot_manhattan_ax(
        ax2b, d_n589["chr"], d_n589["pos"], d_n589["p"], d_n589["masked"], offsets, ticks, total_x,
        title="(b) Mitochondrial variable segment Node 589 stoichiometry (REML h2 = 0.615, lambda_GC = 0.996, Joint-GLS)",
        annotations=[
            (3, 3_470_104, "Chr3:3.47 Mb (AT3G11070, 0 bp, AtMitoCarta)\nJoint-GLS P = 8.39e-8 | LMM P = 5.77e-9", 3_200_000, 0.7, "#b71c1c"),
            (2, 8_431_112, "Chr2:8.43 Mb (RECA2, 10.4 kb, AtMitoCarta)\nJoint-GLS P = 1.44e-7 | EUR LMM P = 2.89e-8", 2_800_000, 0.8, "#0d47a1"),
            (5, 22_028_000, "MRE11\n(P = 2.57e-6)", -13_500_000, 1.1, "#2e7d32"),
        ],
        ylim_top=9.2,
    )

    # Row 3: Paired-end repeat crossing across single 123 bp repeat R024
    ax2c = fig2.add_subplot(gs2[2, 0])
    d_r24 = jgls["A5_rep_R024_pe_cross"]
    plot_manhattan_ax(
        ax2c, d_r24["chr"], d_r24["pos"], d_r24["p"], d_r24["masked"], offsets, ticks, total_x,
        title="(c) Single 123 bp repeat R024 paired-end crossing ratio (n = 348, REML h2 = 0.447, lambda_GC = 1.022, Joint-GLS)",
        annotations=[
            (2, 12_612_701, "Chr2:12.61 Mb (near AtTIM10, AtMitoCarta)\nJoint-GLS P = 3.08e-8", 3_200_000, 0.6, "#b71c1c"),
            (1, 17_572_897, "OSB1 (AT1G47720)\n(P = 2.94e-5)", 2_600_000, 1.3, "#0d47a1"),
            (2, 746_098, "WHY3\n(P = 7.30e-5)", 2_200_000, 1.4, "#2e7d32"),
        ],
        ylim_top=9.2,
    )

    rng = np.random.default_rng(20261117)
    box_records = []

    ax2d1 = fig2.add_subplot(gs2[0, 1])
    make_genotype_boxplot(
        ax2d1, df_eur, bfile, "B1_mt_S3S4_decontam_gc", "2_1684015",
        ["Ref", "Alt"], "Adj. RINT log2(S3/S4)", "(d) 2_1684015 (EMB2761)\nLarge1 log2(S3/S4)", rng, box_records
    )

    ax2d2 = fig2.add_subplot(gs2[0, 2])
    make_genotype_boxplot(
        ax2d2, df_eur, bfile, "B1_mt_S3S4_pure_gc", "1_23149498",
        ["Ref", "Alt"], "Adj. RINT pure log2(S3/S4)", "(e) 1_23149498 (mTERF25/PPR)\nPure-cyto log2(S3/S4)", rng, box_records
    )

    ax2e1 = fig2.add_subplot(gs2[1, 1])
    make_genotype_boxplot(
        ax2e1, df_eur, bfile, "C1_Node589_88bp_log2", "3_3470104",
        ["Ref", "Alt"], "Adj. RINT Node 589", "(f) 3_3470104 (AT3G11070, 0 bp)\nNode 589 stoichiometry", rng, box_records
    )

    ax2e2 = fig2.add_subplot(gs2[1, 2])
    make_genotype_boxplot(
        ax2e2, df_eur, bfile, "C1_Node589_88bp_log2", "2_8431112",
        ["Ref", "Alt"], "Adj. RINT Node 589", "(g) 2_8431112 (RECA2, 10.4 kb)\nNode 589 stoichiometry", rng, box_records
    )

    ax2f1 = fig2.add_subplot(gs2[2, 1])
    make_genotype_boxplot(
        ax2f1, df_eur, bfile, "A5_rep_R024_pe_cross", "2_12612701",
        ["Ref", "Alt"], "Adj. RINT R024 PE cross", "(h) 2_12612701 (AtTIM10)\n123 bp R024 PE crossing", rng, box_records
    )

    ax2f2 = fig2.add_subplot(gs2[2, 2])
    make_genotype_boxplot(
        ax2f2, df_eur, bfile, "B1_mt_S1S2_decontam_gc", "2_744882",
        ["Ref", "Alt"], "Adj. RINT log2(S1/S2)", "(i) 2_744882 (WHY3 #1 lead)\nLarge1 copy-1 log2(S1/S2)", rng, box_records
    )

    for ext in ("pdf", "svg", "png"):
        fig2.savefig(os.path.join(OUT_DIR, f"figS_nuc_org_gwas_main.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig2)

    # Save boxplot source TSV & GEMMA cross-check JSON + master tables
    pd.DataFrame(box_records).to_csv(os.path.join(OUT_DIR, "boxplot_genotype_source_data.tsv"), sep="\t", index=False)
    with open(os.path.join(OUT_DIR, "gemma_crosscheck_summary.json"), "w") as f:
        json.dump(gemma_chk, f, indent=2)

    art_rows = [
        {"stage": "v1_lumped_machines_no_GC", "cohort": "ALL_746", "n": 746, "trait": "B_pt_core_rcv", "lambda_gc": 0.9768, "n_sig_outside_numt": 118, "min_p": 9.36e-12, "lead": "Chr5:14,053,320", "mechanism": "Rare (<10 sample) instruments lumped + per-library PCR GC curvature"},
        {"stage": "v1_unlumped_91_machines_no_GC", "cohort": "ALL_746", "n": 746, "trait": "B_pt_core_rcv", "lambda_gc": 1.0712, "n_sig_outside_numt": 63, "min_p": 3.51e-11, "lead": "Chr5:14,053,320", "mechanism": "Within-machine per-library PCR/tagmentation GC slope heterogeneity"},
        {"stage": "v2_pure_cyto_quadratic_GC_detrend", "cohort": "EUR_NONCLONE", "n": 619, "trait": "B2_pt_pure_core_rcv_gc", "lambda_gc": round(d_pt_clean["lambda_gc"], 4), "n_sig_outside_numt": int(np.sum(d_pt_clean["p"][~d_pt_clean["masked"]] < 2.93e-8)), "min_p": float(d_pt_clean["p"][~d_pt_clean["masked"]].min()), "lead": "none_significant", "mechanism": "Eliminated by sample-level ridge quadratic GC + log(L) detrending"},
        {"stage": "v1_naive_subcircle_ratio", "cohort": "ALL_746", "n": 746, "trait": "B_mt_subcircle_log2ratio", "lambda_gc": 0.9785, "n_sig_outside_numt": 2, "min_p": 4.83e-09, "lead": "Chr2:3,233,923", "mechanism": "100% of S1/S2 sit inside polymorphic Chr2:3.20-3.55 Mb giant nuMt"},
        {"stage": "v2_positive_control_chr2_numt", "cohort": "EUR_NONCLONE", "n": 619, "trait": "D_chr2_numt_copy_est", "lambda_gc": round(d_numt["lambda_gc"], 4), "n_sig_outside_numt": 0, "min_p": float(d_numt["p"].min()), "lead": "Chr2:3,398,726 (cis)", "mechanism": "Empirical Chr2 nuclear excess depth accurately maps cis insertion"},
        {"stage": "v1_USA_HPG1_clonal_lineage", "cohort": "ALL_746", "n": 746, "trait": "C_mt_nonmajor_mean_share_nonuc", "lambda_gc": 1.0180, "n_sig_outside_numt": 1, "min_p": 2.46e-09, "lead": "Chr5:21,969,701", "mechanism": "47/47 carriers in USA HPG1 near-clonal lineage (46 MTc05, 42 rare machines)"},
    ]
    pd.DataFrame(art_rows).to_csv(os.path.join(OUT_DIR, "table_artifact_elimination_stages.tsv"), sep="\t", index=False)

    print(f"ALL PAPER FIGURES & TABLES EXPORTED in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
