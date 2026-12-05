#!/usr/bin/env python3
"""
Fast 5-second publication figure re-renderer from saved .assoc.tsv.gz & boxplot_genotype_source_data.tsv,
with crisp non-overlapping titles, well-separated callout boxes, and exact GEMMA -lmm 4 -c P_LRT/P_Wald values.
"""
import gzip
import math
import os
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

A = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001"
G_DIR = A + "/gwas"
V1_DIR = G_DIR + "/results/pan-traits-v1"
OUT_DIR = G_DIR + "/results/nuc-org-v2/paper_ready"
ASSOC_DIR = OUT_DIR + "/assoc_joint_gls"

CHR_LENS = {1: 30427671, 2: 19698289, 3: 23459830, 4: 18585056, 5: 26975502}


def compute_cum_offsets():
    offsets, ticks = {}, []
    cur, gap = 0, 1_800_000
    for ch in range(1, 6):
        offsets[ch] = cur
        ticks.append((cur + CHR_LENS[ch] / 2.0, f"Chr{ch}"))
        cur += CHR_LENS[ch] + gap
    return offsets, ticks, cur - gap


def load_saved_gz(name):
    df = pd.read_csv(os.path.join(ASSOC_DIR, f"{name}.joint_gls.assoc.tsv.gz"), sep="\t")
    return (
        df["chr"].values.astype(np.int32),
        df["pos"].values.astype(np.int32),
        df["p_joint_gls"].values.astype(np.float64),
        df["numt_nupt_masked"].values.astype(bool),
    )


def load_v1_assoc(assoc_path):
    chrs, poss, pvals = [], [], []
    with open(assoc_path) as f:
        hdr = f.readline().split()
        ic, ips, ip = hdr.index("chr"), hdr.index("ps"), hdr.index("p_wald")
        for line in f:
            s = line.split()
            chrs.append(int(s[ic]))
            poss.append(int(s[ips]))
            pvals.append(max(float(s[ip]), 1e-300))
    chrs = np.array(chrs, dtype=np.int32)
    poss = np.array(poss, dtype=np.int32)
    pvals = np.array(pvals, dtype=np.float64)
    msk = (chrs == 2) & (poss >= 3_180_000) & (poss <= 3_570_000)
    return chrs, poss, pvals, msk


def plot_manhattan_ax(ax, chrs, poss, pvals, masked, offsets, ticks, total_x, title,
                      gw_thr=2.93e-8, sug_thr=1e-6, annotations=None, show_masked=False, ylim_top=9.6, is_prestrided=False, show_chr2_numt_band=False):
    lp = -np.log10(np.clip(pvals, 1e-300, 1.0))
    xs = np.array([offsets[int(c)] for c in chrs], dtype=np.float64) + poss
    if is_prestrided:
        # .assoc.tsv.gz already stores 1-in-20 for lp < 2.0 and 100% for lp >= 2.0:
        # match density smoothly across lp = 2.0 so there is zero horizontal density seam!
        idx_arr = np.arange(len(lp))
        keep_bg = (lp >= 3.2) | ((lp >= 2.0) & ((idx_arr % 20) == 0)) | (lp < 2.0)
    else:
        keep_bg = (lp >= 3.0) | ((np.arange(len(lp)) % 12) == 0)
    palette = {1: "#2b5c8f", 2: "#5b8fd9", 3: "#2b5c8f", 4: "#5b8fd9", 5: "#2b5c8f"}

    for ch in range(1, 6):
        mask_use = np.zeros_like(masked) if show_masked else masked
        m = (chrs == ch) & (~mask_use) & keep_bg
        ax.scatter(xs[m], lp[m], s=5.5, c=palette[ch], alpha=0.82, linewidths=0, rasterized=True)
        hi = (chrs == ch) & (~mask_use) & (lp >= -math.log10(sug_thr))
        if np.any(hi):
            ax.scatter(xs[hi], lp[hi], s=15, c="#c0392b", alpha=0.95, linewidths=0.25, edgecolors="#7b241c", zorder=4)

    ax.axhline(-math.log10(gw_thr), color="#b71c1c", linestyle="--", linewidth=0.9, alpha=0.85)
    ax.axhline(-math.log10(sug_thr), color="#616161", linestyle=":", linewidth=0.8, alpha=0.75)

    if show_chr2_numt_band:
        c2_a = offsets[2] + 3_180_000
        c2_b = offsets[2] + 3_570_000
        ax.axvspan(c2_a, c2_b, color="#ffcc80", alpha=0.45, zorder=0, label="Chr2:3.18-3.57 Mb giant nuMt")
        ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)

    ax.set_ylim(0, ylim_top)
    ax.set_xlim(-1_000_000, total_x + 1_000_000)
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks], fontsize=8.5)
    ax.set_ylabel(r"$-\log_{10}(P)$", fontsize=8.8)
    ax.set_title(title, fontsize=9.2, fontweight="bold", loc="left", pad=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if annotations:
        for ach, apos, label, tx_frac, ty_val, col in annotations:
            ax_x = offsets[ach] + apos
            near = (chrs == ach) & (np.abs(poss - apos) <= 8000)
            ay = float(np.max(lp[near])) if np.any(near) else 6.5
            ax.scatter([ax_x], [ay], s=30, c=col, zorder=6, edgecolors="black", linewidths=0.45)
            ax.annotate(
                label,
                xy=(ax_x, ay),
                xytext=(tx_frac * total_x, ty_val),
                fontsize=7.4,
                fontweight="bold",
                color=col,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=7, shrinkA=2, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=0.6, alpha=0.95),
                zorder=7,
            )


def plot_box_from_tsv(ax, box_df, tname, rs, ylabel, title, rng):
    sub = box_df[(box_df["trait"] == tname) & (box_df["rs"] == rs)]
    g0 = sub[sub["genotype_dosage"] == 0]["covar_adjusted_rint"].values
    g2 = sub[sub["genotype_dosage"] == 2]["covar_adjusted_rint"].values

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
        ax.scatter(np.full(len(arr), idx_g) + jit, arr, s=10.5, c=col, alpha=0.68, edgecolors="none", rasterized=True)

    ax.axhline(0.0, color="#9e9e9e", linestyle=":", linewidth=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Ref\n(n={len(g0)})", f"Alt\n(n={len(g2)})"], fontsize=8.0)
    ax.set_ylabel(ylabel, fontsize=8.2)
    ax.set_title(title, fontsize=8.4, fontweight="bold", loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"

    offsets, ticks, total_x = compute_cum_offsets()

    s3s4_chr, s3s4_pos, s3s4_p, s3s4_msk = load_saved_gz("B1_mt_S3S4_decontam_gc")
    n589_chr, n589_pos, n589_p, n589_msk = load_saved_gz("C1_Node589_88bp_log2")
    r24_chr, r24_pos, r24_p, r24_msk = load_saved_gz("A5_rep_R024_pe_cross")
    box_df = pd.read_csv(os.path.join(OUT_DIR, "boxplot_genotype_source_data.tsv"), sep="\t")

    v1_pt_path = os.path.join(V1_DIR, "B_pt_core_rcv", "fast_resid_fullbatch", "B_pt_core_rcv.assoc.txt")
    v1_mt_path = os.path.join(V1_DIR, "B_mt_subcircle_log2ratio", "fast_resid", "output", "B_mt_subcircle_log2ratio.assoc.txt")
    if not os.path.exists(v1_mt_path):
        v1_mt_path = os.path.join(V1_DIR, "B_mt_subcircle_log2ratio", "fast_resid", "B_mt_subcircle_log2ratio.assoc.txt")
    v1_pt_chr, v1_pt_pos, v1_pt_p, v1_pt_msk = load_v1_assoc(v1_pt_path)
    v1_mt_chr, v1_mt_pos, v1_mt_p, v1_mt_msk = load_v1_assoc(v1_mt_path)

    # =========================================================================
    # FIGURE S1: Artifact Identification & Elimination (Zero-Overlap Layout)
    # =========================================================================
    fig1 = plt.figure(figsize=(13.6, 8.8), dpi=300)
    gs1 = gridspec.GridSpec(2, 2, width_ratios=[1.52, 1.0], height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.27)

    ax1a = fig1.add_subplot(gs1[0, 0])
    plot_manhattan_ax(
        ax1a, v1_mt_chr, v1_mt_pos, v1_mt_p, v1_mt_msk, offsets, ticks, total_x,
        title="(a) Unadjusted subcircle ratio log2((S1+S2)/(S3+S4)) hits Chr2 giant nuMt",
        annotations=[
            (2, 3_233_923, "Chr2:3.20-3.55 Mb giant nuMt (641 kb)\nNaive subcircle P = 4.83e-9 | cis excess P = 3.15e-11", 0.37, 8.6, "#bf360c"),
        ],
        show_masked=True,
        ylim_top=10.8,
        show_chr2_numt_band=True,
    )

    ax1b = fig1.add_subplot(gs1[1, 0])
    plot_manhattan_ax(
        ax1b, v1_pt_chr, v1_pt_pos, v1_pt_p, v1_pt_msk, offsets, ticks, total_x,
        title="(c) Plastid dispersion before GC detrending (91 machines controlled: 63 false peaks)",
        annotations=[
            (5, 14_053_320, "Chr5:14.05 Mb PCR/GC slope artifact\nP = 3.51e-11 -> P = 0.41 after quadratic GC detrend", 0.35, 10.3, "#6a1b9a"),
        ],
        ylim_top=12.0,
    )

    ax1c = fig1.add_subplot(gs1[0, 1])
    # Note: load_saved_gz stores all SNPs with p<0.01 plus exact 1-in-20 uniform stride across all 1.78M SNPs!
    # Reconstruct exact empirical QQ from full v1_pt_p and exact 1-in-20 uniform stride of Joint-GLS scans:
    for label, pv_raw, col, is_strided_gz, gz_name in [
        ("Plastid spread (91 mach, no GC detrend: 63 hits)", v1_pt_p[~v1_pt_msk], "#8e24aa", False, None),
        ("Large1 log2(S3/S4) clean Joint-GLS (lambda_GC=1.009)", None, "#c62828", True, "B1_mt_S3S4_decontam_gc"),
        ("Node 589 stoich clean Joint-GLS (lambda_GC=0.988)", None, "#1565c0", True, "C1_Node589_88bp_log2"),
        ("123 bp R024 PE cross clean Joint-GLS (lambda_GC=1.005)", None, "#2e7d32", True, "A5_rep_R024_pe_cross"),
    ]:
        if not is_strided_gz:
            pv = np.sort(pv_raw[(pv_raw > 0) & (~np.isnan(pv_raw))])
            n = len(pv)
            exp = -np.log10((np.arange(1, n + 1) - 0.5) / n)
            obs = -np.log10(pv)
            idx = np.unique(np.concatenate([np.arange(min(2000, n)), np.geomspace(min(2000, n - 1), n - 1, num=900, dtype=int)]))
            ax1c.plot(exp[idx], obs[idx], linestyle="none", marker=".", markersize=3.2, color=col, alpha=0.88, label=label)
        else:
            # Combine exact tail (p < 0.01, all M_clean SNPs) with uniform 1-in-20 bulk (p >= 0.01)
            df_g = pd.read_csv(os.path.join(ASSOC_DIR, f"{gz_name}.joint_gls.assoc.tsv.gz"), sep="\t")
            df_g = df_g[df_g["numt_nupt_masked"] == 0]
            p_tail = np.sort(df_g[df_g["p_joint_gls"] < 0.01]["p_joint_gls"].values)
            p_bulk = np.sort(df_g[df_g["p_joint_gls"] >= 0.01]["p_joint_gls"].values)
            n_est = len(p_tail) + 20 * len(p_bulk)
            ranks_tail = np.arange(1, len(p_tail) + 1)
            ranks_bulk = len(p_tail) + 10 + 20 * np.arange(len(p_bulk))
            exp_all = -np.log10(np.concatenate([(ranks_tail - 0.5) / n_est, (ranks_bulk - 0.5) / n_est]))
            obs_all = -np.log10(np.concatenate([p_tail, p_bulk]))
            idx = np.unique(np.concatenate([np.arange(min(2000, len(obs_all))), np.geomspace(min(2000, len(obs_all) - 1), len(obs_all) - 1, num=900, dtype=int)]))
            ax1c.plot(exp_all[idx], obs_all[idx], linestyle="none", marker=".", markersize=3.2, color=col, alpha=0.88, label=label)
    ax1c.plot([0, 6.6], [0, 6.6], color="#424242", linestyle="--", linewidth=0.9)
    ax1c.set_xlim(0, 6.5)
    ax1c.set_ylim(0, 11.4)
    ax1c.set_xlabel(r"Expected $-\log_{10}(P)$", fontsize=8.6)
    ax1c.set_ylabel(r"Observed $-\log_{10}(P)$", fontsize=8.6)
    ax1c.set_title("(b) QQ calibration before vs. after decontamination", fontsize=9.2, fontweight="bold", loc="left", pad=5)
    ax1c.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)
    ax1c.spines["top"].set_visible(False)
    ax1c.spines["right"].set_visible(False)

    ax1d = fig1.add_subplot(gs1[1, 1])
    stages = [
        "v1 Naive\n(<10 mach\nlumped)",
        "+ Unlumped\n91 exact\nmachines",
        "+ Pure-cyto &\nsample quad\nGC detrend",
        "v2 Clean\nEUR_NONCLONE\n(n = 619)",
    ]
    pt_false_counts = [118, 63, 0, 0]
    bars = ax1d.bar(np.arange(4), pt_false_counts, width=0.48, color=["#d95f02", "#7570b3", "#1b9e77", "#1b9e77"], alpha=0.86)
    for rect, cnt in zip(bars, pt_false_counts):
        ax1d.text(rect.get_x() + rect.get_width() / 2.0, cnt + 3.0, f"{cnt} peaks", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1d.set_xticks(np.arange(4))
    ax1d.set_xticklabels(stages, fontsize=7.6)
    ax1d.set_ylim(0, 136)
    ax1d.set_ylabel("Genome-wide SNPs (P < 2.93e-8)", fontsize=8.6)
    ax1d.set_title("(d) Plastid false-positive elimination across steps", fontsize=9.2, fontweight="bold", loc="left", pad=5)
    ax1d.spines["top"].set_visible(False)
    ax1d.spines["right"].set_visible(False)

    for ext in ("pdf", "svg", "png"):
        fig1.savefig(os.path.join(OUT_DIR, f"figS_nuc_org_artifact_decontam.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig1)

    # =========================================================================
    # FIGURE S2: Main Nuclear-Organelle GWAS (Zero-Overlap 3x3 Layout)
    # =========================================================================
    fig2 = plt.figure(figsize=(14.6, 10.8), dpi=300)
    gs2 = gridspec.GridSpec(3, 3, width_ratios=[2.35, 0.82, 0.82], height_ratios=[1.0, 1.0, 1.0], hspace=0.44, wspace=0.28)

    ax2a = fig2.add_subplot(gs2[0, 0])
    plot_manhattan_ax(
        ax2a, s3s4_chr, s3s4_pos, s3s4_p, s3s4_msk, offsets, ticks, total_x,
        title="(a) 6.59 kb Large1 subcircle log2(S3/S4) (h2 = 0.627, lambda_GC = 1.009)",
        annotations=[
            (2, 1_684_015, "Chr2:1.68 Mb (EMB2761, AtMitoCarta)\nGEMMA P_LRT = 2.93e-9 | Joint-GLS P = 2.26e-8 | LMM P = 1.71e-13", 0.34, 7.85, "#b71c1c"),
        ],
        ylim_top=9.6,
        is_prestrided=True,
    )

    ax2b = fig2.add_subplot(gs2[1, 0])
    plot_manhattan_ax(
        ax2b, n589_chr, n589_pos, n589_p, n589_msk, offsets, ticks, total_x,
        title="(b) Mitochondrial Node 589 stoichiometry (h2 = 0.615, lambda_GC = 0.988)",
        annotations=[
            (2, 8_431_112, "Chr2:8.43 Mb (RECA2, 10.4 kb)\nGEMMA P_LRT = 3.89e-8 | EUR P = 2.89e-8", 0.01, 7.80, "#0d47a1"),
            (3, 3_470_104, "Chr3:3.47 Mb (AT3G11070, 0 bp, AtMitoCarta)\nGEMMA P_LRT = 1.89e-8 | LMM P = 5.77e-9", 0.50, 7.85, "#b71c1c"),
            (5, 22_028_000, "MRE11\n(P = 2.57e-6)", 0.80, 6.45, "#2e7d32"),
        ],
        ylim_top=9.6,
        is_prestrided=True,
    )

    ax2c = fig2.add_subplot(gs2[2, 0])
    plot_manhattan_ax(
        ax2c, r24_chr, r24_pos, r24_p, r24_msk, offsets, ticks, total_x,
        title="(c) Single 123 bp repeat R024 PE crossing (n = 348, h2 = 0.447, lambda_GC = 1.005)",
        annotations=[
            (1, 17_572_897, "OSB1 (AT1G47720)\n(P = 2.94e-5)", 0.015, 6.2, "#0d47a1"),
            (2, 746_098, "WHY3\n(P = 7.30e-5)", 0.30, 5.8, "#2e7d32"),
            (2, 12_612_701, "Chr2:12.61 Mb (near AtTIM10, AtMitoCarta)\nGEMMA P_LRT = 2.31e-9 | Joint-GLS P = 3.08e-8", 0.46, 7.85, "#b71c1c"),
        ],
        ylim_top=9.6,
        is_prestrided=True,
    )

    rng = np.random.default_rng(20261117)
    plot_box_from_tsv(fig2.add_subplot(gs2[0, 1]), box_df, "B1_mt_S3S4_decontam_gc", "2_1684015",
                      "Adj. RINT log2(S3/S4)", "(d) 2_1684015 (EMB2761)\nGEMMA P_LRT = 2.93e-9", rng)
    plot_box_from_tsv(fig2.add_subplot(gs2[0, 2]), box_df, "B1_mt_S3S4_pure_gc", "1_23149498",
                      "Adj. RINT pure S3/S4", "(e) 1_23149498 (mTERF25)\nGEMMA P_LRT = 1.32e-8", rng)
    plot_box_from_tsv(fig2.add_subplot(gs2[1, 1]), box_df, "C1_Node589_88bp_log2", "3_3470104",
                      "Adj. RINT Node 589", "(f) 3_3470104 (AT3G11070)\nGEMMA P_LRT = 1.89e-8", rng)
    plot_box_from_tsv(fig2.add_subplot(gs2[1, 2]), box_df, "C1_Node589_88bp_log2", "2_8431112",
                      "Adj. RINT Node 589", "(g) 2_8431112 (RECA2)\nGEMMA P_LRT = 3.89e-8", rng)
    plot_box_from_tsv(fig2.add_subplot(gs2[2, 1]), box_df, "A5_rep_R024_pe_cross", "2_12612701",
                      "Adj. RINT R024 PE", "(h) 2_12612701 (AtTIM10)\nGEMMA P_LRT = 2.31e-9", rng)
    plot_box_from_tsv(fig2.add_subplot(gs2[2, 2]), box_df, "B1_mt_S1S2_decontam_gc", "2_744882",
                      "Adj. RINT log2(S1/S2)", "(i) 2_744882 (WHY3 #1)\nGEMMA P_LRT = 1.79e-7", rng)

    for ext in ("pdf", "svg", "png"):
        fig2.savefig(os.path.join(OUT_DIR, f"figS_nuc_org_gwas_main.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig2)
    print("Clean figures rendered successfully!", flush=True)


if __name__ == "__main__":
    main()
