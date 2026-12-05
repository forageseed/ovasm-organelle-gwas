#!/usr/bin/env python3
"""
Render unified Main Figure 6 (fig6_ath_population_main.{pdf,svg,png}) AND
updated Supplementary GWAS Figure (figS_nuc_org_gwas_main.{pdf,svg,png}),
incorporating empirical raw phenotype distribution histograms alongside
Arabidopsis (2n=10, Chr1-Chr5) Manhattan plots and lead-SNP genotype boxplots.
"""
import math
import os
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PAN_ROOT = "/home/jiazc/data24t/projects/ovasm-paper-pan"
A = PAN_ROOT + "/ath1001"
T3_DIR = A + "/analysis/struct-traits/traits-v3"
D_DIR = A + "/analysis/struct-traits/nuc-org-v2"
V1_DIR = A + "/gwas/results/pan-traits-v1"
OUT_READY = A + "/gwas/results/nuc-org-v2/paper_ready"
ASSOC_DIR = OUT_READY + "/assoc_joint_gls"
FIG_DIR = PAN_ROOT + "/figures"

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


def load_v1_assoc_p_clean(assoc_path):
    pvals = []
    with open(assoc_path) as f:
        hdr = f.readline().split()
        ic, ips, ip = hdr.index("chr"), hdr.index("ps"), hdr.index("p_wald")
        for line in f:
            s = line.split()
            ch, ps = int(s[ic]), int(s[ips])
            if not (ch == 2 and 3_180_000 <= ps <= 3_570_000):
                pvals.append(max(float(s[ip]), 1e-300))
    return np.array(pvals, dtype=np.float64)


def plot_trait_hist(ax, vals, xlabel, title, color="#3b6fb6", vline0=True, bins=32):
    v = vals[np.isfinite(vals)]
    q01, q99 = np.percentile(v, [0.5, 99.5])
    span = q99 - q01
    lo, hi = q01 - 0.08 * span, q99 + 0.08 * span
    v_clip = v[(v >= lo) & (v <= hi)]
    cnts, edges, _ = ax.hist(v_clip, bins=bins, color=color, alpha=0.62, edgecolor="white", linewidth=0.45, density=False)
    if len(v_clip) > 30 and np.std(v_clip) > 1e-6:
        kde = gaussian_kde(v_clip, bw_method=0.28)
        xs = np.linspace(edges[0], edges[-1], 200)
        bw = edges[1] - edges[0]
        ax.plot(xs, kde(xs) * len(v_clip) * bw, color="#1a252f", linewidth=1.25, alpha=0.9)
    med = float(np.median(v))
    iqr = float(np.percentile(v, 75) - np.percentile(v, 25))
    ax.axvline(med, color="#b71c1c", linestyle="-", linewidth=1.1, label=f"med={med:.2f}\nIQR={iqr:.2f}")
    if vline0 and lo < 0 < hi:
        ax.axvline(0.0, color="#616161", linestyle=":", linewidth=0.85)
    ax.set_xlabel(xlabel, fontsize=7.8)
    ax.set_ylabel(f"Accessions (n={len(v)})", fontsize=7.9)
    ax.set_title(title, fontsize=8.3, fontweight="bold", loc="left", pad=4)
    ax.legend(loc="upper left" if med > (lo + hi) / 2 else "upper right", fontsize=6.6, frameon=True, framealpha=0.88)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_manhattan_ax(ax, chrs, poss, pvals, masked, offsets, ticks, total_x, title,
                      gw_thr=3.195e-7, sug_thr=1.0e-5, annotations=None, ylim_top=9.5):
    lp = -np.log10(np.clip(pvals, 1e-300, 1.0))
    xs = np.array([offsets[int(c)] for c in chrs], dtype=np.float64) + poss
    idx_arr = np.arange(len(lp))
    keep_bg = (lp >= 3.2) | ((lp >= 2.0) & ((idx_arr % 20) == 0)) | (lp < 2.0)
    palette = {1: "#2b5c8f", 2: "#5b8fd9", 3: "#2b5c8f", 4: "#5b8fd9", 5: "#2b5c8f"}

    for ch in range(1, 6):
        m = (chrs == ch) & (~masked) & keep_bg
        ax.scatter(xs[m], lp[m], s=4.8, c=palette[ch], alpha=0.82, linewidths=0, rasterized=True)
        hi = (chrs == ch) & (~masked) & (lp >= -math.log10(gw_thr))
        if np.any(hi):
            ax.scatter(xs[hi], lp[hi], s=14.5, c="#c0392b", alpha=0.95, linewidths=0.25, edgecolors="#7b241c", zorder=4)

    ax.axhline(-math.log10(gw_thr), color="#b71c1c", linestyle="--", linewidth=0.85, alpha=0.85)
    ax.axhline(-math.log10(sug_thr), color="#616161", linestyle=":", linewidth=0.75, alpha=0.75)

    ax.set_ylim(0, ylim_top)
    ax.set_xlim(-1_000_000, total_x + 1_000_000)
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks], fontsize=8.0)
    ax.set_ylabel(r"$-\log_{10}(P)$", fontsize=8.2)
    ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if annotations:
        for ach, apos, label, tx_frac, ty_val, col in annotations:
            ax_x = offsets[ach] + apos
            near = (chrs == ach) & (np.abs(poss - apos) <= 8000)
            ay = float(np.max(lp[near])) if np.any(near) else 6.5
            ax.scatter([ax_x], [ay], s=25, c=col, zorder=6, edgecolors="black", linewidths=0.4)
            ax.annotate(
                label,
                xy=(ax_x, ay),
                xytext=(tx_frac * total_x, ty_val),
                fontsize=6.9,
                fontweight="bold",
                color=col,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.75, mutation_scale=6.5, shrinkA=2, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.19", fc="white", ec=col, lw=0.55, alpha=0.95),
                zorder=7,
            )


def plot_mini_box(ax, box_df, tname, rs, title, rng):
    sub = box_df[(box_df["trait"] == tname) & (box_df["rs"] == rs)]
    g0 = sub[sub["genotype_dosage"] == 0]["covar_adjusted_rint"].values
    g2 = sub[sub["genotype_dosage"] == 2]["covar_adjusted_rint"].values
    bp = ax.boxplot(
        [g0, g2], positions=[0, 1], widths=0.46, patch_artist=True, showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.45),
        boxprops=dict(linewidth=0.8), whiskerprops=dict(linewidth=0.8), capprops=dict(linewidth=0.8),
    )
    cols = ["#4e79a7", "#e15759"]
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.42)
    for idx_g, (arr, col) in enumerate(zip([g0, g2], cols)):
        jit = rng.uniform(-0.14, 0.14, size=len(arr))
        ax.scatter(np.full(len(arr), idx_g) + jit, arr, s=9.0, c=col, alpha=0.66, edgecolors="none", rasterized=True)
    ax.axhline(0.0, color="#9e9e9e", linestyle=":", linewidth=0.75)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Ref\n({len(g0)})", f"Alt\n({len(g2)})"], fontsize=7.4)
    ax.set_ylabel("Adj. RINT", fontsize=7.6)
    ax.set_title(title, fontsize=7.8, fontweight="bold", loc="left", pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(OUT_READY, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"

    # Load 1001G structural tables & EUR_NONCLONE raw traits
    rep_df = pd.read_csv(os.path.join(T3_DIR, "col0_large_repeat_copies_by_sample.tsv"), sep="\t")
    tr_v3 = pd.read_csv(os.path.join(T3_DIR, "traits_by_run.v3.tsv"), sep="\t")
    rep_m = rep_df.merge(tr_v3[["sample", "admixture_group", "mt_pav_block1"]], on="sample", how="left")

    box_df = pd.read_csv(os.path.join(OUT_READY, "boxplot_genotype_source_data.tsv"), sep="\t")
    eur_ids = set(box_df[box_df["trait"] == "B1_mt_S3S4_decontam_gc"]["ecotype_id"].astype(str).unique())
    v2_df = pd.read_csv(os.path.join(D_DIR, "nuc_org_v2_traits.tsv"), sep="\t", dtype={"ecotype_id": str})
    df_eur = v2_df[v2_df["ecotype_id"].isin(eur_ids)].copy().reset_index(drop=True)

    offsets, ticks, total_x = compute_cum_offsets()
    s3s4_chr, s3s4_pos, s3s4_p, s3s4_msk = load_saved_gz("B1_mt_S3S4_decontam_gc")
    n589_chr, n589_pos, n589_p, n589_msk = load_saved_gz("C1_Node589_88bp_log2")
    r24_chr, r24_pos, r24_p, r24_msk = load_saved_gz("A5_rep_R024_pe_cross")
    v1_pt_p = load_v1_assoc_p_clean(os.path.join(V1_DIR, "B_pt_core_rcv", "fast_resid_fullbatch", "B_pt_core_rcv.assoc.txt"))

    # =========================================================================
    # 1. MAIN FIGURE 6: Arabidopsis Pan-Graph, 1001G Structure, Trait Histograms & GWAS
    # =========================================================================
    fig = plt.figure(figsize=(16.6, 12.8), dpi=300)
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.86, 2.30], hspace=0.28)

    # Top row (a-d)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], width_ratios=[1.02, 1.02, 1.04, 1.08], wspace=0.28)

    axa = fig.add_subplot(gs_top[0, 0])
    labels_a = ["De novo\n(48f)", "Heuristic\n(47f)", "Rel-wt\n(47f)", "pan-v4\n(47f)", "Release\npanel", "Release\nreads"]
    rates_a = [40.7, 7.7, 6.9, 3.7, 1.3, 0.7]
    cols_a = ["#b0bec5", "#90caf9", "#64b5f6", "#42a5f5", "#1e88e5", "#0d47a1"]
    bars_a = axa.bar(np.arange(len(rates_a)), rates_a, width=0.58, color=cols_a, edgecolor="#263238", linewidth=0.5)
    for rect, v in zip(bars_a, rates_a):
        axa.text(rect.get_x() + rect.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    axa.set_xticks(np.arange(len(labels_a)))
    axa.set_xticklabels(labels_a, fontsize=7.0)
    axa.set_ylim(0, 47.5)
    axa.set_ylabel("Wrong anchor-end joins (%)", fontsize=8.1)
    axa.set_title("(a) Arabidopsis LOO wrong-join stepdown\n(v2 recall 99.91%, median 3 mols)", fontsize=8.4, fontweight="bold", loc="left", pad=4)
    axa.spines["top"].set_visible(False)
    axa.spines["right"].set_visible(False)

    axb = fig.add_subplot(gs_top[0, 1])
    bins_r = np.linspace(0.6, 2.8, 34)
    r1_b0 = rep_m[rep_m["mt_pav_block1"] == 0]["R1_depth"].dropna().values
    r1_b1 = rep_m[rep_m["mt_pav_block1"] == 1]["R1_depth"].dropna().values
    r2_all = rep_m["R2_depth"].dropna().values
    axb.hist(r1_b0, bins=bins_r, color="#4e79a7", alpha=0.78, label=f"Large1, no Blk1 (n={len(r1_b0)})")
    axb.hist(r1_b1, bins=bins_r, color="#e15759", alpha=0.78, label=f"Large1, +6.2 kb Blk1 (n={len(r1_b1)})")
    axb.hist(r2_all, bins=bins_r, histtype="step", color="#2e7d32", linewidth=1.45, label="Large2 (533/534 2-copy)")
    axb.axvline(1.5, color="#424242", linestyle="--", linewidth=0.85)
    axb.set_xlabel("Normalized 31-mer depth (copies)", fontsize=7.9)
    axb.set_ylabel("1001G runs (n = 534)", fontsize=8.1)
    axb.set_title("(b) Large1 (6.59 kb) bimodal copy depth\nco-segregating with 6.2 kb Block 1", fontsize=8.4, fontweight="bold", loc="left", pad=4)
    axb.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.9)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)

    axc = fig.add_subplot(gs_top[0, 2])
    geo_order = [("asia", "Asia"), ("central_europe", "C. Eur"), ("germany", "Germany"), ("western_europe", "W. Eur"), ("spain", "Spain")]
    f_l1, f_b1, x_lbls = [], [], []
    for gkey, glbl in geo_order:
        sub_g = rep_m[rep_m["admixture_group"] == gkey]
        if len(sub_g) > 0:
            f_l1.append(float((sub_g["R1_copies"] == 2).mean()))
            f_b1.append(float((sub_g["mt_pav_block1"] == 1).mean()))
            x_lbls.append(f"{glbl}\n(n={len(sub_g)})")
    xg = np.arange(len(x_lbls))
    w_bar = 0.35
    b_l1 = axc.bar(xg - w_bar / 2, f_l1, width=w_bar, color="#c62828", alpha=0.85, label="Large1 2 copies (Class 1)")
    axc.bar(xg + w_bar / 2, f_b1, width=w_bar, color="#f28e2b", alpha=0.85, label="6.2 kb Block 1 present")
    for rect in b_l1:
        h = rect.get_height()
        axc.text(rect.get_x() + rect.get_width() / 2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, color="#8e0000", fontweight="bold")
    axc.set_xticks(xg)
    axc.set_xticklabels(x_lbls, fontsize=7.1)
    axc.set_ylim(0, 0.88)
    axc.set_ylabel("Carrier frequency", fontsize=8.1)
    axc.set_title("(c) Longitudinal cline across Eurasia\n(ARI = 0.925 mt vs. pt haplogroups)", fontsize=8.4, fontweight="bold", loc="left", pad=4)
    axc.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.9)
    axc.spines["top"].set_visible(False)
    axc.spines["right"].set_visible(False)

    axd = fig.add_subplot(gs_top[0, 3])
    pv_v1 = np.sort(v1_pt_p[v1_pt_p > 0])
    n_v1 = len(pv_v1)
    exp_v1 = -np.log10((np.arange(1, n_v1 + 1) - 0.5) / n_v1)
    obs_v1 = -np.log10(pv_v1)
    idx_v1 = np.unique(np.concatenate([np.arange(min(1800, n_v1)), np.geomspace(1800, n_v1 - 1, num=800, dtype=int)]))
    axd.plot(exp_v1[idx_v1], obs_v1[idx_v1], linestyle="none", marker=".", markersize=3.0, color="#8e24aa", alpha=0.88,
             label="91 mach, no GC detrend (63 false hits)")
    for label, gz_name, col in [
        ("Large1 S3/S4 Joint-GLS (lam=1.009)", "B1_mt_S3S4_decontam_gc", "#c62828"),
        ("Node 589 Joint-GLS (lam=0.988)", "C1_Node589_88bp_log2", "#1565c0"),
        ("R024 PE Joint-GLS (lam=1.005)", "A5_rep_R024_pe_cross", "#2e7d32"),
    ]:
        df_g = pd.read_csv(os.path.join(ASSOC_DIR, f"{gz_name}.joint_gls.assoc.tsv.gz"), sep="\t")
        df_g = df_g[df_g["numt_nupt_masked"] == 0]
        p_tail = np.sort(df_g[df_g["p_joint_gls"] < 0.01]["p_joint_gls"].values)
        p_bulk = np.sort(df_g[df_g["p_joint_gls"] >= 0.01]["p_joint_gls"].values)
        n_est = len(p_tail) + 20 * len(p_bulk)
        ranks_tail = np.arange(1, len(p_tail) + 1)
        ranks_bulk = len(p_tail) + 10 + 20 * np.arange(len(p_bulk))
        exp_all = -np.log10(np.concatenate([(ranks_tail - 0.5) / n_est, (ranks_bulk - 0.5) / n_est]))
        obs_all = -np.log10(np.concatenate([p_tail, p_bulk]))
        idx = np.unique(np.concatenate([np.arange(min(1800, len(obs_all))), np.geomspace(min(1800, len(obs_all) - 1), len(obs_all) - 1, num=800, dtype=int)]))
        axd.plot(exp_all[idx], obs_all[idx], linestyle="none", marker=".", markersize=3.0, color=col, alpha=0.88, label=label)
    axd.plot([0, 6.5], [0, 6.5], color="#424242", linestyle="--", linewidth=0.85)
    axd.set_xlim(0, 6.5)
    axd.set_ylim(0, 11.2)
    axd.set_xlabel(r"Expected $-\log_{10}(P)$", fontsize=7.9)
    axd.set_ylabel(r"Observed $-\log_{10}(P)$", fontsize=8.1)
    axd.set_title("(d) Artifact decontamination QQ\n(plastid false peaks: 118 -> 63 -> 0)", fontsize=8.4, fontweight="bold", loc="left", pad=4)
    axd.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92)
    axd.spines["top"].set_visible(False)
    axd.spines["right"].set_visible(False)

    # Bottom 3 rows x 3 columns: [Col 1: Raw Phenotype Histogram | Col 2: A. thaliana Chr1-Chr5 Manhattan | Col 3: Genotype Boxplots]
    gs_bot = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=outer[1], width_ratios=[0.82, 2.25, 1.25], hspace=0.44, wspace=0.24)

    # Row 1: Large1 log2(S3/S4)
    plot_trait_hist(
        fig.add_subplot(gs_bot[0, 0]),
        df_eur["B1_mt_S3S4_decontam_gc"].astype(float).values,
        xlabel="Raw decontam log2(S3 / S4)",
        title="(e) Trait dist: Large1 log2(S3/S4)",
        color="#c62828",
        bins=32,
    )
    plot_manhattan_ax(
        fig.add_subplot(gs_bot[0, 1]), s3s4_chr, s3s4_pos, s3s4_p, s3s4_msk, offsets, ticks, total_x,
        title="(f) A. thaliana (Chr1-Chr5) GWAS: Large1 log2(S3/S4) (h2 = 0.627, lam_GC = 1.009)",
        annotations=[
            (2, 1_684_015, "Chr2:1.68 Mb (EMB2761 & PPR AT2G04860, AtMitoCarta)\nGEMMA P_LRT = 2.93e-9 | Joint-GLS P = 2.26e-8", 0.34, 7.80, "#b71c1c"),
        ],
        ylim_top=9.5,
    )

    # Row 2: Node 589 stoichiometry
    plot_trait_hist(
        fig.add_subplot(gs_bot[1, 0]),
        df_eur["C1_Node589_88bp_log2"].astype(float).values,
        xlabel="Raw log2((Node589 + 0.02 D)/D)",
        title="(g) Trait dist: Node 589 stoich",
        color="#1565c0",
        bins=32,
    )
    plot_manhattan_ax(
        fig.add_subplot(gs_bot[1, 1]), n589_chr, n589_pos, n589_p, n589_msk, offsets, ticks, total_x,
        title="(h) A. thaliana (Chr1-Chr5) GWAS: Node 589 stoichiometry (h2 = 0.615, lam_GC = 0.988)",
        annotations=[
            (2, 8_431_112, "Chr2:8.43 Mb (RECA2, 10.4 kb, AtMitoCarta)\nGEMMA P_LRT = 3.89e-8 | Joint-GLS P = 1.44e-7", 0.01, 7.80, "#0d47a1"),
            (3, 3_470_104, "Chr3:3.47 Mb (AT3G11070 / SAM50, 0 bp, AtMitoCarta)\nGEMMA P_LRT = 1.89e-8 | Joint-GLS P = 8.39e-8", 0.49, 7.85, "#b71c1c"),
            (5, 22_028_000, "MRE11 / AtSLP2\n(P = 2.57e-6)", 0.81, 6.05, "#2e7d32"),
        ],
        ylim_top=9.5,
    )

    # Row 3: 123 bp repeat R024 PE crossing
    plot_trait_hist(
        fig.add_subplot(gs_bot[2, 0]),
        df_eur["A5_rep_R024_pe_cross"].dropna().astype(float).values,
        xlabel="Raw log2((obs_alt + 0.5)/(E + 0.5))",
        title="(i) Trait dist: 123 bp R024 PE",
        color="#2e7d32",
        bins=28,
    )
    plot_manhattan_ax(
        fig.add_subplot(gs_bot[2, 1]), r24_chr, r24_pos, r24_p, r24_msk, offsets, ticks, total_x,
        title="(j) A. thaliana (Chr1-Chr5) GWAS: 123 bp R024 PE crossing (n = 348, h2 = 0.447)",
        annotations=[
            (1, 17_572_897, "OSB1 (AT1G47720)\n(P = 2.94e-5)", 0.015, 6.20, "#0d47a1"),
            (2, 746_098, "WHY3 / AT2G02750\n(P = 7.30e-5)", 0.28, 5.75, "#2e7d32"),
            (2, 12_612_701, "Chr2:12.61 Mb (near AtTIM10, AtMitoCarta)\nGEMMA P_LRT = 2.31e-9 | Joint-GLS P = 3.08e-8", 0.47, 7.80, "#b71c1c"),
        ],
        ylim_top=9.5,
    )

    # Right column (k): 3x2 grid of genotype boxplots
    gs_h = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=gs_bot[:, 2], hspace=0.46, wspace=0.36)
    rng = np.random.default_rng(20261117)
    plot_mini_box(fig.add_subplot(gs_h[0, 0]), box_df, "B1_mt_S3S4_decontam_gc", "2_1684015",
                  "(k) 2_1684015 (EMB2761/PPR)\nP_LRT = 2.93e-9", rng)
    plot_mini_box(fig.add_subplot(gs_h[0, 1]), box_df, "B1_mt_S3S4_pure_gc", "1_23149498",
                  "1_23149498 (mTERF25)\nP_LRT = 1.32e-8", rng)
    plot_mini_box(fig.add_subplot(gs_h[1, 0]), box_df, "C1_Node589_88bp_log2", "3_3470104",
                  "3_3470104 (SAM50, 0 bp)\nP_LRT = 1.89e-8", rng)
    plot_mini_box(fig.add_subplot(gs_h[1, 1]), box_df, "C1_Node589_88bp_log2", "2_8431112",
                  "2_8431112 (RECA2)\nP_LRT = 3.89e-8", rng)
    plot_mini_box(fig.add_subplot(gs_h[2, 0]), box_df, "A5_rep_R024_pe_cross", "2_12612701",
                  "2_12612701 (AtTIM10)\nP_LRT = 2.31e-9", rng)
    plot_mini_box(fig.add_subplot(gs_h[2, 1]), box_df, "B1_mt_S1S2_decontam_gc", "2_744882",
                  "2_744882 (AT2G02750/WHY3)\nP_LRT = 1.79e-7", rng)

    for out_base in (
        os.path.join(FIG_DIR, "fig6_ath_population_main"),
        os.path.join(OUT_READY, "fig6_ath_population_main"),
    ):
        for ext in ("pdf", "svg", "png"):
            fig.savefig(f"{out_base}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # =========================================================================
    # 2. ALSO UPDATE figS_nuc_org_gwas_main WITH M_eff THRESHOLD & HISTOGRAMS
    # =========================================================================
    fig2 = plt.figure(figsize=(16.4, 10.6), dpi=300)
    gs2 = gridspec.GridSpec(3, 4, width_ratios=[0.85, 2.30, 0.72, 0.72], hspace=0.44, wspace=0.26)

    plot_trait_hist(fig2.add_subplot(gs2[0, 0]), df_eur["B1_mt_S3S4_decontam_gc"].astype(float).values,
                    "Raw decontam log2(S3 / S4)", "(a) Large1 log2(S3/S4) dist", "#c62828", bins=32)
    plot_manhattan_ax(
        fig2.add_subplot(gs2[0, 1]), s3s4_chr, s3s4_pos, s3s4_p, s3s4_msk, offsets, ticks, total_x,
        title="(b) A. thaliana (2n=10, Chr1-Chr5): Large1 log2(S3/S4) (h2 = 0.627, lam_GC = 1.009)",
        annotations=[(2, 1_684_015, "Chr2:1.68 Mb (EMB2761 & PPR AT2G04860, AtMitoCarta)\nGEMMA P_LRT = 2.93e-9 | Joint-GLS P = 2.26e-8", 0.34, 7.80, "#b71c1c")],
        ylim_top=9.5,
    )
    rng2 = np.random.default_rng(20261117)
    plot_mini_box(fig2.add_subplot(gs2[0, 2]), box_df, "B1_mt_S3S4_decontam_gc", "2_1684015", "(c) 2_1684015 (EMB2761/PPR)\nP_LRT = 2.93e-9", rng2)
    plot_mini_box(fig2.add_subplot(gs2[0, 3]), box_df, "B1_mt_S3S4_pure_gc", "1_23149498", "(d) 1_23149498 (mTERF25)\nP_LRT = 1.32e-8", rng2)

    plot_trait_hist(fig2.add_subplot(gs2[1, 0]), df_eur["C1_Node589_88bp_log2"].astype(float).values,
                    "Raw log2((Node589 + 0.02 D)/D)", "(e) Node 589 stoich dist", "#1565c0", bins=32)
    plot_manhattan_ax(
        fig2.add_subplot(gs2[1, 1]), n589_chr, n589_pos, n589_p, n589_msk, offsets, ticks, total_x,
        title="(f) A. thaliana (2n=10, Chr1-Chr5): Node 589 stoichiometry (h2 = 0.615, lam_GC = 0.988)",
        annotations=[
            (2, 8_431_112, "Chr2:8.43 Mb (RECA2, 10.4 kb, AtMitoCarta)\nGEMMA P_LRT = 3.89e-8 | Joint-GLS P = 1.44e-7", 0.01, 7.80, "#0d47a1"),
            (3, 3_470_104, "Chr3:3.47 Mb (AT3G11070 / SAM50, 0 bp, AtMitoCarta)\nGEMMA P_LRT = 1.89e-8 | Joint-GLS P = 8.39e-8", 0.49, 7.85, "#b71c1c"),
            (5, 22_028_000, "MRE11 / AtSLP2\n(P = 2.57e-6)", 0.81, 6.05, "#2e7d32"),
        ],
        ylim_top=9.5,
    )
    plot_mini_box(fig2.add_subplot(gs2[1, 2]), box_df, "C1_Node589_88bp_log2", "3_3470104", "(g) 3_3470104 (SAM50, 0 bp)\nP_LRT = 1.89e-8", rng2)
    plot_mini_box(fig2.add_subplot(gs2[1, 3]), box_df, "C1_Node589_88bp_log2", "2_8431112", "(h) 2_8431112 (RECA2)\nP_LRT = 3.89e-8", rng2)

    plot_trait_hist(fig2.add_subplot(gs2[2, 0]), df_eur["A5_rep_R024_pe_cross"].dropna().astype(float).values,
                    "Raw log2((obs_alt + 0.5)/(E + 0.5))", "(i) 123 bp R024 PE dist", "#2e7d32", bins=28)
    plot_manhattan_ax(
        fig2.add_subplot(gs2[2, 1]), r24_chr, r24_pos, r24_p, r24_msk, offsets, ticks, total_x,
        title="(j) A. thaliana (2n=10, Chr1-Chr5): 123 bp R024 PE crossing (n = 348, h2 = 0.447)",
        annotations=[
            (1, 17_572_897, "OSB1 (AT1G47720)\n(P = 2.94e-5)", 0.015, 6.20, "#0d47a1"),
            (2, 746_098, "WHY3 / AT2G02750\n(P = 7.30e-5)", 0.28, 5.75, "#2e7d32"),
            (2, 12_612_701, "Chr2:12.61 Mb (near AtTIM10, AtMitoCarta)\nGEMMA P_LRT = 2.31e-9 | Joint-GLS P = 3.08e-8", 0.47, 7.80, "#b71c1c"),
        ],
        ylim_top=9.5,
    )
    plot_mini_box(fig2.add_subplot(gs2[2, 2]), box_df, "A5_rep_R024_pe_cross", "2_12612701", "(k) 2_12612701 (AtTIM10)\nP_LRT = 2.31e-9", rng2)
    plot_mini_box(fig2.add_subplot(gs2[2, 3]), box_df, "B1_mt_S1S2_decontam_gc", "2_744882", "(l) 2_744882 (AT2G02750/WHY3)\nP_LRT = 1.79e-7", rng2)

    for ext in ("pdf", "svg", "png"):
        fig2.savefig(os.path.join(OUT_READY, f"figS_nuc_org_gwas_main.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig2)
    print("Both Main Figure 6 and Supplementary GWAS Figure with phenotype histograms rendered!", flush=True)


if __name__ == "__main__":
    main()
