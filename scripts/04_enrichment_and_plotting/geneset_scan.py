#!/usr/bin/env python3
"""Per-SNP p-value dump for gene-set enrichment (geneset-enrich-v1).

Same model as new-pheno-gwas-v1 Track 1 (exact REML Joint-GLS, EUR_NONCLONE, same
covariates, RINT, MAF >= 0.05, missingness <= 0.10, nuMt/nuPt masks), for the 20 Track 1
traits plus the 6 core nuc-org-v2 traits. Read-only on existing caches; writes only to
results/geneset-enrich-v1/. Output: pvals.npy (traits x SNPs, float32, NaN = not tested),
snps.npz (chr, pos, masked), traits.tsv (name, n, lam, pve, min_p).
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy import stats

A = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001"
G = A + "/gwas"
TR1 = G + "/results/new-pheno-gwas-v1"
OUT = G + "/results/geneset-enrich-v1"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, TR1)
from shared_tiered_gwas import load_bim_and_masks
from nuc_org_v2_fast_gwas import rint, build_design, load_nuclear_organelle_masks
from exact_joint_gls_scan import exact_joint_reml

LIMIT = int(os.environ.get("LIMIT_TRAITS", "0"))  # smoke test: first N traits only
MAX_SNPS = int(os.environ.get("MAX_SNPS", "0"))    # smoke test: first N SNPs only

TRACK1 = [
    ("N1_mt_IR_pe_cross", ["N1_mt_IR_log_exp", "D_chr2_numt_copy_est"]),
    ("N1_mt_DR_pe_cross", ["N1_mt_DR_log_exp", "D_chr2_numt_copy_est"]),
    ("N1_mt_DR_vs_IR_diff", ["N1_mt_DR_log_exp", "N1_mt_IR_log_exp", "D_chr2_numt_copy_est"]),
    ("N2_mt_fork_entropy_pure", ["N2_fork_pure_mean_reads", "D_chr2_numt_copy_est"]),
    ("N2_mt_fork_entropy_all12", ["N2_fork_all12_mean_reads", "D_chr2_numt_copy_est"]),
    ("N2_mt_branch_instab_pc1", ["D_chr2_numt_copy_est"]),
    ("N3_joint_mt_pt_het_pc1", ["D3_mt_pure_sites_n", "D3_pt_pure_sites_n", "D_chr2_numt_copy_est"]),
    ("N3_mt_vs_pt_het_log2ratio", ["D3_mt_pure_sites_n", "D3_pt_pure_sites_n", "D_chr2_numt_copy_est"]),
    ("N3_joint_mt_pt_core_rcv_pc1", ["D_chr2_numt_copy_est"]),
    ("N3_mt_vs_pt_core_rcv_diff", ["D_chr2_numt_copy_est"]),
    ("N4_pt_IR_vs_SSC_log2ratio", []),
    ("N4_pt_quadripartite_dev", []),
    ("N5_mt_CG_to_TA_het_share", ["N5_mt_cg_to_ta_tested", "D_chr2_numt_copy_est"]),
    ("N5_mt_oxidative_GC_to_TA_het_share", ["N5_mt_ox_gc_to_ta_tested", "D_chr2_numt_copy_est"]),
    ("N5_mt_indel_het_share", ["N5_mt_indel_tested", "D_chr2_numt_copy_est"]),
    ("N5_pt_CG_to_TA_het_share", ["N5_pt_cg_to_ta_tested"]),
    ("N5_pt_transversion_het_share", ["N5_pt_ox_gc_to_ta_tested", "N5_pt_other_tv_tested"]),
    ("N5_pt_Ts_over_Tv_log2ratio", ["N5_pt_cg_to_ta_tested", "N5_pt_other_tv_tested"]),
    ("N5_pt_indel_het_share", ["N5_pt_indel_tested"]),
    ("N5_joint_CG_to_TA_het_share", ["N5_mt_cg_to_ta_tested", "N5_pt_cg_to_ta_tested", "D_chr2_numt_copy_est"]),
]
CORE = [(t, ["D_chr2_numt_copy_est"]) for t in (
    "B1_mt_S3S4_decontam_gc", "B1_mt_S3S4_pure_gc", "C1_Node589_88bp_log2",
    "A5_rep_R024_pe_cross", "B1_mt_S1S2_decontam_gc", "B1_mt_L2_subcircle_decontam_gc")]
SPECS = CORE + TRACK1
BASE_CONT = ["mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median",
             "mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad"]
BASE_CAT = ["machine", "seq_centre", "mt_snp_haplogroup_coarse"]


def main():
    t0 = time.time()
    bfile = G + "/geno/ath1135.maf05"
    fam = [l.split()[1] for l in open(bfile + ".fam")]
    fam_pos = {e: i for i, e in enumerate(fam)}
    K_full = np.loadtxt(G + "/kinship/ath1135.maf05.cXX.txt")
    df = pd.read_csv(TR1 + "/track1_1001g/track1_phenotypes.tsv", sep="\t", dtype={"ecotype_id": str})
    print(f"cohort n={len(df)}", flush=True)
    specs = SPECS[:LIMIT] if LIMIT else SPECS

    masks = load_nuclear_organelle_masks()
    bim_ch, bim_pos, bim_id, snp_masked = load_bim_and_masks(bfile, masks)
    M = len(bim_id) if not MAX_SNPS else min(MAX_SNPS, len(bim_id))

    cont = [c for c in BASE_CONT if c in df.columns]
    cat = [c for c in BASE_CAT if c in df.columns]
    models, ucache = [], {}
    for tname, extra in specs:
        extra = [c for c in extra if c in df.columns]
        sub = df.dropna(subset=["ecotype_id", tname] + cont + extra).copy().reset_index(drop=True)
        sub = sub[sub["ecotype_id"].isin(fam_pos)].reset_index(drop=True)
        raw = sub[tname].astype(float).values
        nu = len(np.unique(raw))
        if len(sub) < 200 or np.std(raw) < 1e-8 or nu < 5:
            print(f"SKIP {tname} n={len(sub)} uniq={nu}", flush=True)
            continue
        y = rint(raw) if nu >= 8 else (raw - raw.mean()) / max(raw.std(), 1e-12)
        X = build_design(sub, cont + extra, cat)
        ids = tuple(sub["ecotype_id"].tolist())
        f_idx = np.array([fam_pos[e] for e in ids], dtype=np.int64)
        lam, pve, y_unit, Q, w, ev, U, dof = exact_joint_reml(y, X, K_full[np.ix_(f_idx, f_idx)])
        ucache.setdefault(ids, (f_idx, U))
        models.append(dict(trait=tname, n=len(ids), ids=ids, lam=float(lam), pve=float(pve),
                           y_unit=y_unit, Q=Q, w=w, dof=int(dof)))
        print(f"null {tname}: n={len(ids)} lam={lam:.3g} pve={pve:.3f}", flush=True)

    P = np.full((len(models), M), np.nan, dtype=np.float32)
    N_fam = len(fam)
    bpl = (N_fam + 3) // 4
    lut = np.array([2.0, np.nan, 1.0, 0.0])
    by_ids = {}
    for k, m in enumerate(models):
        by_ids.setdefault(m["ids"], []).append(k)
    CH = 8192
    with open(bfile + ".bed", "rb") as fh:
        assert fh.read(3) == b"\x6c\x1b\x01"
        for s in range(0, M, CH):
            e = min(s + CH, M)
            raw = np.frombuffer(fh.read((e - s) * bpl), dtype=np.uint8).reshape(e - s, bpl)
            gc = np.empty((e - s, bpl * 4), dtype=np.uint8)
            gc[:, 0::4] = raw & 3; gc[:, 1::4] = (raw >> 2) & 3
            gc[:, 2::4] = (raw >> 4) & 3; gc[:, 3::4] = (raw >> 6) & 3
            G_all = lut[gc[:, :N_fam]].T
            msk = snp_masked[s:e]
            for ids, ks in by_ids.items():
                f_idx, U = ucache[ids]
                Gs = G_all[f_idx, :]
                n = len(f_idx)
                nanm = np.isnan(Gs)
                miss = nanm.sum(0)
                mean = np.nansum(Gs, 0) / np.maximum(n - miss, 1)
                af = mean / 2
                ok = (miss <= 0.10 * n) & (np.minimum(af, 1 - af) >= 0.05) & (~msk)
                v = np.where(ok)[0]
                if not len(v):
                    continue
                Gv = Gs[:, v].copy()
                if nanm[:, v].any():
                    r, c = np.where(nanm[:, v]); Gv[r, c] = mean[v[c]]
                H = U.T @ Gv
                for k in ks:
                    m = models[k]
                    Gw = H * m["w"][:, None]
                    QtG = m["Q"].T @ Gw
                    den = np.maximum((Gw * Gw).sum(0) - (QtG * QtG).sum(0), 1e-30)
                    cr = m["y_unit"] @ Gw
                    r2 = np.clip(cr * cr / den, 0, 1 - 1e-15)
                    P[k, s + v] = stats.f.sf(m["dof"] * r2 / (1 - r2), 1, m["dof"])
            if (s // CH) % 40 == 0:
                print(f"  {e}/{M} {time.time()-t0:.0f}s", flush=True)

    np.save(OUT + "/pvals.npy", P)
    np.savez(OUT + "/snps.npz", chr=bim_ch[:M], pos=bim_pos[:M], masked=snp_masked[:M])
    with open(OUT + "/traits.tsv", "w") as f:
        f.write("trait\tn\tlam\tpve\tmin_p\tlead_chr\tlead_pos\n")
        for k, m in enumerate(models):
            j = int(np.nanargmin(P[k]))
            f.write(f"{m['trait']}\t{m['n']}\t{m['lam']:.4g}\t{m['pve']:.4f}\t{P[k, j]:.3e}\t{bim_ch[j]}\t{bim_pos[j]}\n")
    print(f"DONE {len(models)} traits x {M} SNPs in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
