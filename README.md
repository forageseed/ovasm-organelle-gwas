# ovasm-organelle-gwas

Reproducible analysis scripts for *Arabidopsis thaliana* nuclear–organelle genome-wide association studies (GWAS), four-tier decontamination, 284-level fine maternal-haplogroup conditioning, and HiFi physical assembly-graph calibration accompanying the OVASM manuscript.

> 配套仓库：OVASM 拟南芥 1001 Genomes（*n* = 745 / 去污染 EUR *n* = 618）细胞器结构与遗传稳定性表型的四重去污染、Joint-GLS/GEMMA 关联扫描、284 精细母系单倍群条件检验及 *n* = 59 HiFi 物理校准全套分析脚本。

---

## Repository Structure

```text
ovasm-organelle-gwas/
├── config/
│   ├── nuc_org_v2_specs.json                 # Phenotype specifications & extra nuMt covariates
│   └── table_artifact_elimination_stages.tsv # Stage-by-stage artifact elimination audit
└── scripts/
    ├── 01_cohort_and_genotypes/              # 1001G sample QC, SNP matrix conversion, covariates & Chr2 nuMt
    ├── 02_decontamination_and_gwas/          # Four-tier decontamination, Joint-GLS, GEMMA, Meff, permutations & conditioning
    ├── 03_curated_and_hifi_calibration/      # 15 curated short-read traits (T1-T15) & 30 HiFi physical traits (n=59)
    └── 04_enrichment_and_plotting/           # AtMitoCarta/TAIR10 window enrichment & publication figure scripts
```

## Method Summary

1. **Four-Tier Decontamination Pipeline (`02_decontamination_and_gwas/`, `03_curated_and_hifi_calibration/`)**
   - **Tier 1 (Nuclear-homology masking & Chr2 nuclear-excess subtraction):** Aligns 1,299 mitochondrial and 2,643 plastid pan-graph nodes against TAIR10 and MTPT intervals (`BLASTn v2.17.0+`, ≥31 bp, ≥90% identity) to isolate nuclear-free pure cores ($\mathcal{C}_{\mathrm{mt,pure}}$ 43 nodes / 18,934 bp; $\mathcal{C}_{\mathrm{pt,pure}}$ 60 nodes / 23,009 bp) and the Chr2-homologous core ($\mathcal{C}_{\mathrm{mt,Chr2}}$ 104 nodes / 61,250 bp), subtracts per-sample Chr2 nuclear excess, and masks ±30 kb flanking 71 nuMt/nuPt intervals (retaining 1,653,468 SNPs).
   - **Tier 2 (GC–length ridge detrending & instrument adjustment):** Fits per-sample length-weighted quadratic ridge regression ($\lambda_{\mathrm{ridge}} = 10^{-3}$) on pure cores in Python to remove intra-library PCR/tagmentation GC–length curvature, alongside unlumped adjustment for all 91 sequencing machine IDs.
   - **Tier 3 (Founder-bottleneck & near-clonal pruning):** Removes 96 USA accessions (eliminating HPG1/MTc01 clonal confounding) and applies greedy kinship pruning ($r_{ij} > 0.95$, pruning 31 accessions while keeping higher mitochondrial depth) to obtain **n = 618** independent Eurasian accessions from the **n = 745** QC-passed core cohort.
   - **Tier 4 (Kinship LMM & 284 fine maternal-haplogroup conditioning):** Controls nuclear population structure via standardized GRM in REML P3D/EMMAX Joint-GLS and exact GEMMA (`v0.98.5`, `-lmm 4 -c`), followed by within-haplogroup demeaned partial correlation and fixed-effect conditioning across 34-level lumped and all 284 fine maternal haplogroups, leave-one-center-out audits, median mt/nuc depth splits (`n = 309` vs `309`), 50,000 MVN & 10,000 stratified permutations, and AtMitoCarta/TAIR10 ±10/25/50 kb Fisher window scans.

2. **Significance Thresholds (`compute_meff_and_appendix.py`, `shared_tiered_gwas.py`)**
   - Linkage pruning (`PLINK2 v2.0.0-a.7.13`, `--indep-pairwise 50 5 0.2`) yields $M_{\mathrm{eff}} = 156{,}371$ independent SNPs.
   - Single-trait genome-wide significance: $P = 3.20 \times 10^{-7}$ ($-\log_{10} P = 6.50$).
   - 15-trait study-wide Li–Ji threshold ($12.0$ effective independent traits): $P = 2.66 \times 10^{-8}$ ($-\log_{10} P = 7.57$).

## Usage Note on Local Paths

The scripts preserve the exact production parameters executed on our compute cluster (`/home/jiazc/data24t/...`). When reproducing from exported input tables (`OVASM_Supplementary_Tables.xlsx` Tables S4–S6, 1001 Genomes VCF/BED genotype matrices, TAIR10/Araport11 GFF, and AtMitoCarta gene lists), update the top-level directory constants (`BASE_DIR`, genotype PLINK prefixes, or `ATMITO_TSV`) at the header of the target script or set `OVASM_GWAS_ROOT` accordingly.

## License & Related Repository

- License: [MIT](LICENSE)
- Core OVASM assembler, PanReconstruct & MethylProfile: [https://github.com/forageseed/ovasm](https://github.com/forageseed/ovasm)
