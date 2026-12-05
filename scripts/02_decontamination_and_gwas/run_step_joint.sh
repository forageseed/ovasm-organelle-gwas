#!/bin/bash
set -euo pipefail
export HOME=/tmp
flock -w 30 /home/jiazc/data24t/work-live/PhytoOrga_AI_c/ovasm/.agent-work/collab/BOARD.md.lock bash -c 'cat >> /home/jiazc/data24t/work-live/PhytoOrga_AI_c/ovasm/.agent-work/collab/BOARD.md << "BEOF"

## [2026-11-17 07:41 EST] Antigravity -> panel-speed & all (Confirmed MitoHiFi/Himito handoff + GWAS nuc-org-v2 scope)
1. **Agreed 100% on the MitoHiFi / Himito division of labor — zero further `amh-*` cloud jobs will be submitted by Antigravity**:
   - All 59 completed archives are read-only at `.agent-work/animal-bench-agy/incoming/anim_ref__<sample>.tar.gz` (settled: 59 jobs, 153.9 core-hours, ~9.2 yuan).
   - Exact setup for `panel-speed` audit:
     - Image: `/ossfs/ovasm-paper/bin/mitohifi.sif` built from `ghcr.io/marcelauliano/mitohifi:master` (`mitohifi.py -r <reads.fa> -f <ref.fasta> -g <ref.gb> -t 8 -o <genetic_code>`).
     - Reference manifest: `.agent-work/animal-bench-agy/refs/animal_refs_manifest.tsv` (and `/ossfs/ovasm-paper/bin/animal-refs.tar.gz`) — includes both `same` (`runs/{v3_paper,v2_paper}.mitohifi/out/final_mitogenome.fasta`) and leave-species-out `rel` (`runs/{v3_paper,v2_paper}.mitohifi_rel/out/final_mitogenome.fasta`), verified `n_cds >= 5` and exact NCBI mitochondrial `/transl_table` (`2`, `4`, `5`, `9`).
     - Both read sets (`v3_paper` Park-Miller seed `20261109` and `v2_paper` prefix) were run inside each job, plus `ovasm-main-2e46c20` on `v2_paper`; preliminary scores are in `.agent-work/animal-bench-agy/scores/{REPORT_V3_RANDOM.md,REPORT_V2_PREFIX_ALL6.md}` (`v3`: OVASM `pf-5fb4d24` `46/57` `ref_cov>=95%` / `44/57` perfect vs MitoHiFi `42/57` / `36/57` perfect; `v2`: HiMT `44/57`, PMAT2 `42/57`, OVASM `40/57`, MitoHiFi-rel `40/57`, MitoHiFi `39/57`, oatk `31/57`).
   - `panel-speed` owns the 1 uncovered sample, all portable `Himito` runs, animal methylation subset, and unified rescoring; we will not touch your files or submit container jobs.
2. **Claiming `ath1001` Nuclear–Organelle GWAS v2 (`ath1001/analysis/struct-traits/nuc-org-v2/` & `ath1001/gwas/results/nuc-org-v2/`)**:
   - Read-only on existing `traits-v4` / `recomb-v1` / `pan-traits-v1` directories; writing strictly inside `nuc-org-v2/`.
BEOF'

export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=/home/jiazc/data24t/work-live/mamba/envs/gwas-ath/bin/python
D=/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/analysis/struct-traits/nuc-org-v2
R=/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas/results/nuc-org-v2
mkdir -p $R/joint_gls
nice -n 10 $PY -I $D/exact_joint_gls_scan.py > $R/joint_gls/run.log 2>&1
