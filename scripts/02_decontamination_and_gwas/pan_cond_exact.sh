#!/bin/bash
# pan_cond_exact.sh <trait> <rs>: conditional scan with the SNP dosage as a gemma covariate (-c: intercept + dosage) on the
# covariate-residual phenotype of <trait>/fast_resid. Unlike fast_resid_cond_<rs> (dosage removed by OLS before the mixed
# model), the SNP is conditioned on inside the mixed model. -> <trait>/cond_exact_<rs>/
set -uo pipefail
t=$1; rs=$2
G=/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas
E=/home/jiazc/data24t/work-live/mamba/envs/gwas-ath/bin
PY="/home/jiazc/data24t/work-live/PhytoOrga_AI_c/PhytoScience/.venv/bin/python -I"
BFILE=$G/geno/ath1135.maf05; KIN=$G/kinship/ath1135.maf05.cXX.txt
W=$G/results/pan-traits-v1/$t; d=$W/cond_exact_$rs
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 TMPDIR=$G/tmp
L="nice -n 10 prlimit --as=34359738368"
mkdir -p $d/in; cd $d
cp $W/fast_resid/in/g.fam in/g.fam; ln -sf $BFILE.bed in/g.bed; ln -sf $BFILE.bim in/g.bim
$L $PY $G/scripts/gwas_lead_dosage.py $BFILE $rs | awk '{print 1, $1}' > in/covar.txt || exit 3
/usr/bin/time -v -o gemma.time $L $E/gemma -bfile in/g -k $KIN -c in/covar.txt -lmm 1 -maf 0.05 -miss 0.1 -outdir . -o $t > gemma.stdout 2>&1
echo "exit $?" > done.txt
echo "cond_exact $t finished $(date '+%F %T') $(cat done.txt)"
