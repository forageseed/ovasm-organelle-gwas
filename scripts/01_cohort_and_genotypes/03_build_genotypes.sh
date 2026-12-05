#!/bin/bash
# extract matrix -> bed -> filter -> kinship -> PCs
set -euo pipefail
G=/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas
ENV=/home/jiazc/data24t/work-live/mamba/envs/gwas-ath
export PATH=$ENV/bin:$PATH TMPDIR=$G/tmp
LIM=$((32*1024*1024*1024))
cd $G; mkdir -p geno logs
R=raw/snp_matrix_imputed
[ -d $R/extracted ] || { mkdir -p $R/extracted; tar xzf $R/1001_SNP_MATRIX.tar.gz -C $R/extracted; }
find $R/extracted -type f -exec ls -l {} \;
H5=$(find $R/extracted -name 'imputed_snps_binary.hdf5' | head -1)
prlimit --as=$LIM python -I scripts/h5_to_bed.py $H5 geno/ath1135.imputed.raw 2>&1 | tee logs/h5_to_bed.log
T=8
prlimit --as=$LIM plink2 --bfile geno/ath1135.imputed.raw --freq --missing --out geno/ath1135.imputed.raw --threads $T --memory 16000 > logs/plink_raw_stats.log 2>&1
prlimit --as=$LIM plink2 --bfile geno/ath1135.imputed.raw --max-alleles 2 --snps-only --maf 0.05 --geno 0.1 --make-bed --out geno/ath1135.maf05 --threads $T --memory 16000 > logs/plink_filter.log 2>&1
grep -E "variants|samples" geno/ath1135.maf05.log
# kinship (centered), timed
mkdir -p kinship; cd kinship
# gemma needs a non-missing phenotype column to keep everyone: use a dummy fam
mkdir -p in; ln -sf ../../geno/ath1135.maf05.bed in/g.bed; ln -sf ../../geno/ath1135.maf05.bim in/g.bim
awk '{print $1,$2,0,0,0,1}' ../geno/ath1135.maf05.fam > in/g.fam
/usr/bin/time -v -o ../logs/kinship.time prlimit --as=$LIM gemma -bfile in/g -gk 1 -maf 0.05 -miss 0.1 -outdir . -o ath1135.maf05 > ../logs/kinship.log 2>&1
cd ..
grep -E "Elapsed|Maximum resident" logs/kinship.time
# PCs: LD-pruned SNPs, 10 PCs
prlimit --as=$LIM plink2 --bfile geno/ath1135.maf05 --indep-pairwise 50kb 0.5 --out geno/ath1135.maf05.prune --threads $T --memory 16000 > logs/plink_prune.log 2>&1
/usr/bin/time -v -o logs/pca.time prlimit --as=$LIM plink2 --bfile geno/ath1135.maf05 --extract geno/ath1135.maf05.prune.prune.in --pca 10 --out geno/ath1135.maf05.pca --threads $T --memory 16000 > logs/plink_pca.log 2>&1
wc -l geno/ath1135.maf05.prune.prune.in geno/ath1135.maf05.pca.eigenvec
cat geno/ath1135.maf05.pca.eigenval | tr '\n' ' '
cut -d' ' -f2 geno/ath1135.maf05.fam > geno/samples.txt
python3 scripts/02_map_runs.py $G geno/samples.txt | tee logs/map_runs.log
echo BUILD_DONE
