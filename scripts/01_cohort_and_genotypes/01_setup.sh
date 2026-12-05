#!/bin/bash
# env + downloads; run detached
set -u
G=/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas
mkdir -p $G/raw/snp_matrix_imputed $G/raw/ena $G/raw/arapheno $G/scripts $G/logs $G/tmp
cd $G
B=https://1001genomes.org/data/GMI-MPI/releases/v3.1
( cd raw/snp_matrix_imputed
  for f in 1001_SNP_MATRIX.tar.gz h5m2csv.py hdf5_demo.py; do
    curl -sS -L --retry 5 -C - -o $f $B/SNP_matrix_imputed_hdf5/$f; echo "curl $f rc=$?"
  done
  curl -sS -L -o README_v3.1 $B/README
  curl -sS -L -o vcf.md5 $B/1001genomes_snp-short-indel_only_ACGTN.vcf.gz.md5
  ls -l; md5sum 1001_SNP_MATRIX.tar.gz; sha256sum 1001_SNP_MATRIX.tar.gz
) > logs/download_matrix.log 2>&1 &
( cd raw/ena
  curl -sS -L --retry 3 -o PRJNA273563_read_run.tsv "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA273563&result=read_run&fields=run_accession,experiment_accession,sample_accession,secondary_sample_accession,sample_alias,sample_title,library_name,experiment_title,experiment_alias,run_alias,instrument_model,library_layout,library_strategy,library_source,read_count,base_count,scientific_name,tax_id&limit=0"
  echo rc=$?; wc -l PRJNA273563_read_run.tsv
  curl -sS -L --retry 3 -o PRJNA273563_sample.tsv "https://www.ebi.ac.uk/ena/portal/api/search?result=sample&query=study_accession%3DPRJNA273563&fields=sample_accession,secondary_sample_accession,sample_alias,sample_title,ecotype,cultivar,strain,description&limit=0"
  echo rc=$?; wc -l PRJNA273563_sample.tsv
) > logs/download_ena.log 2>&1 &
export MAMBA_ROOT_PREFIX=/home/jiazc/data24t/work-live/mamba
export HOME=/home/jiazc/data24t/work-live/home
export TMPDIR=$G/tmp
/home/jiazc/data24t/work-live/tools/bin/micromamba create -y -p /home/jiazc/data24t/work-live/mamba/envs/gwas-ath -c conda-forge -c bioconda python=3.11 gemma plink2 plink bcftools numpy pandas scipy matplotlib h5py > logs/env_create.log 2>&1
echo "env rc=$?" >> logs/env_create.log
wait
echo done > logs/setup.done
