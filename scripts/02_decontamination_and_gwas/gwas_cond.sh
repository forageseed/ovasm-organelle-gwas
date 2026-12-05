#!/bin/bash
# gwas_cond.sh (claude-main 11-17): log2_mt_nuc quick scan conditioned on the lead SNP inside the chr2 mitochondrial
# insertion (chr2:3398726). The lead genotype joins the covariates before residualising.
G=/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas
E=/home/jiazc/data24t/work-live/mamba/envs/gwas-ath/bin
PY="/home/jiazc/data24t/work-live/PhytoOrga_AI_c/PhytoScience/.venv/bin/python -I"
t=log2_mt_nuc; W=$G/results/traits-v2-snapshot/$t; d=$W/fast_resid_cond; mkdir -p $d/in; cd $d || exit 1
ln -sf $W/with_mitotype/in/g.bed in/g.bed; ln -sf $W/with_mitotype/in/g.bim in/g.bim
rs=$(awk '$1 == 2 && $4 == 3398726 {print $2}' in/g.bim | head -1); echo "lead $rs" > cond.log
$PY - "$W/with_mitotype/in/g" "$rs" > lead.dosage <<'P'
import sys, numpy as np
pre, rs = sys.argv[1:3]
bim = [l.split()[1] for l in open(pre + ".bim")]; n = sum(1 for _ in open(pre + ".fam")); i = bim.index(rs)
b = (n + 3) // 4
with open(pre + ".bed", "rb") as f:
    f.seek(3 + i * b); raw = np.frombuffer(f.read(b), dtype=np.uint8)
g = np.array([(raw >> s) & 3 for s in (0, 2, 4, 6)]).T.reshape(-1)[:n]
m = {0: 2.0, 1: np.nan, 2: 1.0, 3: 0.0}
v = np.array([m[x] for x in g]); v[np.isnan(v)] = np.nanmean(v)
print("\n".join(f"{x:.4f}" for x in v))
P
paste -d' ' $W/with_mitotype/in/covar.txt lead.dosage > covar_plus.txt
$PY $G/scripts/gwas_resid.py $W/with_mitotype/in/g.fam covar_plus.txt in/g.fam >> cond.log 2>&1 || exit 2
$PY -c "
import numpy as np
y=[l.split()[5] for l in open('$W/with_mitotype/in/g.fam')]; v=[float(x) for x in open('lead.dosage')]
ok=[i for i,x in enumerate(y) if x not in ('NA','-9')]
a=np.array([v[i] for i in ok]); b=np.array([float(y[i]) for i in ok])
print('lead allele counts among used', {k:int((a.round()==k).sum()) for k in (0,1,2)}, 'r with trait', round(float(np.corrcoef(a,b)[0,1]),3))" >> cond.log
/usr/bin/time -v -o gemma.time nice -n 10 prlimit --as=34359738368 $E/gemma -bfile in/g -k $G/kinship/ath1135.maf05.cXX.txt -lmm 1 -maf 0.05 -miss 0.1 -outdir . -o $t > gemma.stdout 2>&1
echo "exit $?" > finished.txt
cat cond.log; grep -E "pve estimate|se\(pve\)" $t.log.txt | tr "\n" ";"; echo
awk 'NR>1 && $NF>0 {print $1, $3, $NF}' $t.assoc.txt | sort -g -k3,3 | head -12
echo "inside insertion:"; awk 'NR>1 && $1==2 && $3>=3239038 && $3<=3509765 {print $1,$3,$NF}' $t.assoc.txt | sort -g -k3,3 | head -3
