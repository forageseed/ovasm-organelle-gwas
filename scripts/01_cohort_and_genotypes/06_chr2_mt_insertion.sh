#!/bin/bash
# Locate the chr2 pericentromeric mitochondrial insertion in TAIR10 by aligning the reference mitochondrial genome to chr2.
set -euo pipefail
G=/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001/gwas
FA=/home/jiazc/data24t/projects/import24/jiazc/At_genome/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa
MM=/home/jiazc/data24t/work-live/mamba/envs/pobench-lh-1/bin/minimap2
W=$G/mask; mkdir -p $W; cd $W
python3 - "$FA" <<'EOF'
import sys
name=None; out=None
want={'2':'chr2.fa','Mt':'mt.fa','M':'mt.fa','ChrM':'mt.fa','Chr2':'chr2.fa'}
for l in open(sys.argv[1]):
    if l.startswith('>'):
        name=l[1:].split()[0]
        if out: out.close()
        out=open(want[name],'w') if name in want else None
        if out: out.write('>'+name+'\n')
        print('seq',name)
    elif out: out.write(l)
if out: out.close()
EOF
prlimit --as=$((16*1024*1024*1024)) $MM -x asm5 -t 4 --secondary=no chr2.fa mt.fa > mt_vs_chr2.asm5.paf 2> minimap2.log
prlimit --as=$((16*1024*1024*1024)) $MM -x asm20 -t 4 -N 50 -p 0.1 chr2.fa mt.fa > mt_vs_chr2.asm20.paf 2>> minimap2.log
python3 - <<'EOF'
import collections
def load(p):
    r=[]
    for l in open(p):
        f=l.split('\t')
        r.append(dict(qs=int(f[2]),qe=int(f[3]),ts=int(f[7]),te=int(f[8]),m=int(f[9]),bl=int(f[10]),mapq=int(f[11])))
    return r
for name in ('asm5','asm20'):
    h=[x for x in load(f'mt_vs_chr2.{name}.paf') if x['bl']>=1000 and x['m']/x['bl']>=0.95]
    h.sort(key=lambda x:x['ts'])
    # merge target intervals within 50 kb
    cl=[]
    for x in h:
        if cl and x['ts']-cl[-1][1]<=50000: cl[-1][1]=max(cl[-1][1],x['te']); cl[-1][2]+=x['te']-x['ts']; cl[-1][3]+=1
        else: cl.append([x['ts'],x['te'],x['te']-x['ts'],1])
    print(name,'hits >=1 kb and >=95% id:',len(h),'aligned target bp:',sum(x['te']-x['ts'] for x in h))
    for c in sorted(cl,key=lambda c:-c[2])[:8]:
        print('  chr2:%d-%d span %d bp, aligned %d bp in %d blocks'%(c[0]+1,c[1],c[1]-c[0],c[2],c[3]))
    if name=='asm5':
        best=max(cl,key=lambda c:c[2])
        open('chr2_mt_insertion.bed','w').write('2\t%d\t%d\tchr2_mt_insertion_TAIR10\n'%(best[0],best[1]))
        print('MASK chr2:%d-%d (1-based inclusive start), written to mask/chr2_mt_insertion.bed (BED, 0-based start)'%(best[0]+1,best[1]))
EOF
