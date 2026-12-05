#!/usr/bin/env python3
"""Extract named SNPs from a PLINK bed as a table: ecotype_id, snp_<id> (count of allele A1; empty if missing)."""
import argparse, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--bfile', required=True)
ap.add_argument('--snps', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
want = [s for s in a.snps.split(',') if s]
ids = [l.split()[1] for l in open(a.bfile + '.fam')]
N = len(ids)
bpl = (N + 3) // 4
idx = {}
for i, l in enumerate(open(a.bfile + '.bim')):
    r = l.split('\t')[1]
    if r in want:
        idx[r] = i
miss = [s for s in want if s not in idx]
if miss:
    sys.exit(f'ERROR: SNP ids not in {a.bfile}.bim: {miss}')
lut = {0: '2', 1: '', 2: '1', 3: '0'}
cols = {}
with open(a.bfile + '.bed', 'rb') as fh:
    for s in want:
        fh.seek(3 + idx[s] * bpl)
        raw = np.frombuffer(fh.read(bpl), dtype=np.uint8)
        g = np.stack([(raw >> sh) & 3 for sh in (0, 2, 4, 6)], axis=1).reshape(-1)[:N]
        cols[s] = [lut[int(x)] for x in g]
with open(a.out, 'w') as o:
    o.write('ecotype_id\t' + '\t'.join('snp_' + s for s in want) + '\n')
    for i, e in enumerate(ids):
        o.write(e + '\t' + '\t'.join(cols[s][i] for s in want) + '\n')
