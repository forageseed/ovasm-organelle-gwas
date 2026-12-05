#!/usr/bin/env python3
"""1001G imputed SNP matrix (HDF5, 0/1 per accession) -> PLINK bed/bim/fam.
Usage: h5_to_bed.py <imputed_snps_binary.hdf5> <out_prefix>
Value 1 -> homozygous A1 (written as allele 'B' = non-reference), 0 -> homozygous A2 ('A' = reference), <0 -> missing.
The binary matrix carries no nucleotide alleles, so A/B are placeholders."""
import sys, h5py, numpy as np
h5, out = sys.argv[1], sys.argv[2]
f = h5py.File(h5, 'r')
print('datasets:', {k: (f[k].shape, f[k].dtype) for k in f.keys()})
for k in f.keys():
    print(k, 'attrs:', {a: (v if np.size(v) < 20 else np.shape(v)) for a, v in f[k].attrs.items()})
acc = [a.decode() if isinstance(a, bytes) else str(a) for a in f['accessions'][:]]
pos = f['positions'][:]
regions = f['positions'].attrs['chr_regions']
chrs = f['positions'].attrs.get('chrs', None)
snps = f['snps']
ns, na = snps.shape
assert na == len(acc) and ns == len(pos), (snps.shape, len(acc), len(pos))
with open(out + '.fam', 'w') as o:
    for a in acc: o.write(f'{a} {a} 0 0 0 -9\n')
chrom = np.zeros(ns, dtype=np.int8)
for i, (s, e) in enumerate(regions):
    c = chrs[i] if chrs is not None else i + 1
    c = c.decode() if isinstance(c, bytes) else str(c)
    chrom[s:e] = int(c.lower().replace('chr', ''))
assert (chrom > 0).all()
with open(out + '.bim', 'w') as o:
    for c, p in zip(chrom, pos): o.write(f'{c}\t{c}_{p}\t0\t{p}\tB\tA\n')
pad = (-na) % 4
vals = set(); nmiss = 0
with open(out + '.bed', 'wb') as o:
    o.write(bytes([0x6c, 0x1b, 0x01]))
    step = 50000
    for s in range(0, ns, step):
        g = snps[s:s + step]
        if s == 0 or s // step % 40 == 0: vals |= set(np.unique(g).tolist())
        code = np.full(g.shape, 1, dtype=np.uint8)      # 01 = missing
        code[g == 0] = 3                                  # hom A2
        code[g == 1] = 0                                  # hom A1
        nmiss += int((code == 1).sum())
        if pad: code = np.concatenate([code, np.zeros((code.shape[0], pad), dtype=np.uint8)], axis=1)
        c4 = code.reshape(code.shape[0], -1, 4)
        b = c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)
        o.write(b.astype(np.uint8).tobytes())
print('snps', ns, 'accessions', na, 'values seen (sampled chunks)', sorted(vals), 'missing calls', nmiss)
print('per-chrom snps', {int(c): int((chrom == c).sum()) for c in np.unique(chrom)})
