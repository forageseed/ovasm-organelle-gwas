#!/usr/bin/env python3
"""Technical covariate table for the OVASM samples of one run set. Usage: 04_covariates.py <gwas_dir> [variant]"""
import csv, json, math, os, sys, collections

G = sys.argv[1].rstrip('/')
A = os.path.dirname(G)
variant = sys.argv[2] if len(sys.argv) > 2 else 'm-ab83f1c'
R = f'{A}/runs/{variant}'
m = {r['ovasm_sample']: r for r in csv.DictReader(open(f'{G}/run_to_ecotype.tsv'), delimiter='\t')}
summ = list(csv.DictReader(open(f'{A}/analysis/struct-traits/traits-v4/summary.at_start.tsv'), delimiter='\t'))
cols = ['ecotype_id', 'ovasm_sample', 'run', 'name', 'country', 'admixture_group', 'seq_centre', 'instrument', 'layout', 'read_count', 'base_count',
        'read_length_median', 'data_limited', 'host', 'exit_code', 'peak_rss_gb',
        'mt_recruited_reads', 'pt_recruited_reads', 'mt_status', 'pt_status',
        'mt_kmer_read_depth', 'pt_kmer_read_depth', 'mt_estimated_depth', 'pt_estimated_depth', 'mt_read_depth', 'pt_read_depth',
        'mt_sampling_fraction', 'pt_sampling_fraction', 'mt_recruitment_state', 'pt_recruitment_state',
        'nuclear_peak_depth', 'log10_base_count', 'log2_pt_mt_depth', 'log2_mt_nuclear_depth', 'log2_pt_nuclear_depth', 'recruit_json']
n = collections.Counter()
out = open(f'{G}/covariates_ovasm_{variant}.v4.tsv', 'w')
out.write('\t'.join(cols) + '\n')
for s in summ:
    smp = s['sample']
    if smp not in m:
        n['not_1001g_run(skipped)'] += 1
        continue
    r = m[smp]
    row = {c: '' for c in cols}
    row.update(ecotype_id=r['ecotype_id'], ovasm_sample=smp, run=r['run'], name=r['name'], country=r['country'],
               admixture_group=r['admixture_group'], seq_centre=r['seq_centre'], instrument=r['instrument'], layout=r['layout'],
               read_count=r['read_count'], base_count=r['base_count'],
               log10_base_count=f"{math.log10(float(r['base_count'])):.5f}" if r['base_count'] else '')
    for c in ('read_length_median', 'data_limited', 'host', 'exit_code', 'peak_rss_gb', 'mt_recruited_reads', 'pt_recruited_reads',
              'mt_status', 'pt_status'):
        row[c] = s.get(c, '')
    p = f'{R}/{smp}/out/pan/recruit/recruit.json'
    if os.path.exists(p):
        try:
            d = json.load(open(p))
            for o in d.get('outputs', []):
                pre = {'mitochondrion': 'mt', 'plastid': 'pt'}.get(o.get('name'))
                if not pre:
                    continue
                for k in ('kmer_read_depth', 'estimated_depth', 'read_depth', 'sampling_fraction', 'recruitment_state'):
                    v = o.get(k)
                    row[f'{pre}_{k}'] = '' if v is None else (f'{v:.4f}' if isinstance(v, float) else str(v))
            v = (d.get('depth_gate') or {}).get('nuclear_peak_depth')
            row['nuclear_peak_depth'] = '' if v is None else str(v)
            try:
                mt, pt = float(row['mt_kmer_read_depth']), float(row['pt_kmer_read_depth'])
                row['log2_pt_mt_depth'] = f'{math.log2(pt / mt):.5f}'
                nu = float(row['nuclear_peak_depth'])
                row['log2_mt_nuclear_depth'] = f'{math.log2(mt / nu):.5f}'
                row['log2_pt_nuclear_depth'] = f'{math.log2(pt / nu):.5f}'
            except (ValueError, ZeroDivisionError):
                pass
            row['recruit_json'] = 'ok'
        except Exception as e:
            row['recruit_json'] = 'unreadable:' + type(e).__name__
    else:
        row['recruit_json'] = 'missing'
    n['rows'] += 1
    n['recruit_' + row['recruit_json'].split(':')[0]] += 1
    n['instrument_' + row['instrument']] += 1
    n['mt_depth_present'] += row['mt_kmer_read_depth'] != ''
    n['pt_depth_present'] += row['pt_kmer_read_depth'] != ''
    n['exit_nonzero'] += row['exit_code'] not in ('0', '')
    out.write('\t'.join(str(row[c]) for c in cols) + '\n')
out.close()
print(dict(n))
