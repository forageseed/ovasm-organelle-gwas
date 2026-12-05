#!/usr/bin/env python3
"""run -> 1001G ecotype id. Usage: 02_map_runs.py <gwas_dir> [genotype_sample_list]"""
import csv, sys, os, collections
G = sys.argv[1]
A = os.path.dirname(G.rstrip('/'))
geno = None
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
    geno = set(l.split()[0] for l in open(sys.argv[2]) if l.strip())
acc = {}
for r in csv.reader(open(f'{A}/meta/accessions_1001g.csv')):
    acc[r[0]] = dict(name=r[2], country=r[3], lat=r[5], lon=r[6], group=r[10], centre=r[1])
samp = {r['sample_accession']: r for r in csv.DictReader(open(f'{G}/raw/ena/PRJNA273563_sample.tsv'), delimiter='\t')}
runs = list(csv.DictReader(open(f'{G}/raw/ena/PRJNA273563_read_run.tsv'), delimiter='\t'))
summ = {}
sp = f'{A}/runs/m-ab83f1c/summary.tsv'
for r in csv.DictReader(open(sp), delimiter='\t'):
    summ[r['sample']] = r
all1135 = set(l.strip() for l in open(f'{A}/meta/all1135.list') if l.strip())
rows = []; problems = []
for r in runs:
    cands = {'sample_alias': r['sample_alias'].strip(), 'library_name': r['library_name'].strip(),
             'experiment_alias': r['experiment_alias'].strip()}
    s = samp.get(r['sample_accession'])
    if s: cands['sample_ecotype'] = s['ecotype'].strip()
    vals = set(v for v in cands.values() if v)
    status = 'ok'; eco = ''
    if len(vals) == 1:
        eco = vals.pop()
    else:
        # only accept when the sample-level fields agree; otherwise ambiguous
        status = 'ambiguous_fields:' + ';'.join(f'{k}={v}' for k, v in cands.items())
        sv = set(v for k, v in cands.items() if k in ('sample_alias', 'sample_ecotype') and v)
        if len(sv) == 1: eco = sv.pop(); status = 'ok_sample_fields_agree(' + status + ')'
    if eco and not eco.isdigit(): status = 'non_numeric_id:' + eco; eco_ok = ''
    rows.append([r, eco, status])
cnt = collections.Counter(e for _, e, s in rows if e and s.startswith('ok'))
out = open(f'{G}/run_to_ecotype.tsv', 'w')
hdr = ['run', 'ovasm_sample', 'ecotype_id', 'name', 'country', 'lat', 'lon', 'admixture_group', 'seq_centre', 'biosample', 'instrument', 'layout',
       'read_count', 'base_count', 'in_accessions', 'in_genotypes', 'runs_for_ecotype', 'in_all1135_list', 'in_m-ab83f1c_summary', 'summary_ecotype_agrees', 'map_status']
out.write('\t'.join(hdr) + '\n')
n = collections.Counter()
for r, eco, st in sorted(rows, key=lambda x: x[0]['run_accession']):
    a = acc.get(eco, {})
    smp = 'ath_' + r['run_accession']
    sm = summ.get(smp)
    agree = ''
    if sm is not None and sm.get('ecotype_id'):
        agree = 'yes' if sm['ecotype_id'] == eco else 'NO'
    ing = '' if geno is None else ('yes' if eco in geno else 'no')
    out.write('\t'.join([r['run_accession'], smp, eco, a.get('name', ''), a.get('country', ''), a.get('lat', ''), a.get('lon', ''), a.get('group', ''), a.get('centre', ''),
                         r['sample_accession'], r['instrument_model'], r['library_layout'], r['read_count'], r['base_count'],
                         'yes' if eco in acc else 'no', ing, str(cnt.get(eco, 0)), 'yes' if smp in all1135 else 'no',
                         'yes' if sm is not None else 'no', agree, st]) + '\n')
    n['runs'] += 1
    n['status_' + st.split(':')[0].split('(')[0]] += 1
    n['in_acc'] += eco in acc
    if geno is not None: n['in_geno'] += eco in geno
    n['in_summary'] += sm is not None
    if agree: n['summary_agree_' + agree] += 1
out.close()
print(dict(n))
ecos = set(e for _, e, s in rows if e)
print('distinct ecotypes mapped:', len(ecos), '| in accessions file:', len(ecos & set(acc)), '| accessions file size:', len(acc),
      '| accessions with no run:', sorted(set(acc) - ecos)[:20])
if geno is not None:
    print('genotype samples:', len(geno), '| ecotypes with run and genotype:', len(ecos & geno), '| genotype samples without run:', sorted(geno - ecos)[:20],
          '| run ecotypes without genotype:', sorted(ecos - geno)[:20])
print('ecotypes with >1 run:', {e: c for e, c in cnt.items() if c > 1})
print('non-ok:', [(r['run_accession'], s) for r, e, s in rows if s != 'ok'][:20])
print('instruments:', collections.Counter(r['instrument_model'] for r, _, _ in rows))
print('all1135.list runs missing from ENA table:', sorted(all1135 - set('ath_' + r['run_accession'] for r, _, _ in rows))[:10])
ath_summ = [s for s in summ if s.startswith('ath_')]
print('summary ath_ samples:', len(ath_summ), 'mapped:', sum(1 for s in ath_summ if any(('ath_' + r['run_accession']) == s and e in acc for r, e, _ in rows)))

NL = chr(10); TAB = chr(9)
with open(f'{G}/accessions_strata.tsv', 'w') as o:
    o.write(TAB.join(['ecotype_id', 'name', 'country', 'admixture_group', 'seq_centre', 'lat', 'lon']) + NL)
    for e, a in acc.items():
        o.write(TAB.join([e, a['name'], a['country'], a['group'], a['centre'], a['lat'], a['lon']]) + NL)
print('seq_centre (accessions table column 2):', collections.Counter(a['centre'] for a in acc.values()))
print('admixture groups:', collections.Counter(a['group'] for a in acc.values()))
