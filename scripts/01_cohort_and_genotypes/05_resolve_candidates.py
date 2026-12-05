#!/usr/bin/env python3
"""Resolve organelle-genome-maintenance candidates in the Araport11 GFF (never from remembered coordinates).
Usage: 05_resolve_candidates.py <gff> <out.tsv>
A symbol is 'resolved' only if exactly one locus matches (a) symbol= on a gene/mRNA line, or (b) a listed alias symbol,
or (c) a description regex. Task-supplied AGI ids are checked against the same evidence. Everything else is 'unresolved'
and is excluded from the check."""
import re, sys, collections

gff, out = sys.argv[1], sys.argv[2]
genes = {}                       # agi -> dict
text = collections.defaultdict(str)
syms = collections.defaultdict(set)
for l in open(gff):
    if l.startswith('#'):
        continue
    f = l.rstrip('\n').split('\t')
    if len(f) < 9 or f[2] not in ('gene', 'mRNA'):
        continue
    at = dict(x.split('=', 1) for x in f[8].split(';') if '=' in x)
    agi = at.get('ID', '').split('.')[0]
    if f[2] == 'gene':
        genes[agi] = dict(chr=f[0].replace('Chr', ''), start=int(f[3]), end=int(f[4]))
    for k in ('symbol', 'Alias'):
        for s in at.get(k, '').split(','):
            if s:
                syms[agi].add(s.upper())
    text[agi] += ' | '.join(at.get(k, '') for k in ('full_name', 'computational_description', 'curator_summary', 'Note')) + ' | '

# symbol, aliases that may appear as symbol= in the GFF, description regex, AGI given by the task (or None)
SPEC = [
    ('MSH1', [], None, 'AT3G24320'), ('RECA1', [], None, None), ('RECA2', [], None, 'AT2G19490'), ('RECA3', [], None, 'AT3G10140'),
    ('RADA', [], r'RadA-like', None), ('RECG1', ['RECG'], r'ortholog of the bacterial RecG', None),
    ('ODB1', ['RAD52-1'], r'\bODB1\b', None), ('MRE11', [], r'\| *MEIOTIC RECOMBINATION 11 *\|', None),
    ('WHY1', [], None, None), ('WHY2', [], r'Encodes WHY2\b|\| *WHIRLY 2 *\|', 'AT1G71260'), ('WHY3', [], None, None),
    ('OSB1', [], None, 'AT1G47720'), ('OSB2', [], r'\bOSB2\b', None), ('OSB3', [], None, None), ('OSB4', [], None, None),
    ('POLIA', ['POL1A', 'POLGAMMA2'], r'\| *polymerase gamma 2 *\|', None),
    ('POLIB', ['POL1B', 'POLGAMMA1'], r'\| *polymerase gamma 1 *\|', None),
    ('TWINKLE', [], r'Twinkle is a dual localized', None),
]
rows = []
for sym, aliases, rx, given in SPEC:
    by_sym = sorted(a for a, s in syms.items() if sym in s)
    by_alias = sorted(a for a, s in syms.items() if any(x in s for x in aliases))
    by_desc = sorted(a for a, t in text.items() if rx and re.search(rx, t))
    ev = []
    if by_sym: ev.append('symbol=' + sym + ':' + ','.join(by_sym))
    if by_alias: ev.append('alias_symbol(' + '/'.join(aliases) + '):' + ','.join(by_alias))
    if by_desc: ev.append('description:' + ','.join(by_desc))
    hits = set(by_sym) or set(by_alias) or set(by_desc)
    status, agi = 'unresolved', ''
    if given:
        agi = given
        support = given in set(by_sym) | set(by_alias) | set(by_desc)
        status = 'resolved' if (given in genes and support) else 'unresolved'
        ev.insert(0, 'AGI given in task' + ('' if support else ' but NOT supported by GFF text'))
    elif len(hits) == 1:
        agi = hits.pop()
        allh = set(by_sym) | set(by_alias) | set(by_desc)
        status = 'resolved' if allh == {agi} else 'unresolved'
        if status == 'unresolved': ev.append('conflicting evidence')
    elif len(hits) > 1:
        ev.append('ambiguous')
    g = genes.get(agi) if status == 'resolved' else None
    if status == 'resolved' and (g is None or not g['chr'].isdigit()):
        status = 'unresolved'; ev.append('no nuclear gene record')
    rows.append([sym, agi if status == 'resolved' else '', 'gene', g['chr'] if g and status == 'resolved' else '',
                 g['start'] if g and status == 'resolved' else '', g['end'] if g and status == 'resolved' else '', status, '; '.join(ev),
                 text.get(agi, '')[:140].replace('\t', ' ') if agi else ''])

# RFL cluster(s) on chr1, defined from the annotation: PPR/TPR genes named RFLn / RPFn (symbol or curator text)
rfl = []
for agi, g in genes.items():
    if g['chr'] != '1':
        continue
    t = text[agi]
    named = any(re.fullmatch(r'(RFL|RPF)\d+', s) for s in syms[agi]) or re.search(r'\bRFL\d+\b|RNA processing factor \d', t, re.I)
    ppr = re.search(r'entatricopeptide|etratricopeptide|\bPPR\b|RNA processing factor', t, re.I)
    if named and ppr:
        rfl.append((g['start'], g['end'], agi, ','.join(sorted(s for s in syms[agi] if re.fullmatch(r'(RFL|RPF)\d+', s)))))
rfl.sort()
clusters = []
for s, e, agi, sy in rfl:
    if clusters and s - clusters[-1]['end'] <= 500000:
        clusters[-1]['end'] = max(clusters[-1]['end'], e); clusters[-1]['genes'].append(agi + ('(' + sy + ')' if sy else ''))
    else:
        clusters.append(dict(start=s, end=e, genes=[agi + ('(' + sy + ')' if sy else '')]))
for i, c in enumerate(clusters, 1):
    rows.append([f'RFL_cluster_chr1_{i}', '', 'interval', '1', c['start'], c['end'], 'resolved',
                 f"{len(c['genes'])} RFL/RPF-named PPR genes chained at <=500 kb: " + ','.join(c['genes']), ''])
with open(out, 'w') as o:
    o.write('# built by 05_resolve_candidates.py from ' + gff + '\n')
    o.write('symbol\tagi\ttype\tchr\tstart\tend\tstatus\tevidence\tgff_text\n')
    for r in rows:
        o.write('\t'.join(str(x) for x in r) + '\n')
for r in rows:
    print('\t'.join(str(x) for x in r[:8]))
