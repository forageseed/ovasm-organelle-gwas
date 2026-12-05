#!/usr/bin/env python3
"""Summarise a GEMMA association table: lambda, top loci with nearest genes (genome-wide and with the flagged interval
removed), candidate-gene check with a matched-window enrichment test, Manhattan, QQ."""
import argparse, json, os, re
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--assoc', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--gff', required=True)
ap.add_argument('--candidates', required=True)
ap.add_argument('--name', default='trait')
ap.add_argument('--top', type=int, default=10)
ap.add_argument('--clump-kb', type=float, default=100)
ap.add_argument('--cand-kb', type=float, default=50)
ap.add_argument('--mask-bed', default=None)
ap.add_argument('--mask-flank-kb', type=float, default=50)
ap.add_argument('--gemma-log', default=None)
ap.add_argument('--prep-json', default=None)
ap.add_argument('--perm-json', default=None)
ap.add_argument('--enrich-n', type=int, default=2000)
a = ap.parse_args()

d = pd.read_csv(a.assoc, sep='\t')
pcol = 'p_wald' if 'p_wald' in d.columns else [c for c in d.columns if c.startswith('p_')][0]
d = d[np.isfinite(d[pcol]) & (d[pcol] > 0)].copy()
d['chr'] = d['chr'].astype(int)
d['ps'] = d['ps'].astype(int)
d = d.sort_values(['chr', 'ps']).reset_index(drop=True)


def lam_of(p):
    return float(np.median(stats.chi2.isf(p, 1)) / stats.chi2.ppf(0.5, 1)) if len(p) else float('nan')


# flagged interval(s): mask +- flank
flag = np.zeros(len(d), dtype=bool)
core = np.zeros(len(d), dtype=bool)
masks = []
if a.mask_bed and os.path.exists(a.mask_bed):
    for l in open(a.mask_bed):
        f = l.split()
        if len(f) < 3 or l.startswith('#'):
            continue
        c, s, e = int(f[0].replace('Chr', '')), int(f[1]) + 1, int(f[2])
        fl = int(a.mask_flank_kb * 1000)
        masks.append(dict(name=f[3] if len(f) > 3 else 'mask', chr=c, start=s, end=e, flagged_start=max(1, s - fl), flagged_end=e + fl))
        flag |= ((d.chr == c) & (d.ps >= s - fl) & (d.ps <= e + fl)).values
        core |= ((d.chr == c) & (d.ps >= s) & (d.ps <= e)).values
d['flagged'] = flag
p = d[pcol].values
lam = lam_of(p)
bonf = 0.05 / len(d)
res = {'trait': a.name, 'n_snps_tested': int(len(d)), 'p_column': pcol, 'lambda_gc': lam,
       'lambda_gc_excluding_flagged_interval': lam_of(p[~flag]), 'bonferroni_0.05': bonf,
       'n_snps_below_bonferroni': int((p < bonf).sum()), 'n_snps_below_bonferroni_outside_flagged': int((p[~flag] < bonf).sum()),
       'n_snps_below_1e-5': int((p < 1e-5).sum()), 'min_p': float(p.min())}
if a.prep_json and os.path.exists(a.prep_json):
    pj = json.load(open(a.prep_json))
    res['n_used'] = pj.get('n_used')
    res['sample_filter_steps'] = pj.get('steps')
    res['covariates_used'] = pj.get('covariates_used')
    res['transform'] = pj.get('transform')
    res['binary'] = pj.get('binary')
    for k, v in pj.items():
        if k.startswith('n_cases') or k.startswith('n_controls') or k == 'minor_class_count':
            res[k] = v
if a.gemma_log and os.path.exists(a.gemma_log):
    pat = re.compile(r'## (pve estimate in the null model|se\(pve\) in the null model|number of analyzed individuals|number of covariates|number of analyzed SNPs) = (\S+)')
    for l in open(a.gemma_log):
        m = pat.match(l.strip())
        if m:
            res['gemma ' + m.group(1)] = float(m.group(2))
perm = None
if a.perm_json and os.path.exists(a.perm_json):
    perm = json.load(open(a.perm_json))
    thr = perm['perm_threshold_neglog10p_0.05']
    res['perm_threshold_neglog10p_0.05'] = thr
    res['perm_permutations'] = perm['permutations']
    res['perm_strata'] = perm['strata_columns']
    res['n_snps_above_perm_threshold(gemma p)'] = int((-np.log10(p) >= thr).sum())
    res['n_snps_above_perm_threshold_outside_flagged(gemma p)'] = int((-np.log10(p[~flag]) >= thr).sum())
    res['perm_empirical_genomewide_p_of_observed_max(p3d)'] = perm['empirical_genomewide_p_of_observed_max']
if masks:
    res['flagged_intervals'] = masks
    if core.any() or flag.any():
        sub = d[flag]
        b = sub.loc[sub[pcol].idxmin()]
        res['flagged_interval_lead_snp'] = dict(rs=str(b.rs), chr=int(b.chr), pos=int(b.ps), p=float(b[pcol]),
                                                n_snps_in_flagged=int(flag.sum()), n_snps_in_mask_core=int(core.sum()),
                                                passes_bonferroni=bool(b[pcol] < bonf))

# gene models (nuclear chromosomes only)
G = []
for l in open(a.gff):
    if l.startswith('#'):
        continue
    f = l.rstrip('\n').split('\t')
    if len(f) < 9 or f[2] != 'gene':
        continue
    c = f[0].replace('Chr', '')
    if not c.isdigit():
        continue
    at = dict(x.split('=', 1) for x in f[8].split(';') if '=' in x)
    G.append((int(c), int(f[3]), int(f[4]), at.get('ID', ''), at.get('symbol', ''), at.get('full_name', at.get('Note', ''))[:60]))
G = pd.DataFrame(G, columns=['chr', 'start', 'end', 'id', 'symbol', 'desc'])


def label(r):
    return r.id + ('(' + r.symbol + ')' if r.symbol else '')


def nearest(c, pos, flank=10000):
    g = G[G.chr == c]
    dist = np.where((g.start <= pos) & (g.end >= pos), 0, np.minimum(abs(g.start - pos), abs(g.end - pos)))
    i = int(np.argmin(dist))
    r = g.iloc[i]
    win = g[dist <= flank]
    return f'{label(r)}:{int(dist[i])}bp', r.desc, ','.join(label(x) for x in win.itertuples())


call = pd.read_csv(a.candidates, sep='\t', comment='#', dtype=str).fillna('')
unres = call[call.status != 'resolved'].symbol.tolist()
cand = call[call.status == 'resolved'].copy()
for k in ('chr', 'start', 'end'):
    cand[k] = cand[k].astype(int)
cw = a.cand_kb * 1000
w = a.clump_kb * 1000


def clump(df, ntop):
    top = []
    for r in df.sort_values(pcol).head(200000).itertuples():
        if any(r.chr == t.chr and abs(r.ps - t.ps) <= w for t in top):
            continue
        top.append(r)
        if len(top) >= ntop:
            break
    rows = []
    for r in top:
        near, desc, win = nearest(r.chr, r.ps)
        pv = getattr(r, pcol)
        nsup = int(((d.chr == r.chr) & (abs(d.ps - r.ps) <= w) & (d[pcol] < 1e-5)).sum())
        cc = [f'{c.symbol}' + (f'({c.agi})' if c.agi else '') for c in cand.itertuples() if c.chr == r.chr and c.start - cw <= r.ps <= c.end + cw]
        row = dict(chr=r.chr, pos=r.ps, rs=r.rs, af=r.af, beta=r.beta, se=r.se, p=pv, neglog10p=-np.log10(pv),
                   passes_bonferroni=bool(pv < bonf))
        if perm:
            row['passes_perm_threshold'] = bool(-np.log10(pv) >= perm['perm_threshold_neglog10p_0.05'])
        row.update(in_flagged_interval=bool(r.flagged), snps_p_lt_1e5_in_clump=nsup, nearest_gene=near, nearest_gene_desc=desc,
                   candidate_genes_within_window=';'.join(cc), genes_within_10kb=win)
        rows.append(row)
    return pd.DataFrame(rows)


top = clump(d, a.top)
top.to_csv(f'{a.out}/{a.name}.top_loci.tsv', sep='\t', index=False)
topm = clump(d[~d.flagged], a.top) if flag.any() else top
topm.to_csv(f'{a.out}/{a.name}.top_loci.flagged_interval_removed.tsv', sep='\t', index=False)

# candidate check: best SNP within +-cand_kb of each candidate, and whether a reported lead SNP falls there
alltop = pd.concat([top, topm]).drop_duplicates(['chr', 'pos'])
pos_by_chr = {c: g.ps.values for c, g in d.groupby('chr')}
p_by_chr = {c: g[pcol].values for c, g in d.groupby('chr')}


def window_min(c, s, e):
    ps = pos_by_chr.get(c)
    if ps is None:
        return 0, np.nan, -1
    i, j = np.searchsorted(ps, s, 'left'), np.searchsorted(ps, e, 'right')
    if j <= i:
        return 0, np.nan, -1
    k = i + int(np.argmin(p_by_chr[c][i:j]))
    return j - i, float(p_by_chr[c][k]), int(ps[k])


crow = []
for c in cand.itertuples():
    nwin, bp, bpos = window_min(c.chr, c.start - cw, c.end + cw)
    hit = alltop[(alltop.chr == c.chr) & (alltop.pos >= c.start - cw) & (alltop.pos <= c.end + cw)]
    crow.append(dict(symbol=c.symbol, agi=c.agi, type=c.type, chr=c.chr, start=c.start, end=c.end, n_snps_in_window=nwin,
                     best_snp_pos=bpos if nwin else '', best_p=bp if nwin else '',
                     best_p_x_n_snps_in_window=min(1.0, bp * nwin) if nwin else '',
                     lead_snp_within_window='yes' if len(hit) else 'no', lead_snp_positions=','.join(str(x) for x in hit.pos)))
crow = pd.DataFrame(crow)
crow.to_csv(f'{a.out}/{a.name}.candidate_check.tsv', sep='\t', index=False)
res['candidates_with_lead_snp_within_window'] = crow[crow.lead_snp_within_window == 'yes'].symbol.tolist()
res['candidates_unresolved_not_checked'] = unres
res['candidate_window_kb'] = a.cand_kb
res['clump_kb'] = a.clump_kb

# enrichment: candidate genes (type gene) vs random genes matched on SNP count in the same-size window
cg = cand[cand.type == 'gene']
if len(cg) >= 3 and a.enrich_n > 0:
    rng = np.random.RandomState(7)
    allg = G[~G.id.isin(cg.agi)].reset_index(drop=True)
    stat = np.array([window_min(r.chr, r.start - cw, r.end + cw) for r in allg.itertuples()], dtype=float)
    gn, gp = stat[:, 0], stat[:, 1]
    okg = gn > 0
    obs = [window_min(r.chr, r.start - cw, r.end + cw) for r in cg.itertuples()]
    obs = [(n_, p_) for n_, p_, _ in obs if n_ > 0]
    order = np.argsort(gn)
    rank = np.empty(len(gn)); rank[order] = np.arange(len(gn))
    dec = (rank * 10 // len(gn)).astype(int)
    edges = np.sort(gn)[(np.arange(1, 10) * len(gn)) // 10]
    pools = {k: np.where((dec == k) & okg)[0] for k in range(10)}
    obs_stat = float(np.mean([-np.log10(p_) for _, p_ in obs]))
    obs_min = float(min(p_ for _, p_ in obs))
    null = np.empty(a.enrich_n); nullmin = np.empty(a.enrich_n)
    od = [int(np.searchsorted(edges, n_, 'right')) for n_, _ in obs]
    for i in range(a.enrich_n):
        ps_ = np.array([gp[rng.choice(pools[k])] for k in od])
        null[i] = np.mean(-np.log10(ps_)); nullmin[i] = ps_.min()
    res['enrichment_test'] = {
        'description': f'{len(obs)} resolved candidate genes; statistic = mean -log10(min p) in gene +-{a.cand_kb:g} kb windows; '
                       f'null = {a.enrich_n} random gene sets matched on SNP-count decile of the window',
        'observed_mean_neglog10_minp': obs_stat, 'null_mean': float(null.mean()), 'null_q95': float(np.quantile(null, .95)),
        'empirical_p_mean_stat': float((1 + (null >= obs_stat).sum()) / (a.enrich_n + 1)),
        'observed_smallest_window_minp': obs_min,
        'empirical_p_smallest_window_minp': float((1 + (nullmin <= obs_min).sum()) / (a.enrich_n + 1))}

json.dump(res, open(f'{a.out}/{a.name}.summary.json', 'w'), indent=1)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_colwidth', 50)
print(json.dumps(res, indent=1))
print('== top loci (genome-wide)')
print(top.drop(columns=['genes_within_10kb']).to_string())
if flag.any():
    print('== top loci (flagged interval removed)')
    print(topm.drop(columns=['genes_within_10kb']).to_string())
print('== candidates')
print(crow.to_string())

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lens = d.groupby('chr').ps.max()
    off = {}
    cum = 0
    for c in sorted(lens.index):
        off[c] = cum
        cum += lens[c] + 2e6
    x = d.ps.values + d.chr.map(off).values
    y = -np.log10(p)
    keep = (y > 1.5) | (np.random.RandomState(1).rand(len(y)) < 0.05)  # thin the bulk
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=200)
    col = np.where(d.chr.values % 2 == 1, '#2a5d9f', '#7fa6d6')
    ax.scatter(x[keep] / 1e6, y[keep], c=col[keep], s=2.5, linewidths=0, rasterized=True)
    ax.axhline(-np.log10(bonf), color='#bb3333', lw=0.8, ls='--', label='Bonferroni 0.05')
    if perm:
        ax.axhline(perm['perm_threshold_neglog10p_0.05'], color='#d08a00', lw=0.8, ls='-.',
                   label=f"permutation 0.05 (n={perm['permutations']})")
    for mk in masks:
        ax.axvspan((mk['flagged_start'] + off[mk['chr']]) / 1e6, (mk['flagged_end'] + off[mk['chr']]) / 1e6, color='#999999', alpha=0.25, lw=0,
                   label='flagged: chr2 mt insertion +- %g kb' % a.mask_flank_kb)
    for r in top.itertuples():
        if r.p < 1e-6:
            ax.annotate(r.nearest_gene.split(':')[0], ((r.pos + off[r.chr]) / 1e6, r.neglog10p), fontsize=5.5,
                        xytext=(2, 2), textcoords='offset points')
    ax.set_xticks([(off[c] + lens[c] / 2) / 1e6 for c in sorted(lens.index)])
    ax.set_xticklabels([f'Chr{c}' for c in sorted(lens.index)])
    ax.set_ylabel('-log10(p)')
    ax.legend(fontsize=6, frameon=False, loc='upper right', ncol=3)
    ax.set_title(f"{a.name}  (n={res.get('n_used', '?')}; {len(d):,} SNPs; lambda {lam:.3f})", fontsize=9)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f'{a.out}/{a.name}.manhattan.png')
    plt.close(fig)
    ys = np.sort(y)[::-1]
    n = len(ys)
    ex = -np.log10((np.arange(1, n + 1) - 0.5) / n)
    k = np.unique(np.concatenate([np.arange(min(n, 20000)), np.linspace(0, n - 1, 20000).astype(int)]))
    fig, ax = plt.subplots(figsize=(3.6, 3.6), dpi=200)
    ax.scatter(ex[k], ys[k], s=3, c='#2a5d9f', linewidths=0, rasterized=True)
    ax.plot([0, ex.max()], [0, ex.max()], color='#bb3333', lw=0.8)
    ax.set_xlabel('expected -log10(p)')
    ax.set_ylabel('observed -log10(p)')
    ax.set_title(f'{a.name}  lambda {lam:.3f}', fontsize=9)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f'{a.out}/{a.name}.qq.png')
    plt.close(fig)
    print('plots written')
except Exception as e:  # tables are already written
    print('PLOTS NOT WRITTEN:', repr(e))
