#!/usr/bin/env python3
"""Prepare GEMMA inputs (fam with phenotype, covariate file) from a trait table. Called by run_gwas.sh."""
import argparse, json, os, re, sys
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--trait', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--fam', required=True)
ap.add_argument('--eigenvec', required=True)
ap.add_argument('--trait-col', default=None)
ap.add_argument('--id-col', default=None)
ap.add_argument('--covar-file', action='append', default=[], help='extra table(s) keyed by ecotype id in the first column')
ap.add_argument('--covars', default='')
ap.add_argument('--pcs', type=int, default=0)
ap.add_argument('--keep-if', action='append', default=[], help='e.g. "read_length_median>=90"; repeatable')
ap.add_argument('--strata', default='', help='columns to carry into phenotype_used.tsv for stratified permutation')
ap.add_argument('--int', dest='rint', action='store_true')
a = ap.parse_args()


def read(path):
    return pd.read_csv(path, sep=',' if path.endswith('.csv') else '\t', dtype=str, comment='#')


t = read(a.trait)
idc = a.id_col or t.columns[0]
tc = a.trait_col or t.columns[1]
if idc not in t.columns or tc not in t.columns:
    sys.exit(f'ERROR: id column {idc!r} or trait column {tc!r} not in {a.trait} (columns: {list(t.columns)})')
t[idc] = t[idc].str.strip()
rep = {'trait_file': a.trait, 'id_col': idc, 'trait_col': tc, 'rows': int(len(t)), 'steps': []}
t = t[t[idc].notna() & (t[idc] != '')]
dup = t[idc][t[idc].duplicated(keep=False)]
if len(dup):
    sys.exit(f'ERROR: {dup.nunique()} ecotype ids occur more than once in {a.trait} (e.g. {sorted(set(dup))[:5]}); give one row per ecotype')
t = t.set_index(idc)
for cf in a.covar_file:
    c = read(cf)
    c[c.columns[0]] = c[c.columns[0]].str.strip()
    c = c[c[c.columns[0]].notna() & (c[c.columns[0]] != '')]
    if c[c.columns[0]].duplicated().any():
        sys.exit(f'ERROR: duplicated ecotype ids in covariate file {cf}')
    c = c.set_index(c.columns[0])
    new = [x for x in c.columns if x not in t.columns]
    t = t.join(c[new], how='left')
covs = [c for c in a.covars.split(',') if c]
strata = [c for c in a.strata.split(',') if c]
for c in covs + strata:
    if c not in t.columns:
        sys.exit(f'ERROR: column {c!r} not found in the trait table or covariate files (have: {list(t.columns)})')

fam = pd.read_csv(a.fam, sep=r'\s+', header=None, dtype=str)
ids = fam[1].tolist()
rep['steps'].append(['rows with an ecotype id', int(len(t))])
t = t[t.index.isin(ids)]
rep['steps'].append(['in genotype panel', int(len(t))])

# trait: numeric, or two-level text -> 0/1
raw = t[tc].where(t[tc].notna() & (t[tc].str.strip() != '') & (~t[tc].str.strip().str.upper().isin(['NA', 'NAN', '-9'])))
num = pd.to_numeric(raw, errors='coerce')
if num.notna().sum() < raw.notna().sum():
    lv = sorted(raw.dropna().unique())
    if len(lv) != 2:
        sys.exit(f'ERROR: trait {tc!r} is not numeric and has {len(lv)} levels; use one-vs-rest columns (run_cytonuclear_scan.sh)')
    num = raw.map({lv[0]: 0.0, lv[1]: 1.0})
    rep['binary_coding'] = {lv[0]: 0, lv[1]: 1}
t[tc] = num
t = t[t[tc].notna()]
rep['steps'].append(['trait value present', int(len(t))])

for expr in a.keep_if:
    m = re.match(r'^\s*([^<>=!]+?)\s*(>=|<=|==|!=|>|<)\s*(.+?)\s*$', expr)
    if not m or m.group(1) not in t.columns:
        sys.exit(f'ERROR: cannot apply --keep-if {expr!r}')
    col, op, val = m.groups()
    try:
        v = float(val)
        s = pd.to_numeric(t[col], errors='coerce')
    except ValueError:
        v = val.strip('"\'')
        s = t[col]
    ok = {'>=': s >= v, '<=': s <= v, '==': s == v, '!=': s != v, '>': s > v, '<': s < v}[op] if not isinstance(v, str) else \
        {'==': s == v, '!=': s != v}[op]
    t = t[ok.fillna(False)]
    rep['steps'].append([f'keep if {expr}', int(len(t))])

X = pd.DataFrame(index=t.index)
notes = []
for c in covs:
    r = t[c].where(t[c].notna() & (t[c].str.strip() != ''))
    n = pd.to_numeric(r, errors='coerce')
    if n.notna().sum() == r.notna().sum() and n.nunique() > 2:
        X[c] = n
    else:  # categorical -> indicator columns; most frequent level is the baseline
        lv = r.value_counts()
        for l in lv.index[1:]:
            X[f'{c}={l}'] = np.where(r.isna(), np.nan, (r == l).astype(float))
        notes.append(f'{c}: categorical, baseline {lv.index[0]!r}, levels {lv.to_dict()}')
if a.pcs > 0:
    ev = pd.read_csv(a.eigenvec, sep=r'\s+', dtype=str)
    ev.columns = [c.lstrip('#') for c in ev.columns]
    ev = ev.set_index('IID')
    X = X.join(ev[[f'PC{i}' for i in range(1, a.pcs + 1)]].astype(float), how='left')
complete = X.notna().all(axis=1) if X.shape[1] else pd.Series(True, index=t.index)
t, X = t[complete], X[complete]
rep['steps'].append(['all covariates present', int(len(t))])
y = t[tc].astype(float)
rep['n_used'] = int(len(y))
if len(y) < 50:
    json.dump(rep, open(f'{a.out}/prep.json', 'w'), indent=1)
    sys.exit(f'ERROR: only {len(y)} usable accessions (need >= 50); steps: {rep["steps"]}')
uniq = np.unique(y)
rep['binary'] = bool(len(uniq) == 2)
if rep['binary']:
    rep['n_controls(value=%g)' % uniq[0]] = int((y == uniq[0]).sum())
    rep['n_cases(value=%g)' % uniq[1]] = int((y == uniq[1]).sum())
    rep['minor_class_count'] = int(min((y == uniq[0]).sum(), (y == uniq[1]).sum()))
    if a.rint:
        notes.append('--int ignored for a binary trait')
        a.rint = False
    y = (y == uniq[1]).astype(float)
rep['raw_mean_sd_skew'] = [float(y.mean()), float(y.std()), float(stats.skew(y))]
yraw = y.copy()
if a.rint:
    y = pd.Series(stats.norm.ppf((stats.rankdata(y, method='average') - 0.375) / (len(y) + 0.25)), index=y.index)
rep['transform'] = 'rank-based inverse normal (Blom offset 3/8)' if a.rint else 'none'

# drop constant / collinear covariate columns
keep = []
M = np.ones((len(X), 1))
for c in X.columns:
    v = X[c].values.astype(float)
    if np.nanstd(v) == 0:
        notes.append(f'dropped constant covariate {c}')
        continue
    M2 = np.column_stack([M, v])
    if np.linalg.matrix_rank(M2) < M2.shape[1]:
        notes.append(f'dropped collinear covariate {c}')
        continue
    M = M2
    keep.append(c)
X = X[keep]
rep['covariates_used'] = keep
rep['n_covariate_columns'] = len(keep)
rep['notes'] = notes

os.makedirs(f'{a.out}/in', exist_ok=True)
ymap = y.to_dict()
Xd = X.to_dict('index')
with open(f'{a.out}/in/g.fam', 'w') as o:
    for i in ids:
        o.write(f'{i} {i} 0 0 0 {ymap[i]:.8g}\n' if i in ymap else f'{i} {i} 0 0 0 NA\n')
with open(f'{a.out}/in/covar.txt', 'w') as o:
    for i in ids:
        if i in ymap:
            o.write(' '.join(['1'] + [f'{Xd[i][c]:.8g}' for c in keep]) + '\n')
        else:
            o.write(' '.join(['1'] + ['NA'] * len(keep)) + '\n')
used = pd.DataFrame({'ecotype_id': y.index, 'value_used': y.values, 'value_raw': yraw.values})
for c in strata:
    used['strata:' + c] = t[c].fillna('NA').values
used = pd.concat([used, X.reset_index(drop=True)], axis=1)
used.to_csv(f'{a.out}/phenotype_used.tsv', sep='\t', index=False)
json.dump(rep, open(f'{a.out}/prep.json', 'w'), indent=1)
print(json.dumps(rep, indent=1))
