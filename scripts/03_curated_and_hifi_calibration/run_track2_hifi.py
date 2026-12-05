#!/usr/bin/env python3
"""
Track 2: Direct HiFi GFA & FASTA Phenotype Extraction (133 completed A. thaliana HiFi assemblies)
+ Exact REML LMM GWAS across deduplicated 1001G accessions (n<=55, MAF>=0.08, tiered -log10 P >= 5/4/3).
Read-only on panel140/members and /var/tmp/jiazc-ovasm/athpan/hifi; writes strictly to results/new-pheno-gwas-v1/track2_hifi/.
"""
import collections
import concurrent.futures
import csv
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
import numpy as np
import pandas as pd

PAN = "/home/jiazc/data24t/projects/ovasm-paper-pan"
A = PAN + "/ath1001"
G_DIR = A + "/gwas"
OUT_ROOT = G_DIR + "/results/new-pheno-gwas-v1"
OUT_DIR = OUT_ROOT + "/track2_hifi"
os.makedirs(OUT_DIR, exist_ok=True)

MM = "/home/jiazc/data24t/work-live/mamba/envs/lesp-verkko/bin/minimap2"
MAN = PAN + "/panel140/manifest.tsv"
HIFI48_DIR = "/var/tmp/jiazc-ovasm/athpan/hifi"
P140_DIR = PAN + "/panel140/members"

HP8_RE = re.compile(r"A{8,}|C{8,}|G{8,}|T{8,}")

sys.path.insert(0, OUT_ROOT)
from shared_tiered_gwas import (
    load_augmented_cands_and_genes, run_tiered_lmm_scan,
    load_nuclear_organelle_masks,
)


def shannon_norm(counts):
    tot = sum(counts)
    k = sum(1 for c in counts if c > 0)
    if tot <= 0 or k <= 1:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / tot
            h -= p * math.log2(p)
    return h / math.log2(k)


def shannon_raw(shares):
    pos = [float(s) for s in shares if s is not None and float(s) > 0.0]
    if len(pos) <= 1:
        return 0.0
    tot = sum(pos)
    h = 0.0
    for s in pos:
        p = s / tot
        h -= p * math.log2(p)
    return h


def parse_gfa(gfa_path):
    segs = {}      # name -> (len, dp, seq)
    adj = collections.defaultdict(set)
    end_links = collections.defaultdict(list)  # oriented_end -> [ev, ...]
    links_list = []

    with open(gfa_path) as f:
        for line in f:
            t = line.rstrip("\n").split("\t")
            if not t:
                continue
            rec = t[0]
            if rec == "S" and len(t) >= 3:
                sid = t[1]
                seq = "" if t[2] == "*" else t[2].upper()
                ln = len(seq)
                dp = np.nan
                for tag in t[3:]:
                    if tag.startswith("LN:i:"):
                        ln = int(tag[5:])
                    elif tag.startswith("dp:f:"):
                        dp = float(tag[5:])
                segs[sid] = (ln, dp, seq)
            elif rec == "L" and len(t) >= 5:
                u, uo, v, vo = t[1], t[2], t[3], t[4]
                ev = np.nan
                for tag in t[5:]:
                    if tag.startswith("ev:i:"):
                        ev = int(tag[5:])
                adj[u].add(v)
                adj[v].add(u)
                links_list.append((u, uo, v, vo, ev))
                end_links[(u, uo)].append((v, vo, ev))
                flip_vo = "-" if vo == "+" else "+"
                end_links[(v, flip_vo)].append((u, "-" if uo == "+" else "+", ev))

    # Connected components over S segments
    seen = set()
    n_cc = 0
    for s in segs:
        if s not in seen:
            n_cc += 1
            stack = [s]
            seen.add(s)
            while stack:
                cur = stack.pop()
                for nb in adj.get(cur, ()):
                    if nb not in seen and nb in segs:
                        seen.add(nb)
                        stack.append(nb)

    branch_ends = sum(1 for k, lst in end_links.items() if len(lst) >= 2)
    switch_entropies = []
    for k, lst in end_links.items():
        if len(lst) >= 2:
            evs = [x[2] for x in lst if not math.isnan(x[2])]
            if len(evs) >= 2 and sum(evs) >= 10:
                switch_entropies.append(shannon_norm(evs))
    link_switch_entropy = float(np.mean(switch_entropies)) if switch_entropies else 0.0

    tot_bp = sum(v[0] for v in segs.values())
    atgc = gc = hp8 = 0
    for _, _, seq in segs.values():
        if seq:
            atgc += seq.count("A") + seq.count("C") + seq.count("G") + seq.count("T")
            gc += seq.count("G") + seq.count("C")
            hp8 += len(HP8_RE.findall(seq))

    return {
        "segs": segs,
        "links": links_list,
        "end_links": end_links,
        "n_unitigs": len(segs),
        "n_links": len(links_list),
        "n_cc": n_cc,
        "cyclomatic": max(0, len(links_list) - len(segs) + n_cc),
        "branch_ends": branch_ends,
        "link_switch_entropy": link_switch_entropy,
        "total_bp": tot_bp,
        "gc": (gc / atgc) if atgc > 0 else np.nan,
        "hp8_segs": hp8,
    }


def read_fasta_stats(fa_path):
    seqs = {}
    cur = None
    buf = []
    with open(fa_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur is not None:
            seqs[cur] = "".join(buf).upper()
    tot_bp = sum(len(s) for s in seqs.values())
    hp8 = sum(len(HP8_RE.findall(s)) for s in seqs.values())
    atgc = sum(s.count("A") + s.count("C") + s.count("G") + s.count("T") for s in seqs.values())
    gc = sum(s.count("G") + s.count("C") for s in seqs.values())
    return tot_bp, hp8, (gc / atgc if atgc > 0 else np.nan)


def merge_intervals_len(ivs):
    if not ivs:
        return 0
    ivs.sort()
    tot = 0
    cs, ce = ivs[0]
    for s, e in ivs[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            tot += ce - cs
            cs, ce = s, e
    tot += ce - cs
    return tot


def run_minimap_metrics(mt_fa, pt_fa):
    # 1. MTPT: plastid against mitochondrion
    mtpt_bp = np.nan
    try:
        p1 = subprocess.run([MM, "-x", "asm20", "-c", "--secondary=yes", mt_fa, pt_fa],
                            capture_output=True, text=True, check=True)
        by_t = collections.defaultdict(list)
        for line in p1.stdout.splitlines():
            f = line.split("\t")
            if len(f) < 11:
                continue
            nmatch, blen = int(f[9]), int(f[10])
            ts, te = int(f[7]), int(f[8])
            if blen >= 100 and (nmatch / max(blen, 1)) >= 0.90:
                by_t[f[5]].append((ts, te))
        mtpt_bp = sum(merge_intervals_len(v) for v in by_t.values())
    except Exception:
        pass

    # 2. Self repeats on mitochondrion (DR vs IR)
    dr_bp = ir_bp = np.nan
    rep_dr_share = np.nan
    rep_large_n = np.nan
    try:
        p2 = subprocess.run([MM, "-X", "-c", "-x", "asm5", mt_fa, mt_fa],
                            capture_output=True, text=True, check=True)
        dr_ivs = collections.defaultdict(list)
        ir_ivs = collections.defaultdict(list)
        large_ivs = collections.defaultdict(list)
        for line in p2.stdout.splitlines():
            f = line.split("\t")
            if len(f) < 11:
                continue
            qn, qs, qe = f[0], int(f[2]), int(f[3])
            strand = f[4]
            tn, ts, te = f[5], int(f[7]), int(f[8])
            nmatch, blen = int(f[9]), int(f[10])
            if blen < 100 or (nmatch / max(blen, 1)) < 0.95:
                continue
            if qn == tn and strand == "+" and abs(qs - ts) < 50 and abs(qe - te) < 50:
                continue
            if strand == "+":
                dr_ivs[qn].append((qs, qe))
                dr_ivs[tn].append((ts, te))
            else:
                ir_ivs[qn].append((qs, qe))
                ir_ivs[tn].append((ts, te))
            if blen >= 500:
                large_ivs[qn].append((qs, qe))
                large_ivs[tn].append((ts, te))
        dr_bp = sum(merge_intervals_len(v) for v in dr_ivs.values())
        ir_bp = sum(merge_intervals_len(v) for v in ir_ivs.values())
        tot_r = dr_bp + ir_bp
        rep_dr_share = (dr_bp / tot_r) if tot_r > 0 else np.nan
        # Count distinct merged large repeat intervals (>=500 bp)
        n_l = 0
        for v in large_ivs.values():
            v.sort()
            last = None
            for s, e in v:
                if last is None or s > last[1]:
                    n_l += 1
                    last = [s, e]
                else:
                    last[1] = max(last[1], e)
        rep_large_n = n_l
    except Exception:
        pass

    return mtpt_bp, dr_bp, ir_bp, rep_dr_share, rep_large_n


def extract_one_member(task):
    member, source_set, root, mrow = task
    mt_dir = os.path.join(root, "mitochondrion")
    pt_dir = os.path.join(root, "plastid")

    mt_sum = json.load(open(os.path.join(mt_dir, "summary.json")))
    pt_sum = json.load(open(os.path.join(pt_dir, "summary.json")))
    mt_gfa = parse_gfa(os.path.join(mt_dir, "organelle.gfa"))
    pt_gfa = parse_gfa(os.path.join(pt_dir, "organelle.gfa"))

    mt_fa = os.path.join(mt_dir, "molecules.fasta")
    pt_fa = os.path.join(pt_dir, "molecules.fasta")
    mt_asm_bp, mt_hp8_mol, mt_mol_gc = read_fasta_stats(mt_fa)
    pt_asm_bp, pt_hp8_mol, pt_mol_gc = read_fasta_stats(pt_fa)

    mtpt_bp, dr_bp, ir_bp, rep_dr_share, rep_large_n = run_minimap_metrics(mt_fa, pt_fa)

    # Mitochondrion summary metrics
    mt_chrs = (mt_sum.get("chromosomes") or {}).get("chromosomes") or []
    conf_shares = []
    for ch in mt_chrs:
        for cf in (ch.get("conformations") or []):
            if cf.get("share") is not None:
                conf_shares.append(float(cf["share"]))
    mt_primary_share = max(conf_shares) if conf_shares else 1.0
    mt_conf_entropy = shannon_raw(conf_shares)
    mt_core_depth = (mt_sum.get("assessment") or {}).get("single_copy_depth") or (mt_sum.get("recruitment") or {}).get("core_depth")
    pt_core_depth = (pt_sum.get("assessment") or {}).get("single_copy_depth") or (pt_sum.get("recruitment") or {}).get("core_depth")
    mt_recomb_rep = (mt_sum.get("assessment") or {}).get("recombining_repeats")

    # Plastid quadripartite & SSC isomerism directly from plastid organelle.gfa + summary.json
    pt_segs = pt_gfa["segs"]
    dps = sorted(v[1] for v in pt_segs.values() if not math.isnan(v[1]) and v[0] >= 5000)
    med_dp = float(dps[0]) if dps else np.nan
    ir_segs = [k for k, v in pt_segs.items() if not math.isnan(med_dp) and v[1] >= 1.45 * med_dp and 10000 <= v[0] <= 40000]
    if not ir_segs:
        # fallback from summary repeats
        pt_chrs = (pt_sum.get("chromosomes") or {}).get("chromosomes") or []
        for ch in pt_chrs:
            for r in (ch.get("repeats") or []):
                seg_short = r.get("segment")
                for k in pt_segs:
                    if k.endswith("." + str(seg_short)) or k == seg_short:
                        ir_segs.append(k)
    pt_ir_len = sum(pt_segs[k][0] for k in ir_segs) if ir_segs else np.nan
    sc_segs = [(pt_segs[k][0], k, pt_segs[k][1]) for k in pt_segs if k not in set(ir_segs)]
    sc_segs.sort(reverse=True)
    pt_lsc_len = sc_segs[0][0] if len(sc_segs) >= 1 else np.nan
    pt_ssc_len = sc_segs[1][0] if len(sc_segs) >= 2 else np.nan
    pt_ir_over_lsc_depth = (
        np.mean([pt_segs[k][1] for k in ir_segs]) / sc_segs[0][2]
        if ir_segs and sc_segs and not math.isnan(sc_segs[0][2]) and sc_segs[0][2] > 0 else np.nan
    )

    # Plastid SSC orientation minor share from ev:i links attached to IR branching ends
    pt_ssc_minor = np.nan
    pt_ssc_entropy = np.nan
    if len(sc_segs) >= 2 and ir_segs:
        all_end_shares = []
        for ir_k in ir_segs:
            for ori in ("+", "-"):
                lst = [x[2] for x in pt_gfa["end_links"].get((ir_k, ori), []) if not math.isnan(x[2])]
                if len(lst) == 2 and sum(lst) >= 10:
                    all_end_shares.append(min(lst) / sum(lst))
        if all_end_shares:
            pt_ssc_minor = float(np.mean(all_end_shares))
            p = pt_ssc_minor
            pt_ssc_entropy = -(p * math.log2(p) + (1 - p) * math.log2(1 - p)) if 0 < p < 1 else 0.0

    # IR spanning long-read pairings from summary.json (when single HiFi read spans 26kb IR)
    pt_ir_span_minor = np.nan
    pt_chrs = (pt_sum.get("chromosomes") or {}).get("chromosomes") or []
    for ch in pt_chrs:
        for r in (ch.get("repeats") or []):
            pr = r.get("pairings")
            if isinstance(pr, list) and len(pr) == 2 and sum(pr) > 0:
                pt_ir_span_minor = min(pr) / sum(pr)
                break

    mt_unique_bp = mt_gfa["total_bp"]
    pt_unique_bp = pt_gfa["total_bp"]

    return {
        "member": member,
        "source_set": source_set,
        "ecotype_id": mrow.get("ecotype_id", "") if mrow else "",
        "sample_name": mrow.get("sample_name", "") if mrow else "",
        "in_1001G": mrow.get("in_1001G", "") if mrow else "",
        "mt_core_depth": float(mt_core_depth) if mt_core_depth else np.nan,
        "pt_core_depth": float(pt_core_depth) if pt_core_depth else np.nan,
        "H_mt_total_bp": mt_unique_bp,
        "H_mt_assembled_len_bp": float(sum(mt_sum.get("lengths") or [mt_asm_bp])),
        "H_mt_n_molecules": float(mt_sum.get("molecules") or 0),
        "H_mt_gfa_unitigs": float(mt_gfa["n_unitigs"]),
        "H_mt_gfa_branch_ends": float(mt_gfa["branch_ends"]),
        "H_mt_gfa_cyclomatic": float(mt_gfa["cyclomatic"]),
        "H_mt_link_switch_entropy": float(mt_gfa["link_switch_entropy"]),
        "H_mt_primary_share": float(mt_primary_share),
        "H_mt_conf_entropy": float(mt_conf_entropy),
        "H_mt_recomb_repeats": float(mt_recomb_rep) if mt_recomb_rep is not None else np.nan,
        "H_mt_mtpt_bp": float(mtpt_bp) if not math.isnan(mtpt_bp) else np.nan,
        "H_mt_mtpt_frac": (float(mtpt_bp) / mt_asm_bp) if (not math.isnan(mtpt_bp) and mt_asm_bp > 0) else np.nan,
        "H_mt_rep_dr_bp": float(dr_bp) if not math.isnan(dr_bp) else np.nan,
        "H_mt_rep_ir_bp": float(ir_bp) if not math.isnan(ir_bp) else np.nan,
        "H_mt_rep_dr_share": float(rep_dr_share) if not math.isnan(rep_dr_share) else np.nan,
        "H_mt_rep_large_n": float(rep_large_n) if not math.isnan(rep_large_n) else np.nan,
        "H_mt_gc": float(mt_gfa["gc"]) if not math.isnan(mt_gfa["gc"]) else float(mt_mol_gc),
        "H_mt_hp8_count": float(mt_hp8_mol),
        "H_mt_hp8_per_100kb": (1e5 * mt_hp8_mol / mt_asm_bp) if mt_asm_bp > 0 else np.nan,
        "H_pt_total_bp": float(sum(pt_sum.get("lengths") or [pt_asm_bp])),
        "H_pt_unique_bp": float(pt_unique_bp),
        "H_pt_ir_len_bp": float(pt_ir_len) if not math.isnan(pt_ir_len) else np.nan,
        "H_pt_lsc_len_bp": float(pt_lsc_len) if not math.isnan(pt_lsc_len) else np.nan,
        "H_pt_ssc_len_bp": float(pt_ssc_len) if not math.isnan(pt_ssc_len) else np.nan,
        "H_pt_ir_over_lsc_depth": float(pt_ir_over_lsc_depth) if not math.isnan(pt_ir_over_lsc_depth) else np.nan,
        "H_pt_ssc_junc_minor_share": float(pt_ssc_minor) if not math.isnan(pt_ssc_minor) else np.nan,
        "H_pt_ssc_junc_entropy": float(pt_ssc_entropy) if not math.isnan(pt_ssc_entropy) else np.nan,
        "H_pt_ir_span_minor_share": float(pt_ir_span_minor) if not math.isnan(pt_ir_span_minor) else np.nan,
        "H_pt_gc": float(pt_gfa["gc"]) if not math.isnan(pt_gfa["gc"]) else float(pt_mol_gc),
        "H_pt_hp8_count": float(pt_hp8_mol),
        "H_pt_hp8_per_100kb": (1e5 * pt_hp8_mol / pt_asm_bp) if pt_asm_bp > 0 else np.nan,
        "H_mt_over_pt_core_depth": math.log2(mt_core_depth / pt_core_depth) if (mt_core_depth and pt_core_depth and mt_core_depth > 0 and pt_core_depth > 0) else np.nan,
    }


def main():
    t0 = time.time()
    bfile = G_DIR + "/geno/ath1135.maf05"
    fam = [l.split()[1] for l in open(bfile + ".fam")]
    fam_pos = {e: i for i, e in enumerate(fam)}
    K_full = np.loadtxt(G_DIR + "/kinship/ath1135.maf05.cXX.txt")

    by_key = {}
    for r in csv.DictReader(open(MAN), delimiter="\t"):
        if r.get("sample_index"):
            by_key[r["sample_index"]] = r
        for run in (r.get("runs") or "").split(";"):
            if run:
                by_key[run] = r
                by_key["athh_" + run] = r

    tasks = []
    for d in sorted(pathlib.Path(P140_DIR).iterdir()):
        root = d / "ovasm"
        if (root / "mitochondrion/summary.json").exists() and (root / "plastid/summary.json").exists():
            k = d.name.split("_")[0] if d.name.startswith("AT") else d.name
            tasks.append((d.name, "panel140", str(root), by_key.get(k) or by_key.get(d.name)))

    for d in sorted(pathlib.Path(HIFI48_DIR).glob("athh_*")):
        root = d / "out/ovasm"
        if (root / "mitochondrion/summary.json").exists() and (root / "plastid/summary.json").exists():
            tasks.append((d.name, "old48", str(root), by_key.get(d.name) or by_key.get(d.name.replace("athh_", ""))))

    print(f"Found {len(tasks)} completed HiFi assemblies ({sum(1 for t in tasks if t[1]=='panel140')} panel140 + {sum(1 for t in tasks if t[1]=='old48')} old48)", flush=True)

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(extract_one_member, tasks):
            rows.append(res)

    df_all = pd.DataFrame(rows)
    df_all["in_fam"] = df_all["ecotype_id"].isin(fam_pos)
    df_all["log2_mt_core_depth"] = np.log2(df_all["mt_core_depth"].clip(lower=1.0))
    df_all["log2_pt_core_depth"] = np.log2(df_all["pt_core_depth"].clip(lower=1.0))
    # Dual-organelle homopolymer z-sum
    for col in ("H_mt_hp8_per_100kb", "H_pt_hp8_per_100kb"):
        pass
    m_hp = df_all["H_mt_hp8_per_100kb"]
    p_hp = df_all["H_pt_hp8_per_100kb"]
    df_all["H_joint_hp8_per_100kb"] = ((m_hp - m_hp.mean()) / m_hp.std()) + ((p_hp - p_hp.mean()) / p_hp.std())
    df_all.to_csv(OUT_DIR + "/hifi_phenotypes_all.tsv", sep="\t", index=False)
    print(f"Extracted {len(df_all)} HiFi rows ({df_all['in_fam'].sum()} matching ath1135.fam) in {time.time()-t0:.1f}s", flush=True)

    # Deduplicate replicates per ecotype_id matching fam_pos (prefer panel140, then highest mt_core_depth)
    df_fam = df_all[df_all["in_fam"]].copy()
    df_fam["_prio"] = np.where(df_fam["source_set"] == "panel140", 1e6, 0.0) + df_fam["mt_core_depth"].fillna(0.0)
    df_dedup = (
        df_fam.sort_values("_prio", ascending=False)
        .drop_duplicates(subset=["ecotype_id"])
        .drop(columns=["_prio"])
        .reset_index(drop=True)
    )
    df_dedup.to_csv(OUT_DIR + "/hifi_phenotypes_gwas_dedup.tsv", sep="\t", index=False)
    print(f"Deduplicated HiFi GWAS cohort: n={len(df_dedup)} unique ecotypes ({(df_dedup['source_set']=='panel140').sum()} panel140, {(df_dedup['source_set']=='old48').sum()} old48)", flush=True)

    # Summary stats of all H_ traits on GWAS cohort
    h_cols = [c for c in df_dedup.columns if c.startswith("H_")]
    print("\n=== Track 2 HiFi GWAS Phenotype Summary (unique ecotypes) ===", flush=True)
    for c in h_cols:
        s = df_dedup[c].dropna()
        if len(s):
            print(f"  {c:32s}: n={len(s):2d}, uniq={s.nunique():2d}, med={s.median():.4g}, sd={s.std():.4g}, range=[{s.min():.4g}, {s.max():.4g}]", flush=True)

    trait_specs = [
        ("H_mt_total_bp", ["log2_mt_core_depth"], True),
        ("H_mt_assembled_len_bp", ["log2_mt_core_depth"], True),
        ("H_mt_n_molecules", ["log2_mt_core_depth"], False),
        ("H_mt_gfa_branch_ends", ["log2_mt_core_depth"], True),
        ("H_mt_gfa_cyclomatic", ["log2_mt_core_depth"], True),
        ("H_mt_link_switch_entropy", ["log2_mt_core_depth"], True),
        ("H_mt_primary_share", ["log2_mt_core_depth"], True),
        ("H_mt_conf_entropy", ["log2_mt_core_depth"], True),
        ("H_mt_mtpt_bp", ["log2_mt_core_depth"], True),
        ("H_mt_mtpt_frac", ["log2_mt_core_depth"], True),
        ("H_mt_rep_dr_bp", ["log2_mt_core_depth"], True),
        ("H_mt_rep_ir_bp", ["log2_mt_core_depth"], True),
        ("H_mt_rep_dr_share", ["log2_mt_core_depth"], True),
        ("H_mt_rep_large_n", ["log2_mt_core_depth"], True),
        ("H_mt_gc", ["log2_mt_core_depth"], True),
        ("H_mt_hp8_count", ["log2_mt_core_depth"], True),
        ("H_mt_hp8_per_100kb", ["log2_mt_core_depth"], True),
        ("H_pt_total_bp", ["log2_pt_core_depth"], True),
        ("H_pt_unique_bp", ["log2_pt_core_depth"], True),
        ("H_pt_ir_len_bp", ["log2_pt_core_depth"], True),
        ("H_pt_lsc_len_bp", ["log2_pt_core_depth"], True),
        ("H_pt_ssc_len_bp", ["log2_pt_core_depth"], True),
        ("H_pt_ir_over_lsc_depth", ["log2_pt_core_depth"], True),
        ("H_pt_ssc_junc_minor_share", ["log2_pt_core_depth"], True),
        ("H_pt_ssc_junc_entropy", ["log2_pt_core_depth"], True),
        ("H_pt_ir_span_minor_share", ["log2_pt_core_depth"], True),
        ("H_pt_gc", ["log2_pt_core_depth"], True),
        ("H_pt_hp8_count", ["log2_pt_core_depth"], True),
        ("H_pt_hp8_per_100kb", ["log2_pt_core_depth"], True),
        ("H_mt_over_pt_core_depth", [], True),
        ("H_joint_hp8_per_100kb", ["log2_mt_core_depth", "log2_pt_core_depth"], True),
    ]

    known_1001g_leads = [
        "2_1684015", "1_23149498", "3_3470104",
        "2_8431112", "2_12612701", "2_744882", "2_203607",
    ]

    masks = load_nuclear_organelle_masks()
    cands, genes_by_chr = load_augmented_cands_and_genes()

    run_tiered_lmm_scan(
        df=df_dedup,
        trait_specs=trait_specs,
        base_cont=[],
        base_cat=["source_set"],
        fam=fam,
        fam_pos=fam_pos,
        K_full=K_full,
        bfile=bfile,
        masks=masks,
        cands=cands,
        genes_by_chr=genes_by_chr,
        out_prefix=OUT_DIR + "/track2",
        maf_min=0.08,
        miss_max=0.10,
        min_n=30,
        target_snps=known_1001g_leads,
        thin_mod=20,
    )


if __name__ == "__main__":
    main()
