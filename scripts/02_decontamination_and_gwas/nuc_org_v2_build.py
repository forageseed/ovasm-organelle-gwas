#!/usr/bin/env python3
"""
Build clean, nuclear-decontaminated, GC-detrended, haplotype-aware and locus-specific
nuclear-organelle phenotypes (nuc-org-v2) from existing 1001G pan-graph caches.
Reads existing caches read-only; writes everything into analysis/struct-traits/nuc-org-v2/.
"""
import collections
import csv
import json
import math
import os
import pickle
import statistics
import sys
import time
import numpy as np

A = "/home/jiazc/data24t/projects/ovasm-paper-pan/ath1001"
ST_DIR = A + "/analysis/struct-traits"
V3 = ST_DIR + "/traits-v3"
V4 = ST_DIR + "/traits-v4"
RV = ST_DIR + "/recomb-v1"
RUNS = A + "/runs/m-ab83f1c"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

T0 = time.time()
# Reuse Panel & canon helpers from struct_traits.py
src = open(ST_DIR + "/struct_traits.py").read()
src = src[:src.index("# ---------------------------------------------------------------- load")]
src = src.replace("LOG = open(os.path.join(OUT, 'results.txt'), 'w')", "LOG = open(os.path.join(OUT, 'build.log'), 'w')")
exec(compile(src, "struct_traits_head", "exec"))


def wmedian(pairs):
    pairs = [(float(v), float(w)) for v, w in pairs if v is not None and not math.isnan(v) and w > 0]
    if not pairs:
        return None
    pairs.sort()
    tot = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= tot * 0.5:
            return v
    return pairs[-1][0]


def load_fasta_gc(fa_path):
    gc = {}
    seq = []
    cur = None
    with open(fa_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None and seq:
                    s = "".join(seq).upper()
                    atgc = sum(s.count(b) for b in "ACGT")
                    gc[cur] = (s.count("G") + s.count("C")) / max(atgc, 1)
                cur = line[1:].split()[0]
                seq = []
            else:
                seq.append(line)
        if cur is not None and seq:
            s = "".join(seq).upper()
            atgc = sum(s.count(b) for b in "ACGT")
            gc[cur] = (s.count("G") + s.count("C")) / max(atgc, 1)
    return gc


def parse_blast_nodes(blast_path, min_aln=31, min_id=90.0):
    """Classify nodes with nuclear BLAST hits into chr2_giant_numt vs other_nuclear."""
    chr2_nodes = set()
    other_nuc_nodes = set()
    any_nuc_nodes = set()
    with open(blast_path) as f:
        for line in f:
            t = line.rstrip("\n").split("\t")
            if len(t) < 8:
                continue
            node = t[0]
            s_chr = t[3]
            s_st, s_en = int(t[4]), int(t[5])
            if s_st > s_en:
                s_st, s_en = s_en, s_st
            aln_len = int(t[6])
            pident = float(t[7])
            if aln_len < min_aln or pident < min_id:
                continue
            any_nuc_nodes.add(node)
            if s_chr in ("Chr2", "2") and s_en >= 3180000 and s_st <= 3570000:
                chr2_nodes.add(node)
            else:
                other_nuc_nodes.add(node)
    return any_nuc_nodes, chr2_nodes, other_nuc_nodes


print("Loading caches and reference tables...", flush=True)
panels = {o: Panel(p) for o, p in PANEL.items()}
RC = pickle.load(open(RV + "/cache.pkl", "rb"))["cache"]
C1 = pickle.load(open(V4 + "/cache.pkl", "rb"))
C2 = pickle.load(open(V4 + "/cache2.pkl", "rb"))["cache"]
STT = pickle.load(open(V4 + "/state.pkl", "rb"))
shared, own = STT["shared_nodes"], STT["own"]

DROP = {"ath_SRR1946559"}
T_rows = [r for r in csv.DictReader(open(V4 + "/traits_by_ecotype.tsv"), delimiter="\t") if r["sample"] not in DROP]
SAMPLES = [r["sample"] for r in T_rows]
TR = {r["sample"]: r for r in T_rows}

mt_gc = load_fasta_gc(V3 + "/col0/nodes.mt.fa")
pt_gc = load_fasta_gc(V3 + "/col0/nodes.pt.fa")
mt_any_nuc, mt_chr2_nuc, mt_other_nuc = parse_blast_nodes(RV + "/verify/nodes.mt.vs_nuclear.raw.tsv")
pt_any_nuc, _, _ = parse_blast_nodes(RV + "/verify/nodes.pt.vs_nuclear.raw.tsv")

say(f"Nuclear BLAST node audit: mt total={len(panels['mitochondrion'].names)}, any_nuc={len(mt_any_nuc)}, chr2_numt={len(mt_chr2_nuc)}, other_numt={len(mt_other_nuc)}; pt total={len(panels['plastid'].names)}, any_nupt={len(pt_any_nuc)}")

# Max visits per node in panel walks
maxvisit = {}
for o, pan in panels.items():
    mv = collections.Counter()
    for run, ws in pan.run_steps.items():
        for w in ws:
            c = collections.Counter(x[:-1] for x in w)
            for n, k in c.items():
                mv[n] = max(mv[n], k)
    maxvisit[o] = mv

PRES = {
    o: {s: {n: (d, call) for n, d, call in C1["cache"][s]["org"][o]["presence"]} for s in SAMPLES}
    for o in ("mitochondrion", "plastid")
}

# Core single-copy nodes
core_all = {}
for o, pan in panels.items():
    rate = collections.Counter()
    for s in SAMPLES:
        for n, (d, call) in PRES[o][s].items():
            if call == "present" and d is not None:
                rate[n] += 1
    core_all[o] = [
        n for n in pan.names
        if rate[n] >= 0.95 * len(SAMPLES)
        and pan.length[n] >= 150
        and own[o].get(n, 0) >= 100
        and maxvisit[o][n] <= 1
        and n not in shared[o]
    ]

mt_pure_core = [n for n in core_all["mitochondrion"] if n not in mt_any_nuc]
mt_chr2_only_core = [n for n in core_all["mitochondrion"] if n in mt_chr2_nuc and n not in mt_other_nuc]
pt_pure_core = [n for n in core_all["plastid"] if n not in pt_any_nuc]

say(f"mt_pure_core: {len(mt_pure_core)} nodes, {sum(panels['mitochondrion'].length[n] for n in mt_pure_core)} bp")
say(f"mt_chr2_only_core: {len(mt_chr2_only_core)} nodes, {sum(panels['mitochondrion'].length[n] for n in mt_chr2_only_core)} bp")
say(f"pt_pure_core: {len(pt_pure_core)} nodes, {sum(panels['plastid'].length[n] for n in pt_pure_core)} bp")

# Node -> Col-0 ChrM and ChrC positions
mt_aln = collections.defaultdict(list)
for line in open(V3 + "/col0/nodes.mt.paf"):
    t = line.split("\t")
    if (int(t[3]) - int(t[2])) / max(int(t[1]), 1) >= 0.85:
        mt_aln[t[0]].append((int(t[7]) + int(t[8])) // 2)

pt_aln = collections.defaultdict(list)
for line in open(V3 + "/col0/nodes.pt.paf"):
    t = line.split("\t")
    if (int(t[3]) - int(t[2])) / max(int(t[1]), 1) >= 0.85:
        pt_aln[t[0]].append((int(t[7]) + int(t[8])) // 2)

# Col-0 ChrM Large1 (R1) & Large2 (R2) segments S1..S4
LR = {r["repeat"]: r for r in csv.DictReader(open(V3 + "/col0_large_repeats.tsv"), delimiter="\t")}
r1a = (int(LR["R1"]["copy1_start"]), int(LR["R1"]["copy1_end"]))
r1b = (int(LR["R1"]["copy2_start"]), int(LR["R1"]["copy2_end"]))
r2a = (int(LR["R2"]["copy1_start"]), int(LR["R2"]["copy1_end"]))
r2b = (int(LR["R2"]["copy2_start"]), int(LR["R2"]["copy2_end"]))
R1_NODES = [n for n in LR["R1"]["panel_nodes_with_own_kmers"].split(",") if n]
R2_NODES = [n for n in LR["R2"]["panel_nodes_with_own_kmers"].split(",") if n]


def mt_seg(x):
    if r2a[1] < x < r1a[0]:
        return "S1"
    if r1a[1] < x < r2b[0]:
        return "S2"
    if r2b[1] < x < r1b[0]:
        return "S3"
    if x > r1b[1] or x < r2a[0]:
        return "S4"
    return None


seg_pure_nodes = collections.defaultdict(list)
seg_decontam_nodes = collections.defaultdict(list)
for n in core_all["mitochondrion"]:
    if len(mt_aln.get(n, ())) == 1 and mt_seg(mt_aln[n][0]):
        sg = mt_seg(mt_aln[n][0])
        if n not in mt_any_nuc:
            seg_pure_nodes[sg].append(n)
        if n not in mt_other_nuc:
            seg_decontam_nodes[sg].append(n)

for sg in ("S1", "S2", "S3", "S4"):
    say(f"Segment {sg}: pure={len(seg_pure_nodes[sg])} nodes ({sum(panels['mitochondrion'].length[n] for n in seg_pure_nodes[sg])} bp), decontam={len(seg_decontam_nodes[sg])} nodes ({sum(panels['mitochondrion'].length[n] for n in seg_decontam_nodes[sg])} bp)")

# Col-0 ChrC compartments: LSC 1..84170, IRb 84171..110434, SSC 110435..128214, IRa 128215..154478
pt_ir_nodes = set()
with open(V3 + "/panel_inverted_repeats.plastid.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        for n in r["nodes_longest_variant"].split(","):
            if n and n not in pt_any_nuc and n not in shared["plastid"]:
                pt_ir_nodes.add(n)

pt_lsc_nodes = []
pt_ssc_nodes = []
for n in pt_pure_core:
    ps = pt_aln.get(n, [])
    if len(ps) == 1:
        x = ps[0]
        if 500 <= x <= 83600:
            pt_lsc_nodes.append(n)
        elif 110900 <= x <= 127700:
            pt_ssc_nodes.append(n)
say(f"Plastid pure compartments: LSC={len(pt_lsc_nodes)} nodes ({sum(panels['plastid'].length[n] for n in pt_lsc_nodes)} bp), SSC={len(pt_ssc_nodes)} nodes ({sum(panels['plastid'].length[n] for n in pt_ssc_nodes)} bp), IR={len(pt_ir_nodes)} nodes")

# Variable node blocks (mitochondrion 6 blocks + plastid 3 blocks from results.posthoc.txt)
MT_VAR_BLOCKS = {
    "Blk1_6200bp": ["924", "925", "929", "931", "932", "934", "936", "967", "969", "972", "975", "977", "979", "981"],
    "Blk2_1544bp": ["985", "987", "1019", "1020", "1022"],
    "Blk3_417bp": ["940", "958"],
    "Blk4_221bp": ["172", "951"],
    "Node589_88bp": ["589"],
    "Node938_88bp": ["938"],
}
PT_VAR_BLOCKS = {
    "PtBlk1_190bp": ["104", "914", "964"],
    "PtNode643": ["643"],
    "PtNode2254": ["2254"],
}

# Fit within-sample GC + log-length bias curves & compute clean relative depths
P = {s: {} for s in SAMPLES}
SPECS = []


def register(name, extra_cont=None, min_n=180):
    SPECS.append({"name": name, "extra_cont": extra_cont or [], "min_n": min_n})


def fit_gc_curve(nodes, depths_dict, gc_dict, length_dict, med_depth):
    """Weighted ridge regression of log2(d / med_depth) on (gc - 0.44), (gc - 0.44)^2, log(len/500)."""
    xs, ys, ws = [], [], []
    for n in nodes:
        d = depths_dict.get(n)
        if d is None or d <= 0.1 * med_depth:
            continue
        g = gc_dict.get(n, 0.44) - 0.44
        ll = math.log(max(length_dict[n], 50) / 500.0)
        xs.append([1.0, g, g * g, ll])
        ys.append(math.log2(d / med_depth))
        ws.append(float(length_dict[n]))
    if len(xs) < 15:
        return np.zeros(4, dtype=np.float64)
    X = np.array(xs, dtype=np.float64)
    y = np.array(ys, dtype=np.float64)
    w = np.array(ws, dtype=np.float64)
    w /= w.sum()
    Xw = X * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    reg = np.diag([0.0, 1e-3, 1e-2, 1e-3])
    beta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)
    return beta


def eval_gc_log2(node, beta, gc_dict, length_dict):
    g = gc_dict.get(node, 0.44) - 0.44
    ll = math.log(max(length_dict.get(node, 200), 50) / 500.0)
    return float(beta[0] + beta[1] * g + beta[2] * g * g + beta[3] * ll)


mt_pan = panels["mitochondrion"]
pt_pan = panels["plastid"]

# Store cleaned relative depths per sample for downstream block/substoich discovery
mt_rel_clean_all = {}
pt_rel_clean_all = {}

for s in SAMPLES:
    R = P[s]
    tr = TR[s]
    # Nuclear k-mer depth proxy from bases_scanned (~135 Mb A. thaliana genome, k=31 factor (L-30)/L)
    rl = float(tr["mean_read_length"]) if tr["mean_read_length"] else 100.0
    bases = float(tr["bases_scanned"]) if tr["bases_scanned"] else 0.0
    nuc_kmer_proxy = max((bases / 1.35e8) * max(rl - 30.0, 20.0) / max(rl, 50.0), 0.25)

    # --- Mitochondrion ---
    pr_m = {n: d for n, (d, _) in PRES["mitochondrion"][s].items() if d is not None}
    d_mt_pure = wmedian([(pr_m[n], mt_pan.length[n]) for n in mt_pure_core if n in pr_m])
    d_mt_chr2 = wmedian([(pr_m[n], mt_pan.length[n]) for n in mt_chr2_only_core if n in pr_m])
    if d_mt_pure and d_mt_pure > 2.0:
        R["mt_core_depth"] = d_mt_pure
        delta_chr2 = max(0.0, (d_mt_chr2 - d_mt_pure)) if d_mt_chr2 is not None else 0.0
        R["D_chr2_numt_copy_est"] = (d_mt_chr2 - d_mt_pure) / nuc_kmer_proxy if d_mt_chr2 is not None else None
        R["D1_log2_pure_mt_nuc"] = math.log2(d_mt_pure / nuc_kmer_proxy)

        beta_m = fit_gc_curve(mt_pure_core, pr_m, mt_gc, mt_pan.length, d_mt_pure)
        R["mt_gc_slope"] = float(beta_m[1])
        R["mt_gc_quad"] = float(beta_m[2])

        rel_m = {}
        for n, d in pr_m.items():
            if n in mt_other_nuc or n in shared["mitochondrion"]:
                continue
            # Subtract empirical Chr2 insertion nuclear read contribution on single-visit Chr2 nodes
            d_adj = max(d - delta_chr2 * max(1, maxvisit["mitochondrion"].get(n, 1)), 0.0) if n in mt_chr2_nuc else d
            corr_factor = 2.0 ** eval_gc_log2(n, beta_m, mt_gc, mt_pan.length)
            rel_m[n] = (d_adj / d_mt_pure) / max(corr_factor, 0.25)
        mt_rel_clean_all[s] = rel_m

        # Pure-cyto core RCV (GC-detrended!)
        mad_m = wmedian([(abs(rel_m[n] - 1.0), mt_pan.length[n]) for n in mt_pure_core if n in rel_m])
        if mad_m is not None:
            R["B1_mt_pure_core_rcv_gc"] = 1.4826 * mad_m

        # Pure-cyto subcircle stoichiometry (S3 and S4 have 4.0 kb and 13.0 kb of 100% zero-nuMt nodes!)
        sm_pure = {}
        for sg, ns in seg_pure_nodes.items():
            w = sum(mt_pan.length[n] for n in ns if n in rel_m and rel_m[n] > 0.05)
            if w >= 1500:
                sm_pure[sg] = (sum(rel_m[n] * mt_pan.length[n] for n in ns if n in rel_m and rel_m[n] > 0.05) / w, w)
        if "S3" in sm_pure and "S4" in sm_pure:
            R["B1_mt_S3S4_pure_gc"] = math.log2(sm_pure["S3"][0] / sm_pure["S4"][0])

        # Decontaminated full-genome subcircle stoichiometry (all 4 segments S1..S4: 77.2 kb total!)
        sm_dec = {}
        for sg, ns in seg_decontam_nodes.items():
            w = sum(mt_pan.length[n] for n in ns if n in rel_m and rel_m[n] > 0.05)
            if w >= 3000:
                sm_dec[sg] = (sum(rel_m[n] * mt_pan.length[n] for n in ns if n in rel_m and rel_m[n] > 0.05) / w, w)
        if all(k in sm_dec for k in ("S1", "S2", "S3", "S4")):
            a_d = (sm_dec["S1"][0] * sm_dec["S1"][1] + sm_dec["S2"][0] * sm_dec["S2"][1]) / (sm_dec["S1"][1] + sm_dec["S2"][1])
            b_d = (sm_dec["S3"][0] * sm_dec["S3"][1] + sm_dec["S4"][0] * sm_dec["S4"][1]) / (sm_dec["S3"][1] + sm_dec["S4"][1])
            R["B1_mt_L2_subcircle_decontam_gc"] = math.log2(a_d / b_d)
            R["B1_mt_S1S2_decontam_gc"] = math.log2(sm_dec["S1"][0] / sm_dec["S2"][0])
            R["B1_mt_S3S4_decontam_gc"] = math.log2(sm_dec["S3"][0] / sm_dec["S4"][0])

        # Large1 (6.6 kb) & Large2 (4.2 kb) continuous copy-number residuals
        r1_vals = [(rel_m[n], own["mitochondrion"].get(n, 1)) for n in R1_NODES if n in rel_m]
        if r1_vals:
            r1_est = wmedian(r1_vals)
            is_c1 = 1 if r1_est >= 1.5 else 0
            R["is_large1_2copy"] = is_c1
            R["B1_mt_large1_copy_resid_gc"] = r1_est - (2.0 if is_c1 else 1.0)
            if "B1_mt_S3S4_pure_gc" in R:
                if is_c1 == 1:
                    R["B1_mt_S3S4_pure_class1_gc"] = R["B1_mt_S3S4_pure_gc"]
                else:
                    R["B1_mt_S3S4_pure_class2_gc"] = R["B1_mt_S3S4_pure_gc"]
            # Haplotype-specific subcircle metrics on decontaminated S1..S4!
            if "B1_mt_L2_subcircle_decontam_gc" in R:
                if is_c1 == 1:
                    R["B1_mt_S1S2_class1_only_gc"] = R["B1_mt_S1S2_decontam_gc"]
                    R["B1_mt_L2_subcircle_class1_gc"] = R["B1_mt_L2_subcircle_decontam_gc"]
                    R["B1_mt_own_topo_imbalance_gc"] = math.sqrt(
                        (R["B1_mt_L2_subcircle_decontam_gc"] ** 2 + R["B1_mt_S1S2_decontam_gc"] ** 2 + R["B1_mt_S3S4_decontam_gc"] ** 2) / 3.0
                    )
                else:
                    R["B1_mt_L2_subcircle_class2_gc"] = R["B1_mt_L2_subcircle_decontam_gc"]
                    R["B1_mt_own_topo_imbalance_gc"] = abs(R["B1_mt_L2_subcircle_decontam_gc"])

        r2_pure = [n for n in R2_NODES if n in rel_m and n not in mt_any_nuc]
        r2_use = r2_pure if r2_pure else [n for n in R2_NODES if n in rel_m]
        if r2_use:
            r2_est = wmedian([(rel_m[n], own["mitochondrion"].get(n, 1)) for n in r2_use])
            if r2_est is not None:
                R["B1_mt_large2_copy_resid_gc"] = r2_est - 2.0

        # Variable linkage blocks (quantitative across all & carrier-only substoichiometry)
        for bname, bnodes in MT_VAR_BLOCKS.items():
            clean_bn = [n for n in bnodes if n in rel_m]
            if clean_bn:
                bw = sum(mt_pan.length[n] for n in clean_bn)
                bv = sum(rel_m[n] * mt_pan.length[n] for n in clean_bn) / max(bw, 1)
                R[f"C1_{bname}_log2"] = math.log2(bv + 0.03)
                if bv >= 0.08:
                    R[f"C1_{bname}_carrier_stoich"] = math.log2(bv)

    # --- Plastid ---
    pr_p = {n: d for n, (d, _) in PRES["plastid"][s].items() if d is not None}
    d_pt_lsc = wmedian([(pr_p[n], pt_pan.length[n]) for n in pt_lsc_nodes if n in pr_p])
    if d_pt_lsc and d_pt_lsc > 5.0:
        R["pt_core_depth"] = d_pt_lsc
        R["D1_log2_pure_pt_nuc"] = math.log2(d_pt_lsc / nuc_kmer_proxy)
        if R.get("mt_core_depth"):
            R["D1_log2_pure_pt_mt_ratio"] = math.log2(d_pt_lsc / R["mt_core_depth"])

        beta_p = fit_gc_curve(pt_lsc_nodes, pr_p, pt_gc, pt_pan.length, d_pt_lsc)
        R["pt_gc_slope"] = float(beta_p[1])
        R["pt_gc_quad"] = float(beta_p[2])

        rel_p = {}
        for n, d in pr_p.items():
            if n in pt_any_nuc or n in shared["plastid"]:
                continue
            corr_p = 2.0 ** eval_gc_log2(n, beta_p, pt_gc, pt_pan.length)
            rel_p[n] = (d / d_pt_lsc) / max(corr_p, 0.25)
        pt_rel_clean_all[s] = rel_p

        mad_p = wmedian([(abs(rel_p[n] - 1.0), pt_pan.length[n]) for n in pt_lsc_nodes if n in rel_p])
        if mad_p is not None:
            R["B2_pt_pure_core_rcv_gc"] = 1.4826 * mad_p

        ssc_v = wmedian([(rel_p[n], pt_pan.length[n]) for n in pt_ssc_nodes if n in rel_p])
        ir_v = wmedian([(rel_p[n], pt_pan.length[n]) for n in pt_ir_nodes if n in rel_p and pt_pan.length[n] >= 100])
        if ssc_v and ssc_v > 0.2:
            R["B2_pt_SSC_over_LSC_gc"] = math.log2(ssc_v)
        if ir_v and ir_v > 0.5:
            R["B2_pt_IR_over_LSC_gc"] = math.log2(ir_v / 2.0)

        for bname, bnodes in PT_VAR_BLOCKS.items():
            clean_bn = [n for n in bnodes if n in rel_p]
            if clean_bn:
                bw = sum(pt_pan.length[n] for n in clean_bn)
                bv = sum(rel_p[n] * pt_pan.length[n] for n in clean_bn) / max(bw, 1)
                if bv >= 0.08:
                    R[f"C2_{bname}_carrier_stoich"] = math.log2(bv)

# Register B, C1/C2, D1/D2 traits
for nm in (
    "D_chr2_numt_copy_est",
    "D1_log2_pure_mt_nuc",
    "D1_log2_pure_pt_nuc",
    "D1_log2_pure_pt_mt_ratio",
    "B1_mt_pure_core_rcv_gc",
    "B1_mt_S3S4_pure_gc",
    "B1_mt_S3S4_pure_class1_gc",
    "B1_mt_S3S4_pure_class2_gc",
    "B1_mt_L2_subcircle_decontam_gc",
    "B1_mt_S1S2_decontam_gc",
    "B1_mt_S3S4_decontam_gc",
    "B1_mt_S1S2_class1_only_gc",
    "B1_mt_L2_subcircle_class1_gc",
    "B1_mt_L2_subcircle_class2_gc",
    "B1_mt_own_topo_imbalance_gc",
    "B1_mt_large1_copy_resid_gc",
    "B1_mt_large2_copy_resid_gc",
    "B2_pt_pure_core_rcv_gc",
    "B2_pt_SSC_over_LSC_gc",
    "B2_pt_IR_over_LSC_gc",
):
    register(nm, extra_cont=["D_chr2_numt_copy_est"] if nm != "D_chr2_numt_copy_est" else [], min_n=150)

for bname in MT_VAR_BLOCKS:
    register(f"C1_{bname}_log2", extra_cont=["D_chr2_numt_copy_est"], min_n=250)
    register(f"C1_{bname}_carrier_stoich", extra_cont=["D_chr2_numt_copy_est"], min_n=140)
for bname in PT_VAR_BLOCKS:
    register(f"C2_{bname}_carrier_stoich", extra_cont=[], min_n=140)

# --- Automatic discovery of pure-cytoplasmic substoichiometric / variable-depth nodes ---
cand_sub_nodes = []
for n in mt_pan.names:
    if n in mt_any_nuc or n in shared["mitochondrion"] or mt_pan.length[n] < 60 or own["mitochondrion"].get(n, 0) < 25:
        continue
    vals = [mt_rel_clean_all[s][n] for s in mt_rel_clean_all if n in mt_rel_clean_all[s] and mt_rel_clean_all[s][n] >= 0.05]
    if len(vals) < 220:
        continue
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    iqr_ratio = (q75 - q25) / max(med, 0.1)
    n_sub = sum(1 for v in vals if 0.08 <= v <= 0.78)
    if n_sub >= 35 or iqr_ratio >= 0.22:
        cand_sub_nodes.append((iqr_ratio, n_sub, n, mt_pan.length[n]))
cand_sub_nodes.sort(reverse=True)
say(f"Discovered {len(cand_sub_nodes)} pure-cyto high-variance/substoichiometric mt nodes; keeping top 8 non-redundant")
picked_sub = []
for iqr_r, n_sub, n, nlen in cand_sub_nodes:
    vec = {s: math.log2(mt_rel_clean_all[s][n]) for s in mt_rel_clean_all if n in mt_rel_clean_all[s] and mt_rel_clean_all[s][n] >= 0.05}
    # Avoid >0.80 correlation with already-picked nodes
    dup = False
    for _, pvec in picked_sub:
        common = [s for s in vec if s in pvec]
        if len(common) >= 150:
            r = np.corrcoef([vec[s] for s in common], [pvec[s] for s in common])[0, 1]
            if abs(r) > 0.80:
                dup = True
                break
    if not dup:
        picked_sub.append((n, vec))
        tcol = f"C3_mt_pure_node{n}_stoich"
        for s, val in vec.items():
            P[s][tcol] = val
        register(tcol, extra_cont=["D_chr2_numt_copy_est"], min_n=180)
        if len(picked_sub) >= 8:
            break

# --- Direction 1: Paired-end intermediate repeat crossing & locus-specific ectopic branch fractions ---
# Map panel nodes -> repeat family R004..R036 (50-556 bp active mitochondrial repeats)
node_to_rfam = {}
with open(V3 + "/panel_repeats.mitochondrion.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        fam = r["family"]
        bp_med = int(r["bp_median_variant"])
        if 40 <= bp_med <= 550 and r["tandem_only"] == "False":
            for n in r["nodes_longest_variant"].split(","):
                if n and n not in node_to_rfam:
                    node_to_rfam[n] = fam

rfam_cross = collections.defaultdict(dict)  # fam -> sample -> (cross, exp)

for s in SAMPLES:
    if s not in RC:
        continue
    R = P[s]
    wins = {
        "50_100": (50, 100),
        "50_150": (50, 150),
        "100_250": (100, 250),
        "50_250": (50, 250),
        "150_400": (150, 400),
    }
    cr = collections.Counter()
    ex = collections.Counter()
    cr_pure = collections.Counter()
    ex_pure = collections.Counter()
    fam_ce = collections.defaultdict(lambda: [0.0, 0.0])

    for j in RC[s]["junctions"]:
        if j["source"] not in ("reads", "contradicted_by_reads") or j["exp"] <= 0:
            continue
        j_nodes = [j["l"][:-1], j["r"][:-1]] + [x[:-1] for x in j["rep"] if x != "UNMAPPED"]
        if any(n in mt_other_nuc or n in shared["mitochondrion"] for n in j_nodes):
            continue
        is_pure_j = all(n not in mt_any_nuc for n in j_nodes)
        bp = j["repeat_bp"]
        for wname, (lo, hi) in wins.items():
            if lo <= bp < hi:
                cr[wname] += j["cross"]
                ex[wname] += j["exp"]
                if is_pure_j:
                    cr_pure[wname] += j["cross"]
                    ex_pure[wname] += j["exp"]
        fams = {node_to_rfam[x[:-1]] for x in j["rep"] if x != "UNMAPPED" and x[:-1] in node_to_rfam}
        for fm in fams:
            fam_ce[fm][0] += j["cross"]
            fam_ce[fm][1] += j["exp"]

    for wname in wins:
        min_e = 12.0 if wname == "150_400" else 25.0
        if ex[wname] >= min_e:
            R[f"A1_pe_cross_{wname}"] = math.log2((cr[wname] + 0.5) / (ex[wname] + 0.5))
            R[f"A1_pe_exp_{wname}"] = ex[wname]
        if ex_pure[wname] >= 10.0 and wname in ("50_100", "50_150", "50_250"):
            R[f"A1_pe_cross_pure_{wname}"] = math.log2((cr_pure[wname] + 0.5) / (ex_pure[wname] + 0.5))
            R[f"A1_pe_exp_pure_{wname}"] = ex_pure[wname]

    for fm, (c_v, e_v) in fam_ce.items():
        if e_v >= 10.0:
            rfam_cross[fm][s] = (math.log2((c_v + 0.5) / (e_v + 0.5)), e_v)

for wname in ("50_100", "50_150", "100_250", "50_250", "150_400"):
    register(f"A1_pe_cross_{wname}", extra_cont=[f"A1_pe_exp_{wname}", "D_chr2_numt_copy_est"], min_n=200)
for wname in ("50_100", "50_150", "50_250"):
    register(f"A1_pe_cross_pure_{wname}", extra_cont=[f"A1_pe_exp_pure_{wname}", "D_chr2_numt_copy_est"], min_n=180)

# Register top 10 individual paired-end repeat families R004..R036 with >= 250 samples
for fm, sdict in sorted(rfam_cross.items(), key=lambda kv: -len(kv[1]))[:12]:
    if len(sdict) < 220:
        continue
    vals = [v[0] for v in sdict.values()]
    if statistics.stdev(vals) < 0.08:
        continue
    cname = f"A5_rep_{fm}_pe_cross"
    ecov = f"A5_rep_{fm}_pe_exp"
    for s, (val, ev) in sdict.items():
        P[s][cname] = val
        P[s][ecov] = math.log2(ev)
    register(cname, extra_cont=[ecov, "D_chr2_numt_copy_est"], min_n=200)

# Individual structural branch ends & pure-cytoplasmic ectopic branch z-scores (from RC[s]['edges'] and RC[s]['bridges'])
BE = mt_pan.branch_ends()
NR = len(mt_pan.run_steps)
clean_end_series = []

for x, (ts, kind) in BE.items():
    if kind != "structural":
        continue
    base_nodes = [x[:-1]] + [t[:-1] for t in ts]
    if any(bn in mt_other_nuc or bn in shared["mitochondrion"] for bn in base_nodes):
        continue
    is_pure_cyto = all(bn not in mt_any_nuc for bn in base_nodes)
    nsv = [mt_pan.ns.get(canon(x, t)) or 0 for t in ts]
    ref = ts[max(range(len(ts)), key=lambda i: (nsv[i], -i))]
    fr = {}
    tot_r = {}
    for s in SAMPLES:
        if s not in RC:
            continue
        Ed = RC[s]["edges"]
        tot = sum(Ed.get(canon(x, t), 0) for t in ts)
        if tot >= 15:
            alt_share = 1.0 - Ed.get(canon(x, ref), 0) / tot
            # Minor-isomer fraction min(share, 1-share) captures active ectopic stoichiometry regardless of which isomer is major!
            fr[s] = min(alt_share, 1.0 - alt_share)
            tot_r[s] = tot
    if len(fr) < 280:
        continue
    vals = np.array(list(fr.values()))
    if np.std(vals) < 0.025 or np.mean(vals > 0.01) < 0.25:
        continue
    # Filter out ends strongly driven by read length (technical mapping artifact)
    rls = np.array([float(TR[s]["mean_read_length"]) for s in fr])
    rho_rl = abs(np.corrcoef(vals, rls)[0, 1]) if np.std(rls) > 0 else 0.0
    if rho_rl > 0.35:
        continue
    clean_end_series.append((is_pure_cyto, float(np.std(vals)), len(fr), x, fr, tot_r))

clean_end_series.sort(key=lambda r: (r[0], r[1]), reverse=True)
say(f"Selected {len(clean_end_series)} read-length-clean structural branch ends ({sum(1 for r in clean_end_series if r[0])} pure-cytoplasmic)")

# Aggregate standardized ectopic z-score across pure-cytoplasmic clean ends + top 12 non-redundant individual ends
pure_ends = [r for r in clean_end_series if r[0]]
for tag, elist in (("pure_cyto", pure_ends), ("all_clean", clean_end_series)):
    if len(elist) >= 3:
        z_by_s = collections.defaultdict(list)
        for _, _, _, x, fr, _ in elist:
            m_e = statistics.mean(fr.values())
            sd_e = max(statistics.stdev(fr.values()), 1e-4)
            for s, v in fr.items():
                z_by_s[s].append((v - m_e) / sd_e)
        cname = f"A2_ectopic_branch_z_{tag}"
        for s, zs in z_by_s.items():
            if len(zs) >= max(2, len(elist) // 2):
                P[s][cname] = sum(zs) / len(zs)
        register(cname, extra_cont=["D_chr2_numt_copy_est"], min_n=250)

picked_ends = []
for is_pure, sd_v, n_v, x, fr, tot_r in clean_end_series:
    dup = False
    for _, pfr in picked_ends:
        common = [s for s in fr if s in pfr]
        if len(common) >= 200:
            r = np.corrcoef([fr[s] for s in common], [pfr[s] for s in common])[0, 1]
            if abs(r) > 0.80:
                dup = True
                break
    if not dup:
        picked_ends.append((x, fr))
        tag_x = x.replace("+", "p").replace("-", "m")
        cname = f"A3_fork_{tag_x}_{'pure' if is_pure else 'dec'}"
        rcov = f"A3_fork_{tag_x}_reads"
        for s, v in fr.items():
            P[s][cname] = v
            P[s][rcov] = math.log2(tot_r[s])
        register(cname, extra_cont=[rcov, "D_chr2_numt_copy_est"], min_n=220)
        if len(picked_ends) >= 12:
            break

# Also individual anchor-bridge ectopic fractions from RC[s]['bridges'] (non-inherited polymorphic repeats)
E_br = collections.defaultdict(dict)
for s in SAMPLES:
    if s not in RC:
        continue
    for u, bs in RC[s]["bridges"].items():
        mb = [b for b in bs if b["measured"]]
        if not mb or bs[0]["end"] in (None, "NEW"):
            continue
        e = bs[0]["end"]
        if e[:-1] in mt_other_nuc or e[:-1] in shared["mitochondrion"]:
            continue
        c = E_br[e].setdefault(s, collections.Counter())
        for b in mb:
            c[b["partner"] or "unmapped"] += b["reads"]

picked_br = 0
for e, d in sorted(E_br.items(), key=lambda kv: -len(kv[1])):
    if len(d) < 300:
        continue
    maj = collections.Counter(max(c, key=c.get) for c in d.values()).most_common(1)[0][0]
    fr = {}
    for s, c in d.items():
        tot = sum(c.values())
        if tot >= 15:
            sh = 1.0 - c.get(maj, 0) / tot
            if sh < 0.80:  # exclude fixed inherited switches
                fr[s] = sh
    if len(fr) < 260:
        continue
    vals = np.array(list(fr.values()))
    if np.std(vals) < 0.02 or np.mean(vals > 0) < 0.20:
        continue
    rls = np.array([float(TR[s]["mean_read_length"]) for s in fr])
    if np.std(rls) > 0 and abs(np.corrcoef(vals, rls)[0, 1]) > 0.35:
        continue
    tag_e = e.replace("+", "p").replace("-", "m")
    cname = f"A4_bridge_{tag_e}_ectopic"
    for s, v in fr.items():
        P[s][cname] = v
    register(cname, extra_cont=["D_chr2_numt_copy_est"], min_n=220)
    picked_br += 1
    if picked_br >= 6:
        break

# --- Direction 4: Pure Cytoplasmic Heteroplasmy (strictly zero nuclear BLAST hit on flanks & alleles!) ---
sites = C1["sites"]
for o, p, nuc_set in (("mitochondrion", "mt", mt_any_nuc), ("plastid", "pt", pt_any_nuc)):
    st, sh = sites[o], shared[o]
    pure_sites = set(
        i for i in st
        if st[i]["left"][:-1] not in sh and st[i]["left"][:-1] not in nuc_set
        and st[i]["right"][:-1] not in sh and st[i]["right"][:-1] not in nuc_set
        and all(a == "-" or (a[:-1] not in sh and a[:-1] not in nuc_set) for a in st[i]["alleles"])
    )
    say(f"{o} STRICT pure-cytoplasmic variant sites (zero nuclear BLAST hit): {len(pure_sites)} of {len(st)}")
    for s in SAMPLES:
        R = P[s]
        if o == "mitochondrion":
            g = C2[s]["mt_allele_depth"]
        else:
            g = {}
            try:
                for r in table(f"{RUNS}/{s}/out/pan/plastid/genotypes.tsv"):
                    g.setdefault(int(r["site"]), []).append((r["allele"], None if r["depth"] == "-" else int(r["depth"]), r["call"], int(r["kmers"])))
            except Exception:
                continue
        tested = nz = 0
        dn = dm = 0
        for i, al in g.items():
            if i not in pure_sites:
                continue
            mj = [a for a in al if a[2] == "major"]
            if not mj or mj[0][1] is None:
                continue
            for a, d, call, km in al:
                if call == "major" or d is None or km < 2:
                    continue
                tested += 1
                nz += (d >= 2)
                dn += d
                dm += d + mj[0][1]
        if tested >= 15 and dm > 0:
            R[f"D3_{p}_pure_cyto_het_share"] = dn / dm
            R[f"D3_{p}_pure_cyto_ge2_frac"] = nz / tested
            R[f"D3_{p}_pure_sites_n"] = tested

register("D3_mt_pure_cyto_het_share", extra_cont=["D3_mt_pure_sites_n", "D_chr2_numt_copy_est"], min_n=250)
register("D3_mt_pure_cyto_ge2_frac", extra_cont=["D3_mt_pure_sites_n", "D_chr2_numt_copy_est"], min_n=250)
register("D3_pt_pure_cyto_het_share", extra_cont=["D3_pt_pure_sites_n"], min_n=250)

# Write output table & trait specs JSON
BASE_KEEP = [
    "ecotype_id", "run", "sample", "mt_snp_haplogroup_coarse",
    "mt_pav_block1", "mt_pav_block2", "mt_pav_block3",
    "mean_read_length", "bases_scanned", "pt_span_median", "mt_span_median",
    "instrument", "machine",
]
EXTRA_META = ["mt_core_depth", "pt_core_depth", "mt_gc_slope", "mt_gc_quad", "pt_gc_slope", "pt_gc_quad", "is_large1_2copy"]
ALL_P_COLS = []
seen_c = set(BASE_KEEP + EXTRA_META)
for s in SAMPLES:
    for k in P[s]:
        if k not in seen_c:
            seen_c.add(k)
            ALL_P_COLS.append(k)

out_tsv = os.path.join(OUT, "nuc_org_v2_traits.tsv")
with open(out_tsv, "w") as f:
    hdr = BASE_KEEP + EXTRA_META + ALL_P_COLS
    f.write("\t".join(hdr) + "\n")
    for s in SAMPLES:
        r = TR[s]
        row = [r.get(k, "") for k in BASE_KEEP]
        for k in EXTRA_META + ALL_P_COLS:
            v = P[s].get(k)
            row.append("" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v)))
        f.write("\t".join(row) + "\n")

specs_json = os.path.join(OUT, "nuc_org_v2_specs.json")
with open(specs_json, "w") as f:
    json.dump(SPECS, f, indent=2)

say(f"Wrote {out_tsv} ({len(SAMPLES)} ecotypes, {len(SPECS)} registered GWAS traits) in {time.time()-T0:.1f}s")
