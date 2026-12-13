#!/usr/bin/env python3
"""scripts/analyze.py — produce the 6 report figures from results/."""
import os, re, glob
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = 'results'
OUT = 'results/plots'
os.makedirs(OUT, exist_ok=True)

# ---------- CSV parsing ----------
def parse_comment(path):
    """First line of CSV is '# mode=... trials=... time_s=...'."""
    info = {}
    with open(path) as f:
        first = f.readline().strip()
    for tok in first.lstrip('#').split():
        if '=' in tok:
            k, v = tok.split('=', 1)
            try:
                info[k] = float(v) if '.' in v else int(v)
            except ValueError:
                info[k] = v
    return info

def read_hits(path):
    """Return (line -> hit_count) and total_trials."""
    hits, total = {}, None
    with open(path) as f:
        for line in f:
            if line.startswith('#') or line.startswith('line,'):
                continue
            parts = line.strip().split(',')
            if len(parts) == 3:
                hits[int(parts[0])] = int(parts[1])
                total = int(parts[2])
    return hits, total

# ---------- Plot helpers ----------
def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {p}")

# ---------- Fig 1: baseline hit distribution ----------
def fig1():
    files = sorted(glob.glob(f'{RESULTS}/exp1_baseline/observer_*.csv'))
    if not files:
        print("  [fig1] no exp1 data; skipping"); return
    # average hits across runs
    agg = defaultdict(float)
    for f in files:
        hits, _ = read_hits(f)
        for k, v in hits.items(): agg[k] += v / len(files)
    lines = sorted(agg)
    vals = [agg[l] for l in lines]
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ['red' if l == 42 else 'steelblue' for l in lines]
    ax.bar(lines, vals, color=colors)
    ax.set_xlabel('Cache line'); ax.set_ylabel('Mean hit count')
    ax.set_title(f'Fig 1: Baseline hit distribution (n={len(files)} runs, secret=42)')
    ax.set_xticks(range(0, 64, 4))
    save(fig, 'fig1_baseline_hits.png')

# ---------- Fig 2: accuracy vs noise ----------
def fig2():
    levels = [0, 2, 4, 8]
    accs, labels = [], []
    for n in levels:
        d = f'{RESULTS}/exp2_noise_{n}'
        files = sorted(glob.glob(f'{d}/observer_*.csv')) or sorted(glob.glob(f'{d}/*.csv'))
        if not files: continue
        acc = np.mean([read_hits(f)[0].get(42, 0) / read_hits(f)[1] * 100 for f in files])
        accs.append(acc); labels.append(f'{n} noise threads')
    if not accs:
        print("  [fig2] no exp2 data; skipping"); return
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, accs, color=['green','orange','coral','crimson'][:len(accs)])
    for b, a in zip(bars, accs):
        ax.text(b.get_x()+b.get_width()/2, a+1, f'{a:.1f}%', ha='center', fontsize=11)
    ax.set_ylabel('Line-42 detection accuracy (%)')
    ax.set_title('Fig 2: Accuracy vs concurrent noise threads')
    ax.set_ylim(0, 105)
    save(fig, 'fig2_accuracy_vs_noise.png')

# ---------- Fig 3+4: campaign speedup + efficiency ----------
def fig3_4():
    d = f'{RESULTS}/exp4_campaign_scaling'
    files = sorted(glob.glob(f'{d}/omp_*.log'))
    if not files:
        print("  [fig3/4] no exp4 data; skipping"); return
    # read CSVs moved into results/exp4
    csvs = sorted(glob.glob(f'{d}/campaign_omp_*.csv'))
    times = {}
    for c in csvs:
        info = parse_comment(c)
        if 'threads' in info and 'time_s' in info:
            times[int(info['threads'])] = info['time_s']
    if not times:
        print("  [fig3/4] no time_s in exp4 CSVs; skipping"); return
    threads = sorted(times)
    base = times[min(threads)]
    speedup = [base / times[t] for t in threads]
    eff     = [s / t * 100 for s, t in zip(speedup, threads)]

    # Speedup vs threads
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(threads, speedup, 'o-', color='steelblue', label='Measured')
    ax.plot(threads, threads, '--', color='gray', label='Ideal (linear)')
    ax.set_xlabel('OpenMP threads'); ax.set_ylabel('Speedup T(1)/T(n)')
    ax.set_title('Fig 3: Campaign speedup (E-cluster 4-7, memory-bound)')
    ax.legend(); ax.grid(alpha=0.3)
    save(fig, 'fig3_campaign_speedup.png')

    # Efficiency vs threads
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(t) for t in threads], eff, color='steelblue')
    for i, e in enumerate(eff):
        ax.text(i, e + 2, f'{e:.0f}%', ha='center')
    ax.set_xlabel('OpenMP threads'); ax.set_ylabel('Parallel efficiency (%)')
    ax.set_title('Fig 4: Campaign parallel efficiency')
    ax.set_ylim(0, 110)
    save(fig, 'fig4_campaign_efficiency.png')

# ---------- Fig 5+6: recovery speedup + efficiency (OMP + MPI) ----------
def fig5_6():
    d = f'{RESULTS}/exp5_recovery_scaling'
    omp_t, mpi_t = {}, {}
    for c in glob.glob(f'{d}/recovery_omp_*.csv'):
        info = parse_comment(c)
        if 'threads' in info and 'time_s' in info:
            omp_t[int(info['threads'])] = info['time_s']
    for c in glob.glob(f'{d}/recovery_mpi_*.csv'):
        info = parse_comment(c)
        if 'ranks' in info and 'time_s' in info:
            mpi_t[int(info['ranks'])] = info['time_s']
    if not omp_t and not mpi_t:
        print("  [fig5/6] no exp5 data; skipping"); return

    fig, ax = plt.subplots(figsize=(7, 4))
    if omp_t:
        ts = sorted(omp_t); base = omp_t[ts[0]]
        ax.plot(ts, [base / omp_t[t] for t in ts], 'o-', color='steelblue', label='OpenMP')
    if mpi_t:
        ts = sorted(mpi_t); base = mpi_t[ts[0]]
        ax.plot(ts, [base / mpi_t[t] for t in ts], 's-', color='darkorange', label='MPI')
    all_ts = sorted(set(list(omp_t)+list(mpi_t)))
    if all_ts: ax.plot(all_ts, all_ts, '--', color='gray', label='Ideal')
    ax.set_xlabel('Workers (threads or ranks)'); ax.set_ylabel('Speedup')
    ax.set_title('Fig 5: Recovery speedup (compute-bound)')
    ax.legend(); ax.grid(alpha=0.3)
    save(fig, 'fig5_recovery_speedup.png')

    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.35
    if omp_t:
        ts = sorted(omp_t); base = omp_t[ts[0]]
        eff = [(base/omp_t[t])/t*100 for t in ts]
        ax.bar([t - w/2 for t in ts], eff, width=w, color='steelblue', label='OpenMP')
    if mpi_t:
        ts = sorted(mpi_t); base = mpi_t[ts[0]]
        eff = [(base/mpi_t[t])/t*100 for t in ts]
        ax.bar([t + w/2 for t in ts], eff, width=w, color='darkorange', label='MPI')
    ax.set_xlabel('Workers'); ax.set_ylabel('Parallel efficiency (%)')
    ax.set_title('Fig 6: Recovery parallel efficiency')
    ax.legend(); ax.set_ylim(0, 110)
    save(fig, 'fig6_recovery_efficiency.png')

# ---------- Main ----------
if __name__ == '__main__':
    print(f"Analyzing {RESULTS}/ ...")
    fig1(); fig2(); fig3_4(); fig5_6()
    print(f"\nAll plots written to {OUT}/")
