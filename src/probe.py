# -*- coding: utf-8 -*-

import numpy as np
import gzip
import os
import time

RAW_PATH = "../data/sx-stackoverflow.txt.gz"  # run from src/, like the other relative paths
NPY_PATH = "../outputs/edges.npy"

# --- 1. Data Ingestion (Runs only once) ---
if not os.path.exists(NPY_PATH):
    print("Reading .gz and converting to .npy (This will take a few minutes)...")
    os.makedirs("../outputs", exist_ok=True)

    edges = []
    with gzip.open(RAW_PATH, 'rt') as f:
        for line in f:
            u, v, t = line.strip().split()
            # Time first for easy sorting
            edges.append((int(t), int(u), int(v)))

    print("Sorting data chronologically...")
    edges_array = np.array(edges, dtype=np.int32)
    edges_array = edges_array[edges_array[:, 0].argsort()]  # Sort by time

    np.save(NPY_PATH, edges_array)
    print(f"Saved numpy array to {NPY_PATH}")
    del edges, edges_array

# --- 2. The Probe ---
print("Loading memory-mapped data...")
# mmap_mode='r' loads data instantly without filling RAM
data = np.load(NPY_PATH, mmap_mode='r')
times = data[:, 0]

t_min = int(times[0])
t_max = int(times[-1])
duration = t_max - t_min

print(f"Dataset Range: {t_min} to {t_max} ({duration} seconds)\n")
print(f"{'N':<5} | {'Max |V|':<10} | {'Max |E|':<10} | {'Max |V*|':<10} | {'Max |E0|':<15}")
print("-" * 60)

for current_N in range(4, 21, 2):
    delta_t = duration / current_N

    max_v = 0
    max_e = 0
    max_v_star = 0
    max_e0 = 0

    period_nodes = []

    # Pre-calculate period boundaries using O(log M) binary search
    for j in range(1, current_N + 1):
        start_t = t_min + (j - 1) * delta_t
        end_t = t_min + j * delta_t if j < current_N else t_max

        idx_start = np.searchsorted(times, start_t, side='left')
        idx_end = np.searchsorted(
            times, end_t, side='right' if j == current_N else 'left')

        period_data = data[idx_start:idx_end]

        # Unique nodes in this period
        nodes = np.unique(period_data[:, 1:])
        num_edges = len(period_data)

        max_v = max(max_v, len(nodes))
        max_e = max(max_e, num_edges)
        period_nodes.append(nodes)

    for j in range(current_N - 1):
        v_star = np.intersect1d(
            period_nodes[j], period_nodes[j+1], assume_unique=True)
        v_star_len = len(v_star)
        e0 = (v_star_len * (v_star_len - 1)) // 2

        max_v_star = max(max_v_star, v_star_len)
        max_e0 = max(max_e0, e0)

    print(f"{current_N:<5} | {max_v:<10} | {max_e:<10} | {max_v_star:<10} | {max_e0:<15}")
