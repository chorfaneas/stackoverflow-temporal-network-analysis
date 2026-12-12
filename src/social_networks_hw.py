# %% [Markdown]
# ### 1. Setup and Imports
import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import warnings
import time
import random
import scipy.sparse as sp
from scipy.sparse.linalg import cg, eigsh
import gzip
import pickle
import math


warnings.filterwarnings("ignore", category=RuntimeWarning)

FILE_PATH = "../data/sx-stackoverflow.txt.gz"  # run from src/, like CACHE_PATH
CACHE_PATH = "../outputs/raw_edges.npy"

N = 20

# %% [Markdown]
# ### 2. Data Loading and Filtering
print("--- Loading 100% of Data ---")
t0 = time.time()

if os.path.exists(CACHE_PATH):
    print("Loading edges from cached .npy file...")
    edges = np.load(CACHE_PATH)
else:
    import gzip
    print("Reading .txt.gz and converting to .npy (First time only)...")
    os.makedirs("../outputs", exist_ok=True)

    u_list, v_list, t_list = [], [], []
    with gzip.open(FILE_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                u_list.append(int(parts[0]))
                v_list.append(int(parts[1]))
                t_list.append(int(parts[2]))

    edges = np.column_stack((u_list, v_list, t_list)).astype(np.int32)
    print("Sorting chronologically...")
    edges = edges[edges[:, 2].argsort()]
    np.save(CACHE_PATH, edges)

t_min, t_max = edges[0, 2], edges[-1, 2]
print(f"Loaded {len(edges):,} edges in {time.time() - t0:.2f}s")
print(f"Time range: {t_min} to {t_max}")

# %% [Markdown]
# ### 3. Interval Splitting (Part I, Q1)
delta_t = (t_max - t_min) / N
boundaries = [t_min + j * delta_t for j in range(N + 1)]
boundaries[-1] = t_max + 1
split_indices = np.searchsorted(edges[:, 2], boundaries)

print(
    f"Divided the full timeline into {N} intervals of size delta_t = {delta_t:.2f}s")

# %% [Markdown]
# ### 4. Subgraph Creation & Gephi Export (Part I, Q2 & Q3)

print("--- Building Subgraphs ---")
subgraphs = []
periods = []
num_nodes = []
num_edges = []

for j in range(N):
    print(f"Processing Period {j+1}/{N}...")
    start_idx = split_indices[j]
    end_idx = split_indices[j+1]
    period_edges = edges[start_idx:end_idx]
    u_arr = period_edges[:, 0]
    v_arr = period_edges[:, 1]
    valid_mask = u_arr != v_arr
    clean_edges = period_edges[valid_mask]
    G = nx.Graph()
    G.add_edges_from(clean_edges[:, :2])
    gephi_filename = f"../outputs/subgraph_Period_{j+1}.graphml"
    print(
        f"  Exporting to Gephi: {gephi_filename} (May take a moment for large graphs...)")
    nx.write_graphml(G, gephi_filename)
    subgraphs.append(G)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    periods.append(f"P{j+1}")
    num_nodes.append(n_nodes)
    num_edges.append(n_edges)

    print(f"  Nodes |V|: {n_nodes:,} | Edges |E|: {n_edges:,}")

# %% [Markdown]
# ### 5. Plotting Time Evolution (Part I, Q3)

fig, ax1 = plt.subplots(figsize=(12, 6))

ax1.set_xlabel('Time Periods')
ax1.set_ylabel('Number of Nodes |V|', color='blue')
ax1.plot(periods, num_nodes, color='blue', marker='o', label='Nodes |V|')
ax1.tick_params(axis='y', labelcolor='blue')

ax2 = ax1.twinx()
ax2.set_ylabel('Number of Edges |E|', color='red')
ax2.plot(periods, num_edges, color='red', marker='s', label='Edges |E|')
ax2.tick_params(axis='y', labelcolor='red')

plt.title(f"Time Evolution of Active Nodes and Edges (N={N})")
fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# %% [Markdown]
# ### 6. Centrality Measures & PDFs (Part I, Q4)

print("\n--- Computing Centralities for all Periods ---")

target_period = N - 1
G = subgraphs[target_period]
n_total = G.number_of_nodes()

if n_total > 0:
    print(f"\nAnalyzing Period {target_period+1}/{N} (Nodes: {n_total:,})")

    # 1. Degree Centrality
    deg_cent = np.array(list(nx.degree_centrality(G).values()))

    # 2. Betweenness Centrality (Approximation k=100)
    print("  Calculating Betweenness...")
    bet_dict = nx.betweenness_centrality(G, k=100, seed=42)
    bet_cent = np.array(list(bet_dict.values()))

    # 3. Closeness Centrality (Wasserman-Faust pivot sampling)
    print("  Calculating Closeness...")
    sample_size = min(1000, n_total)
    sample_nodes = random.sample(list(G.nodes()), sample_size)
    close_cent = []
    for node in sample_nodes:
        paths = nx.single_source_shortest_path_length(G, node)
        reachable = len(paths)
        if reachable > 1:
            sum_dist = sum(paths.values())
            c = ((reachable - 1.0) / sum_dist) * \
                ((reachable - 1.0) / (n_total - 1.0))
            close_cent.append(c)
        else:
            close_cent.append(0.0)
    close_cent = np.array(close_cent)

    # Sparse Matrix setup for Katz & Eigenvector
    print("  Building Sparse Matrix...")
    A = nx.to_scipy_sparse_array(G, dtype=float)

    # 4. Eigenvector Centrality
    print("  Calculating Eigenvector...")
    try:
        lambdas_e, evecs = eigsh(A, k=1, which='LM', maxiter=1000)
        eigen_cent = np.abs(evecs[:, 0])
    except:
        eigen_cent = np.zeros(n_total)

    # 5. Katz Centrality (Conjugate Gradients)
    print("  Calculating Katz...")
    try:
        lambda_max = lambdas_e[0] if 'lambdas_e' in locals() else eigsh(
            A, k=1, which='LM', return_eigenvectors=False)[0]
        alpha = 0.85 / lambda_max if lambda_max > 0 else 0.1
    except:
        alpha = 0.01

    I = sp.eye(n_total)
    b = np.ones(n_total)
    x, info = cg(I - alpha * A, b, maxiter=1000)
    katz_cent = x / np.linalg.norm(x)

    # --- Visualization with Log-Bins and explicit P(0) ---
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    fig.suptitle(
        f"Centrality Distributions (Relative Frequencies) - Period {target_period+1}", fontsize=16)

    metrics = [deg_cent, close_cent, bet_cent, eigen_cent, katz_cent]
    titles = ["Degree", "Closeness (Sampled)",
              "Betweenness (k=100)", "Eigenvector", "Katz"]
    colors = ['skyblue', 'salmon', 'lightgreen', 'gold', 'mediumpurple']

    for i, ax in enumerate(axes):
        data = metrics[i]
        data_nonzero = data[data > 0]

        p_zero = 1.0 - (len(data_nonzero) / len(data))

        if len(data_nonzero) == 0:
            ax.set_title(f"{titles[i]}\nP(0) = {p_zero:.2%}")
            continue

        bins = np.logspace(np.log10(data_nonzero.min()),
                           np.log10(data_nonzero.max()), 20)
        weights = np.ones_like(data_nonzero) / n_total

        ax.hist(data_nonzero, bins=bins, weights=weights,
                color=colors[i], edgecolor='black')
        ax.set_xscale('log')
        ax.set_title(f"{titles[i]}\nP(0) = {p_zero:.2%}")
        ax.set_xlabel("Value (Log Scale)")
        ax.set_ylabel("Relative Frequency")

    plt.tight_layout()
    plt.show()
# %% [Markdown]
# ### 7. Computing Sets V* and E* for Successive Periods (Part II, Q1)


v_star_volumes = []
e_star_t1_volumes = []
e_star_t2_volumes = []
pair_labels = []
transition_data = {}

for j in range(N-1):
    print(f"\n--- Processing Transition: Period {j+1} -> Period {j+2} ---")

    G1 = subgraphs[j]
    G2 = subgraphs[j+1]

    nodes_1 = set(G1.nodes())
    nodes_2 = set(G2.nodes())

    V_star = nodes_1.intersection(nodes_2)

    E_star_1 = [(u, v) for u, v in G1.edges() if u in V_star and v in V_star]

    E_star_2 = [(u, v) for u, v in G2.edges() if u in V_star and v in V_star]

    vol_V = len(V_star)
    vol_E1 = len(E_star_1)
    vol_E2 = len(E_star_2)

    v_star_volumes.append(vol_V)
    e_star_t1_volumes.append(vol_E1)
    e_star_t2_volumes.append(vol_E2)
    pair_labels.append(f"P{j+1}-P{j+2}")

    print(f"|V*| = {vol_V} nodes")
    print(f"|E*_P1| = {vol_E1} edges (Training Set)")
    print(f"|E*_P2| = {vol_E2} edges (Testing Set)")

    transition_data[f"P{j+1}_P{j+2}"] = {
        "V_star": V_star,
        "E_star_1": E_star_1,
        "E_star_2": E_star_2
    }

# %% [Markdown]
# ### 8. Plotting Transition Volumes (Part II)

fig, ax1 = plt.subplots(figsize=(12, 6))

ax1.set_xlabel('Coupled Time Periods (T_j, T_j+1)')
ax1.set_ylabel('Volume of Common Nodes |V*|', color='blue')
ax1.plot(pair_labels, v_star_volumes, marker='o',
         color='blue', label='|V*|', linewidth=2)
ax1.tick_params(axis='y', labelcolor='blue')

ax2 = ax1.twinx()
ax2.set_ylabel('Volume of Restricted Edges |E*|', color='green')
ax2.plot(pair_labels, e_star_t1_volumes, marker='s', color='green',
         linestyle='--', label='|E*| Period 1', linewidth=2)
ax2.plot(pair_labels, e_star_t2_volumes, marker='^', color='red',
         linestyle='-.', label='|E*| Period 2', linewidth=2)
ax2.tick_params(axis='y', labelcolor='green')

plt.title("Volumes of V* and E* during Successive Network Transitions")
fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# %% [Markdown]
# ### 9. Computing Similarity Matrices (Part II, Q2)

print("\n--- Computing Similarity Metrics ---")

last_transition_key = list(transition_data.keys())[-1]
data = transition_data[last_transition_key]

print(f"\nCalculating metrics for {last_transition_key}...")

V_star = data["V_star"]
E_star_1 = data["E_star_1"]

if len(V_star) > 0:
    V_star_list = np.array(list(V_star))
    node_to_idx = {node: i for i, node in enumerate(V_star_list)}

    row_indices = [node_to_idx[u] for u, v in E_star_1]
    col_indices = [node_to_idx[v] for u, v in E_star_1]
    n_nodes = len(V_star_list)

    A = sp.coo_matrix((np.ones(len(E_star_1)), (row_indices,
                      col_indices)), shape=(n_nodes, n_nodes))
    A = A.tocsr()
    A = A + A.T
    A.data = np.ones_like(A.data)

    degrees = np.array(A.sum(axis=1)).flatten()

    with np.errstate(divide='ignore'):
        log_deg = np.log(degrees)

    adamic_weights = np.zeros_like(degrees, dtype=float)
    valid_nodes = degrees > 1
    adamic_weights[valid_nodes] = 1.0 / log_deg[valid_nodes]
    D = sp.diags(adamic_weights)

    A2 = A @ A
    SA_mat = A @ D @ A

    candidates_mask = sp.triu(A + A2, k=1).tocoo()
    rows, cols = candidates_mask.row, candidates_mask.col

    print(f"  Found {len(rows):,} candidate pairs (Distance <= 2).")

    deg_u = degrees[rows]
    deg_v = degrees[cols]

    # 1. Common Neighbors (SCN)
    A2_csr = A2.tocsr()
    scn = np.asarray(A2_csr[rows, cols]).flatten()

    # 2. Jaccard's Coefficient (SJC)
    union_size = deg_u + deg_v - scn
    sjc = np.where(union_size > 0, scn / union_size, 0.0)

    # 3. Adamic / Adar (SA)
    SA_csr = SA_mat.tocsr()
    sa = np.asarray(SA_csr[rows, cols]).flatten()

    # 4. Preferential Attachment (SPA)
    spa = deg_u * deg_v

    # 5. Graph Distance (SGD)
    A_csr = A.tocsr()
    is_direct_edge = np.asarray(A_csr[rows, cols]).flatten() > 0
    sgd = np.where(is_direct_edge, -1.0, -2.0)

    actual_u = V_star_list[rows]
    actual_v = V_star_list[cols]

    out_path = f"../outputs/similarity_metrics_{last_transition_key}.npz"
    np.savez_compressed(out_path, u=actual_u, v=actual_v,
                        sgd=sgd, scn=scn, sjc=sjc, sa=sa, spa=spa)
    print(f"  Saved safely to {out_path}")

    del A, A2, SA_mat, candidates_mask, A2_csr, SA_csr, A_csr
    del actual_u, actual_v, sgd, scn, sjc, sa, spa

print("\nComputation completed.")

# %% [Markdown]
# ### 10. Link Prediction: Training Algorithm (Eq. 19 - Bucket-Based)

print("\n--- Starting Link Prediction (Training & Testing) ---")


def calculate_accuracy(predicted_edges, ground_truth_edges, E0):
    E = len(ground_truth_edges)

    if E == 0 or E0 == 0:
        return 0.0
    if E0 == E:
        correct = len(predicted_edges.intersection(ground_truth_edges))
        return correct / E

    lambda_val = E / E0
    correct = len(predicted_edges.intersection(ground_truth_edges))
    total_pred = len(predicted_edges)

    TPR = correct / E
    denominator_tnr = E0 - E
    false_positives = total_pred - correct

    if denominator_tnr > 0:
        TNR = 1 - (max(0, false_positives) / denominator_tnr)
    else:
        TNR = 0.0

    accuracy = (lambda_val * TPR) + ((1 - lambda_val) * TNR)
    return float(accuracy)


optimal_rules = {}
metric_names = ["SGD", "SCN", "SJC", "SA", "SPA"]
metric_keys = ["sgd", "scn", "sjc", "sa", "spa"]

last_transition_key = list(transition_data.keys())[-1]
data = transition_data[last_transition_key]

print(f"\n--- Analyzing Transition: {last_transition_key} ---")

file_path = f"../outputs/similarity_metrics_{last_transition_key}.npz"
if os.path.exists(file_path):
    npz_data = np.load(file_path)
    u_arr, v_arr = npz_data['u'], npz_data['v']

    gt_train = set([tuple(sorted((int(u), int(v))))
                   for u, v in data["E_star_1"]])
    gt_test = set([tuple(sorted((int(u), int(v))))
                  for u, v in data["E_star_2"]])

    V_star_size = len(data["V_star"])
    E0 = (V_star_size * (V_star_size - 1)) / 2
    E_train = len(gt_train)
    E_test = len(gt_test)

    if E0 > 0 and E_train > 0:
        lambda_train = E_train / E0
        lambda_test = E_test / E0 if E0 > 0 else 0

        candidates = [tuple(sorted((int(u_arr[i]), int(v_arr[i]))))
                      for i in range(len(u_arr))]
        y_train = np.array(
            [edge in gt_train for edge in candidates], dtype=bool)
        y_test = np.array([edge in gt_test for edge in candidates], dtype=bool)

        optimal_rules[last_transition_key] = {}

        for idx, metric in enumerate(metric_names):
            s_arr = npz_data[metric_keys[idx]]

            sort_idx = np.argsort(-s_arr)
            s_sorted = s_arr[sort_idx]
            y_train_sorted = y_train[sort_idx]

            tp_cumsum = np.cumsum(y_train_sorted)
            fp_cumsum = np.cumsum(~y_train_sorted)

            tp_sweep = np.insert(tp_cumsum, 0, 0)
            fp_sweep = np.insert(fp_cumsum, 0, 0)

            tpr_sweep = tp_sweep / E_train
            tnr_sweep = 1.0 - (fp_sweep / (E0 - E_train))
            acc_sweep = (lambda_train * tpr_sweep) + \
                ((1 - lambda_train) * tnr_sweep)

            best_idx = np.argmax(acc_sweep)
            best_threshold = float(
                'inf') if best_idx == 0 else s_sorted[best_idx - 1]

            pred_mask = s_arr >= best_threshold
            total_pred = np.sum(pred_mask)

            tp_train = np.sum(pred_mask & y_train)
            tpr_train = tp_train / E_train
            tnr_train = 1.0 - ((total_pred - tp_train) / (E0 - E_train))
            final_train_acc = (lambda_train * tpr_train) + \
                ((1 - lambda_train) * tnr_train)

            if E_test > 0:
                tp_test = np.sum(pred_mask & y_test)
                tpr_test = tp_test / E_test
                tnr_test = 1.0 - ((total_pred - tp_test) / (E0 - E_test))
                final_test_acc = (lambda_test * tpr_test) + \
                    ((1 - lambda_test) * tnr_test)
            else:
                final_test_acc = 0.0

            optimal_rules[last_transition_key][metric] = {
                "train_acc": final_train_acc,
                "test_acc": final_test_acc,
                "threshold": best_threshold
            }

        print("\n  [Results Ranking (Based on Testing Accuracy)]")
        ranked = sorted(optimal_rules[last_transition_key].items(
        ), key=lambda x: x[1]['test_acc'], reverse=True)
        for m, res in ranked:
            print(
                f"  {m:<4}:  train = {res['train_acc']:.4f} | test = {res['test_acc']:.4f}  (Threshold >= {res['threshold']:.4f})")
else:
    print("Missing .npz file. Run Cell 9 first.")
