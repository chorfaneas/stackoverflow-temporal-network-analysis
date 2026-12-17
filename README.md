# Stack Overflow Temporal Network: Centrality and Link Prediction

Coursework for the MSc in *Advanced Informatics and Computing Systems – Software Development and Artificial Intelligence* (track: *Artificial Intelligence and Smart Software Applications*), Department of Informatics, University of Piraeus. Course: **Social Network Analysis**. Team project: the code includes work by other team members. Repository maintained by Christos Orfaneas.

## Purpose
Time-aware analysis of the Stack Overflow temporal interaction network: the edge stream is split into
time periods, centrality measures are tracked across periods, and similarity-based link prediction
is evaluated between consecutive periods.

- `src/social_networks_hw.py` – main analysis: splits the edge stream into periods, exports
  per-period subgraphs (GraphML, for Gephi), computes degree, closeness, betweenness, eigenvector and
  Katz centrality, the node/edge sets shared by successive periods, similarity matrices (e.g.
  Adamic–Adar) and a bucket-based link-prediction scheme with accuracy evaluation.
- `src/probe.py` – quick inspection of the raw edge file.

## Technologies
Python, NumPy, SciPy (sparse matrices), NetworkX, Matplotlib.

## Data
Download `sx-stackoverflow.txt.gz` from SNAP (https://snap.stanford.edu/data/sx-stackoverflow.html)
into `data/`. The script caches parsed edges and per-period graphs in `outputs/` (several GB).

## Installation and running
```bash
pip install -r requirements.txt
mkdir outputs
cd src
python social_networks_hw.py
```
