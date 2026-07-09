"""
Mapper regime map of the on-chain feature space. EXPLORATORY / IN-SAMPLE:
the graph is built on the full history, so nothing here is a tradable
signal - it is hypothesis generation about market regimes.

Pipeline: 7 oriented z-features -> lens = PCA(2) -> cover (10 cubes, 40%
overlap) -> DBSCAN clustering per cube -> graph. Nodes are colored by the
mean forward 5-day return of their member days.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"

import numpy as np
import pandas as pd
import kmapper as km
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from signal_model import load_panel, build_features

def main():
    panel = load_panel()
    feats = build_features(panel).dropna()
    X = feats.values
    fwd5 = (np.log(panel["price"]).shift(-5) - np.log(panel["price"])).reindex(feats.index)

    mapper = km.KeplerMapper(verbose=0)
    lens = mapper.fit_transform(X, projection=PCA(n_components=2), scaler=None)
    graph = mapper.map(lens, X,
                       cover=km.Cover(n_cubes=10, perc_overlap=0.4),
                       clusterer=DBSCAN(eps=1.5, min_samples=5))

    rows = []
    for node, members in graph["nodes"].items():
        idx = feats.index[members]
        r = fwd5.loc[idx].dropna()
        rows.append({
            "node": node, "n_days": len(members),
            "fwd5d_mean": r.mean(), "fwd5d_median": r.median(),
            "share_2026": float((idx.year == 2026).mean()),
            "date_min": idx.min().date(), "date_max": idx.max().date(),
            **{f"mean_{c}": feats.loc[idx, c].mean() for c in feats.columns},
        })
    summary = pd.DataFrame(rows).sort_values("fwd5d_mean")
    summary.to_csv(RESULTS / "mapper_node_summary.csv", index=False)

    color = np.nan_to_num(fwd5.values)
    mapper.visualize(graph, path_html=str(RESULTS / "mapper_regimes.html"),
                     title="BTC on-chain regimes (Mapper, colored by fwd 5d return - IN-SAMPLE)",
                     color_values=color, color_function_name="fwd 5d log-return",
                     X=X, X_names=list(feats.columns),
                     lens=lens, lens_names=["PCA1", "PCA2"])
    print(f"nodes: {len(graph['nodes'])} | edges: {sum(len(v) for v in graph['links'].values())}")
    cols = ["node","n_days","fwd5d_mean","share_2026","date_min","date_max"]
    print("\nWorst 5 nodes by forward 5d return:")
    print(summary[cols].head(5).round(4).to_string(index=False))
    print("\nBest 5 nodes:")
    print(summary[cols].tail(5).round(4).to_string(index=False))
    return graph, summary

if __name__ == "__main__":
    main()
