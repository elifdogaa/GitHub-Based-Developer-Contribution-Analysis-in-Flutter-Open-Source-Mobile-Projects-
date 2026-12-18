import pandas as pd
import networkx as nx
from networkx.algorithms.community import louvain_communities
import matplotlib.pyplot as plt

# 1. Veriyi yükle
nodes_df = pd.read_csv("nodes.csv")
edges_df = pd.read_csv("edges.csv")

# 2. Yönlü (PageRank için) ve Yönsüz (Louvain & yol metrikleri için) ağırlıklı graf
G_dir = nx.DiGraph()
G_undir = nx.Graph()

for _, row in nodes_df.iterrows():
    attrs = {
        "label": row["label"],
        "node_type": row["node_type"],
        "total_contributions": row["total_contributions"],
    }
    G_dir.add_node(row["id"], **attrs)
    G_undir.add_node(row["id"], **attrs)

for _, row in edges_df.iterrows():
    G_dir.add_edge(row["source"], row["target"], weight=float(row["weight"]))
    G_undir.add_edge(row["source"], row["target"], weight=float(row["weight"]))

print(f"Yönlü graf: {G_dir.number_of_nodes()} düğüm, {G_dir.number_of_edges()} kenar")

# 3. Merkezilik metrikleri
degree_dict = dict(G_undir.degree())
weighted_degree_dict = dict(G_undir.degree(weight="weight"))
betweenness_dict = nx.betweenness_centrality(G_undir, normalized=True)
closeness_dict = nx.closeness_centrality(G_undir)
pagerank_dict = nx.pagerank(G_dir, weight="weight")

# 4. Louvain Topluluk Tespiti
communities = louvain_communities(G_undir, weight="weight", seed=42)
community_map = {}
for cid, comm in enumerate(communities):
    for node in comm:
        community_map[node] = cid

print(f"Tespit edilen Louvain topluluk sayısı: {len(communities)}")

# 5. Sonuç tablosunu oluştur ve kaydet
results = []
for node in G_undir.nodes():
    results.append({
        "id": node,
        "label": G_undir.nodes[node]["label"],
        "node_type": G_undir.nodes[node]["node_type"],
        "degree": degree_dict[node],
        "weighted_degree": weighted_degree_dict[node],
        "betweenness": round(betweenness_dict[node], 6),
        "closeness": round(closeness_dict[node], 6),
        "pagerank": round(pagerank_dict[node], 6),
        "community_id": community_map[node],
    })

metrics_df = pd.DataFrame(results)
metrics_df.to_csv("centrality_metrics.csv", index=False)
print("centrality_metrics.csv kaydedildi.")

# Öne çıkan özetler
devs = metrics_df[metrics_df["node_type"] == "Developer"]
repos = metrics_df[metrics_df["node_type"] == "Repository"]

print("\n--- En Çok Repoya Katkı Veren İlk 10 Geliştirici (Degree) ---")
print(devs.sort_values("degree", ascending=False)[["id", "degree", "weighted_degree", "betweenness", "community_id"]].head(10).to_string(index=False))

print("\n--- En Merkezi İlk 10 Repo (PageRank) ---")
print(repos.sort_values("pagerank", ascending=False)[["id", "degree", "weighted_degree", "pagerank", "community_id"]].head(10).to_string(index=False))

print("\n--- En Önemli Köprü Geliştiriciler (Betweenness) ---")
print(devs.sort_values("betweenness", ascending=False)[["id", "degree", "betweenness", "closeness", "community_id"]].head(10).to_string(index=False))

# 6. Gephi için .graphml çıktısı (5. göreve destek)
nx.write_graphml(G_undir, "flutter_network_with_metrics.graphml")
print("\nflutter_network_with_metrics.graphml kaydedildi.")