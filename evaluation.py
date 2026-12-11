import warnings
warnings.filterwarnings("ignore")

import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix


# ==========================================================
# 修改这里
# ==========================================================

# =======================================================================================================
# EMBEDDING_PATH = "/home/xty/python-xulie/Conversion-Sequence/embedding_hBM_prot.npy"
# H5AD_PATH = "/home/xty/python-xulie/dataset_with_sequence/hBM_prot_with_seq.h5ad"
# SAVE_FIG = "/home/xty/python-xulie/Conversion-Sequence/ESM_hBM_prot.pdf"
# =======================================================================================================
# EMBEDDING_PATH = "/home/xty/python-xulie/Conversion-Sequence/embedding_npop1.npy"
# H5AD_PATH = "/home/xty/python-xulie/dataset_with_sequence/Protein_npop1_Imputed_withCellType_with_seq.h5ad"
# SAVE_FIG = "/home/xty/python-xulie/Conversion-Sequence/ESM_npop1.pdf"
# =======================================================================================================
EMBEDDING_PATH = "/home/xty/python-xulie/Conversion-Sequence/embedding_npop5.npy"
H5AD_PATH = "/home/xty/python-xulie/dataset_with_sequence/Protein_npop5_Imputed_withCellType_with_seq.h5ad"
SAVE_FIG = "/home/xty/python-xulie/Conversion-Sequence/ESM_npop5.pdf"






RANDOM_SEED = 42
# ==========================================================


def purity_score(y_true, y_pred):
    cm = contingency_matrix(y_true, y_pred)
    return np.sum(np.max(cm, axis=0)) / np.sum(cm)


def dimension_reduce(embedding):
    x = PCA(
        n_components=min(50, embedding.shape[1]),
        random_state=RANDOM_SEED
    ).fit_transform(embedding)

    x = TSNE(
        n_components=2,
        random_state=RANDOM_SEED,
        init="pca"
    ).fit_transform(x)

    return x


# ==========================================================
# Load embedding
# ==========================================================
embedding = np.load(EMBEDDING_PATH)

print("Embedding shape:", embedding.shape)

# ==========================================================
# Load labels
# ==========================================================
adata = sc.read_h5ad(H5AD_PATH)

labels = LabelEncoder().fit_transform(
    adata.obs["cell_type"].values
)

cell_types = np.unique(adata.obs["cell_type"].values)

print("Label shape:", labels.shape)

assert embedding.shape[0] == len(labels), \
    f"Embedding({embedding.shape[0]}) 与 Label({len(labels)})数量不一致！"

# ==========================================================
# KMeans
# ==========================================================
kmeans = KMeans(
    n_clusters=len(np.unique(labels)),
    random_state=RANDOM_SEED,
    n_init=20
)

pred = kmeans.fit_predict(embedding)

ari = adjusted_rand_score(labels, pred)
nmi = normalized_mutual_info_score(labels, pred)
asw = silhouette_score(embedding, pred)
ps = purity_score(labels, pred)

print("\n================ Evaluation ================")
print(f"ARI : {ari:.4f}")
print(f"NMI : {nmi:.4f}")
print(f"ASW : {asw:.4f}")
print(f"PS  : {ps:.4f}")
print("===========================================\n")

# ==========================================================
# PCA + TSNE
# ==========================================================
embedding_2d = dimension_reduce(embedding)

# ==========================================================
# Plot（与你原来的风格一致）
# ==========================================================
colors = plt.cm.Set3(np.arange(len(cell_types)))

plt.figure(figsize=(6, 6))

for i in range(len(cell_types)):
    plt.scatter(
        embedding_2d[labels == i, 0],
        embedding_2d[labels == i, 1],
        s=10,
        color=colors[i],
        label=cell_types[i]
    )

plt.xlabel("TSNE 1")
plt.ylabel("TSNE 2")

plt.xticks([])
plt.yticks([])

plt.title("scPROTEIN")

plt.legend(
    markerscale=2,
    fontsize=8,
    frameon=False
)

plt.tight_layout()

plt.savefig(
    SAVE_FIG,
    dpi=300,
    bbox_inches="tight",
    format="pdf"
)

plt.show()

print(f"\nPDF已保存：{SAVE_FIG}")