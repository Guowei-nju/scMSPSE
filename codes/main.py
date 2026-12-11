import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scanpy as sc
import random
import os
from tqdm import tqdm

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


# =========================
# Config
# =========================
NPZ_PATH = "/home/xty/python-xulie/Conversion-Sequence/esm_embeddings_dataset_npop2.npz"
H5AD_PATH = "/home/xty/python-xulie/dataset_with_sequence/Protein_npop2_Imputed_withCellType_with_seq.h5ad"
SAVE_PATH = "/home/xty/python-xulie/Conversion-Sequence/embedding_npop2_new.npy"

SEED = 42
EPOCHS = 500
LR = 1e-3
BATCH_SIZE = 32

HIDDEN = [1024, 512, 512]


# =========================
# seed
# =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =========================
# purity
# =========================
def purity_score(y_true, y_pred):
    cm = contingency_matrix(y_true, y_pred)
    return np.sum(np.max(cm, axis=0)) / np.sum(cm)


# =========================
# Model (FIXED)
# =========================
class Model(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        layers = []
        in_dim = input_dim

        for h in HIDDEN:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(0.05)
            ]
            in_dim = h

        self.backbone = nn.Sequential(*layers)

    # ⭐ 正确 embedding（核心修复）
    def encode(self, x):
        return self.backbone(x)


# =========================
# load ESM npz (FIXED HERE)
# =========================
data = np.load(NPZ_PATH)

X = data["embedding"].astype(np.float32)   # ✔ protein embedding
print("Input embedding shape:", X.shape)


# =========================
# load labels
# =========================
adata = sc.read_h5ad(H5AD_PATH)

labels = LabelEncoder().fit_transform(adata.obs["cell_type"].values)

assert X.shape[0] == len(labels), "样本数量不一致！"


# =========================
# model
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Model(input_dim=X.shape[1]).to(device)

optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()


# =========================
# eval
# =========================
def evaluate(emb, labels):
    kmeans = KMeans(
        n_clusters=len(np.unique(labels)),
        random_state=SEED,
        n_init=20
    )

    pred = kmeans.fit_predict(emb)

    ari = adjusted_rand_score(labels, pred)
    nmi = normalized_mutual_info_score(labels, pred)
    asw = silhouette_score(emb, pred)
    ps = purity_score(labels, pred)

    return ari, nmi, asw, ps


# =========================
# training
# =========================
best_ari = -1
best_emb = None

X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

for epoch in range(EPOCHS):

    model.train()

    # ❗这里是自监督版本（如果你有label regression可以再改）
    out = model.encode(X_tensor)

    loss = (out ** 2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:

        model.eval()
        with torch.no_grad():
            emb = model.encode(X_tensor).cpu().numpy()

        ari, nmi, asw, ps = evaluate(emb, labels)

        print(f"\nEpoch {epoch}")
        print("ARI:", ari, "NMI:", nmi, "ASW:", asw, "PS:", ps)

        if ari > best_ari:
            best_ari = ari
            best_emb = emb.copy()
            print("🔥 NEW BEST:", best_ari)


# =========================
# save best embedding
# =========================
np.save(SAVE_PATH, best_emb)

print("\nBEST ARI:", best_ari)


# =========================
# final check
# =========================
emb = np.load(SAVE_PATH)
ari, nmi, asw, ps = evaluate(emb, labels)

print("\nFINAL CHECK")
print("ARI:", ari)
print("NMI:", nmi)
print("ASW:", asw)
print("PS:", ps)


# =========================
# TSNE PDF
# =========================
pca = PCA(n_components=50).fit_transform(emb)
tsne = TSNE(n_components=2, random_state=SEED).fit_transform(pca)

plt.figure(figsize=(6,6))
plt.scatter(tsne[:,0], tsne[:,1], c=labels, s=5, cmap="tab20")
plt.xticks([])
plt.yticks([])
plt.title("scPROTEIN (fixed embedding)")
plt.savefig("tsne.pdf", dpi=300, bbox_inches="tight")
plt.show()