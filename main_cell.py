import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import scanpy as sc
import random
import os
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


# ==========================================================
# Config（所有可调参数统一放这里）
# ==========================================================

# ---------- 文件路径 ----------·
GENE_EMBEDDING = "/home/xty/python-xulie/prot_LargeModel/LucaOne/npop5/LucaOne_embeddings_dataset_npop5.npz"
NP_SAVE = "/home/xty/python-xulie/prot_LargeModel/LucaOne/npop5/LucaOne_cell_embedding.npy"
PROCESS_DATA = "/home/xty/python-xulie/dataset_with_sequence/Protein_npop5_Imputed_withCellType_with_seq.h5ad"

# ---------- 随机种子 ----------
SEED = 42

# ---------- 网络结构 ----------
HIDDEN_SIZES = [1024, 512, 256]
DROPOUT = 0.05

# ---------- 正则化 ----------
USE_REG_CELL = True
REG_WEIGHT = 0.0

# ---------- DataLoader ----------
BATCH_SIZE = 32
VAL_SIZE = 300
VAL_RATIO = 0.1

# ---------- 训练 ----------
NUM_EPOCHS = 500
LEARNING_RATE = 1e-3

# ---------- 聚类评估 ----------
EVAL_INTERVAL = 5
KMEANS_SEED = 42

# ---------- Loss ----------
LOSS_TYPE = "MSE"
# 可选：
# "MSE"
# "SmoothL1"
# "Huber"

# ---------- Optimizer ----------
OPTIMIZER = "Adam"
# 可选：
# "Adam"
# "AdamW"

WEIGHT_DECAY = 0.0


# 文件路径
gene_embedding = GENE_EMBEDDING
np_save = NP_SAVE
process_data = PROCESS_DATA

# 随机种子设置
seed = SEED
if float(torch.version.cuda) >= 10.2:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)


# 评估函数：Purity Score
def purity_score(y_true, y_pred):
    from collections import Counter
    total = 0
    for cluster in np.unique(y_pred):
        idx = np.where(y_pred == cluster)[0]
        labels = y_true[idx]
        most_common = Counter(labels).most_common(1)[0][1]
        total += most_common
    return total / len(y_true)


# 评估函数：ARI, ASW, NMI, PS
def evaluate_embedding(embedding, labels, n_clusters):
    kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=KMEANS_SEED
)
    pred = kmeans.fit_predict(embedding)

    ari = adjusted_rand_score(labels, pred)
    nmi = normalized_mutual_info_score(labels, pred)
    asw = silhouette_score(embedding, pred)
    ps = purity_score(labels, pred)

    return ari, nmi, asw, ps


# 读取数据并处理标签
adata = sc.read_h5ad(process_data)
labels = adata.obs["cell_type"].values  # 真实标签列

# 转换标签为数字
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
labels = le.fit_transform(labels)


# 自定义数据集类
class EmbeddingCellDataset(Dataset):
    def __init__(self, embeddings, cell_data):
        self.embeddings = embeddings
        self.cell_data = cell_data

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, index):
        return self.embeddings[index], self.cell_data[index]


# 定义回归模型
class RegressionModel(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        hidden_sizes=HIDDEN_SIZES,
        dropout=DROPOUT,
        use_reg_cell=False
    ):
        super(RegressionModel, self).__init__()
        self.use_reg_cell = use_reg_cell

        layers = []
        in_features = input_size
        for hidden in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden))
            layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = hidden

        self.backbone = nn.Sequential(*layers)
        self.cell_embedding = nn.Linear(hidden_sizes[-1], output_size)

    def get_embedding(self):
        return self.cell_embedding.state_dict()["weight"]

    def forward(self, x):
        x = self.backbone(x)
        x = self.cell_embedding(x)
        if self.use_reg_cell:
            reg = torch.norm(self.cell_embedding.weight, p=2)
        else:
            reg = None
        return x, reg


# 测试模型
@torch.no_grad()
def test_model(model, loader, device):
    model.eval()
    all_labels = []
    all_preds = []
    for embeddings, cell_data in tqdm(loader, desc="Validating"):
        embeddings = embeddings.to(device)
        cell_data = cell_data.to(device)

        output = model(embeddings)
        output = torch.sigmoid(output[0])  # 使用 Sigmoid 将输出转为概率
        output = output.cpu().numpy()
        cell_data = cell_data.cpu().numpy()

        all_preds.append(output)
        all_labels.append(cell_data)

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    auc_scores = []
    for i in range(all_labels.shape[1]):
        auc = roc_auc_score(all_labels[:, i], all_preds[:, i])
        auc_scores.append(auc)
    avg_auc = np.mean(auc_scores)
    return avg_auc


# 加载嵌入和细胞数据
saved_data = np.load(gene_embedding)
embeddings = saved_data['embedding']
cell_data = saved_data['cell_data']
reg_weights = REG_WEIGHT
use_reg_cell = USE_REG_CELL

# 转换为 PyTorch Dataset
dataset = EmbeddingCellDataset(embeddings, cell_data)

# 划分训练集和验证集 (2000 样本作为验证集)
val_size = int(len(dataset) * VAL_RATIO)
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# 创建 DataLoader
batch_size = BATCH_SIZE
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# 初始化模型
input_size = embeddings.shape[1]  # 输入维度
output_size = cell_data.shape[1]  # 输出维度
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = RegressionModel(
    input_size=input_size,
    output_size=output_size,
    hidden_sizes=HIDDEN_SIZES,
    dropout=DROPOUT,
    use_reg_cell=use_reg_cell
).to(device)

# 定义损失函数和优化器
# criterion = nn.BCEWithLogitsLoss()  # 使用 BCEWithLogitsLoss

if LOSS_TYPE == "MSE":
    criterion = nn.MSELoss()

elif LOSS_TYPE == "SmoothL1":
    criterion = nn.SmoothL1Loss()

elif LOSS_TYPE == "Huber":
    criterion = nn.HuberLoss()

else:
    raise ValueError(f"Unsupported LOSS_TYPE: {LOSS_TYPE}")
if OPTIMIZER == "Adam":

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

elif OPTIMIZER == "AdamW":

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

else:
    raise ValueError(f"Unsupported OPTIMIZER: {OPTIMIZER}")

##################################################################################################################################
# 训练模型
num_epochs = NUM_EPOCHS
patience = 15
best_score = 0.0
wait = 0

best_epoch = -1
best_metrics = {
    "ari": -1,
    "nmi": -1,
    "asw": -1,
    "ps": -1
}
best_embedding = None

for epoch in range(num_epochs):
    # 每5个epoch进行一次评估
    if (epoch + 1) % 5 == 0:
        model.eval()
        with torch.no_grad():
            cell_emb = model.get_embedding().detach().cpu().numpy()  # (2506, 128)

        n_clusters = len(np.unique(labels))  # 使用真实标签的类别数进行聚类

        ari, nmi, asw, ps = evaluate_embedding(cell_emb, labels, n_clusters)

        print(f"\n===== Evaluation @ Epoch {epoch+1} =====")
        print(f"ARI: {ari:.4f}")
        print(f"NMI: {nmi:.4f}")
        print(f"ASW: {asw:.4f}")
        print(f"PS : {ps:.4f}")
        print("=====================================\n")
        # ===== ✅ 记录最优结果（以 ARI 为主）=====
        if ari > best_metrics["ari"]:
            best_epoch = epoch + 1
            best_metrics["ari"] = ari
            best_metrics["nmi"] = nmi
            best_metrics["asw"] = asw
            best_metrics["ps"] = ps

            best_embedding = cell_emb.copy()  # 保存当前最优 embedding

            print(f"🔥 New BEST @ Epoch {best_epoch} | ARI={ari:.4f}")
    
    model.train()
    running_loss = 0.0
    for embeddings, cell_data in tqdm(train_loader, desc=f"Training Epoch {epoch+1}/{num_epochs}"):
        embeddings = embeddings.to(device)
        cell_data = cell_data.to(device)
        outputs = model(embeddings)
        
        if use_reg_cell:
            loss = criterion(outputs[0], cell_data) + reg_weights * outputs[1]
        else:
            loss = criterion(outputs[0], cell_data)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

# 训练完成后保存模型参数作为 embedding
# embedding = model.get_embedding().detach().cpu().numpy()
# np.save(np_save, embedding)  # 保存模型权重为 embedding
# print("模型的权重已保存为 embedding")
if best_embedding is not None:
    np.save(np_save, best_embedding)
    print(f"已将最优 embedding（Epoch {best_epoch}）保存到: {np_save}")
else:
    # 兜底（理论上不会发生）
    embedding = model.get_embedding().detach().cpu().numpy()
    np.save(np_save, embedding)
    print("⚠️ 未记录到最优结果，已保存最后一个 epoch 的 embedding")

print("训练完成。")
print("\n================ BEST RESULT ================")
print(f"Best Epoch: {best_epoch}")
print(f"Best ARI : {best_metrics['ari']:.4f}")
print(f"Best NMI : {best_metrics['nmi']:.4f}")
print(f"Best ASW : {best_metrics['asw']:.4f}")
print(f"Best PS  : {best_metrics['ps']:.4f}")
print("============================================\n")

# 读取生成的embedding
data_embedding = np.load(np_save)
print("Shape:", data_embedding.shape)
print("Data type:", data_embedding.dtype)
print(cell_data.shape)
print(labels.shape)
print(model.get_embedding().shape)