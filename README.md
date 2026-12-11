<div align="center">

# 🧬 scMSPSE

**Protein Sequence-Informed Representation Learning for Single-Cell Mass Spectrometry Proteomics**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scanpy](https://img.shields.io/badge/Scanpy-Single--Cell-2F80ED?style=flat-square)](https://scanpy.readthedocs.io/)
[![ESM-2](https://img.shields.io/badge/PLM-ESM--2%20%7C%20LucaOne-8A2BE2?style=flat-square)](https://github.com/facebookresearch/esm)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

*Bridging pretrained protein language models and single-cell proteomics for high-quality cell representation learning.*

[Overview](#-overview) • [Workflow](#-pipeline-workflow) • [Installation](#%EF%B8%8F-installation) • [Project Structure](#-project-structure) • [Usage](#-usage) • [License](#-license)

</div>

---

## 📖 Overview

**scMSPSE** is a representation learning framework tailored for **single-cell mass spectrometry (MS) proteomics**. By encoding amino acid sequences with pretrained protein language models (such as **ESM-2** and **LucaOne**) and coupling them with single-cell protein expression matrices via neural regression, `scMSPSE` learns biologically meaningful, sequence-informed cell embeddings for downstream clustering and visualization.

### ✨ Key Highlights
- **Automated Sequence Retrieval**: Batch-fetches FASTA sequences directly from the UniProt REST API with length filtering and truncation.
- **PLM Integration**: Seamlessly extracts 1280-D protein representations using `esm2_t33_650M_UR50D` (and supports custom embeddings such as LucaOne).
- **End-to-End Cell Embedding Learning**: Learns cell representations directly from the final linear layer weights of a sequence-to-expression regression network.
- **Comprehensive Benchmarking**: Built-in K-Means evaluation (**ARI**, **NMI**, **ASW**, **PS**) and publication-ready **t-SNE** / **UMAP** vector plotting.

---

## 🔄 Pipeline Workflow

```mermaid
flowchart LR
    A[".h5ad Expression Matrix<br/>(Cells × Proteins)"] --> B["UniProt REST API<br/>FASTA Retrieval & Truncation"]
    B --> C["Protein Language Model<br/>(ESM-2 / LucaOne)"]
    C --> D["Packed .npz Dataset<br/>(Embeddings + Expression)"]
    D --> E["RegressionModel<br/>(MLP Training)"]
    E --> F["Learned Cell Embeddings<br/>(cell_embedding.npy)"]
    F --> G["Evaluation & Visualization<br/>(ARI, NMI, ASW, PS | t-SNE & UMAP)"]
```

---

## 🛠️ Installation

We recommend using **Conda** with Python 3.8+ and a CUDA-enabled GPU.

```bash
# 1. Create and activate a virtual environment
conda create -n scmspse python=3.8 -y
conda activate scmspse

# 2. Install PyTorch (adjust according to your CUDA version)
pip install torch torchvision torchaudio

# 3. Install core dependencies
pip install scanpy anndata pandas numpy scipy scikit-learn matplotlib tqdm requests fair-esm
```

---

## 📂 Project Structure

| File / Directory | Description |
| :--- | :--- |
| `main_cell.py` | **Main training script** — regresses cell expression from protein sequence embeddings and saves the best cell embeddings (`.npy`). |
| `main.py` | Experimental self-supervised embedding training and quick t-SNE evaluation script. |
| `evaluation.py` | **Downstream evaluation** — computes K-Means clustering metrics (`ARI`, `NMI`, `ASW`, `PS`) and exports t-SNE PDF figures. |
| `conversion.ipynb` | **Data preprocessing** — reads `.h5ad`, fetches UniProt FASTA sequences, inspects distributions, and truncates sequences. |
| `ESM.ipynb` | **Feature extraction** — runs `esm2_t33_650M_UR50D` to generate protein embeddings and packages `.npz` archives. |
| `test.ipynb` | **Analysis & plotting** — expression clipping, baseline PCA/UMAP checks, and Scanpy UMAP visualization. |
| `protein_sequences.csv` | Cached mapping table of UniProt Accession IDs and amino acid sequences. |
| `LICENSE` | MIT License file. |

---

## 🚀 Usage

### Step 1 · Data Preparation & Sequence Retrieval

Prepare your single-cell proteomics dataset in `AnnData` (`.h5ad`) format containing:
- `adata.obs["cell_type"]`: Ground-truth cell type annotations.
- `adata.var_names` or `adata.var["Accession"]`: UniProt protein Accession IDs.

Run `conversion.ipynb` (and `test.ipynb` if clipping is needed) to:
1. Query the UniProt REST API (`https://rest.uniprot.org/uniprotkb/{acc}.fasta`) and save sequences to `adata.var["sequence"]`.
2. Filter out unmatched proteins and truncate sequences to `1024` residues for ESM-2 compatibility.
3. *(Optional)* Clip extreme expression values (`np.clip(adata.X, -10, 10)`) and cast to `float32` for datasets like SCoPE2.

---

### Step 2 · Extract Protein Sequence Embeddings

Run `ESM.ipynb` to encode all protein sequences using **ESM-2** (`esm2_t33_650M_UR50D`, layer 33 mean pooling):

> [!TIP]
> If you encounter GPU out-of-memory (OOM) errors during extraction, reduce `batch_size` from `4` to `2` in `ESM.ipynb`.

The generated `.npz` file contains:

| Key | Shape | Description |
| :--- | :--- | :--- |
| `embedding` | `(n_proteins, 1280)` | Protein sequence representations from ESM-2 / LucaOne |
| `cell_data` | `(n_proteins, n_cells)` | Transposed single-cell expression matrix (`adata.X.T`) |
| `names` | `(n_proteins,)` | Corresponding UniProt Accession IDs |

---

### Step 3 · Train & Learn Cell Embeddings

Configure paths and hyperparameters in the `Config` block of `main_cell.py`:

```python
# File paths
GENE_EMBEDDING = "/path/to/embeddings_dataset.npz"
NP_SAVE        = "/path/to/save/cell_embedding.npy"
PROCESS_DATA   = "/path/to/dataset_with_seq.h5ad"

# Model & Training hyperparameters
HIDDEN_SIZES   = [1024, 512, 256]
DROPOUT        = 0.05
BATCH_SIZE     = 32
NUM_EPOCHS     = 500
LEARNING_RATE  = 1e-3
LOSS_TYPE      = "MSE"      # Options: "MSE", "SmoothL1", "Huber"
OPTIMIZER      = "Adam"     # Options: "Adam", "AdamW"
```

Launch training:

```bash
python main_cell.py
```

> [!NOTE]
> Every 5 epochs, `main_cell.py` extracts the learned `cell_embedding` weights and evaluates K-Means clustering. The embedding achieving the highest **ARI** is automatically saved to `NP_SAVE`.

---

### Step 4 · Evaluation & Visualization

Update the file paths in `evaluation.py`:

```python
EMBEDDING_PATH = "/path/to/cell_embedding.npy"
H5AD_PATH      = "/path/to/dataset_with_seq.h5ad"
SAVE_FIG       = "/path/to/output_tsne.pdf"
```

Run evaluation:

```bash
python evaluation.py
```

#### 📊 Evaluation Metrics

| Metric | Full Name | Purpose |
| :--- | :--- | :--- |
| **ARI** | Adjusted Rand Index | Measures clustering agreement with ground-truth labels |
| **NMI** | Normalized Mutual Information | Evaluates shared information between predicted and true clusters |
| **ASW** | Average Silhouette Width | Quantifies cluster separation and compactness in embedding space |
| **PS** | Purity Score | Computes the proportion of dominant-class cells per cluster |

For **UMAP** visualizations, run the Scanpy plotting cells (`sc.pp.neighbors` & `sc.pl.umap`) in `test.ipynb`.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

Copyright © 2026 **Wei Guo**.
