# EEG Seizure Detection — Hybrid Deep Learning Pipeline

> Seizure detection from multi-channel EEG using parallel and sequential CNN-LSTM-GCN architectures, trained and evaluated on the CHB-MIT Scalp EEG Database with **>82% accuracy** on held-out patients.

---

## Table of Contents

- [Motivation](#motivation)
- [Pipeline Overview](#pipeline-overview)
- [Model Architectures](#model-architectures)
- [Graph Construction](#graph-construction)
- [Key Technical Details](#key-technical-details)
- [Results](#results)
- [Dataset & Setup](#dataset--setup)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Dependencies](#dependencies)

---

## Motivation

Epileptic seizures arise from abnormal, synchronized electrical bursts that propagate across spatially distributed brain regions. Detecting them from scalp EEG is challenging because:

- **Temporal patterns** (frequency shifts, spike-wave discharges) unfold over time within each channel.
- **Spatial patterns** (inter-electrode synchrony, propagation paths) unfold across channels simultaneously.

Standard CNNs or LSTMs treat each channel independently and miss the graph-structured connectivity of the brain. This project explicitly models both dimensions by pairing a CNN-LSTM temporal extractor with Graph Convolutional Networks (GCN) that operate over a dynamically computed brain connectivity graph.

---

## Pipeline Overview

![Pipeline Overview](assets/pipeline_overview.png)

```
Raw EEG CSVs
     │
     ▼
 Channel Selection ── 23 bipolar channels, standardized order
     │
     ▼
 Windowing ─────────── 256-sample non-overlapping windows
     │
     ├──► StandardScaler normalization
     │
     ├──► Pearson correlation matrix per window → Adjacency matrix (23×23)
     │         (absolute value, diagonal zeroed)
     │
     ▼
 Model input:
     ├── X  → (N, 256, 23)   EEG window
     ├── F  → (N, 23, 256)   Node feature matrix  [Combined model only]
     └── A  → (N, 23, 23)    Adjacency matrix
```

**Train/test split**: Inter-person — patients `chb01`–`chb20` for training, `chb21`–`chb24` for testing. This tests generalisation to unseen subjects, making the evaluation more clinically meaningful than a within-patient split.

---

## Model Architectures

![Architecture Comparison](assets/architecture_comparison.png)

### 1. Dual-Path Combined Model (Late Fusion / Parallel)

Two independent branches process temporal and spatial information simultaneously. Their outputs are normalized and concatenated before the final classifier — a classic late-fusion strategy.

```mermaid
graph TD
    In1[EEG Window\n256×23] --> CNN[Conv1D × 2\n64→128 filters]
    CNN --> LSTM[LSTM 64→32]
    LSTM --> BN1[BatchNorm]

    In2[Node Features\n23×256] --> GCN1[GCNConv 64]
    In3[Adjacency Matrix\n23×23] --> GCN1
    GCN1 --> GCN2[GCNConv 32]
    GCN2 --> GAP[Global Avg Pool]
    GAP --> BN2[BatchNorm]

    BN1 --> Cat[Concatenate]
    BN2 --> Cat
    Cat --> Dense[Dense 64 → Sigmoid]
    Dense --> Out[Seizure Probability]
```

**Inputs**: `[X_scaled (N,256,23), X_gnn (N,23,256), A_clean (N,23,23)]`

**Why BatchNorm before concatenation?** The CNN-LSTM and GCN branches can produce embeddings on very different scales. Normalizing each branch independently before fusion prevents one branch from dominating the concatenated representation.

---

### 2. CNN-LSTM-GCN Model (Sequential)

Rather than running two branches in parallel, this model treats the brain as a *dynamic graph whose node features are learned from the temporal signal*. The LSTM output is reshaped into per-node embeddings, which are then refined by GCN layers.

```mermaid
graph LR
    Input[EEG Window\n256×23] --> CNN[Conv1D × 2\nTemporal Filter]
    CNN --> LSTM[LSTM 64→32\nSequence Encoding]
    LSTM --> Dense0[Dense → 23×32\nNode Embedding]
    Dense0 --> Reshape[Reshape\n23 nodes × 32 features]
    Reshape --> GCN[GCNConv 64→32\nSpatial Refinement]
    GCN --> GAP[Global Avg Pool]
    GAP --> Output[Dense → Sigmoid]
```

**Inputs**: `[X_scaled (N,256,23), A_clean (N,23,23)]`

**Why this design?** The temporal LSTM already captures how each channel evolves over 256 timesteps. Projecting that into a node embedding and running GCN on top allows the spatial layer to ask: *given these temporal signatures, which inter-electrode relationships matter for seizure classification?*

---

## Graph Construction

![Brain Connectivity Map](assets/brain_connectivity.png)

*Each cell represents the absolute Pearson correlation between two EEG channels over a 256-sample window. Brighter = stronger co-activation. This matrix forms the adjacency input to the GCN.*

The adjacency matrix `A` for each EEG window is computed from **Pearson correlation** between the 23 channels:

```python
# data[i] shape: (256, 23)  → transpose to (23, 256) for corrcoef
corr = np.corrcoef(data[i].T)       # (23, 23)
np.fill_diagonal(corr, 0)           # remove self-loops
A[i] = np.abs(corr)                 # undirected, strength-only
```

This produces a **dynamic, data-driven graph** — the connectivity structure changes per window, capturing transient synchrony bursts characteristic of ictal activity.

**NaN handling**: Flatline EEG segments (zero-variance channels) produce NaN correlations. These are replaced with zeros via `np.nan_to_num` before training.

---

## Key Technical Details

![Multi-Channel EEG Signal](assets/eeg_multichannel.png)

*Sample EEG recording across 8 of the 23 bipolar channels. Each channel captures voltage differences between electrode pairs, encoding regional brain activity.*

| Component | Details |
|---|---|
| EEG channels | 23 bipolar: `FP1-F7`, `C3-P3`, `C4-P4`, `CZ-PZ`, `F3-C3`, `F4-C4`, `F7-T7`, `F8-T8`, `FP1-F3`, `FP2-F4`, `FP2-F8`, `FT10-T8`, `FT9-FT10`, `FZ-CZ`, `P3-O1`, `P4-O2`, `P7-O1`, `P7-T7`, `P8-O2`, `T7-FT9`, `T7-P7`, `T8-P8-0`, `T8-P8-1` |
| Window size | 256 samples (non-overlapping) |
| Labels | Binary: `0` = preictal (pre-seizure), `1` = ictal (active seizure) |
| Normalization | `StandardScaler` fitted on training set, applied channel-wise |
| GCN library | [Spektral](https://graphneural.network/) `GCNConv` + `GlobalAvgPool` |
| Optimizer | Adam, lr = 0.0005 |
| Loss | Binary cross-entropy |
| Epochs / Batch | 50 epochs, batch size 32 |
| Regularization | L2 (1e-4), SpatialDropout1D (0.2), Dropout (0.3–0.5), BatchNormalization |
| Checkpointing | `ModelCheckpoint` on `val_loss` (best weights saved to `.h5`) |
| Decision threshold | 0.3 (Combined), 0.2 (CNN-LSTM-GCN) — tuned for recall on seizure class |

**Note on Spektral compatibility**: A monkey-patch is applied to `GCNConv.call` to fix a mask-propagation bug where `[None, None]` is passed instead of `None`. This is handled automatically inside the notebook.

---

## Results

Both models achieve **>82% accuracy** on the held-out test patients (`chb21`–`chb24`) as reported from training runs. Exact figures depend on the run — see the classification reports generated at the end of the notebook for precision, recall, and F1 broken down per class.

Decision thresholds are tuned below 0.5 intentionally — in clinical seizure detection, **missed seizures (false negatives) carry greater risk than false alarms**, so the threshold is shifted to favour recall on the positive (seizure) class.

Saved model weights:

| File | Architecture |
|---|---|
| `best_combined_model.h5` | Dual-Path (Late Fusion) |
| `best_cnn_lstm_gcn.h5` | Sequential CNN-LSTM-GCN |

---

## Dataset & Setup

**Source**: Deepa B & Dr. Ramesh K, *Preprocessed CHB-MIT Scalp EEG Database*, IEEE Dataport, 2021.
DOI: [10.21227/awcw-mn88](https://dx.doi.org/10.21227/awcw-mn88)

The original [CHB-MIT dataset](https://physionet.org/content/chbmit/1.0.0/) contains long-term scalp EEG recordings (`.edf`) from 24 pediatric patients with intractable seizures, collected at Boston Children's Hospital. The preprocessed version converts this into ready-to-use `.csv` files, with equal amounts of preictal and ictal data extracted per patient using the `mne` Python package — **4096 seconds (68 minutes) each** of preictal and ictal activity across all annotated seizure events.

**Labels**: `0` = preictal (brain activity *before* a seizure onset), `1` = ictal (active seizure). This is a binary classification between pre-seizure and seizure states, not between a healthy baseline and seizure.

**Included in this repo**: `chbmit_preprocessed_data.csv` — the master file containing balanced preictal/ictal data from all 24 patients, 23 channels + outcome column (24 columns total, ~426 MB in full form). The version here is a reduced metadata copy used to identify the gold-standard channel set.

**Not included (large files)**: The 278 individual session CSVs (139 preictal + 139 ictal), named `{patient}_{file}_{seizureORnoseizure}.csv`. Download these separately.

### How to Get the Data

1. Visit the [IEEE Dataport page](https://ieee-dataport.org/open-access/preprocessed-chb-mit-scalp-eeg-database). A **free IEEE account** is required to download — no paid membership needed.
2. Download the per-patient `.zip` files (e.g., `chb01.zip`, `chb02.zip`, ...).
3. Extract all session `.csv` files into a local `data/` folder inside the project directory.
4. Update the data path in the notebook:
   ```python
   raw_data_path = 'data/'
   ```

### Citation

If you use this dataset, please cite the original paper:

> Deepa, B., & Ramesh, K. (2022). Epileptic seizure detection using deep learning through min max scaler normalization. *International Journal of Health Sciences*, 6(S1), 10981–10996. https://doi.org/10.53730/ijhs.v6nS1.7801

And the original CHB-MIT raw data:

> Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.

---

## Project Structure

Files committed to this repo:

```
EEG-Seizure-Detection/
├── README.md
├── requirements.txt
├── seizure.ipynb                   ← Main notebook: preprocessing, training, evaluation
├── best_cnn_lstm_gcn.h5            ← Saved weights: Sequential model
├── best_combined_model.h5          ← Saved weights: Dual-Path model
├── chbmit_preprocessed_data.csv    ← Channel map & labels
└── assets/                         ← README visualizations
    ├── pipeline_overview.png
    ├── architecture_comparison.png
    ├── brain_connectivity.png
    └── eeg_multichannel.png
```

After cloning, create a local `data/` folder and populate it with the downloaded session CSVs (not tracked by git — add `data/` to your `.gitignore`):

```
data/                               ← create locally, not in repo
├── chb01_01_seizure.csv
├── chb01_01_noseizure.csv
└── ...  (278 files total: 139 preictal + 139 ictal)
```

---

## Getting Started

```bash
# 1. Clone
git clone https://github.com/your-username/EEG-Seizure-Detection.git
cd EEG-Seizure-Detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download & place data
#    → See Dataset & Setup above

# 4. Launch the notebook
jupyter notebook seizure.ipynb
```

The notebook is self-contained and walks through: data loading → windowing → adjacency matrix construction → model building → training → evaluation with confusion matrices and classification reports.

---

## Dependencies

Core libraries:

- `tensorflow` / `keras`
- `spektral` — GCN layers (`pip install spektral`)
- `numpy`, `pandas`, `scikit-learn`
- `matplotlib`

Install all at once:

```bash
pip install -r requirements.txt
```