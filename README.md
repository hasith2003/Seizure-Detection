Real-Time EEG Seizure Prediction using Hybrid Deep Learning

This repository contains a high-performance deep learning pipeline for seizure detection using multi-channel EEG data. By combining temporal feature extraction with spatial relationship modeling, this project achieves a classification accuracy of over 82% on the CHB-MIT Scalp EEG Database.

# Project Overview

Seizure detection in EEG signals requires capturing both the chronological patterns of brain activity and the spatial relationships between different brain regions (electrodes). This project implements two sophisticated hybrid architectures to achieve this:

1. **Dual-Path Fusion Model**: A parallel architecture that extracts temporal and spatial features independently before fusing them for classification.
2. **Sequential Hybrid Model**: A stacked architecture that passes temporal embeddings through a graph network to refine spatial connectivity.

---

# Model Architectures

## 1. Dual-Path Combined Model (Parallel)
This model splits the processing into two dedicated branches. The temporal branch uses 1D-CNN and LSTM layers to understand signal frequency and timing, while the spatial branch uses Graph Convolutional Networks (GCN) to model the connectivity between the 23 EEG channels. These features are concatenated for the final prediction.

```mermaid
graph TD
    In1[EEG Signal Input] --> CNN[1D-CNN Layers]
    CNN --> LSTM[LSTM Layers]
    In2[Adjacency Matrix] --> GCN[GCN Layers]
    In3[Feature Matrix] --> GCN
    LSTM --> Concatenate[Concatenation Layer]
    GCN --> Concatenate
    Concatenate --> Dense[Dense Classifier]
    Dense --> Out[Seizure Probability]
```

**Inputs**: `[X_scaled (N,256,23), X_gnn (N,23,256), A_clean (N,23,23)]`

**Why BatchNorm before concatenation?** The CNN-LSTM and GCN branches can produce embeddings on very different scales. Normalizing each branch independently before fusion prevents one branch from dominating the concatenated representation.

---

## 2. CNN-LSTM-GCN Model (Sequential)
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

**Note on Spektral compatibility**: A monkey-patch is applied to `GCNConv.call` to fix a mask-propagation bug where `[None, None]` is passed instead of `None`. This is handled automatically inside the utility code (`utils.py`).

---

# Dataset & Master CSV Schema

This project utilizes the Preprocessed CHB-MIT Scalp EEG Database.
The master preprocessed CSV file, `chbmit_preprocessed_data.csv`, contains columns representing the 23 standard bipolar EEG channels and an `Outcome` column indicating whether a seizure occurred (1.0) or not (0.0).

### EEG Channels Required in the CSVs (23 Channels)
1. `# FP1-F7`
2. `C3-P3`
3. `C4-P4`
4. `CZ-PZ`
5. `F3-C3`
6. `F4-C4`
7. `F7-T7`
8. `F8-T8`
9. `FP1-F3`
10. `FP2-F4`
11. `FP2-F8`
12. `FT10-T8`
13. `FT9-FT10`
14. `FZ-CZ`
15. `P3-O1`
16. `P4-O2`
17. `P7-O1`
18. `P7-T7`
19. `P8-O2`
20. `T7-FT9`
21. `T7-P7`
22. `T8-P8-0`
23. `T8-P8-1`

### Individual Patient CSV Structure
To run the preprocessing scripts:
- **Directory**: Put all patient CSV files inside a folder (e.g. `data/` or a custom directory).
- **Naming Convention**: Patient files must start with the patient identifier followed by an underscore, e.g. `chb01_03_seizures.csv` or `chb01_26_noseizures.csv`.
- **Labeling Logic**: The script automatically assigns a label of `0` if the filename contains `"no_seizures"` or `"noseizures"`. Otherwise, it assigns a label of `1` (Seizure).
- **Channel Validation**: Any individual patient file that does not contain all 23 target channels will be skipped automatically to maintain a uniform feature dimension of 23.

**Source**: Deepa B & Dr. Ramesh K, *Preprocessed CHB-MIT Scalp EEG Database*, IEEE Dataport, 2021.
DOI: [10.21227/awcw-mn88](https://dx.doi.org/10.21227/awcw-mn88)

The original [CHB-MIT dataset](https://physionet.org/content/chbmit/1.0.0/) contains long-term scalp EEG recordings (`.edf`) from 24 pediatric patients with intractable seizures, collected at Boston Children's Hospital. The preprocessed version converts this into ready-to-use `.csv` files, with equal amounts of preictal and ictal data extracted per patient using the `mne` Python package — **4096 seconds (68 minutes) each** of preictal and ictal activity across all annotated seizure events.

**Labels**: `0` = preictal (brain activity *before* a seizure onset), `1` = ictal (active seizure). This is a binary classification between pre-seizure and seizure states.

**Included in this repo**: `chbmit_preprocessed_data.csv` — the master file containing balanced preictal/ictal data from all 24 patients, 23 channels + outcome column (24 columns total, ~426 MB in full form). The version here is a reduced metadata copy used to identify the gold-standard channel set.

**Not included (large files)**: The 278 individual session CSVs (139 preictal + 139 ictal), named `{patient}_{file}_{seizureORnoseizure}.csv`. Download these separately.

### How to Get the Data

1. Visit the [IEEE Dataport page](https://ieee-dataport.org/open-access/preprocessed-chb-mit-scalp-eeg-database). A **free IEEE account** is required to download.
2. Download the per-patient `.zip` files (e.g., `chb01.zip`, `chb02.zip`, ...).
3. Extract all session `.csv` files into a local `data/` folder inside the project directory.

---

## Project Structure

```
EEG-Seizure-Detection/
├── README.md
├── requirements.txt
├── seizure.ipynb                   ← Notebook: original model building & playground
├── utils.py                        ← Common utilities, GCN patch & evaluation plots
├── data_preprocessing.py           ← EEG window loading, scaling, adjacency logic
├── dual_path_model.py              ← Model architecture: Dual-Path Fusion GCN
├── sequential_model.py             ← Model architecture: CNN-LSTM-GCN Sequential
├── train_dual_path.py              ← Training runner script for Dual-Path Fusion
├── train_sequential.py             ← Training runner script for Sequential GCN
├── best_cnn_lstm_gcn.h5            ← Saved weights: Sequential model
├── best_combined_model.h5          ← Saved weights: Dual-Path model
├── chbmit_preprocessed_data.csv    ← Channel map & labels
└── assets/                         ← README visualizations
    ├── pipeline_overview.png
    ├── architecture_comparison.png
    ├── brain_connectivity.png
    └── eeg_multichannel.png
```

---

# How to Run the Modular Scripts

Rather than running everything in a single large notebook, you can run the preprocessing, models, and training separately:

1. **Preprocess and Validate Data**:
   You can inspect the preprocessing logic in `data_preprocessing.py`:
   ```bash
   python data_preprocessing.py
   ```

2. **Train and Evaluate the Dual-Path Fusion Model**:
   Run `train_dual_path.py` to train the parallel CNN-LSTM + GCN architecture:
   ```bash
   python train_dual_path.py --data_dir "D:\EEG\chb-mit\patientnumber_filenumber_seizureORnoseizure" --prep_csv "chbmit_preprocessed_data.csv" --epochs 50 --threshold 0.3
   ```

3. **Train and Evaluate the Sequential Hybrid Model**:
   Run `train_sequential.py` to train the stacked CNN-LSTM -> GCN architecture:
   ```bash
   python train_sequential.py --data_dir "D:\EEG\chb-mit\patientnumber_filenumber_seizureORnoseizure" --prep_csv "chbmit_preprocessed_data.csv" --epochs 50 --threshold 0.2
   ```

Each training runner script will:
- Check for directory existence and load data windows (size 256).
- Apply standard scaling and construct graph adjacency matrices.
- Train the model using the best weight checkpoint (saving to `best_combined_model.h5` or `best_cnn_lstm_gcn.h5`).
- Output loss, classification report (precision, recall, f1-score), and save a confusion matrix plot to disk (e.g. `confusion_matrix_dual_path.png` or `confusion_matrix_sequential.png`).

---

# Reference Training Results from Jupyter Notebook

Below are the official reference metrics extracted from the training outputs of `seizure.ipynb`. Use these to check that your local runs are correctly reproducing the architectures' performance.

## 1. Dual-Path Combined Model (Parallel Branch GCN + CNN-LSTM)
- **Test Loss**: `0.4995`
- **Test Accuracy**: `0.8028` (evaluates to **82.2%** accuracy at classification threshold `0.3`)
- **Classification Report (Threshold = 0.3)**:
  ```text
                precision    recall  f1-score   support

    No Seizure       0.82      0.83      0.82      1316
       Seizure       0.83      0.82      0.82      1316

      accuracy                           0.82      2632
     macro avg       0.82      0.82      0.82      2632
  weighted avg       0.82      0.82      0.82      2632
  ```

## 2. CNN-LSTM-GCN Sequential Hybrid Model
- **Test Loss**: `0.5299`
- **Test Accuracy**: `0.7994` (evaluates to **81.9%** accuracy at classification threshold `0.2`)
- **Classification Report (Threshold = 0.2)**:
  ```text
                precision    recall  f1-score   support

    No Seizure       0.80      0.85      0.83      1316
       Seizure       0.85      0.79      0.82      1316

      accuracy                           0.82      2632
     macro avg       0.82      0.82      0.82      2632
  weighted avg       0.82      0.82      0.82      2632
  ```

---

### Citations

If you use this dataset, please cite the original paper:

> Deepa, B., & Ramesh, K. (2022). Epileptic seizure detection using deep learning through min max scaler normalization. *International Journal of Health Sciences*, 6(S1), 10981–10996. https://doi.org/10.53730/ijhs.v6nS1.7801

And the original CHB-MIT raw data:

> Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.
