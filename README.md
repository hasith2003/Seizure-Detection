Real-Time EEG Seizure Prediction using Hybrid Deep Learning
This repository contains a high-performance deep learning pipeline for seizure detection using multi-channel EEG data. By combining temporal feature extraction with spatial relationship modeling, this project achieves a classification accuracy of over 82% on the CHB-MIT Scalp EEG Database.

# Project Overview

Seizure detection in EEG signals requires capturing both the chronological patterns of brain activity and the spatial
relationships between different brain regions (electrodes). This project implements two sophisticated hybrid architectures
to achieve this:

Dual-Path Fusion Model: A parallel architecture that extracts temporal and spatial features independently before fusing them for
classification.

Sequential Hybrid Model: A stacked architecture that passes temporal embeddings through a graph network to refine
spatial connectivity.

# Model Architectures

1. Dual-Path Combined Model (Parallel)
   This model splits the processing into two dedicated branches. The temporal branch uses 1D-CNN and LSTM layers to understand signal frequency and timing, while the spatial branch uses Graph Convolutional Networks (GCN) to model the connectivity between the 23 EEG channels. These features are concatenated for the final prediction.

Code snippet
graph TD
In1[EEG Signal Input] --> CNN[1D-CNN Layers]
CNN --> LSTM[LSTM Layers]
In2[Adjacency Matrix] --> GCN[GCN Layers]
In3[Feature Matrix] --> GCN
LSTM --> Concatenate[Concatenation Layer]
GCN --> Concatenate
Concatenate --> Dense[Dense Classifier]
Dense --> Out[Seizure Probability]

2. CNN-LSTM-GCN Model (Sequential)
   In this approach, the model treats the brain as a dynamic graph where the "features" of each node are derived from the
   temporal patterns. The signal first passes through CNN and LSTM layers to create node embeddings, which are then processed
   by GCN layers to capture the spatial spread of electrical activity.

Code snippet
graph LR
Input[EEG Input] --> CNN[CNN Temporal Filter]
CNN --> LSTM[LSTM Sequence Learning]
LSTM --> Reshape[Node Embedding Reshape]
Reshape --> GCN[GCN Spatial Learning]
GCN --> GlobalPool[Global Average Pooling]
GlobalPool --> Output[Sigmoid Output]

# Key Technical Features

Graph Connectivity: Utilizes the Spektral library to implement GCN layers for spatial brain modeling.

Multi-Scale Temporal Extraction: Uses 1D convolutions for local patterns and LSTMs for long-term dependencies.

Normalization & Regularization: Features Batch Normalization, Spatial Dropout, and L2 regularization to ensure stable training and prevent overfitting.

Performance: Consistently achieves >82% accuracy across multiple patient sessions in the CHB-MIT dataset.

# Dataset & Setup

This project utilizes the Preprocessed CHB-MIT Scalp EEG Database available on IEEE Dataport. The dataset consists of segmented EEG data categorized into seizure and non-seizure windows.

# Data Structure

To keep the repository lightweight, the large raw patient data files are not hosted here.

Included in Repo: chbmit_preprocessed_data.csv — This file contains the master metadata, channel mappings, and labels used to orchestrate the training process.

Not Included (Large Files): Individual patient session files (e.g., chb01_03_seizures.csv, chb10_12_noseizures.csv). These are contained within the .zip archives on the source site.

How to Get the Data
Visit the IEEE Dataport - Preprocessed CHB-MIT Scalp EEG Database.

Download the required patient .zip files (e.g., chb01.zip, chb02.zip).

Extract the .csv files into a local folder named data/ within the project directory.

Ensure the file paths in the Jupyter notebook or scripts point to this local data/ directory.



# Getting Started
Clone the repository:

Bash
git clone https://github.com/your-username/EEG-Seizure-Detection.git
cd EEG-Seizure-Detection
Install dependencies:

Bash
pip install -r requirements.txt
Place Data: Download the session CSVs from the link above and place them in the project structure.

Run the Notebook: Open seizure.ipynb to begin preprocessing and model training
