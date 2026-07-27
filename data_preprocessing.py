import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_inter_person_split(folder_path, prep_file_path, train_patients, test_patients, window_size=256):
    """
    Loads individual patient CSV files, checks for target channels,
    and splits them into train and test groups based on patient IDs.
    """
    X_train, y_train = [], []
    X_test, y_test = [], []
    
    if not os.path.exists(prep_file_path):
        raise FileNotFoundError(f"Master preprocessed CSV not found at: {prep_file_path}")
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Raw patient data folder not found at: {folder_path}")

    # 1. GET THE "GOLD STANDARD" CHANNELS
    prep_df = pd.read_csv(prep_file_path, nrows=0)
    target_channels = [c for c in prep_df.columns if c.lower() != 'outcome']
    print(f"[Info] Target channels: {target_channels}")
    print(f"[Info] Targeting these {len(target_channels)} channels specifically.")
    
    csv_files = [f for f in os.listdir(folder_path) if f.endswith(".csv") and "sizuretimes" not in f and "timestamp" not in f]
    if not csv_files:
        print(f"[Warning] No valid CSV files found in {folder_path}.")
        return np.array([]), np.array([]), np.array([]), np.array([])
        
    for filename in csv_files:
        filepath = os.path.join(folder_path, filename)
        df = pd.read_csv(filepath)
        
        # 2. VALIDATION & EXTRACTION
        if not all(chan in df.columns for chan in target_channels):
            print(f"[Warning] Skipping {filename}: Missing one or more target channels.")
            continue
            
        data = df[target_channels].values
        
        # 3. LABELING & WINDOWING
        patient_id = filename.split('_')[0]
        label = 0 if ("no_seizures" in filename or "noseizures" in filename) else 1

        for i in range(0, len(data) - window_size, window_size):
            window = data[i : i + window_size]
            
            if patient_id in train_patients:
                X_train.append(window)
                y_train.append(label)
            elif patient_id in test_patients:
                X_test.append(window)
                y_test.append(label)
                
    return np.array(X_train), np.array(y_train), np.array(X_test), np.array(y_test)


def create_adjacency_matrices(data):
    """
    Calculates absolute correlation coefficient matrices between EEG channels.
    Sets self-loops (diagonal) to 0. Cleans up NaNs.
    Input shape: (Samples, 256, 23)
    Output shape: (Samples, 23, 23)
    """
    num_samples = data.shape[0]
    num_nodes = data.shape[2]
    adj_matrices = np.zeros((num_samples, num_nodes, num_nodes))
    
    print(f"[Info] Processing {num_samples} graphs for adjacency matrices...")
    for i in range(num_samples):
        # Calculate correlation between the channels (nodes)
        # Transpose data[i] to get (23, 256) so corrcoef works on channels (rows)
        corr_matrix = np.corrcoef(data[i].T)
        
        # Take absolute value and remove self-loops (diagonal = 0)
        np.fill_diagonal(corr_matrix, 0)
        adj_matrices[i] = np.abs(corr_matrix)
        
        if i > 0 and i % 5000 == 0:
            print(f"Processed {i} graphs...")
            
    # Clean NaN values arising from flatlines
    adj_matrices_clean = np.nan_to_num(adj_matrices)
    return adj_matrices_clean


def get_preprocessed_data(raw_data_path, preprocessed_csv, train_ids, test_ids, window_size=256):
    """
    Loads raw CSV data, normalizes it using a StandardScaler fit on training data,
    creates GNN inputs (transposed) and adjacency matrices.
    Returns:
        (X_train_scaled, X_train_gnn, A_train_clean, y_train),
        (X_test_scaled, X_test_gnn, A_test_clean, y_test)
    """
    # 1. Load splits
    X_train, y_train, X_test, y_test = load_inter_person_split(
        raw_data_path, preprocessed_csv, train_ids, test_ids, window_size
    )
    
    if X_train.size == 0 or X_test.size == 0:
        raise ValueError("Data loading returned empty training or test datasets. Check your data path and CSV files.")
        
    print(f"[Info] Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")
    
    # 2. Standardize features
    scaler = StandardScaler()
    n_channels = X_train.shape[2]
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, n_channels)).reshape(X_train.shape)
    X_test_scaled = scaler.transform(X_test.reshape(-1, n_channels)).reshape(X_test.shape)
    
    # 3. Transpose for GNN (Samples, Nodes, Features)
    X_train_gnn = X_train_scaled.transpose(0, 2, 1)
    X_test_gnn = X_test_scaled.transpose(0, 2, 1)
    
    # 4. Generate Adjacency Matrices
    print("[Info] Building Brain Graphs for Train set...")
    A_train_clean = create_adjacency_matrices(X_train_scaled)
    print("[Info] Building Brain Graphs for Test set...")
    A_test_clean = create_adjacency_matrices(X_test_scaled)
    
    # 5. Format labels
    y_train = np.asarray(y_train).astype('float32').reshape(-1, 1)
    y_test = np.asarray(y_test).astype('float32').reshape(-1, 1)
    
    return (X_train_scaled, X_train_gnn, A_train_clean, y_train), (X_test_scaled, X_test_gnn, A_test_clean, y_test)


if __name__ == "__main__":
    # Test block to verify structure
    print("Testing data preprocessing script structure...")
    train_ids = [f"chb{i:02d}" for i in range(1, 21)]
    test_ids = [f"chb{i:02d}" for i in range(21, 25)]
    
    print(f"Train patient IDs: {train_ids[:3]} ... {train_ids[-1]}")
    print(f"Test patient IDs: {test_ids}")
