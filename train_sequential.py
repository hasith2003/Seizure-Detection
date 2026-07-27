import os
import argparse
import numpy as np
from sklearn.metrics import classification_report

from data_preprocessing import get_preprocessed_data
from sequential_model import build_cnn_lstm_gcn_model
from utils import plot_confusion_matrix

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the Sequential CNN-LSTM-GCN hybrid model for EEG Seizure Detection.")
    parser.add_argument("--data_dir", type=str, default=r"D:\EEG\chb-mit\patientnumber_filenumber_seizureORnoseizure",
                        help="Path to the directory containing raw patient CSV files.")
    parser.add_argument("--prep_csv", type=str, default="chbmit_preprocessed_data.csv",
                        help="Path to the master preprocessed metadata CSV file.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--model_weight_path", type=str, default="best_cnn_lstm_gcn.h5",
                        help="Filename or path to save the best model weights.")
    parser.add_argument("--threshold", type=float, default=0.2,
                        help="Classification threshold for seizure probabilities.")
    
    args = parser.parse_args()
    
    # 1. Define Patient Splits
    train_ids = [f"chb{i:02d}" for i in range(1, 21)]
    test_ids = [f"chb{i:02d}" for i in range(21, 25)]
    
    print("=" * 60)
    print("RUNNING SEQUENTIAL HYBRID MODEL (CNN -> LSTM -> GCN)")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Preprocessed CSV: {args.prep_csv}")
    print(f"Epochs: {args.epochs} | Batch Size: {args.batch_size} | Threshold: {args.threshold}")
    
    # 2. Get and Normalize Data
    try:
        # Note: We only need X_train_scaled and A_train_clean for training sequential model inputs,
        # but the loader function returns GNN transposed arrays too which can be ignored here.
        (X_train_scaled, _, A_train_clean, y_train), (X_test_scaled, _, A_test_clean, y_test) = get_preprocessed_data(
            args.data_dir, args.prep_csv, train_ids, test_ids
        )
    except Exception as e:
        print(f"\n[Error] Failed to load and preprocess data: {e}")
        print("Please verify that you have downloaded the CHB-MIT CSV files and placed them in the correct directory.")
        return
    
    # 3. Build Model
    print("\n[Info] Constructing and compiling the Sequential hybrid model...")
    model = build_cnn_lstm_gcn_model(
        n_nodes=X_train_scaled.shape[2],
        time_steps=X_train_scaled.shape[1]
    )
    
    # 4. Define Callbacks
    import tensorflow as tf
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        args.model_weight_path, save_best_only=True, monitor='val_loss', mode='min', verbose=1
    )
    
    # 5. Model Training
    print("\n[Info] Starting training...")
    history = model.fit(
        [X_train_scaled, A_train_clean],
        y_train,
        validation_data=([X_test_scaled, A_test_clean], y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[checkpoint],
        verbose=1
    )
    
    # 6. Load Best Weights & Evaluate
    print(f"\n[Info] Loading best model weights from {args.model_weight_path}...")
    if os.path.exists(args.model_weight_path):
        model.load_weights(args.model_weight_path)
    else:
        print(f"[Warning] Weights file {args.model_weight_path} not found. Using final epoch weights.")
        
    loss, acc = model.evaluate([X_test_scaled, A_test_clean], y_test, verbose=0)
    print(f"\n[Success] Sequential Model Test Loss: {loss:.4f} | Test Accuracy: {acc:.4f}")
    
    # 7. Predictions & Metrics
    y_pred_prob = model.predict([X_test_scaled, A_test_clean])
    # Threshold predictions
    y_pred = (y_pred_prob > args.threshold).astype(int)
    
    print("\n" + "=" * 25 + " Classification Report " + "=" * 25)
    print(classification_report(y_test, y_pred, target_names=['No Seizure', 'Seizure']))
    print("=" * 73)
    
    # 8. Plot & Save Confusion Matrix
    cm_plot_path = "confusion_matrix_sequential.png"
    plot_confusion_matrix(
        y_test, y_pred, 
        title="Confusion Matrix - Sequential hybrid model", 
        save_path=cm_plot_path
    )

if __name__ == "__main__":
    main()
