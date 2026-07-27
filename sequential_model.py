import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, Input
from spektral.layers import GCNConv, GlobalAvgPool
from utils import patch_spektral_gcn

# Auto-apply Spektral patch on import
patch_spektral_gcn()

def build_cnn_lstm_gcn_model(n_nodes=23, time_steps=256, l2_reg=1e-4, feature_per_node=32):
    """
    CNN -> LSTM -> GCN architecture for EEG seizure detection.
    
    Extracts temporal embeddings using a CNN-LSTM network, maps those
    embeddings to per-node features, and passes them to a GCN using
    the adjacency graph.
    """
    # 1. Inputs
    eeg_input = Input(shape=(time_steps, n_nodes), name="eeg_input")  # (batch, 256, 23)
    adj_input = Input(shape=(n_nodes, n_nodes), name="adj_input")     # (batch, 23, 23)

    # 2. CNN Temporal Feature Extractor
    x = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(l2_reg))(eeg_input)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    
    # 3. LSTM Temporal Sequence Modeling
    x = layers.LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(x)
    x = layers.LSTM(32, return_sequences=False, dropout=0.2)(x)

    # 4. Create Node Features for GCN
    # Map sequence embedding to per-node embeddings
    x = layers.Dense(n_nodes * feature_per_node, activation='relu')(x)  # (batch, 23*32)
    x = layers.Reshape((n_nodes, feature_per_node))(x)                   # (batch, 23, 32)

    # 5. GCN Spatial Learning
    g = GCNConv(64, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))([x, adj_input])
    g = layers.Dropout(0.4)(g)
    g = GCNConv(32, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))([g, adj_input])
    g = layers.Dropout(0.3)(g)
    g = GlobalAvgPool()(g)  # (batch, 32)

    # 6. Dense Classifier
    g = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(g)
    g = layers.Dropout(0.5)(g)

    output = layers.Dense(1, activation='sigmoid')(g)

    # 7. Model Compilation
    model = models.Model(inputs=[eeg_input, adj_input], outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":
    print("Building and summarizing the Sequential CNN-LSTM-GCN model...")
    model = build_cnn_lstm_gcn_model()
    model.summary()
