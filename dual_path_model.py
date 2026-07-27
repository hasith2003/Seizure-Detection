import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, Input
from spektral.layers import GCNConv, GlobalAvgPool
from utils import patch_spektral_gcn

# Auto-apply Spektral patch on import
patch_spektral_gcn()

def build_combined_model(n_nodes=23, n_features=256, time_steps=256, l2_reg=1e-4):
    """
    Dual-Path Combined model (Late Fusion CNN-LSTM + GCN)
    
    CNN-LSTM branch captures temporal features from EEG raw signals.
    GCN branch captures spatial features from channel correlation graphs.
    """
    # 1. CNN-LSTM Temporal Branch
    cnn_input = Input(shape=(time_steps, n_nodes), name="cnn_input")  # (batch, 256, 23)
    
    x = layers.Conv1D(64, 3, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(cnn_input)
    x = layers.SpatialDropout1D(0.2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    
    x = layers.Conv1D(128, 3, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    
    x = layers.LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(x)
    x = layers.LSTM(32, dropout=0.2)(x)
    
    cnn_out = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(x)
    cnn_out = layers.Dropout(0.5)(cnn_out)
    cnn_out = layers.BatchNormalization()(cnn_out)
    
    # 2. GCN Spatial Branch
    gcn_input_feat = Input(shape=(n_nodes, n_features), name="gcn_input_feat")  # (batch, 23, 256)
    gcn_input_adj = Input(shape=(n_nodes, n_nodes), name="gcn_input_adj")       # (batch, 23, 23)
    
    g = GCNConv(64, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))([gcn_input_feat, gcn_input_adj])
    g = layers.Dropout(0.4)(g)
    g = GCNConv(32, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))([g, gcn_input_adj])
    g = layers.Dropout(0.3)(g)
    g = GlobalAvgPool()(g)
    g = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(g)
    g = layers.Dropout(0.5)(g)
    g = layers.BatchNormalization()(g)
    
    # 3. Concatenation and Dense Classifier
    combined = layers.Concatenate()([cnn_out, g])
    combined = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(combined)
    combined = layers.Dropout(0.5)(combined)
    
    output = layers.Dense(1, activation='sigmoid')(combined)
    
    model = models.Model(inputs=[cnn_input, gcn_input_feat, gcn_input_adj], outputs=output)
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    return model


if __name__ == "__main__":
    print("Building and summarizing the Dual-Path model...")
    model = build_combined_model()
    model.summary()
