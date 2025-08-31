import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np

def create_tf_model(sequence_length, n_features):
    """Cria modelo LSTM com TensorFlow/Keras"""
    inputs = Input(shape=(sequence_length, n_features))
    
    x = LSTM(64, return_sequences=True)(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    x = LSTM(32)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    outputs = Dense(1, activation='relu')(x)  # ReLU para previsão não negativa
    
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model

def train_tf_model(X_train, y_train, X_val, y_val):
    """Treina o modelo TensorFlow"""
    print("Treinando modelo TensorFlow...")
    
    sequence_length, n_features = X_train.shape[1], X_train.shape[2]
    model = create_tf_model(sequence_length, n_features)
    
    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=5)
    ]
    
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

if __name__ == "__main__":
    # Exemplo de uso
    # from preprocess import load_data, create_features, prepare_sequences
    
    # Carregar e preparar dados
    # df = load_data('../data/raw/superstore_sales.csv')
    # df_processed = create_features(df)
    # X, y = prepare_sequences(df_processed)
    
    # Dividir dados (exemplo)
    # split_idx = int(len(X) * 0.8)
    # X_train, X_val = X[:split_idx], X[split_idx:]
    # y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Treinar modelo
    # model, history = train_tf_model(X_train, y_train, X_val, y_val)
    # model.save('../models/tf_model.h5')
    print("Modelo TensorFlow definido. Execute o código de treinamento com seus dados.")
