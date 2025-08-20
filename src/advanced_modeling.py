import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import StandardScaler
import os

def create_lstm_model(X_train, lookback=60):
    """Create LSTM model for time series prediction"""
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(lookback, X_train.shape[2])),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def prepare_lstm_data(df, lookback=60):
    """Prepare data for LSTM training"""
    # Use only technical indicators
    feature_cols = [col for col in df.columns if col not in 
                   ['Target', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume', 
                    'Dividends', 'Stock Splits', 'Capital Gains']]
    
    X = df[feature_cols].values
    y = df['Target'].values
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Create sequences
    X_seq, y_seq = [], []
    for i in range(lookback, len(X_scaled)):
        X_seq.append(X_scaled[i-lookback:i])
        y_seq.append(y[i])
    
    return np.array(X_seq), np.array(y_seq), scaler, feature_cols

def train_lstm_for_stock(ticker, lookback=60, epochs=50):
    """Train LSTM model for a specific stock"""
    print(f"Training LSTM for {ticker}...")
    
    # Load data
    df = pd.read_csv(f"data/processed/{ticker}_processed.csv", parse_dates=['Date'], index_col='Date')
    
    # Prepare LSTM data
    X, y, scaler, feature_cols = prepare_lstm_data(df, lookback)
    
    # Split data (time-series aware)
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Create and train model
    model = create_lstm_model(X_train, lookback)
    history = model.fit(X_train, y_train, 
                       batch_size=32, 
                       epochs=epochs, 
                       validation_data=(X_test, y_test),
                       verbose=0)
    
    # Evaluate
    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]
    
    print(f"  Training Accuracy: {train_acc:.3f}")
    print(f"  Validation Accuracy: {val_acc:.3f}")
    
    return model, history, val_acc

# Run LSTM training for all stocks
print("Training LSTM Models...")
print("=" * 50)

lstm_results = {}
for ticker in ["AAPL", "MSFT", "GOOGL", "SPY"]:
    try:
        model, history, val_acc = train_lstm_for_stock(ticker)
        lstm_results[ticker] = val_acc
    except Exception as e:
        print(f"Error with {ticker}: {e}")

print("\nLSTM Results Summary:")
for ticker, acc in lstm_results.items():
    print(f"{ticker}: {acc:.3f}")