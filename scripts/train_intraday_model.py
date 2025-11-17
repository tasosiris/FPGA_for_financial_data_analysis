"""
Intraday VNQ MLP Predictor - Minute-level Data
===============================================
Trains a neural network on 1-minute bar data to predict next-minute movement.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import ta
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras import callbacks

import joblib

# Setting seeds
np.random.seed(42)
tf.random.set_seed(42)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def load_intraday_data(csv_file):
    """Load minute-level intraday data from CSV."""
    print("="*70)
    print(f"LOADING INTRADAY DATA: {csv_file}")
    print("="*70)
    
    # Read CSV
    df = pd.read_csv(csv_file)
    
    # Parse datetime
    df['UTC'] = pd.to_datetime(df['UTC'], format='%d.%m.%Y %H:%M:%S.%f UTC')
    df = df.set_index('UTC')
    
    print(f"\n✓ Loaded {len(df)} minute bars")
    print(f"  Date range: {df.index[0]} to {df.index[-1]}")
    print(f"  Price range: ${df['Close'].min():.2f} to ${df['Close'].max():.2f}")
    print(f"  Duration: {(df.index[-1] - df.index[0]).total_seconds() / 3600:.1f} hours")
    
    return df


def create_target_variable(df, minutes_ahead=1):
    """Create target: will price be higher N minutes ahead?"""
    print(f"\nCreating target variable ({minutes_ahead} minute(s) ahead)...")
    df['Next_Close'] = df['Close'].shift(-minutes_ahead)
    df['target'] = (df['Next_Close'] > df['Close']).astype(int)
    df = df[:-minutes_ahead].copy()
    print(f"Target distribution:\n{df['target'].value_counts()}")
    print(f"Percentage of up minutes: {df['target'].mean()*100:.2f}%")
    return df


def create_lagged_features(df, lags=5):
    """Add lagged features - fewer lags for intraday data."""
    print(f"\nCreating {lags} lagged features...")
    for i in range(1, lags + 1):
        df[f'Close_lag_{i}'] = df['Close'].shift(i)
    
    df['Returns'] = df['Close'].pct_change()
    for i in range(1, lags + 1):
        df[f'Returns_lag_{i}'] = df['Returns'].shift(i)
    
    for i in range(1, lags + 1):
        df[f'Volume_lag_{i}'] = df['Volume'].shift(i)
    
    return df


def calculate_technical_indicators(df):
    """Calculate technical indicators with shorter windows for intraday."""
    print("\nCalculating intraday technical indicators...")
    
    high, low, close, volume = df['High'], df['Low'], df['Close'], df['Volume']
    
    # Trend indicators (shorter windows)
    print("  - Trend indicators...")
    df['SMA_3'] = ta.trend.sma_indicator(close, window=3)
    df['SMA_5'] = ta.trend.sma_indicator(close, window=5)
    df['SMA_10'] = ta.trend.sma_indicator(close, window=10)
    df['SMA_20'] = ta.trend.sma_indicator(close, window=20)
    df['SMA_50'] = ta.trend.sma_indicator(close, window=50)
    
    df['EMA_3'] = ta.trend.ema_indicator(close, window=3)
    df['EMA_5'] = ta.trend.ema_indicator(close, window=5)
    df['EMA_10'] = ta.trend.ema_indicator(close, window=10)
    df['EMA_20'] = ta.trend.ema_indicator(close, window=20)
    
    # MACD
    macd = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
    df['MACD'] = macd.macd()
    df['MACD_signal'] = macd.macd_signal()
    df['MACD_diff'] = macd.macd_diff()
    
    # ADX
    adx = ta.trend.ADXIndicator(high, low, close, window=14)
    df['ADX'] = adx.adx()
    df['ADX_pos'] = adx.adx_pos()
    df['ADX_neg'] = adx.adx_neg()
    
    # Momentum indicators
    print("  - Momentum indicators...")
    df['RSI_14'] = ta.momentum.rsi(close, window=14)
    df['RSI_7'] = ta.momentum.rsi(close, window=7)
    df['RSI_21'] = ta.momentum.rsi(close, window=21)
    
    stoch = ta.momentum.StochasticOscillator(high, low, close, window=14)
    df['Stoch_K'] = stoch.stoch()
    df['Stoch_D'] = stoch.stoch_signal()
    
    df['CCI'] = ta.trend.cci(high, low, close, window=20)
    df['ROC'] = ta.momentum.roc(close, window=12)
    df['Williams_R'] = ta.momentum.williams_r(high, low, close)
    
    # Volatility indicators
    print("  - Volatility indicators...")
    df['ATR'] = ta.volatility.average_true_range(high, low, close, window=14)
    
    bollinger = ta.volatility.BollingerBands(close, window=20)
    df['BB_high'] = bollinger.bollinger_hband()
    df['BB_mid'] = bollinger.bollinger_mavg()
    df['BB_low'] = bollinger.bollinger_lband()
    df['BB_width'] = bollinger.bollinger_wband()
    df['BB_pct'] = bollinger.bollinger_pband()
    
    keltner = ta.volatility.KeltnerChannel(high, low, close, window=20)
    df['Keltner_high'] = keltner.keltner_channel_hband()
    df['Keltner_low'] = keltner.keltner_channel_lband()
    
    # Volume indicators
    print("  - Volume indicators...")
    df['OBV'] = ta.volume.on_balance_volume(close, volume)
    df['CMF'] = ta.volume.chaikin_money_flow(high, low, close, volume, window=20)
    df['MFI'] = ta.volume.money_flow_index(high, low, close, volume, window=14)
    df['VPT'] = ta.volume.volume_price_trend(close, volume)
    
    # Custom features
    print("  - Additional features...")
    df['Daily_Return'] = close.pct_change()
    df['Log_Return'] = np.log(close / close.shift(1))
    df['Volatility_10'] = df['Daily_Return'].rolling(window=10).std()
    df['Volatility_20'] = df['Daily_Return'].rolling(window=20).std()
    df['High_Low_Ratio'] = (close - low) / (high - low + 1e-10)
    df['SMA_3_10_cross'] = df['SMA_3'] - df['SMA_10']
    df['SMA_5_20_cross'] = df['SMA_5'] - df['SMA_20']
    df['EMA_3_10_cross'] = df['EMA_3'] - df['EMA_10']
    
    print(f"Total features created: {len(df.columns)}")
    return df


def preprocess_data(df):
    """Clean and prepare data."""
    print("\nPreprocessing data...")
    initial_len = len(df)
    df = df.dropna()
    print(f"Dropped {initial_len - len(df)} rows with NaN values")
    print(f"Remaining data points: {len(df)}")
    
    exclude_cols = ['target', 'Next_Close', 'Open', 'High', 'Low', 'Close', 'Volume']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].values
    y = df['target'].values
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    if np.any(np.isinf(X)):
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    return X, y, feature_cols


def normalize_features(X_train, X_test):
    """Normalize features."""
    print("\nNormalizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def build_mlp_model(input_dim):
    """Build MLP model."""
    print(f"\nBuilding MLP model with input dimension: {input_dim}")
    
    model = Sequential([
        Dense(64, activation='relu', input_dim=input_dim, name='hidden_1'),
        Dropout(0.3, name='dropout_1'),
        Dense(32, activation='relu', name='hidden_2'),
        Dropout(0.2, name='dropout_2'),
        Dense(16, activation='relu', name='hidden_3'),
        Dropout(0.2, name='dropout_3'),
        Dense(1, activation='sigmoid', name='output')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print("\nModel Summary:")
    model.summary()
    return model


def train_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=16):
    """Train the model."""
    print(f"\nTraining model for up to {epochs} epochs...")
    
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    print("\nTraining completed!")
    return history


def plot_training_history(history, suffix):
    """Plot training history."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title(f'Intraday Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title(f'Intraday Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = f'plots/training_history_{suffix}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\nTraining history saved as 'plots/training_history_{suffix}.png'")
    plt.close()


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance."""
    print("\n" + "="*70)
    print("MODEL EVALUATION ON TEST SET")
    print("="*70)
    
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\nTest Set Metrics:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Down (0)', 'Up (1)']))
    
    return y_pred, y_pred_proba.flatten()


def plot_confusion_matrix(y_test, y_pred, suffix):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Down (0)', 'Up (1)'],
                yticklabels=['Down (0)', 'Up (1)'])
    plt.title(f'Intraday Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    filename = f'plots/confusion_matrix_{suffix}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved as 'plots/confusion_matrix_{suffix}.png'")
    plt.close()


def save_model_and_scaler(model, scaler, suffix):
    """Save model and scaler."""
    model_path = f'models/intraday/mlp_{suffix}.h5'
    scaler_path = f'models/intraday/scaler_{suffix}.pkl'
    
    print(f"\nSaving model to '{model_path}'...")
    model.save(model_path)
    print(f"Saving scaler to '{scaler_path}'...")
    joblib.dump(scaler, scaler_path)
    print("Model and scaler saved successfully!")
    return model_path, scaler_path


def main():
    """Main training function."""
    print("="*70)
    print("INTRADAY VNQ MLP PREDICTOR - 1-MINUTE BARS")
    print("="*70)
    
    # Configuration
    csv_file = 'data/VNQ.US-USD_Second_2025-11-06_12h-14h_UTC.csv'
    suffix = 'vnq_intraday_1min_nov06'
    minutes_ahead = 1  # Predict 1 minute ahead
    
    # Load data
    df = load_intraday_data(csv_file)
    
    # Create features and target
    df = create_target_variable(df, minutes_ahead=minutes_ahead)
    df = create_lagged_features(df, lags=5)
    df = calculate_technical_indicators(df)
    
    # Prepare data
    X, y, feature_names = preprocess_data(df)
    
    # Save feature names
    with open(f'feature_lists/feature_names_{suffix}.txt', 'w') as f:
        for i, name in enumerate(feature_names, 1):
            f.write(f"{i}. {name}\n")
    print(f"\nFeature names saved to 'feature_lists/feature_names_{suffix}.txt'")
    
    # Split data
    print("\n" + "="*70)
    print("SPLITTING DATA")
    print("="*70)
    
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\nInitial Train/Test Split:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  X_test shape:  {X_test.shape}")
    print(f"  y_test shape:  {y_test.shape}")
    
    # Validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    print(f"\nAfter Validation Split:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  X_val shape:   {X_val.shape}")
    print(f"  y_val shape:   {y_val.shape}")
    
    # Normalize
    X_train_scaled, X_val_scaled, scaler = normalize_features(X_train, X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Build and train
    print("\n" + "="*70)
    print("MODEL BUILDING & TRAINING")
    print("="*70)
    
    model = build_mlp_model(input_dim=X_train_scaled.shape[1])
    history = train_model(model, X_train_scaled, y_train, X_val_scaled, y_val, epochs=50, batch_size=16)
    
    plot_training_history(history, suffix)
    
    # Evaluate
    y_pred, y_pred_proba = evaluate_model(model, X_test_scaled, y_test)
    plot_confusion_matrix(y_test, y_pred, suffix)
    
    # Save
    print("\n" + "="*70)
    print("SAVING MODEL")
    print("="*70)
    model_path, scaler_path = save_model_and_scaler(model, scaler, suffix)
    
    print("\n" + "="*70)
    print("COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nGenerated Files (Intraday 1-minute model):")
    print(f"  1. models/intraday/mlp_{suffix}.h5")
    print(f"  2. models/intraday/scaler_{suffix}.pkl")
    print(f"  3. feature_lists/feature_names_{suffix}.txt")
    print(f"  4. plots/training_history_{suffix}.png")
    print(f"  5. plots/confusion_matrix_{suffix}.png")
    print(f"\nData: {len(df)} minute bars")
    print(f"Prediction: {minutes_ahead} minute(s) ahead")
    print("="*70)


if __name__ == "__main__":
    main()

