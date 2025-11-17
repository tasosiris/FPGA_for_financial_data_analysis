# Project Structure

## 📁 Directory Organization

```
Senior_design/
│
├── 📄 README.md                    # Project overview and documentation
├── 📄 requirements.txt             # Python dependencies
├── 📄 run_all.sh                   # Automated training pipeline
├── 📦 senior_design_project.zip    # Project backup
│
├── 📂 scripts/                     # Training and inference scripts
│   ├── mlp_housing_etf_predictor.py       # Main daily data training script
│   ├── train_intraday_model.py            # Intraday (minute-level) training
│   ├── predict_example.py                 # Prediction examples
│   └── use_vnq_model.py                   # Model usage guide
│
├── 📂 models/                      # Trained models and scalers
│   ├── daily/                      # Daily timeframe models
│   │   ├── mlp_vnq.h5             # Original VNQ model (54% accuracy)
│   │   ├── mlp_vnq_v2.h5          # V2 with yahooquery data (50.5%)
│   │   ├── mlp_vnq_1week.h5       # 1-week ahead (53.9%)
│   │   ├── mlp_vnq_2weeks.h5      # 2-weeks ahead (56.4%) ⭐ BEST
│   │   ├── mlp_vnq_1month.h5      # 1-month ahead (59.7%)
│   │   ├── mlp_vnq_3months.h5     # 3-months ahead (47.8%)
│   │   └── scaler_*.pkl           # Corresponding scalers
│   │
│   └── intraday/                   # Intraday timeframe models
│       ├── mlp_vnq_intraday_1min.h5       # Nov 16 (58.8%)
│       ├── mlp_vnq_intraday_1min_nov06.h5 # Nov 06 (58.7%) - 3x more data
│       ├── scaler_vnq_intraday_1min.pkl
│       └── scaler_vnq_intraday_1min_nov06.pkl
│
├── 📂 data/                        # Input data files
│   ├── VNQ.US-USD_Second_2025-11-16_12h-14h_UTC.csv  # 391 rows
│   └── VNQ.US-USD_Second_2025-11-06_12h-14h_UTC.csv  # 1,197 rows
│
├── 📂 plots/                       # Training visualizations
│   ├── training_history_*.png     # Learning curves
│   └── confusion_matrix_*.png     # Performance matrices
│
├── 📂 feature_lists/               # Feature documentation
│   └── feature_names_*.txt        # List of 75 features per model
│
└── 📂 logs/                        # Training logs
    ├── training_all_timeframes.log
    └── training_output.log
```

## 🎯 Model Summary

### Daily Models (Training: 2,513 days, ~10 years)

| Model | Prediction Window | Test Accuracy | Best Use |
|-------|------------------|---------------|----------|
| `vnq` | Next day | 54.0% | Original baseline |
| `vnq_v2` | Next day | 50.5% | Alternative data source |
| `vnq_1week` | 5 days ahead | 53.9% | Short-term swing |
| `vnq_2weeks` | 10 days ahead | **56.4%** | **Recommended** |
| `vnq_1month` | 21 days ahead | 59.7% | Position trading |
| `vnq_3months` | 63 days ahead | 47.8% | Not recommended |

### Intraday Models (Second-level minute data)

| Model | Training Data | Prediction Window | Test Accuracy | Notes |
|-------|---------------|------------------|---------------|-------|
| `vnq_intraday_1min` | 340 mins (Nov 16) | 1 minute ahead | 58.8% | Limited data |
| `vnq_intraday_1min_nov06` | 1,196 mins (Nov 06) | 1 minute ahead | **58.7%** | **3x more data** |

## 🚀 Quick Start

### Training a New Model
```bash
# Daily model (multiple timeframes)
python3 scripts/mlp_housing_etf_predictor.py

# Intraday model
python3 scripts/train_intraday_model.py
```

### Using a Trained Model
```python
from tensorflow.keras.models import load_model
import joblib

# Load the 2-week model (best performance)
model = load_model('models/daily/mlp_vnq_2weeks.h5')
scaler = joblib.load('models/daily/scaler_vnq_2weeks.pkl')

# Normalize your features
X_scaled = scaler.transform(X_new)

# Predict
predictions = model.predict(X_scaled)
```

## 📊 Model Architecture

All models use the same architecture:
- **Input Layer**: 75 features (59 for intraday)
- **Hidden Layer 1**: 64 neurons + ReLU + Dropout(0.3)
- **Hidden Layer 2**: 32 neurons + ReLU + Dropout(0.2)
- **Hidden Layer 3**: 16 neurons + ReLU + Dropout(0.2)
- **Output Layer**: 1 neuron + Sigmoid (binary classification)
- **Total Parameters**: ~7,489 (daily), ~6,465 (intraday)

## 📝 Features (75 for daily, 59 for intraday)

**Categories:**
- 🔄 Lagged Features (10 days: close prices, returns, volume)
- 📈 Trend Indicators (SMA, EMA, MACD, ADX)
- ⚡ Momentum Indicators (RSI, Stochastic, CCI, ROC, Williams %R)
- 📊 Volatility Indicators (ATR, Bollinger Bands, Keltner Channels)
- 💰 Volume Indicators (OBV, CMF, MFI, VPT)
- ➕ Custom Features (volatility, ratios, crossovers)

See `feature_lists/` for complete feature names per model.

## 🎓 For HLS Implementation

**Recommended Model**: `models/daily/mlp_vnq_2weeks.h5`
- Best accuracy/prediction-window tradeoff
- 56.4% accuracy = 6.4% edge over random
- Suitable timeframe for algorithmic trading
- Well-tested with 463 test samples

**Weight Extraction**:
```python
model = load_model('models/daily/mlp_vnq_2weeks.h5')
for layer in model.layers:
    if hasattr(layer, 'get_weights'):
        weights, biases = layer.get_weights()
        # Convert to fixed-point for HLS
```

## 📌 Important Notes

- All daily models trained on **real market data** from yahooquery
- Intraday model has **limited training data** (single session)
- Models use **StandardScaler** normalization (critical for HLS)
- Predictions are **binary classification**: 0 (down) or 1 (up)
- Performance varies with market conditions

---
*Generated: November 16, 2025*

