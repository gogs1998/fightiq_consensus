# UFC Fight Prediction Pipeline

A complete end-to-end machine learning pipeline for UFC fight prediction using a 4-model ensemble with consensus voting.

## 🎯 Performance (Walk-Forward Backtest 2020-2025)

| Year | Fights | Ensemble Acc | AUC | Consensus Bets | Consensus Acc | ROI |
|------|--------|--------------|-----|----------------|---------------|-----|
| 2020 | 444 | 62.2% | 0.565 | 377 | 63.1% | **+5.1%** |
| 2021 | 497 | 57.7% | 0.563 | 409 | 59.4% | -0.2% |
| 2022 | 506 | 59.9% | 0.592 | 423 | 61.2% | **+1.5%** |
| 2023 | 504 | 58.5% | 0.591 | 417 | 60.9% | **+2.6%** |
| 2024 | 513 | 56.5% | 0.619 | 403 | 58.8% | -0.4% |
| 2025 | 400 | 63.0% | 0.637 | 313 | 64.9% | **+27.6%** |

**Consensus strategy (all 4 models agree): ~60-65% accuracy, +6% average ROI**

## 🏗️ Architecture

### Models
1. **XGBoost** - Gradient boosting with tree learners
2. **LightGBM** - Fast gradient boosting with histogram-based learning  
3. **CatBoost** - Gradient boosting with categorical feature support
4. **Siamese Neural Network** - Deep learning with symmetric fighter encodings

### Consensus Strategy
Only place bets when **all 4 models agree** on the same fighter winning. This filters to higher-confidence predictions with better ROI.

### Features (45 total)

| Category | Count | Examples |
|----------|-------|----------|
| Elo Ratings | 7 | `f_1_elo`, `elo_diff`, `avg_opp_elo_beaten` |
| Win/Loss Streaks | 9 | `win_streak`, `lose_streak`, `rolling_wins_5` |
| Rolling Fight Stats | 21 | `roll_slpm`, `roll_str_acc`, `roll_td_avg` |
| Physical Attributes | 4 | `reach_diff`, `height_diff`, `stance_enc` |
| Career Stats | 3 | `career_fights` |
| Other | 1 | `title_fight` |

All features are **time-shifted** - they only use data available before each fight. **No data leakage.**

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ufc-prediction-pipeline.git
cd ufc-prediction-pipeline

# Install dependencies
pip install -r requirements.txt

# Or install as package
pip install -e .
```

## 🚀 Quick Start

### Command Line
```bash
# Run full pipeline (clean, engineer features, backtest, train)
python -m ufc_predictor.pipeline --mode full --data your_data.csv

# Just run backtest
python -m ufc_predictor.pipeline --mode backtest --data your_data.csv
```

### Python API
```python
from ufc_predictor import Config, Pipeline

# Create configuration
config = Config(
    raw_data_path="your_data.csv",
    output_dir="output",
    n_estimators=300,
    max_depth=5,
)

# Run pipeline
pipeline = Pipeline(config)
pipeline.run_full()
```

## 📁 Project Structure

```
ufc_prediction_pipeline/
├── ufc_predictor/
│   ├── __init__.py
│   └── pipeline.py          # Main pipeline code
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py     # 17 unit tests
├── data/
│   └── sample_data.csv      # Sample data (not included)
├── requirements.txt
├── setup.py
├── pyproject.toml
└── README.md
```

## 📊 Output Files

After running the pipeline, you'll find:

```
output/
├── processed_data.csv       # Feature-engineered dataset
├── backtest_results.csv     # Year-by-year performance metrics
├── elo_ratings.pkl          # Current Elo ratings for all fighters
├── stats_lookup.pkl         # Fighter stat lookups
├── pipeline.log             # Execution log
├── config.json              # Configuration used
└── models/
    ├── xgb.pkl              # Trained XGBoost model
    ├── lgb.pkl              # Trained LightGBM model
    ├── cat.pkl              # Trained CatBoost model
    ├── siamese.pt           # Trained Siamese network
    └── preprocessing.pkl    # Scalers and imputers
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=ufc_predictor
```

**17 tests** covering:
- ✅ Data cleaning and validation
- ✅ Feature engineering (Elo, streaks, rolling stats)
- ✅ No data leakage verification
- ✅ Model training and prediction
- ✅ Model saving/loading
- ✅ Metric calculations
- ✅ Consensus strategy

## 📈 Kelly Criterion Betting

With 1/8 Kelly fraction (3% max bet), backtested performance:

| Metric | Value |
|--------|-------|
| Starting Bankroll | £1,000 |
| Ending Bankroll | £11,219 |
| Return | **+1,022%** |
| Max Drawdown | -57% |

## 📋 Data Requirements

Your input CSV must have these columns:

| Column | Description | Required |
|--------|-------------|----------|
| `event_date` | Date of the fight | ✅ |
| `f_1_name` | Fighter 1 name | ✅ |
| `f_2_name` | Fighter 2 name | ✅ |
| `winner` | Name of winner | ✅ |
| `f_1_odds` | Fighter 1 betting odds | Optional |
| `f_2_odds` | Fighter 2 betting odds | Optional |
| `f_1_SLpM` | Fighter 1 strikes landed/min | Optional |
| `f_2_SLpM` | Fighter 2 strikes landed/min | Optional |
| `f_1_SApM` | Fighter 1 strikes absorbed/min | Optional |
| `f_2_SApM` | Fighter 2 strikes absorbed/min | Optional |
| `f_1_Str_Acc` | Fighter 1 striking accuracy | Optional |
| `f_2_Str_Acc` | Fighter 2 striking accuracy | Optional |
| `f_1_Str_Def` | Fighter 1 striking defense | Optional |
| `f_2_Str_Def` | Fighter 2 striking defense | Optional |
| `f_1_TD_Avg` | Fighter 1 takedown average | Optional |
| `f_2_TD_Avg` | Fighter 2 takedown average | Optional |
| `f_1_TD_Acc` | Fighter 1 takedown accuracy | Optional |
| `f_2_TD_Acc` | Fighter 2 takedown accuracy | Optional |
| `f_1_Sub_Avg` | Fighter 1 submission average | Optional |
| `f_2_Sub_Avg` | Fighter 2 submission average | Optional |
| `reach_diff` | Reach difference (inches) | Optional |
| `height_diff` | Height difference (inches) | Optional |
| `title_fight` | Is title fight (0/1) | Optional |
| `f_1_Stance` | Fighter 1 stance | Optional |
| `f_2_Stance` | Fighter 2 stance | Optional |

## ⚙️ Configuration Options

```python
@dataclass
class Config:
    # Paths
    raw_data_path: str = "data.csv"
    output_dir: str = "output"
    model_dir: str = "output/models"
    
    # Feature engineering
    elo_k_factor: int = 32        # Elo K-factor
    elo_start: int = 1500         # Starting Elo rating
    
    # Model hyperparameters
    n_estimators: int = 300       # Number of trees
    max_depth: int = 5            # Max tree depth
    learning_rate: float = 0.05   # Learning rate
    siamese_epochs: int = 50      # Siamese training epochs
    siamese_hidden_dim: int = 64  # Siamese hidden dimension
    
    # Consensus
    min_agreement: int = 4        # Models that must agree
    
    # Random seed
    seed: int = 42
```

## 🔒 Leakage Prevention

The pipeline ensures **no data leakage**:

1. **Elo ratings** - Updated after each fight, only past ratings used for prediction
2. **Rolling stats** - Computed from past fights only (time-shifted)
3. **Streaks** - Reset after losses, only use historical data
4. **Walk-forward validation** - Train only on data before test period

**Verification**: Shuffled target AUC = 0.508 (random) vs Real AUC = 0.612 ✅

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- UFC Stats for fight data
- scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch teams
