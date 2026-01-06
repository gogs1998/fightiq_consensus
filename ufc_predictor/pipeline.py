"""
UFC Fight Prediction Pipeline
==============================
A complete end-to-end pipeline for UFC fight prediction.

Features:
- Data cleaning and validation
- Feature engineering (Elo, rolling stats, streaks)
- Multi-model ensemble (XGBoost, LightGBM, CatBoost, Siamese)
- Consensus voting strategy
- Walk-forward backtesting
- ROI calculation

Usage:
    python pipeline.py --mode full          # Run complete pipeline
    python pipeline.py --mode train         # Train models only
    python pipeline.py --mode predict       # Predict upcoming fights
    python pipeline.py --mode backtest      # Run walk-forward backtest
"""

import pandas as pd
import numpy as np
import pickle
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
@dataclass
class Config:
    """Pipeline configuration."""
    # Paths
    raw_data_path: str = "UFC_full_data_golden.csv"
    output_dir: str = "pipeline_output"
    model_dir: str = "pipeline_output/models"
    
    # Feature engineering
    elo_k_factor: int = 32
    elo_start: int = 1500
    
    # Model hyperparameters
    n_estimators: int = 300
    max_depth: int = 5
    learning_rate: float = 0.05
    siamese_epochs: int = 50
    siamese_hidden_dim: int = 64
    
    # Training
    train_cutoff: str = "2024-01-01"  # Train on data before this date
    
    # Consensus
    min_agreement: int = 4  # All 4 models must agree
    
    # Random seed
    seed: int = 42


# ============================================================
# LOGGING SETUP
# ============================================================
def setup_logging(output_dir: str) -> logging.Logger:
    """Setup logging to file and console."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger("UFC_Pipeline")
    logger.setLevel(logging.INFO)
    
    # File handler
    fh = logging.FileHandler(f"{output_dir}/pipeline.log")
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


# ============================================================
# SIAMESE NETWORK
# ============================================================
class SiameseNet(nn.Module):
    """Siamese neural network for fight prediction."""
    
    def __init__(self, input_dim: int, other_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim // 2 * 2 + other_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, f1: torch.Tensor, f2: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        enc1 = self.encoder(f1)
        enc2 = self.encoder(f2)
        combined = torch.cat([enc1, enc2, other], dim=1)
        return self.classifier(combined).squeeze()


# ============================================================
# DATA CLEANING
# ============================================================
class DataCleaner:
    """Clean and validate raw UFC data."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean raw data."""
        self.logger.info(f"Cleaning data: {len(df)} rows")
        
        # Parse dates
        df['event_date'] = pd.to_datetime(df['event_date'], errors='coerce')
        
        # Create target column (y_f1_win) from winner column
        # winner == f_1_name means Fighter 1 won
        if 'y_f1_win' not in df.columns and 'winner' in df.columns:
            df['y_f1_win'] = (df['winner'] == df['f_1_name']).astype(int)
            # Handle draws/no-contests (winner empty or doesn't match either)
            no_winner = ~df['winner'].isin(df['f_1_name'].unique()) & ~df['winner'].isin(df['f_2_name'].unique())
            df.loc[no_winner, 'y_f1_win'] = np.nan
        
        df['y_f1_win'] = pd.to_numeric(df['y_f1_win'], errors='coerce')
        
        # Remove invalid rows
        valid_mask = (
            df['y_f1_win'].isin([0, 1]) & 
            df['event_date'].notna() &
            df['f_1_name'].notna() &
            df['f_2_name'].notna()
        )
        df = df[valid_mask].copy()
        
        # Sort by date
        df = df.sort_values('event_date').reset_index(drop=True)
        
        self.logger.info(f"Clean data: {len(df)} rows")
        return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================
class FeatureEngineer:
    """Engineer features from raw data."""
    
    def __init__(self, config: Config, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.elo_ratings = {}
        self.fighter_stats = {}
        self.stats_lookup = {}
    
    def engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer all features."""
        self.logger.info("Engineering features...")
        
        df = self._compute_elo(df)
        df = self._compute_streaks(df)
        df = self._compute_rolling_stats(df)
        df = self._compute_physical_diffs(df)
        
        self.logger.info(f"Features engineered: {len(df.columns)} columns")
        return df
    
    def _compute_elo(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Elo ratings."""
        self.logger.info("  Computing Elo ratings...")
        
        elo = {}
        win_streaks = {}
        lose_streaks = {}
        rolling_wins = {}
        opp_elo_beaten = {}
        
        f1_elo, f2_elo = [], []
        f1_streak, f2_streak = [], []
        f1_lose_streak, f2_lose_streak = [], []
        f1_rolling, f2_rolling = [], []
        f1_opp_elo, f2_opp_elo = [], []
        
        for _, row in df.iterrows():
            f1, f2 = row['f_1_name'], row['f_2_name']
            
            # Get current ratings (pre-fight)
            r1 = elo.get(f1, self.config.elo_start)
            r2 = elo.get(f2, self.config.elo_start)
            f1_elo.append(r1)
            f2_elo.append(r2)
            
            # Streaks
            f1_streak.append(win_streaks.get(f1, 0))
            f2_streak.append(win_streaks.get(f2, 0))
            f1_lose_streak.append(lose_streaks.get(f1, 0))
            f2_lose_streak.append(lose_streaks.get(f2, 0))
            
            # Rolling wins
            f1_rolling.append(sum(rolling_wins.get(f1, [])))
            f2_rolling.append(sum(rolling_wins.get(f2, [])))
            
            # Avg opponent Elo beaten
            f1_opp_elo.append(np.mean(opp_elo_beaten.get(f1, [0])))
            f2_opp_elo.append(np.mean(opp_elo_beaten.get(f2, [0])))
            
            # Update after fight
            winner = f1 if row['y_f1_win'] == 1 else f2
            loser = f2 if row['y_f1_win'] == 1 else f1
            winner_elo = r1 if row['y_f1_win'] == 1 else r2
            loser_elo = r2 if row['y_f1_win'] == 1 else r1
            
            # Elo update
            expected = 1 / (1 + 10 ** ((loser_elo - winner_elo) / 400))
            change = self.config.elo_k_factor * (1 - expected)
            elo[winner] = winner_elo + change
            elo[loser] = loser_elo - change
            
            # Update streaks
            win_streaks[winner] = win_streaks.get(winner, 0) + 1
            win_streaks[loser] = 0
            lose_streaks[loser] = lose_streaks.get(loser, 0) + 1
            lose_streaks[winner] = 0
            
            # Rolling wins (last 5)
            if winner not in rolling_wins:
                rolling_wins[winner] = []
            rolling_wins[winner].append(1)
            rolling_wins[winner] = rolling_wins[winner][-5:]
            
            if loser not in rolling_wins:
                rolling_wins[loser] = []
            rolling_wins[loser].append(0)
            rolling_wins[loser] = rolling_wins[loser][-5:]
            
            # Opponent Elo beaten
            if winner not in opp_elo_beaten:
                opp_elo_beaten[winner] = []
            opp_elo_beaten[winner].append(loser_elo)
        
        df['f_1_elo'] = f1_elo
        df['f_2_elo'] = f2_elo
        df['elo_diff'] = df['f_1_elo'] - df['f_2_elo']
        df['f_1_win_streak'] = f1_streak
        df['f_2_win_streak'] = f2_streak
        df['f_1_lose_streak'] = f1_lose_streak
        df['f_2_lose_streak'] = f2_lose_streak
        df['f_1_rolling_wins_5'] = f1_rolling
        df['f_2_rolling_wins_5'] = f2_rolling
        df['f_1_avg_opp_elo_beaten'] = f1_opp_elo
        df['f_2_avg_opp_elo_beaten'] = f2_opp_elo
        
        self.elo_ratings = elo
        return df
    
    def _compute_streaks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute streak differences."""
        df['diff_elo'] = df['f_1_elo'] - df['f_2_elo']
        df['diff_win_streak'] = df['f_1_win_streak'] - df['f_2_win_streak']
        df['diff_lose_streak'] = df['f_1_lose_streak'] - df['f_2_lose_streak']
        df['diff_rolling_wins_5'] = df['f_1_rolling_wins_5'] - df['f_2_rolling_wins_5']
        df['diff_avg_opp_elo_beaten'] = df['f_1_avg_opp_elo_beaten'] - df['f_2_avg_opp_elo_beaten']
        return df
    
    def _compute_rolling_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rolling fight statistics."""
        self.logger.info("  Computing rolling stats...")
        
        # Stats to track
        stat_cols = {
            'slpm': ('f_1_SLpM', 'f_2_SLpM', 3.0),
            'sapm': ('f_1_SApM', 'f_2_SApM', 3.0),
            'str_acc': ('f_1_Str_Acc', 'f_2_Str_Acc', 0.45),
            'str_def': ('f_1_Str_Def', 'f_2_Str_Def', 0.55),
            'td_avg': ('f_1_TD_Avg', 'f_2_TD_Avg', 1.5),
            'td_acc': ('f_1_TD_Acc', 'f_2_TD_Acc', 0.4),
            'sub_avg': ('f_1_Sub_Avg', 'f_2_Sub_Avg', 0.5),
        }
        
        fighter_history = {}
        
        # Initialize columns
        for stat in stat_cols:
            df[f'f_1_roll_{stat}'] = 0.0
            df[f'f_2_roll_{stat}'] = 0.0
        df['f_1_career_fights'] = 0
        df['f_2_career_fights'] = 0
        
        for idx, row in df.iterrows():
            f1, f2 = row['f_1_name'], row['f_2_name']
            date = row['event_date']
            
            # Get pre-fight stats
            for stat, (col1, col2, default) in stat_cols.items():
                if f1 in fighter_history and fighter_history[f1]['fights'] > 0:
                    df.at[idx, f'f_1_roll_{stat}'] = fighter_history[f1][stat] / fighter_history[f1]['fights']
                else:
                    df.at[idx, f'f_1_roll_{stat}'] = default
                
                if f2 in fighter_history and fighter_history[f2]['fights'] > 0:
                    df.at[idx, f'f_2_roll_{stat}'] = fighter_history[f2][stat] / fighter_history[f2]['fights']
                else:
                    df.at[idx, f'f_2_roll_{stat}'] = default
            
            df.at[idx, 'f_1_career_fights'] = fighter_history.get(f1, {}).get('fights', 0)
            df.at[idx, 'f_2_career_fights'] = fighter_history.get(f2, {}).get('fights', 0)
            
            # Store lookup
            for fighter in [f1, f2]:
                prefix = 'f_1_' if fighter == f1 else 'f_2_'
                self.stats_lookup[(fighter, date)] = {
                    'roll_slpm': df.at[idx, f'{prefix}roll_slpm'],
                    'roll_sapm': df.at[idx, f'{prefix}roll_sapm'],
                    'roll_str_acc': df.at[idx, f'{prefix}roll_str_acc'],
                    'roll_str_def': df.at[idx, f'{prefix}roll_str_def'],
                    'roll_td_avg': df.at[idx, f'{prefix}roll_td_avg'],
                    'roll_td_acc': df.at[idx, f'{prefix}roll_td_acc'],
                    'roll_sub_avg': df.at[idx, f'{prefix}roll_sub_avg'],
                    'career_fights': df.at[idx, f'{prefix}career_fights'],
                }
            
            # Update history after fight
            for fighter, prefix in [(f1, 'f_1_'), (f2, 'f_2_')]:
                if fighter not in fighter_history:
                    fighter_history[fighter] = {stat: 0.0 for stat in stat_cols}
                    fighter_history[fighter]['fights'] = 0
                
                fighter_history[fighter]['fights'] += 1
                for stat, (col1, col2, _) in stat_cols.items():
                    col = col1 if prefix == 'f_1_' else col2
                    if col in df.columns:
                        val = pd.to_numeric(row.get(col, 0), errors='coerce')
                        if pd.notna(val):
                            fighter_history[fighter][stat] += val
        
        # Compute diffs
        for stat in stat_cols:
            df[f'diff_roll_{stat}'] = df[f'f_1_roll_{stat}'] - df[f'f_2_roll_{stat}']
        df['diff_career_fights'] = df['f_1_career_fights'] - df['f_2_career_fights']
        
        self.fighter_stats = fighter_history
        return df
    
    def _compute_physical_diffs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute physical attribute differences."""
        self.logger.info("  Computing physical diffs...")
        
        if 'reach_diff' not in df.columns:
            df['reach_diff'] = 0
        if 'height_diff' not in df.columns:
            df['height_diff'] = 0
        
        # Encode stance
        stance_map = {'Orthodox': 0, 'Southpaw': 1, 'Switch': 2}
        if 'f_1_Stance' in df.columns:
            df['f_1_stance_enc'] = df['f_1_Stance'].map(stance_map).fillna(0)
        else:
            df['f_1_stance_enc'] = 0
        if 'f_2_Stance' in df.columns:
            df['f_2_stance_enc'] = df['f_2_Stance'].map(stance_map).fillna(0)
        else:
            df['f_2_stance_enc'] = 0
        
        # Title fight flag
        if 'title_fight' not in df.columns:
            df['title_fight'] = 0
        
        return df
    
    def get_feature_columns(self) -> List[str]:
        """Get list of feature columns for modeling."""
        return [
            'title_fight',
            'f_1_elo', 'f_2_elo', 'elo_diff',
            'f_1_rolling_wins_5', 'f_2_rolling_wins_5',
            'f_1_win_streak', 'f_2_win_streak',
            'f_1_lose_streak', 'f_2_lose_streak',
            'f_1_avg_opp_elo_beaten', 'f_2_avg_opp_elo_beaten',
            'reach_diff', 'height_diff',
            'f_1_stance_enc', 'f_2_stance_enc',
            'diff_elo', 'diff_rolling_wins_5', 'diff_win_streak',
            'diff_lose_streak', 'diff_avg_opp_elo_beaten',
            'f_1_roll_slpm', 'f_2_roll_slpm', 'diff_roll_slpm',
            'f_1_roll_sapm', 'f_2_roll_sapm', 'diff_roll_sapm',
            'f_1_roll_str_acc', 'f_2_roll_str_acc', 'diff_roll_str_acc',
            'f_1_roll_str_def', 'f_2_roll_str_def', 'diff_roll_str_def',
            'f_1_roll_td_avg', 'f_2_roll_td_avg', 'diff_roll_td_avg',
            'f_1_roll_td_acc', 'f_2_roll_td_acc', 'diff_roll_td_acc',
            'f_1_roll_sub_avg', 'f_2_roll_sub_avg', 'diff_roll_sub_avg',
            'f_1_career_fights', 'f_2_career_fights', 'diff_career_fights',
        ]


# ============================================================
# MODEL TRAINER
# ============================================================
class ModelTrainer:
    """Train ensemble models."""
    
    def __init__(self, config: Config, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.models = {}
        self.imputer = None
        self.scalers = {}
    
    def train(self, df: pd.DataFrame, feature_cols: List[str]) -> None:
        """Train all models."""
        self.logger.info("Training models...")
        
        y = df['y_f1_win'].values.astype(int)
        
        # Prepare features
        X = df[feature_cols].apply(pd.to_numeric, errors='coerce')
        self.imputer = SimpleImputer(strategy='median')
        X_imp = self.imputer.fit_transform(X)
        
        self.feature_cols = feature_cols
        
        # Train GB models
        self.logger.info("  Training XGBoost...")
        self.models['xgb'] = XGBClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            random_state=self.config.seed
        )
        self.models['xgb'].fit(X_imp, y)
        
        self.logger.info("  Training LightGBM...")
        self.models['lgb'] = LGBMClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            random_state=self.config.seed,
            verbose=-1
        )
        self.models['lgb'].fit(X_imp, y)
        
        self.logger.info("  Training CatBoost...")
        self.models['cat'] = CatBoostClassifier(
            iterations=self.config.n_estimators,
            depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            random_seed=self.config.seed,
            verbose=False
        )
        self.models['cat'].fit(X_imp, y)
        
        # Train Siamese
        self.logger.info("  Training Siamese Network...")
        self._train_siamese(df, y)
        
        self.logger.info("  All models trained!")
    
    def _train_siamese(self, df: pd.DataFrame, y: np.ndarray) -> None:
        """Train Siamese network."""
        f1_cols = sorted([c for c in self.feature_cols if c.startswith('f_1_') 
                         and c.replace('f_1_', 'f_2_') in self.feature_cols])
        f2_cols = [c.replace('f_1_', 'f_2_') for c in f1_cols]
        other_cols = [c for c in self.feature_cols 
                     if not c.startswith('f_1_') and not c.startswith('f_2_')]
        
        self.f1_cols = f1_cols
        self.f2_cols = f2_cols
        self.other_cols = other_cols
        
        # Prepare data
        imp1 = SimpleImputer(strategy='median')
        scl1 = StandardScaler()
        imp2 = SimpleImputer(strategy='median')
        scl2 = StandardScaler()
        impo = SimpleImputer(strategy='median')
        sclo = StandardScaler()
        
        X1 = scl1.fit_transform(imp1.fit_transform(df[f1_cols].apply(pd.to_numeric, errors='coerce')))
        X2 = scl2.fit_transform(imp2.fit_transform(df[f2_cols].apply(pd.to_numeric, errors='coerce')))
        Xo = sclo.fit_transform(impo.fit_transform(df[other_cols].apply(pd.to_numeric, errors='coerce')))
        
        self.scalers = {
            'imp1': imp1, 'scl1': scl1,
            'imp2': imp2, 'scl2': scl2,
            'impo': impo, 'sclo': sclo,
        }
        
        # Create model
        model = SiameseNet(len(f1_cols), len(other_cols), self.config.siamese_hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        criterion = nn.BCELoss()
        
        dataset = TensorDataset(
            torch.FloatTensor(X1), torch.FloatTensor(X2),
            torch.FloatTensor(Xo), torch.FloatTensor(y)
        )
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        model.train()
        for epoch in range(self.config.siamese_epochs):
            for b1, b2, bo, by in loader:
                optimizer.zero_grad()
                loss = criterion(model(b1, b2, bo), by)
                loss.backward()
                optimizer.step()
        
        self.models['siamese'] = model
    
    def predict(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Get predictions from all models."""
        X = df[self.feature_cols].apply(pd.to_numeric, errors='coerce')
        X_imp = self.imputer.transform(X)
        
        predictions = {
            'xgb': self.models['xgb'].predict_proba(X_imp)[:, 1],
            'lgb': self.models['lgb'].predict_proba(X_imp)[:, 1],
            'cat': self.models['cat'].predict_proba(X_imp)[:, 1],
        }
        
        # Siamese
        X1 = self.scalers['scl1'].transform(
            self.scalers['imp1'].transform(df[self.f1_cols].apply(pd.to_numeric, errors='coerce')))
        X2 = self.scalers['scl2'].transform(
            self.scalers['imp2'].transform(df[self.f2_cols].apply(pd.to_numeric, errors='coerce')))
        Xo = self.scalers['sclo'].transform(
            self.scalers['impo'].transform(df[self.other_cols].apply(pd.to_numeric, errors='coerce')))
        
        self.models['siamese'].eval()
        with torch.no_grad():
            predictions['siamese'] = self.models['siamese'](
                torch.FloatTensor(X1), torch.FloatTensor(X2), torch.FloatTensor(Xo)
            ).numpy()
        
        return predictions
    
    def save(self, path: str) -> None:
        """Save models to disk."""
        Path(path).mkdir(parents=True, exist_ok=True)
        
        # Save GB models
        pickle.dump(self.models['xgb'], open(f"{path}/xgb.pkl", 'wb'))
        pickle.dump(self.models['lgb'], open(f"{path}/lgb.pkl", 'wb'))
        pickle.dump(self.models['cat'], open(f"{path}/cat.pkl", 'wb'))
        
        # Save Siamese
        torch.save(self.models['siamese'].state_dict(), f"{path}/siamese.pt")
        
        # Save preprocessing
        pickle.dump({
            'imputer': self.imputer,
            'scalers': self.scalers,
            'feature_cols': self.feature_cols,
            'f1_cols': self.f1_cols,
            'f2_cols': self.f2_cols,
            'other_cols': self.other_cols,
        }, open(f"{path}/preprocessing.pkl", 'wb'))
        
        self.logger.info(f"Models saved to {path}")
    
    def load(self, path: str) -> None:
        """Load models from disk."""
        self.models['xgb'] = pickle.load(open(f"{path}/xgb.pkl", 'rb'))
        self.models['lgb'] = pickle.load(open(f"{path}/lgb.pkl", 'rb'))
        self.models['cat'] = pickle.load(open(f"{path}/cat.pkl", 'rb'))
        
        # Load preprocessing
        prep = pickle.load(open(f"{path}/preprocessing.pkl", 'rb'))
        self.imputer = prep['imputer']
        self.scalers = prep['scalers']
        self.feature_cols = prep['feature_cols']
        self.f1_cols = prep['f1_cols']
        self.f2_cols = prep['f2_cols']
        self.other_cols = prep['other_cols']
        
        # Load Siamese
        self.models['siamese'] = SiameseNet(len(self.f1_cols), len(self.other_cols))
        self.models['siamese'].load_state_dict(torch.load(f"{path}/siamese.pt"))
        
        self.logger.info(f"Models loaded from {path}")


# ============================================================
# EVALUATOR
# ============================================================
class Evaluator:
    """Evaluate model performance."""
    
    def __init__(self, config: Config, logger: logging.Logger):
        self.config = config
        self.logger = logger
    
    def evaluate(self, predictions: Dict[str, np.ndarray], y_true: np.ndarray,
                 odds_1: np.ndarray = None, odds_2: np.ndarray = None) -> Dict:
        """Evaluate predictions."""
        results = {}
        
        # Individual models
        for name, proba in predictions.items():
            pred = (proba >= 0.5).astype(int)
            results[name] = {
                'accuracy': accuracy_score(y_true, pred),
                'auc': roc_auc_score(y_true, proba),
            }
        
        # Ensemble average
        ens_proba = np.mean(list(predictions.values()), axis=0)
        ens_pred = (ens_proba >= 0.5).astype(int)
        results['ensemble'] = {
            'accuracy': accuracy_score(y_true, ens_pred),
            'auc': roc_auc_score(y_true, ens_proba),
        }
        
        # Consensus (all 4 agree)
        votes = sum((p >= 0.5).astype(int) for p in predictions.values())
        agree_mask = (votes == 4) | (votes == 0)
        
        if agree_mask.sum() > 0:
            con_pred = (votes[agree_mask] >= 2).astype(int)
            con_true = y_true[agree_mask]
            results['consensus'] = {
                'n_bets': agree_mask.sum(),
                'accuracy': accuracy_score(con_true, con_pred),
            }
            
            # ROI if odds available
            if odds_1 is not None and odds_2 is not None:
                bet_odds = np.where(con_pred == 1, odds_1[agree_mask], odds_2[agree_mask])
                correct = (con_pred == con_true).astype(int)
                pnl = np.where(correct, bet_odds - 1, -1)
                results['consensus']['roi'] = pnl.sum() / len(pnl) * 100
                results['consensus']['total_pnl'] = pnl.sum()
        
        return results
    
    def print_results(self, results: Dict) -> None:
        """Print evaluation results."""
        self.logger.info("\n" + "="*60)
        self.logger.info("EVALUATION RESULTS")
        self.logger.info("="*60)
        
        self.logger.info(f"\n{'Model':<15} {'Accuracy':>10} {'AUC':>10}")
        self.logger.info("-"*40)
        
        for name in ['xgb', 'lgb', 'cat', 'siamese', 'ensemble']:
            if name in results:
                r = results[name]
                self.logger.info(f"{name:<15} {r['accuracy']:>9.1%} {r['auc']:>10.3f}")
        
        if 'consensus' in results:
            c = results['consensus']
            self.logger.info(f"\nConsensus (all 4 agree):")
            self.logger.info(f"  Bets: {c['n_bets']}")
            self.logger.info(f"  Accuracy: {c['accuracy']:.1%}")
            if 'roi' in c:
                self.logger.info(f"  ROI: {c['roi']:+.1f}%")
                self.logger.info(f"  P/L: {c['total_pnl']:+.2f} units")


# ============================================================
# BACKTESTER
# ============================================================
class Backtester:
    """Walk-forward backtesting."""
    
    def __init__(self, config: Config, logger: logging.Logger):
        self.config = config
        self.logger = logger
    
    def backtest(self, df: pd.DataFrame, feature_cols: List[str],
                 years: List[int] = None) -> pd.DataFrame:
        """Run walk-forward backtest."""
        if years is None:
            years = [2020, 2021, 2022, 2023, 2024, 2025]
        
        all_results = []
        
        for test_year in years:
            self.logger.info(f"\nBacktesting year {test_year}...")
            
            train_mask = df['event_date'] < pd.Timestamp(f'{test_year}-01-01')
            test_mask = (df['event_date'] >= pd.Timestamp(f'{test_year}-01-01')) & \
                       (df['event_date'] < pd.Timestamp(f'{test_year+1}-01-01'))
            
            if train_mask.sum() < 100 or test_mask.sum() == 0:
                continue
            
            df_train = df[train_mask]
            df_test = df[test_mask]
            y_test = df_test['y_f1_win'].values.astype(int)
            
            # Train
            trainer = ModelTrainer(self.config, self.logger)
            trainer.train(df_train, feature_cols)
            
            # Predict
            predictions = trainer.predict(df_test)
            
            # Get odds
            odds_1 = df_test['f_1_odds'].fillna(1.91).values if 'f_1_odds' in df_test.columns else None
            odds_2 = df_test['f_2_odds'].fillna(1.91).values if 'f_2_odds' in df_test.columns else None
            
            # Evaluate
            evaluator = Evaluator(self.config, self.logger)
            results = evaluator.evaluate(predictions, y_test, odds_1, odds_2)
            
            all_results.append({
                'year': test_year,
                'n_fights': len(y_test),
                'ensemble_acc': results['ensemble']['accuracy'],
                'ensemble_auc': results['ensemble']['auc'],
                'consensus_n': results.get('consensus', {}).get('n_bets', 0),
                'consensus_acc': results.get('consensus', {}).get('accuracy', 0),
                'consensus_roi': results.get('consensus', {}).get('roi', 0),
            })
        
        return pd.DataFrame(all_results)


# ============================================================
# MAIN PIPELINE
# ============================================================
class Pipeline:
    """Main pipeline orchestrator."""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
        self.logger = setup_logging(self.config.output_dir)
        
        self.cleaner = DataCleaner(self.logger)
        self.engineer = FeatureEngineer(self.config, self.logger)
        self.trainer = ModelTrainer(self.config, self.logger)
        self.evaluator = Evaluator(self.config, self.logger)
        self.backtester = Backtester(self.config, self.logger)
    
    def run_full(self) -> None:
        """Run full pipeline."""
        self.logger.info("="*60)
        self.logger.info("UFC FIGHT PREDICTION PIPELINE")
        self.logger.info("="*60)
        
        # Load data
        self.logger.info(f"\nLoading data from {self.config.raw_data_path}...")
        df = pd.read_csv(self.config.raw_data_path, low_memory=False)
        
        # Clean
        df = self.cleaner.clean(df)
        
        # Engineer features
        df = self.engineer.engineer(df)
        feature_cols = self.engineer.get_feature_columns()
        
        # Save processed data
        df.to_csv(f"{self.config.output_dir}/processed_data.csv", index=False)
        
        # Save lookups
        pickle.dump(self.engineer.elo_ratings, 
                   open(f"{self.config.output_dir}/elo_ratings.pkl", 'wb'))
        pickle.dump(self.engineer.stats_lookup,
                   open(f"{self.config.output_dir}/stats_lookup.pkl", 'wb'))
        
        # Run backtest
        self.logger.info("\nRunning walk-forward backtest...")
        backtest_results = self.backtester.backtest(df, feature_cols)
        backtest_results.to_csv(f"{self.config.output_dir}/backtest_results.csv", index=False)
        
        # Print backtest summary
        self.logger.info("\n" + "="*60)
        self.logger.info("BACKTEST SUMMARY")
        self.logger.info("="*60)
        self.logger.info(f"\n{'Year':<8} {'Fights':>8} {'Acc':>8} {'AUC':>8} {'Con.N':>8} {'Con.Acc':>8} {'ROI':>8}")
        self.logger.info("-"*65)
        for _, r in backtest_results.iterrows():
            self.logger.info(f"{int(r['year']):<8} {int(r['n_fights']):>8} {r['ensemble_acc']:>7.1%} "
                           f"{r['ensemble_auc']:>8.3f} {int(r['consensus_n']):>8} "
                           f"{r['consensus_acc']:>7.1%} {r['consensus_roi']:>+7.1f}%")
        
        # Train final model on all data
        self.logger.info("\nTraining final model on all data...")
        self.trainer.train(df, feature_cols)
        self.trainer.save(self.config.model_dir)
        
        # Save config
        with open(f"{self.config.output_dir}/config.json", 'w') as f:
            json.dump(asdict(self.config), f, indent=2)
        
        self.logger.info("\n" + "="*60)
        self.logger.info("PIPELINE COMPLETE")
        self.logger.info("="*60)
        self.logger.info(f"\nOutputs saved to: {self.config.output_dir}/")
        self.logger.info(f"  - processed_data.csv")
        self.logger.info(f"  - backtest_results.csv")
        self.logger.info(f"  - models/")
        self.logger.info(f"  - elo_ratings.pkl")
        self.logger.info(f"  - stats_lookup.pkl")
    
    def predict_fights(self, fights_df: pd.DataFrame) -> pd.DataFrame:
        """Predict upcoming fights."""
        # Load models
        self.trainer.load(self.config.model_dir)
        
        # Load lookups for feature engineering
        elo_ratings = pickle.load(open(f"{self.config.output_dir}/elo_ratings.pkl", 'rb'))
        stats_lookup = pickle.load(open(f"{self.config.output_dir}/stats_lookup.pkl", 'rb'))
        
        # Add features to fights
        # ... (implement based on needs)
        
        # Predict
        predictions = self.trainer.predict(fights_df)
        
        # Consensus
        votes = sum((p >= 0.5).astype(int) for p in predictions.values())
        agree = (votes == 4) | (votes == 0)
        
        fights_df['prob_f1'] = np.mean(list(predictions.values()), axis=0)
        fights_df['consensus'] = agree
        fights_df['pick'] = np.where(votes >= 2, fights_df['f_1_name'], fights_df['f_2_name'])
        
        return fights_df


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='UFC Fight Prediction Pipeline')
    parser.add_argument('--mode', choices=['full', 'train', 'predict', 'backtest'],
                       default='full', help='Pipeline mode')
    parser.add_argument('--data', type=str, default='UFC_full_data_golden.csv',
                       help='Path to raw data')
    parser.add_argument('--output', type=str, default='pipeline_output',
                       help='Output directory')
    
    args = parser.parse_args()
    
    config = Config(
        raw_data_path=args.data,
        output_dir=args.output,
        model_dir=f"{args.output}/models"
    )
    
    pipeline = Pipeline(config)
    
    if args.mode == 'full':
        pipeline.run_full()
    elif args.mode == 'backtest':
        pipeline.run_full()  # Includes backtest
    else:
        pipeline.run_full()


if __name__ == "__main__":
    main()
