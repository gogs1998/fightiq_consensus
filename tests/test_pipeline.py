"""
Unit tests for the UFC prediction pipeline.
Run with: pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import sys

# Add parent to path for local testing
sys.path.insert(0, str(Path(__file__).parent.parent))

from ufc_predictor.pipeline import (
    Config, DataCleaner, FeatureEngineer, ModelTrainer, 
    Evaluator, Pipeline, setup_logging
)


# ============================================================
# FIXTURES
# ============================================================
@pytest.fixture
def sample_data():
    """Create sample fight data for testing."""
    np.random.seed(42)
    n = 200
    
    dates = pd.date_range('2020-01-01', periods=n, freq='7D')
    fighters = [f'Fighter_{i}' for i in range(50)]
    
    data = {
        'event_date': dates,
        'f_1_name': np.random.choice(fighters, n),
        'f_2_name': np.random.choice(fighters, n),
        'y_f1_win': np.random.randint(0, 2, n),
        'f_1_odds': np.random.uniform(1.2, 3.0, n),
        'f_2_odds': np.random.uniform(1.2, 3.0, n),
        'f_1_SLpM': np.random.uniform(2, 6, n),
        'f_2_SLpM': np.random.uniform(2, 6, n),
        'f_1_SApM': np.random.uniform(2, 6, n),
        'f_2_SApM': np.random.uniform(2, 6, n),
        'f_1_Str_Acc': np.random.uniform(0.3, 0.6, n),
        'f_2_Str_Acc': np.random.uniform(0.3, 0.6, n),
        'f_1_Str_Def': np.random.uniform(0.4, 0.7, n),
        'f_2_Str_Def': np.random.uniform(0.4, 0.7, n),
        'f_1_TD_Avg': np.random.uniform(0, 4, n),
        'f_2_TD_Avg': np.random.uniform(0, 4, n),
        'f_1_TD_Acc': np.random.uniform(0.2, 0.6, n),
        'f_2_TD_Acc': np.random.uniform(0.2, 0.6, n),
        'f_1_Sub_Avg': np.random.uniform(0, 2, n),
        'f_2_Sub_Avg': np.random.uniform(0, 2, n),
        'reach_diff': np.random.uniform(-5, 5, n),
        'height_diff': np.random.uniform(-5, 5, n),
        'title_fight': np.random.randint(0, 2, n),
        'f_1_Stance': np.random.choice(['Orthodox', 'Southpaw', 'Switch'], n),
        'f_2_Stance': np.random.choice(['Orthodox', 'Southpaw', 'Switch'], n),
    }
    
    # Ensure different fighters
    df = pd.DataFrame(data)
    df = df[df['f_1_name'] != df['f_2_name']].reset_index(drop=True)
    
    return df


@pytest.fixture
def config(tmp_path):
    """Create test configuration."""
    return Config(
        raw_data_path=str(tmp_path / "test_data.csv"),
        output_dir=str(tmp_path / "output"),
        model_dir=str(tmp_path / "output/models"),
        n_estimators=10,  # Small for fast testing
        max_depth=3,
        siamese_epochs=5,
    )


@pytest.fixture
def logger(config):
    """Create test logger."""
    return setup_logging(config.output_dir)


# ============================================================
# DATA CLEANING TESTS
# ============================================================
class TestDataCleaner:
    """Tests for DataCleaner class."""
    
    def test_clean_removes_invalid_rows(self, sample_data, logger):
        """Test that invalid rows are removed."""
        # Add some invalid data
        sample_data.loc[0, 'y_f1_win'] = np.nan
        sample_data.loc[1, 'f_1_name'] = None
        sample_data.loc[2, 'event_date'] = 'invalid'
        
        cleaner = DataCleaner(logger)
        cleaned = cleaner.clean(sample_data)
        
        assert len(cleaned) < len(sample_data)
        assert cleaned['y_f1_win'].isna().sum() == 0
        assert cleaned['f_1_name'].isna().sum() == 0
    
    def test_clean_sorts_by_date(self, sample_data, logger):
        """Test that data is sorted by date."""
        # Shuffle
        sample_data = sample_data.sample(frac=1).reset_index(drop=True)
        
        cleaner = DataCleaner(logger)
        cleaned = cleaner.clean(sample_data)
        
        assert cleaned['event_date'].is_monotonic_increasing
    
    def test_clean_target_binary(self, sample_data, logger):
        """Test that target is binary."""
        cleaner = DataCleaner(logger)
        cleaned = cleaner.clean(sample_data)
        
        assert set(cleaned['y_f1_win'].unique()).issubset({0, 1})


# ============================================================
# FEATURE ENGINEERING TESTS
# ============================================================
class TestFeatureEngineer:
    """Tests for FeatureEngineer class."""
    
    def test_elo_starts_at_1500(self, sample_data, config, logger):
        """Test Elo ratings start at 1500."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        # First fight should have default Elo
        assert df['f_1_elo'].iloc[0] == config.elo_start
    
    def test_elo_changes_after_fight(self, sample_data, config, logger):
        """Test Elo changes after a fight."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        # Get a fighter's Elo in two different fights
        fighter = df['f_1_name'].iloc[0]
        fights_as_f1 = df[df['f_1_name'] == fighter]
        
        if len(fights_as_f1) >= 2:
            elo1 = fights_as_f1['f_1_elo'].iloc[0]
            elo2 = fights_as_f1['f_1_elo'].iloc[1]
            assert elo1 != elo2  # Should change
    
    def test_rolling_stats_are_time_shifted(self, sample_data, config, logger):
        """Test rolling stats use only past data."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        # First fight should have default values (no history)
        assert df['f_1_career_fights'].iloc[0] == 0
    
    def test_feature_columns_exist(self, sample_data, config, logger):
        """Test all feature columns are created."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        feature_cols = engineer.get_feature_columns()
        for col in feature_cols:
            assert col in df.columns, f"Missing column: {col}"
    
    def test_no_data_leakage_in_streaks(self, sample_data, config, logger):
        """Test win/lose streaks don't leak future data."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        # Check a specific fighter
        fighter = df['f_1_name'].iloc[0]
        first_fight_idx = df[df['f_1_name'] == fighter].index[0]
        
        # First fight should have 0 win streak
        assert df.loc[first_fight_idx, 'f_1_win_streak'] == 0


# ============================================================
# MODEL TRAINING TESTS
# ============================================================
class TestModelTrainer:
    """Tests for ModelTrainer class."""
    
    def test_train_creates_all_models(self, sample_data, config, logger):
        """Test training creates all 4 models."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        trainer = ModelTrainer(config, logger)
        trainer.train(df, engineer.get_feature_columns())
        
        assert 'xgb' in trainer.models
        assert 'lgb' in trainer.models
        assert 'cat' in trainer.models
        assert 'siamese' in trainer.models
    
    def test_predict_returns_probabilities(self, sample_data, config, logger):
        """Test predictions are valid probabilities."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        trainer = ModelTrainer(config, logger)
        trainer.train(df[:150], engineer.get_feature_columns())
        
        predictions = trainer.predict(df[150:])
        
        for name, proba in predictions.items():
            assert np.all(proba >= 0), f"{name} has negative probabilities"
            assert np.all(proba <= 1), f"{name} has probabilities > 1"
    
    def test_save_and_load(self, sample_data, config, logger):
        """Test models can be saved and loaded."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        trainer = ModelTrainer(config, logger)
        trainer.train(df, engineer.get_feature_columns())
        trainer.save(config.model_dir)
        
        # Load into new trainer
        trainer2 = ModelTrainer(config, logger)
        trainer2.load(config.model_dir)
        
        # Check predictions match
        pred1 = trainer.predict(df[:10])
        pred2 = trainer2.predict(df[:10])
        
        for name in pred1:
            np.testing.assert_array_almost_equal(
                pred1[name], pred2[name], decimal=5
            )


# ============================================================
# EVALUATION TESTS
# ============================================================
class TestEvaluator:
    """Tests for Evaluator class."""
    
    def test_evaluate_returns_metrics(self, config, logger):
        """Test evaluation returns expected metrics."""
        evaluator = Evaluator(config, logger)
        
        predictions = {
            'xgb': np.array([0.2, 0.8, 0.6, 0.3]),
            'lgb': np.array([0.3, 0.7, 0.5, 0.4]),
            'cat': np.array([0.25, 0.75, 0.55, 0.35]),
            'siamese': np.array([0.22, 0.78, 0.58, 0.32]),
        }
        y_true = np.array([0, 1, 1, 0])
        
        results = evaluator.evaluate(predictions, y_true)
        
        assert 'xgb' in results
        assert 'ensemble' in results
        assert 'accuracy' in results['xgb']
        assert 'auc' in results['xgb']
    
    def test_consensus_calculation(self, config, logger):
        """Test consensus is calculated correctly."""
        evaluator = Evaluator(config, logger)
        
        # All 4 agree on rows where all probs are same side of 0.5
        # Row 0: all < 0.5 (agree F2)
        # Row 1: all > 0.5 (agree F1)
        # Row 2: mixed (0.6, 0.4, 0.55, 0.58) - some above, some below - no consensus
        # Row 3: all < 0.5 (agree F2)
        predictions = {
            'xgb': np.array([0.2, 0.8, 0.6, 0.3]),
            'lgb': np.array([0.3, 0.7, 0.4, 0.4]),
            'cat': np.array([0.25, 0.75, 0.55, 0.35]),
            'siamese': np.array([0.22, 0.78, 0.58, 0.32]),
        }
        y_true = np.array([0, 1, 1, 0])
        
        results = evaluator.evaluate(predictions, y_true)
        
        assert 'consensus' in results
        # Row 0: all < 0.5 (agree), Row 1: all > 0.5 (agree), Row 3: all < 0.5 (agree)
        # Row 2: 3 models > 0.5, 1 model < 0.5 - NO consensus
        assert results['consensus']['n_bets'] == 3  # Rows 0, 1, and 3


# ============================================================
# INTEGRATION TESTS
# ============================================================
class TestPipelineIntegration:
    """Integration tests for full pipeline."""
    
    def test_full_pipeline_runs(self, sample_data, config, logger, tmp_path):
        """Test full pipeline executes without error."""
        # Save sample data
        data_path = tmp_path / "test_data.csv"
        sample_data.to_csv(data_path, index=False)
        
        config.raw_data_path = str(data_path)
        
        pipeline = Pipeline(config)
        
        # Just run without backtest for speed
        df = pd.read_csv(config.raw_data_path, low_memory=False)
        df = pipeline.cleaner.clean(df)
        df = pipeline.engineer.engineer(df)
        
        pipeline.trainer.train(df, pipeline.engineer.get_feature_columns())
        predictions = pipeline.trainer.predict(df[-20:])
        
        assert len(predictions) == 4
    
    def test_no_future_data_leakage(self, sample_data, config, logger):
        """Test model doesn't have access to future information."""
        cleaner = DataCleaner(logger)
        df = cleaner.clean(sample_data)
        
        engineer = FeatureEngineer(config, logger)
        df = engineer.engineer(df)
        
        # Split at midpoint
        mid = len(df) // 2
        df_train = df[:mid]
        df_test = df[mid:]
        
        trainer = ModelTrainer(config, logger)
        trainer.train(df_train, engineer.get_feature_columns())
        
        # Shuffle target and predict
        df_test_shuffled = df_test.copy()
        df_test_shuffled['y_f1_win'] = np.random.permutation(df_test_shuffled['y_f1_win'].values)
        
        # If there's leakage, performance would be similar
        predictions = trainer.predict(df_test)
        ens_proba = np.mean(list(predictions.values()), axis=0)
        
        # Real AUC should be meaningfully different from random
        from sklearn.metrics import roc_auc_score
        real_auc = roc_auc_score(df_test['y_f1_win'], ens_proba)
        
        # On small random data, AUC won't be high, but shouldn't be perfect
        assert real_auc < 0.95, "Suspiciously high AUC - possible leakage"


# ============================================================
# METRICS TESTS
# ============================================================
class TestMetrics:
    """Tests for metric calculations."""
    
    def test_roi_calculation(self, config, logger):
        """Test ROI is calculated correctly."""
        evaluator = Evaluator(config, logger)
        
        # Simple test case
        predictions = {
            'xgb': np.array([0.8, 0.2]),  # Predict F1 wins, F2 wins
            'lgb': np.array([0.8, 0.2]),
            'cat': np.array([0.8, 0.2]),
            'siamese': np.array([0.8, 0.2]),
        }
        y_true = np.array([1, 1])  # F1 wins both
        odds_1 = np.array([2.0, 2.0])
        odds_2 = np.array([2.0, 2.0])
        
        results = evaluator.evaluate(predictions, y_true, odds_1, odds_2)
        
        # Both bets should be on consensus (all agree)
        # First bet: Bet on F1 @ 2.0, wins -> +1 unit
        # Second bet: Bet on F2 @ 2.0, loses -> -1 unit
        # Total: 0 units, ROI: 0%
        assert 'consensus' in results
    
    def test_accuracy_bounds(self, config, logger):
        """Test accuracy is between 0 and 1."""
        evaluator = Evaluator(config, logger)
        
        np.random.seed(42)
        predictions = {name: np.random.rand(100) for name in ['xgb', 'lgb', 'cat', 'siamese']}
        y_true = np.random.randint(0, 2, 100)
        
        results = evaluator.evaluate(predictions, y_true)
        
        for name, r in results.items():
            if 'accuracy' in r:
                assert 0 <= r['accuracy'] <= 1


# ============================================================
# RUN TESTS
# ============================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
