#!/usr/bin/env python
# coding: utf-8

"""
Local Test Script - Run the model and show metrics
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("HULL TACTICAL MARKET PREDICTION - LOCAL TEST")
print("="*80)

# Feature Engineering
class SimpleFeatureEngineer:
    """Lightweight feature engineering for market prediction"""
    
    def create_features(self, df):
        """Create simple but effective features"""
        df_copy = df.copy()
        
        # Get base features (exclude metadata and targets)
        base_features = [col for col in df_copy.columns 
                        if col not in ['date_id', 'forward_returns', 'risk_free_rate', 
                                      'market_forward_excess_returns', 'is_scored',
                                      'lagged_forward_returns', 'lagged_risk_free_rate',
                                      'lagged_market_forward_excess_returns']]
        
        # Select features with reasonable coverage (>30% non-missing)
        selected_features = []
        for col in base_features:
            if df_copy[col].notna().sum() / len(df_copy) > 0.3:
                selected_features.append(col)
        
        # Limit to prevent memory issues
        if len(selected_features) > 80:
            selected_features = selected_features[:80]
        
        # Create lag features for important columns
        important_features = []
        for prefix in ['M', 'V', 'P', 'S']:
            cols = [col for col in selected_features if col.startswith(prefix)]
            important_features.extend(cols[:3])  # Top 3 from each category
        
        # Lag features (1 and 2 days)
        for col in important_features:
            if col in df_copy.columns:
                df_copy[f'{col}_lag1'] = df_copy[col].shift(1)
                df_copy[f'{col}_lag2'] = df_copy[col].shift(2)
        
        # Rolling features (5 and 20 day windows)
        for col in important_features[:5]:  # Top 5 only
            if col in df_copy.columns:
                df_copy[f'{col}_ma5'] = df_copy[col].rolling(window=5).mean()
                df_copy[f'{col}_ma20'] = df_copy[col].rolling(window=20).mean()
        
        return df_copy

# Model Definition
class SimplePredictor:
    """Ensemble predictor with multiple models"""
    
    def __init__(self):
        self.models = []
        self.feature_engineer = SimpleFeatureEngineer()
        self.feature_columns = None
        self.scaler = StandardScaler()
        
    def prepare_data(self, df, target_col=None):
        """Prepare data for modeling"""
        # Engineer features
        df_eng = self.feature_engineer.create_features(df)
        
        # Get feature columns
        exclude_cols = ['date_id', 'forward_returns', 'risk_free_rate', 
                       'market_forward_excess_returns', 'is_scored',
                       'lagged_forward_returns', 'lagged_risk_free_rate',
                       'lagged_market_forward_excess_returns']
        
        feature_cols = [col for col in df_eng.columns if col not in exclude_cols]
        
        # Handle missing values
        X = df_eng[feature_cols].copy()
        X = X.fillna(X.median())
        X = X.fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        
        if target_col and target_col in df_eng.columns:
            y = df_eng[target_col].values
            return X, y, feature_cols
        
        return X, None, feature_cols
    
    def train(self, train_df, target_col='market_forward_excess_returns'):
        """Train ensemble of models"""
        print("\n📊 Preparing training data...")
        X, y, self.feature_columns = self.prepare_data(train_df, target_col)
        
        # Remove rows with missing target
        valid_idx = ~np.isnan(y)
        X = X[valid_idx]
        y = y[valid_idx]
        
        print(f"✓ Training on {len(X):,} samples with {len(self.feature_columns)} features")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train models
        self.models = []
        
        # Model 1: Gradient Boosting (40% weight)
        print("\n🌳 Training Gradient Boosting...")
        gb_model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42,
            verbose=0
        )
        gb_model.fit(X_scaled, y)
        self.models.append(('gb', gb_model, 0.4))
        print("✓ Gradient Boosting trained")
        
        # Model 2: Random Forest (30% weight)
        print("\n🌲 Training Random Forest...")
        rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        rf_model.fit(X_scaled, y)
        self.models.append(('rf', rf_model, 0.3))
        print("✓ Random Forest trained")
        
        # Model 3: Ridge Regression (30% weight)
        print("\n📈 Training Ridge Regression...")
        ridge_model = Ridge(alpha=1.0, random_state=42)
        ridge_model.fit(X_scaled, y)
        self.models.append(('ridge', ridge_model, 0.3))
        print("✓ Ridge Regression trained")
        
        print(f"\n✅ Trained {len(self.models)} models successfully")
        
    def predict(self, test_df):
        """Predict using ensemble"""
        X, _, _ = self.prepare_data(test_df)
        
        # Ensure same features as training
        if self.feature_columns:
            missing_cols = set(self.feature_columns) - set(X.columns)
            for col in missing_cols:
                X[col] = 0
            X = X[self.feature_columns]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Ensemble prediction
        predictions = np.zeros(len(X))
        for name, model, weight in self.models:
            pred = model.predict(X_scaled)
            predictions += weight * pred
        
        return predictions

# Position Sizing
class SimplePositionSizer:
    """Dynamic position sizing with risk management"""
    
    def __init__(self):
        self.historical_returns = []
        
    def calculate_position(self, predicted_return):
        """
        Calculate position size based on predicted return
        Returns value between 0 and 2 (0% to 200% allocation)
        """
        # Conservative Kelly-inspired sizing
        if predicted_return > 0:
            # Scale up for positive predictions
            position = 1.0 + min(predicted_return * 30, 0.8)
        else:
            # Scale down for negative predictions
            position = max(0.6 + predicted_return * 30, 0.2)
        
        # Ensure within valid range [0, 2]
        position = np.clip(position, 0.0, 2.0)
        
        return position

# Evaluation Metrics
def calculate_metrics(predictions, actuals, positions):
    """Calculate performance metrics"""
    # Strategy returns
    strategy_returns = predictions * positions
    
    # Actual returns
    actual_returns = actuals
    
    # Calculate metrics
    metrics = {}
    
    # Mean return
    metrics['mean_predicted_return'] = np.mean(predictions)
    metrics['mean_actual_return'] = np.mean(actual_returns)
    metrics['mean_strategy_return'] = np.mean(strategy_returns)
    
    # Volatility
    metrics['predicted_volatility'] = np.std(predictions)
    metrics['actual_volatility'] = np.std(actual_returns)
    metrics['strategy_volatility'] = np.std(strategy_returns)
    
    # Sharpe ratio (annualized, assuming daily returns)
    if metrics['strategy_volatility'] > 0:
        metrics['sharpe_ratio'] = (metrics['mean_strategy_return'] / metrics['strategy_volatility']) * np.sqrt(252)
    else:
        metrics['sharpe_ratio'] = 0
    
    # Directional accuracy
    correct_direction = np.sum((predictions > 0) == (actual_returns > 0))
    metrics['directional_accuracy'] = correct_direction / len(predictions)
    
    # Position statistics
    metrics['mean_position'] = np.mean(positions)
    metrics['min_position'] = np.min(positions)
    metrics['max_position'] = np.max(positions)
    
    # Correlation
    metrics['prediction_correlation'] = np.corrcoef(predictions, actual_returns)[0, 1]
    
    return metrics

# Main execution
def main():
    # Load data
    print("\n📁 Loading data...")
    train_df = pd.read_csv('train.csv')
    print(f"✓ Loaded {len(train_df):,} training samples")
    print(f"✓ Date range: {train_df['date_id'].min()} to {train_df['date_id'].max()}")
    print(f"✓ Features: {len([col for col in train_df.columns if col.startswith(('M', 'E', 'I', 'P', 'V', 'S'))])} market features")
    
    # Split data for validation (last 20% for testing)
    split_idx = int(len(train_df) * 0.8)
    train_data = train_df.iloc[:split_idx].copy()
    test_data = train_df.iloc[split_idx:].copy()
    
    print(f"\n📊 Split: {len(train_data):,} train, {len(test_data):,} test")
    
    # Train model
    print("\n" + "="*80)
    print("TRAINING MODELS")
    print("="*80)
    
    predictor = SimplePredictor()
    predictor.train(train_data)
    
    # Make predictions
    print("\n" + "="*80)
    print("MAKING PREDICTIONS")
    print("="*80)
    
    print("\n🔮 Predicting on test set...")
    predictions = predictor.predict(test_data)
    
    # Calculate positions
    position_sizer = SimplePositionSizer()
    positions = [position_sizer.calculate_position(pred) for pred in predictions]
    
    # Get actual returns
    actuals = test_data['market_forward_excess_returns'].values
    
    # Remove NaN values for metrics
    valid_mask = ~np.isnan(actuals)
    predictions_clean = predictions[valid_mask]
    actuals_clean = actuals[valid_mask]
    positions_clean = np.array(positions)[valid_mask]
    
    print(f"✓ Generated {len(predictions_clean):,} valid predictions")
    
    # Calculate metrics
    print("\n" + "="*80)
    print("PERFORMANCE METRICS")
    print("="*80)
    
    metrics = calculate_metrics(predictions_clean, actuals_clean, positions_clean)
    
    print("\n📈 RETURN METRICS:")
    print(f"  Mean Predicted Return:  {metrics['mean_predicted_return']:>10.6f}")
    print(f"  Mean Actual Return:     {metrics['mean_actual_return']:>10.6f}")
    print(f"  Mean Strategy Return:   {metrics['mean_strategy_return']:>10.6f}")
    
    print("\n📊 RISK METRICS:")
    print(f"  Predicted Volatility:   {metrics['predicted_volatility']:>10.6f}")
    print(f"  Actual Volatility:      {metrics['actual_volatility']:>10.6f}")
    print(f"  Strategy Volatility:    {metrics['strategy_volatility']:>10.6f}")
    
    print("\n🎯 PERFORMANCE METRICS:")
    print(f"  Sharpe Ratio (Annual):  {metrics['sharpe_ratio']:>10.4f}")
    print(f"  Directional Accuracy:   {metrics['directional_accuracy']:>10.2%}")
    print(f"  Prediction Correlation: {metrics['prediction_correlation']:>10.4f}")
    
    print("\n💰 POSITION METRICS:")
    print(f"  Mean Position:          {metrics['mean_position']:>10.4f} ({metrics['mean_position']*100:.1f}%)")
    print(f"  Min Position:           {metrics['min_position']:>10.4f} ({metrics['min_position']*100:.1f}%)")
    print(f"  Max Position:           {metrics['max_position']:>10.4f} ({metrics['max_position']*100:.1f}%)")
    
    print("\n" + "="*80)
    print("INTERPRETATION")
    print("="*80)
    
    print("\n📝 What these numbers mean:")
    print(f"  • Sharpe Ratio {metrics['sharpe_ratio']:.2f}: ", end="")
    if metrics['sharpe_ratio'] > 1.0:
        print("✅ GOOD - Strong risk-adjusted returns")
    elif metrics['sharpe_ratio'] > 0.5:
        print("⚠️  OK - Moderate risk-adjusted returns")
    else:
        print("❌ POOR - Weak risk-adjusted returns")
    
    print(f"  • Directional Accuracy {metrics['directional_accuracy']:.1%}: ", end="")
    if metrics['directional_accuracy'] > 0.52:
        print("✅ GOOD - Better than random")
    elif metrics['directional_accuracy'] > 0.48:
        print("⚠️  OK - Close to random")
    else:
        print("❌ POOR - Worse than random")
    
    print(f"  • Correlation {metrics['prediction_correlation']:.3f}: ", end="")
    if abs(metrics['prediction_correlation']) > 0.1:
        print("✅ GOOD - Predictions align with reality")
    elif abs(metrics['prediction_correlation']) > 0.05:
        print("⚠️  OK - Weak alignment")
    else:
        print("❌ POOR - No alignment")
    
    print("\n" + "="*80)
    print("✅ LOCAL TEST COMPLETE")
    print("="*80)
    
    return metrics

if __name__ == '__main__':
    metrics = main()
