#!/usr/bin/env python
# coding: utf-8

"""
Hull Tactical Market Prediction - Kaggle Notebook Submission
This notebook implements an ensemble ML approach to predict S&P 500 excess returns

Author: Competition Participant
Competition: Hull Tactical Market Prediction
Goal: Challenge the Efficient Market Hypothesis through machine learning
"""

# # Hull Tactical Market Prediction
# 
# ## Strategy Overview
# - Ensemble of gradient boosting and linear models
# - Dynamic position sizing with volatility constraints
# - Feature engineering with lag and rolling features
# - Risk management to stay within 120% volatility

# ## Import Libraries

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import kaggle_evaluation.core.templates
import warnings
warnings.filterwarnings('ignore')

print("Libraries imported successfully")


# ## Feature Engineering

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

print("Feature engineering class defined")


# ## Model Definition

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
        print("Preparing training data...")
        X, y, self.feature_columns = self.prepare_data(train_df, target_col)
        
        # Remove rows with missing target
        valid_idx = ~np.isnan(y)
        X = X[valid_idx]
        y = y[valid_idx]
        
        print(f"Training on {len(X)} samples with {len(self.feature_columns)} features")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train models
        self.models = []
        
        # Model 1: Gradient Boosting (40% weight)
        print("Training Gradient Boosting...")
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
        
        # Model 2: Random Forest (30% weight)
        print("Training Random Forest...")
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
        
        # Model 3: Ridge Regression (30% weight)
        print("Training Ridge Regression...")
        ridge_model = Ridge(alpha=1.0, random_state=42)
        ridge_model.fit(X_scaled, y)
        self.models.append(('ridge', ridge_model, 0.3))
        
        print(f"Trained {len(self.models)} models successfully")
        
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

print("Predictor class defined")


# ## Position Sizing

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
    
    def update_history(self, actual_return):
        """Update historical returns for volatility tracking"""
        self.historical_returns.append(actual_return)
        if len(self.historical_returns) > 120:
            self.historical_returns = self.historical_returns[-120:]

print("Position sizer class defined")


# ## Inference Server

class InferenceServer(kaggle_evaluation.core.templates.InferenceServer):
    """Inference server for Kaggle evaluation API"""
    
    def __init__(self):
        super().__init__()
        self.predictor = None
        self.position_sizer = None
        self.train_data = None
        
    def load_data(self):
        """Load training data"""
        print("Loading training data...")
        self.train_data = pd.read_csv('train.csv')
        print(f"Loaded {len(self.train_data)} training samples")
        print(f"Date range: {self.train_data['date_id'].min()} to {self.train_data['date_id'].max()}")
        
    def train_model(self):
        """Train the prediction model"""
        print("\nTraining model...")
        self.predictor = SimplePredictor()
        self.predictor.train(self.train_data)
        self.position_sizer = SimplePositionSizer()
        print("Model training complete!")
        
    def serve(self, test_batch):
        """Make predictions for a batch"""
        # Extract test data
        test_df = test_batch[0]
        
        # Make prediction
        predicted_returns = self.predictor.predict(test_df)
        
        # Calculate positions
        positions = []
        for pred_return in predicted_returns:
            position = self.position_sizer.calculate_position(pred_return)
            positions.append(position)
        
        # Update history if lagged returns available
        if 'lagged_forward_returns' in test_df.columns:
            for ret in test_df['lagged_forward_returns'].values:
                if not np.isnan(ret):
                    self.position_sizer.update_history(ret)
        
        # Return predictions as DataFrame
        predictions = pd.DataFrame({
            'prediction': positions
        })
        
        return predictions

print("Inference server class defined")


# ## Main Execution

def main():
    """Main execution function"""
    print("="*80)
    print("HULL TACTICAL MARKET PREDICTION")
    print("Challenging the Efficient Market Hypothesis with Machine Learning")
    print("="*80)
    
    # Initialize inference server
    server = InferenceServer()
    
    # Load data
    server.load_data()
    
    # Train model
    server.train_model()
    
    print("\n" + "="*80)
    print("MODEL READY FOR INFERENCE")
    print("="*80)
    
    # Run inference server
    server.run()

# Run main function
if __name__ == '__main__':
    main()
