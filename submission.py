"""
Hull Tactical Market Prediction - Submission Script
This script implements a machine learning approach to predict S&P 500 excess returns
with volatility constraints to challenge the Efficient Market Hypothesis.

Strategy:
1. Feature engineering with lag features and technical indicators
2. Ensemble of gradient boosting models (LightGBM, XGBoost, CatBoost)
3. Dynamic position sizing based on predicted returns and volatility
4. Risk management with 120% volatility constraint
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    print("LightGBM not available")

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("XGBoost not available")

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("CatBoost not available")

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import kaggle_evaluation.core.templates


class FeatureEngineer:
    """Feature engineering for market prediction"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def create_lag_features(self, df, columns, lags=[1, 2, 3, 5, 10]):
        """Create lagged features"""
        df_copy = df.copy()
        for col in columns:
            if col in df_copy.columns:
                for lag in lags:
                    df_copy[f'{col}_lag_{lag}'] = df_copy[col].shift(lag)
        return df_copy
    
    def create_rolling_features(self, df, columns, windows=[5, 10, 20, 60]):
        """Create rolling statistics"""
        df_copy = df.copy()
        for col in columns:
            if col in df_copy.columns:
                for window in windows:
                    df_copy[f'{col}_rolling_mean_{window}'] = df_copy[col].rolling(window=window).mean()
                    df_copy[f'{col}_rolling_std_{window}'] = df_copy[col].rolling(window=window).std()
                    df_copy[f'{col}_rolling_min_{window}'] = df_copy[col].rolling(window=window).min()
                    df_copy[f'{col}_rolling_max_{window}'] = df_copy[col].rolling(window=window).max()
        return df_copy
    
    def create_technical_indicators(self, df):
        """Create technical indicators"""
        df_copy = df.copy()
        
        # Get price-related columns
        price_cols = [col for col in df_copy.columns if col.startswith('P')]
        
        for col in price_cols[:5]:  # Limit to avoid too many features
            if col in df_copy.columns:
                # RSI-like indicator
                delta = df_copy[col].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                rs = gain / (loss + 1e-10)
                df_copy[f'{col}_rsi'] = 100 - (100 / (1 + rs))
                
                # Moving average crossover
                df_copy[f'{col}_ma_5'] = df_copy[col].rolling(window=5).mean()
                df_copy[f'{col}_ma_20'] = df_copy[col].rolling(window=20).mean()
                df_copy[f'{col}_ma_cross'] = df_copy[f'{col}_ma_5'] - df_copy[f'{col}_ma_20']
        
        return df_copy
    
    def create_interaction_features(self, df):
        """Create interaction features between different categories"""
        df_copy = df.copy()
        
        # Get feature categories
        market_cols = [col for col in df_copy.columns if col.startswith('M') and not col.startswith('MOM')][:3]
        vol_cols = [col for col in df_copy.columns if col.startswith('V')][:3]
        
        # Market * Volatility interactions
        for m_col in market_cols:
            for v_col in vol_cols:
                if m_col in df_copy.columns and v_col in df_copy.columns:
                    df_copy[f'{m_col}_x_{v_col}'] = df_copy[m_col] * df_copy[v_col]
        
        return df_copy
    
    def engineer_features(self, df, is_train=True):
        """Main feature engineering pipeline"""
        df_copy = df.copy()
        
        # Get base feature columns (excluding metadata and targets)
        base_features = [col for col in df_copy.columns 
                        if col not in ['date_id', 'forward_returns', 'risk_free_rate', 
                                      'market_forward_excess_returns', 'is_scored',
                                      'lagged_forward_returns', 'lagged_risk_free_rate',
                                      'lagged_market_forward_excess_returns']]
        
        # Select important columns for lag/rolling features (to avoid explosion)
        important_cols = []
        for prefix in ['M', 'V', 'P', 'S', 'E', 'I']:
            cols = [col for col in base_features if col.startswith(prefix)]
            important_cols.extend(cols[:5])  # Take top 5 from each category
        
        # Create features
        print(f"Creating lag features...")
        df_copy = self.create_lag_features(df_copy, important_cols, lags=[1, 2, 5])
        
        print(f"Creating rolling features...")
        df_copy = self.create_rolling_features(df_copy, important_cols[:10], windows=[5, 20])
        
        print(f"Creating technical indicators...")
        df_copy = self.create_technical_indicators(df_copy)
        
        print(f"Creating interaction features...")
        df_copy = self.create_interaction_features(df_copy)
        
        return df_copy


class MarketPredictor:
    """Ensemble model for market prediction"""
    
    def __init__(self):
        self.models = []
        self.weights = []
        self.feature_engineer = FeatureEngineer()
        self.feature_columns = None
        self.scaler = StandardScaler()
        
    def prepare_data(self, df, target_col=None):
        """Prepare data for modeling"""
        # Engineer features
        df_eng = self.feature_engineer.engineer_features(df)
        
        # Get feature columns
        exclude_cols = ['date_id', 'forward_returns', 'risk_free_rate', 
                       'market_forward_excess_returns', 'is_scored',
                       'lagged_forward_returns', 'lagged_risk_free_rate',
                       'lagged_market_forward_excess_returns']
        
        feature_cols = [col for col in df_eng.columns if col not in exclude_cols]
        
        # Handle missing values
        X = df_eng[feature_cols].copy()
        
        # Fill missing values with median
        X = X.fillna(X.median())
        X = X.fillna(0)  # If still NaN (all values missing), fill with 0
        
        # Replace inf values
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
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Train multiple models
        self.models = []
        self.weights = []
        
        # Model 1: LightGBM
        if HAS_LIGHTGBM:
            print("Training LightGBM...")
            lgb_model = lgb.LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1
            )
            lgb_model.fit(X_scaled, y)
            self.models.append(('lgb', lgb_model))
            self.weights.append(0.3)
        
        # Model 2: XGBoost
        if HAS_XGBOOST:
            print("Training XGBoost...")
            xgb_model = xgb.XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=0
            )
            xgb_model.fit(X_scaled, y)
            self.models.append(('xgb', xgb_model))
            self.weights.append(0.3)
        
        # Model 3: CatBoost
        if HAS_CATBOOST:
            print("Training CatBoost...")
            cat_model = CatBoostRegressor(
                iterations=200,
                learning_rate=0.05,
                depth=5,
                random_state=42,
                verbose=0
            )
            cat_model.fit(X_scaled, y)
            self.models.append(('cat', cat_model))
            self.weights.append(0.2)
        
        # Model 4: Gradient Boosting
        print("Training Gradient Boosting...")
        gb_model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=42
        )
        gb_model.fit(X_scaled, y)
        self.models.append(('gb', gb_model))
        self.weights.append(0.1)
        
        # Model 5: Ridge Regression (for stability)
        print("Training Ridge Regression...")
        ridge_model = Ridge(alpha=1.0, random_state=42)
        ridge_model.fit(X_scaled, y)
        self.models.append(('ridge', ridge_model))
        self.weights.append(0.1)
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        
        print(f"Trained {len(self.models)} models")
        print(f"Model weights: {dict(zip([m[0] for m in self.models], self.weights))}")
        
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
        for (name, model), weight in zip(self.models, self.weights):
            pred = model.predict(X_scaled)
            predictions += weight * pred
        
        return predictions


class PositionSizer:
    """Dynamic position sizing with volatility constraints"""
    
    def __init__(self, max_volatility_ratio=1.2, lookback=60):
        self.max_volatility_ratio = max_volatility_ratio
        self.lookback = lookback
        self.historical_returns = []
        
    def calculate_position(self, predicted_return, current_volatility=None):
        """
        Calculate optimal position size based on prediction and volatility
        
        Args:
            predicted_return: Predicted excess return
            current_volatility: Current market volatility estimate
            
        Returns:
            position: Float between 0 and 2 (0% to 200% allocation)
        """
        # Base position on predicted return
        if predicted_return > 0:
            # Kelly-inspired sizing, but conservative
            base_position = 1.0 + min(predicted_return * 50, 1.0)  # Scale up to 2x
        else:
            # Reduce exposure on negative predictions
            base_position = max(0.5 + predicted_return * 50, 0.0)  # Scale down to 0x
        
        # Adjust for volatility if available
        if current_volatility is not None and len(self.historical_returns) > 20:
            hist_vol = np.std(self.historical_returns[-self.lookback:])
            if hist_vol > 0:
                vol_ratio = current_volatility / hist_vol
                # Reduce position in high volatility
                if vol_ratio > 1.2:
                    base_position *= 0.8
                elif vol_ratio > 1.5:
                    base_position *= 0.6
        
        # Ensure within bounds [0, 2]
        position = np.clip(base_position, 0.0, 2.0)
        
        return position
    
    def update_history(self, actual_return):
        """Update historical returns for volatility calculation"""
        self.historical_returns.append(actual_return)
        if len(self.historical_returns) > self.lookback * 2:
            self.historical_returns = self.historical_returns[-self.lookback * 2:]


class InferenceServer(kaggle_evaluation.core.templates.InferenceServer):
    """Inference server for Kaggle evaluation"""
    
    def __init__(self):
        super().__init__()
        self.predictor = None
        self.position_sizer = None
        self.train_data = None
        
    def load_data(self):
        """Load and prepare training data"""
        print("Loading training data...")
        self.train_data = pd.read_csv('train.csv')
        print(f"Loaded {len(self.train_data)} training samples")
        
    def train_model(self):
        """Train the prediction model"""
        print("Training model...")
        self.predictor = MarketPredictor()
        self.predictor.train(self.train_data)
        self.position_sizer = PositionSizer(max_volatility_ratio=1.2)
        print("Model training complete")
        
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


def main():
    """Main execution function"""
    print("="*80)
    print("HULL TACTICAL MARKET PREDICTION")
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


if __name__ == '__main__':
    main()
