"""
Backtesting Script for Hull Tactical Market Prediction
This script validates the strategy on historical data with time-series cross-validation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (15, 10)


def calculate_sharpe_ratio(returns, risk_free_rate=0.0):
    """Calculate Sharpe ratio"""
    excess_returns = returns - risk_free_rate
    if len(excess_returns) > 1 and np.std(excess_returns) > 0:
        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
    return 0.0


def calculate_max_drawdown(cumulative_returns):
    """Calculate maximum drawdown"""
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - running_max) / running_max
    return np.min(drawdown)


def calculate_volatility(returns):
    """Calculate annualized volatility"""
    return np.std(returns) * np.sqrt(252)


def calculate_competition_metric(strategy_returns, market_returns, max_vol_ratio=1.2):
    """
    Calculate competition metric (modified Sharpe ratio)
    Penalizes strategies with excess volatility or underperformance
    """
    strategy_vol = calculate_volatility(strategy_returns)
    market_vol = calculate_volatility(market_returns)
    
    # Volatility ratio
    vol_ratio = strategy_vol / market_vol if market_vol > 0 else 1.0
    
    # Sharpe ratio
    sharpe = calculate_sharpe_ratio(strategy_returns)
    
    # Excess return over market
    excess_return = np.mean(strategy_returns) - np.mean(market_returns)
    
    # Penalty for excess volatility
    vol_penalty = max(0, vol_ratio - max_vol_ratio)
    
    # Competition metric (simplified version)
    metric = sharpe - vol_penalty * 2.0
    
    return metric, sharpe, vol_ratio, excess_return


class SimpleBacktester:
    """Simple backtesting framework"""
    
    def __init__(self, train_data):
        self.train_data = train_data
        self.results = []
        
    def run_walk_forward_validation(self, model_class, n_splits=5, min_train_size=1000):
        """
        Run walk-forward validation
        
        Args:
            model_class: Class that implements fit() and predict() methods
            n_splits: Number of time series splits
            min_train_size: Minimum training size
        """
        print("="*80)
        print("WALK-FORWARD VALIDATION")
        print("="*80)
        
        # Prepare data
        df = self.train_data.copy()
        df = df.dropna(subset=['market_forward_excess_returns'])
        
        # Time series split
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        all_predictions = []
        all_actuals = []
        all_positions = []
        all_returns = []
        
        for fold, (train_idx, test_idx) in enumerate(tscv.split(df)):
            if len(train_idx) < min_train_size:
                continue
                
            print(f"\nFold {fold + 1}/{n_splits}")
            print(f"Train size: {len(train_idx)}, Test size: {len(test_idx)}")
            
            # Split data
            train_fold = df.iloc[train_idx]
            test_fold = df.iloc[test_idx]
            
            # Train model
            model = model_class()
            model.train(train_fold)
            
            # Predict
            predictions = model.predict(test_fold)
            actuals = test_fold['market_forward_excess_returns'].values
            
            # Calculate positions (simple: 1 if positive prediction, 0.5 if negative)
            positions = np.where(predictions > 0, 1.0 + predictions * 10, 0.5)
            positions = np.clip(positions, 0, 2)
            
            # Calculate returns
            strategy_returns = positions * actuals
            
            # Store results
            all_predictions.extend(predictions)
            all_actuals.extend(actuals)
            all_positions.extend(positions)
            all_returns.extend(strategy_returns)
            
            # Fold metrics
            mse = mean_squared_error(actuals, predictions)
            mae = mean_absolute_error(actuals, predictions)
            print(f"MSE: {mse:.6f}, MAE: {mae:.6f}")
        
        # Overall metrics
        print("\n" + "="*80)
        print("OVERALL RESULTS")
        print("="*80)
        
        all_predictions = np.array(all_predictions)
        all_actuals = np.array(all_actuals)
        all_positions = np.array(all_positions)
        all_returns = np.array(all_returns)
        
        # Prediction metrics
        mse = mean_squared_error(all_actuals, all_predictions)
        mae = mean_absolute_error(all_actuals, all_predictions)
        r2 = r2_score(all_actuals, all_predictions)
        
        print(f"\nPrediction Metrics:")
        print(f"MSE: {mse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"R²: {r2:.6f}")
        
        # Directional accuracy
        direction_correct = np.sum((all_predictions > 0) == (all_actuals > 0)) / len(all_actuals)
        print(f"Directional Accuracy: {direction_correct:.2%}")
        
        # Strategy metrics
        market_returns = all_actuals  # Buy and hold
        strategy_returns = all_returns
        
        market_sharpe = calculate_sharpe_ratio(market_returns)
        strategy_sharpe = calculate_sharpe_ratio(strategy_returns)
        
        market_vol = calculate_volatility(market_returns)
        strategy_vol = calculate_volatility(strategy_returns)
        
        market_cum_return = np.sum(market_returns)
        strategy_cum_return = np.sum(strategy_returns)
        
        print(f"\nStrategy Performance:")
        print(f"Market Sharpe: {market_sharpe:.4f}")
        print(f"Strategy Sharpe: {strategy_sharpe:.4f}")
        print(f"Market Volatility: {market_vol:.4f}")
        print(f"Strategy Volatility: {strategy_vol:.4f}")
        print(f"Volatility Ratio: {strategy_vol/market_vol:.4f}")
        print(f"Market Cumulative Return: {market_cum_return:.4f}")
        print(f"Strategy Cumulative Return: {strategy_cum_return:.4f}")
        
        # Competition metric
        comp_metric, sharpe, vol_ratio, excess_ret = calculate_competition_metric(
            strategy_returns, market_returns
        )
        print(f"\nCompetition Metric: {comp_metric:.4f}")
        print(f"Excess Return: {excess_ret:.6f}")
        
        # Store results
        self.results = {
            'predictions': all_predictions,
            'actuals': all_actuals,
            'positions': all_positions,
            'strategy_returns': strategy_returns,
            'market_returns': market_returns,
            'metrics': {
                'mse': mse,
                'mae': mae,
                'r2': r2,
                'direction_accuracy': direction_correct,
                'market_sharpe': market_sharpe,
                'strategy_sharpe': strategy_sharpe,
                'market_vol': market_vol,
                'strategy_vol': strategy_vol,
                'vol_ratio': strategy_vol/market_vol,
                'competition_metric': comp_metric
            }
        }
        
        return self.results
    
    def plot_results(self, save_path='backtest_results.png'):
        """Plot backtest results"""
        if not self.results:
            print("No results to plot. Run backtest first.")
            return
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        
        # 1. Cumulative returns
        market_cum = np.cumsum(self.results['market_returns'])
        strategy_cum = np.cumsum(self.results['strategy_returns'])
        
        axes[0, 0].plot(market_cum, label='Market (Buy & Hold)', linewidth=2)
        axes[0, 0].plot(strategy_cum, label='Strategy', linewidth=2)
        axes[0, 0].set_title('Cumulative Returns', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Trading Day')
        axes[0, 0].set_ylabel('Cumulative Return')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Predictions vs Actuals
        axes[0, 1].scatter(self.results['actuals'], self.results['predictions'], 
                          alpha=0.5, s=10)
        axes[0, 1].plot([self.results['actuals'].min(), self.results['actuals'].max()],
                       [self.results['actuals'].min(), self.results['actuals'].max()],
                       'r--', linewidth=2, label='Perfect Prediction')
        axes[0, 1].set_title('Predictions vs Actuals', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Actual Returns')
        axes[0, 1].set_ylabel('Predicted Returns')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Position sizes over time
        axes[1, 0].plot(self.results['positions'], linewidth=1, alpha=0.7)
        axes[1, 0].axhline(y=1.0, color='r', linestyle='--', label='100% Position')
        axes[1, 0].set_title('Position Sizes Over Time', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Trading Day')
        axes[1, 0].set_ylabel('Position Size')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Return distribution
        axes[1, 1].hist(self.results['market_returns'], bins=50, alpha=0.5, 
                       label='Market', density=True)
        axes[1, 1].hist(self.results['strategy_returns'], bins=50, alpha=0.5, 
                       label='Strategy', density=True)
        axes[1, 1].set_title('Return Distribution', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Return')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 5. Rolling Sharpe ratio
        window = 60
        rolling_sharpe_market = pd.Series(self.results['market_returns']).rolling(window).apply(
            lambda x: calculate_sharpe_ratio(x) if len(x) == window else np.nan
        )
        rolling_sharpe_strategy = pd.Series(self.results['strategy_returns']).rolling(window).apply(
            lambda x: calculate_sharpe_ratio(x) if len(x) == window else np.nan
        )
        
        axes[2, 0].plot(rolling_sharpe_market, label='Market', linewidth=2)
        axes[2, 0].plot(rolling_sharpe_strategy, label='Strategy', linewidth=2)
        axes[2, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[2, 0].set_title(f'{window}-Day Rolling Sharpe Ratio', fontsize=12, fontweight='bold')
        axes[2, 0].set_xlabel('Trading Day')
        axes[2, 0].set_ylabel('Sharpe Ratio')
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
        
        # 6. Metrics summary
        metrics = self.results['metrics']
        metric_text = f"""
        Prediction Metrics:
        - MSE: {metrics['mse']:.6f}
        - MAE: {metrics['mae']:.6f}
        - R²: {metrics['r2']:.6f}
        - Direction Acc: {metrics['direction_accuracy']:.2%}
        
        Performance Metrics:
        - Market Sharpe: {metrics['market_sharpe']:.4f}
        - Strategy Sharpe: {metrics['strategy_sharpe']:.4f}
        - Volatility Ratio: {metrics['vol_ratio']:.4f}
        - Competition Metric: {metrics['competition_metric']:.4f}
        """
        
        axes[2, 1].text(0.1, 0.5, metric_text, fontsize=11, 
                       verticalalignment='center', family='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[2, 1].axis('off')
        axes[2, 1].set_title('Performance Summary', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to {save_path}")
        plt.close()


# Simple baseline model for testing
class BaselineModel:
    """Simple baseline model using recent returns and basic features"""
    
    def __init__(self):
        from sklearn.linear_model import Ridge
        self.model = Ridge(alpha=1.0)
        self.feature_cols = None
        
    def train(self, train_df):
        """Train simple model"""
        # Use only non-missing features
        feature_cols = [col for col in train_df.columns 
                       if col not in ['date_id', 'forward_returns', 'risk_free_rate', 
                                     'market_forward_excess_returns']]
        
        # Select features with less than 50% missing
        valid_features = []
        for col in feature_cols:
            if train_df[col].notna().sum() / len(train_df) > 0.5:
                valid_features.append(col)
        
        self.feature_cols = valid_features[:50]  # Limit to 50 features
        
        # Prepare data
        X = train_df[self.feature_cols].fillna(0)
        y = train_df['market_forward_excess_returns'].values
        
        # Remove NaN targets
        valid_idx = ~np.isnan(y)
        X = X[valid_idx]
        y = y[valid_idx]
        
        # Train
        self.model.fit(X, y)
        
    def predict(self, test_df):
        """Predict"""
        X = test_df[self.feature_cols].fillna(0)
        return self.model.predict(X)


def main():
    """Main execution"""
    print("="*80)
    print("BACKTESTING HULL TACTICAL STRATEGY")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    train = pd.read_csv('train.csv')
    print(f"Loaded {len(train)} training samples")
    
    # Run backtest
    backtester = SimpleBacktester(train)
    results = backtester.run_walk_forward_validation(BaselineModel, n_splits=5)
    
    # Plot results
    backtester.plot_results('backtest_results.png')
    
    print("\n" + "="*80)
    print("BACKTEST COMPLETE")
    print("="*80)


if __name__ == '__main__':
    main()
