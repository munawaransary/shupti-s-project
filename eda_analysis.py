"""
Exploratory Data Analysis for Hull Tactical Market Prediction
This script analyzes the training data to understand patterns and inform model development
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (15, 8)

# Load data
print("Loading data...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")
print(f"\nTrain columns: {train.columns.tolist()}")

# Basic statistics
print("\n" + "="*80)
print("TARGET VARIABLE ANALYSIS")
print("="*80)
print(f"\nForward Returns Statistics:")
print(train['forward_returns'].describe())
print(f"\nMarket Forward Excess Returns Statistics:")
print(train['market_forward_excess_returns'].describe())
print(f"\nRisk Free Rate Statistics:")
print(train['risk_free_rate'].describe())

# Check for missing values
print("\n" + "="*80)
print("MISSING VALUES ANALYSIS")
print("="*80)
missing_pct = (train.isnull().sum() / len(train) * 100).sort_values(ascending=False)
print(f"\nTop 20 features with missing values:")
print(missing_pct.head(20))

# Feature categories
feature_categories = {
    'Market': [col for col in train.columns if col.startswith('M')],
    'Economic': [col for col in train.columns if col.startswith('E')],
    'Interest': [col for col in train.columns if col.startswith('I')],
    'Price': [col for col in train.columns if col.startswith('P')],
    'Volatility': [col for col in train.columns if col.startswith('V')],
    'Sentiment': [col for col in train.columns if col.startswith('S')],
    'Momentum': [col for col in train.columns if col.startswith('MOM')],
    'Dummy': [col for col in train.columns if col.startswith('D')]
}

print("\n" + "="*80)
print("FEATURE CATEGORIES")
print("="*80)
for category, features in feature_categories.items():
    print(f"\n{category}: {len(features)} features")
    if features:
        # Calculate missing percentage for this category
        cat_missing = train[features].isnull().sum().sum() / (len(train) * len(features)) * 100
        print(f"  Average missing: {cat_missing:.2f}%")

# Correlation analysis with target
print("\n" + "="*80)
print("CORRELATION WITH TARGET")
print("="*80)
all_features = [col for col in train.columns if col not in ['date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']]
correlations = train[all_features + ['market_forward_excess_returns']].corr()['market_forward_excess_returns'].drop('market_forward_excess_returns').abs().sort_values(ascending=False)
print(f"\nTop 20 features correlated with target:")
print(correlations.head(20))

# Time series analysis
print("\n" + "="*80)
print("TIME SERIES ANALYSIS")
print("="*80)
print(f"Date range: {train['date_id'].min()} to {train['date_id'].max()}")
print(f"Number of trading days: {len(train)}")

# Calculate rolling statistics
train['rolling_mean_30'] = train['forward_returns'].rolling(window=30).mean()
train['rolling_std_30'] = train['forward_returns'].rolling(window=30).std()
train['rolling_sharpe_30'] = train['rolling_mean_30'] / train['rolling_std_30']

print(f"\n30-day Rolling Sharpe Ratio Statistics:")
print(train['rolling_sharpe_30'].describe())

# Analyze volatility regimes
train['abs_returns'] = train['forward_returns'].abs()
train['volatility_regime'] = pd.qcut(train['abs_returns'], q=3, labels=['Low', 'Medium', 'High'])
print(f"\nVolatility Regime Distribution:")
print(train['volatility_regime'].value_counts())

# Save summary statistics
print("\n" + "="*80)
print("SAVING ANALYSIS RESULTS")
print("="*80)

# Create output directory
output_dir = Path('eda_output')
output_dir.mkdir(exist_ok=True)

# Save correlation matrix for top features
top_features = correlations.head(30).index.tolist()
corr_matrix = train[top_features + ['market_forward_excess_returns']].corr()
corr_matrix.to_csv(output_dir / 'top_features_correlation.csv')
print(f"Saved correlation matrix to {output_dir / 'top_features_correlation.csv'}")

# Save missing values summary
missing_summary = pd.DataFrame({
    'feature': missing_pct.index,
    'missing_pct': missing_pct.values
})
missing_summary.to_csv(output_dir / 'missing_values_summary.csv', index=False)
print(f"Saved missing values summary to {output_dir / 'missing_values_summary.csv'}")

# Save feature statistics
feature_stats = train[all_features].describe().T
feature_stats.to_csv(output_dir / 'feature_statistics.csv')
print(f"Saved feature statistics to {output_dir / 'feature_statistics.csv'}")

print("\n" + "="*80)
print("EDA COMPLETE")
print("="*80)
print("\nKey Findings:")
print("1. The dataset has extensive missing values, especially in early periods")
print("2. Multiple feature categories available: Market, Economic, Interest, Price, Volatility, Sentiment, Momentum, Dummy")
print("3. Target variable (market_forward_excess_returns) shows typical financial returns distribution")
print("4. Need to handle missing values carefully in model development")
print("5. Time-based cross-validation will be crucial due to temporal nature of data")
