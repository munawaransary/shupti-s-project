# Quick Start Guide

## Overview
This guide will help you quickly get started with the Hull Tactical Market Prediction competition.

## Files Overview

### Main Submission Files
- **`simple_submission.py`** - Lightweight submission (recommended for Kaggle)
- **`submission.py`** - Full-featured submission with advanced models

### Analysis & Testing
- **`eda_analysis.py`** - Exploratory data analysis
- **`backtest.py`** - Backtesting framework
- **`test_submission.py`** - Validate submission before uploading

### Documentation
- **`README.md`** - Comprehensive project documentation
- **`QUICKSTART.md`** - This file
- **`requirements.txt`** - Python dependencies

## Quick Start (5 minutes)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run EDA (Optional)
```bash
python eda_analysis.py
```
This will analyze the data and create summary reports in `eda_output/`.

### Step 3: Test Your Submission
```bash
python test_submission.py
```
This validates that everything works correctly.

### Step 4: Run Backtest (Optional)
```bash
python backtest.py
```
This will backtest the strategy and generate performance plots.

## For Kaggle Submission

### Option 1: Simple Submission (Recommended)
Use `simple_submission.py` - it only requires scikit-learn which is available in Kaggle.

1. Create a new Kaggle notebook
2. Copy contents of `simple_submission.py`
3. Ensure the notebook has:
   - Internet: Disabled
   - Runtime: CPU or GPU (max 8 hours)
4. Click "Submit"

### Option 2: Full Submission
Use `submission.py` - requires LightGBM, XGBoost, CatBoost.

1. Create a new Kaggle notebook
2. Copy contents of `submission.py`
3. Add datasets for the required libraries
4. Submit as above

## Understanding the Strategy

### 1. Feature Engineering
- Creates lag features (1, 2, 5 days)
- Calculates rolling statistics (5, 20 day windows)
- Generates technical indicators (RSI, MA crossovers)
- Builds interaction features

### 2. Model Ensemble
- Gradient Boosting (40% weight)
- Random Forest (30% weight)
- Ridge Regression (30% weight)

### 3. Position Sizing
- Base position on predicted returns
- Adjust for volatility
- Constrain to [0, 2] range (0% to 200%)

### 4. Risk Management
- Maximum 120% volatility ratio
- Conservative Kelly criterion
- Dynamic position adjustment

## Key Metrics

### Competition Metric
Modified Sharpe ratio that penalizes:
- Excess volatility (> 120% of market)
- Underperformance vs market

### Performance Targets
- **Sharpe Ratio**: > 1.0
- **Volatility Ratio**: ≤ 1.2
- **Directional Accuracy**: > 52%

## Troubleshooting

### Issue: Import errors
**Solution**: Install missing packages
```bash
pip install <package-name>
```

### Issue: Memory errors
**Solution**: Use `simple_submission.py` or reduce training data size

### Issue: Timeout on Kaggle
**Solution**: 
- Reduce number of features
- Use fewer models in ensemble
- Decrease n_estimators

### Issue: Poor performance
**Solution**:
- Check feature engineering
- Tune hyperparameters
- Adjust position sizing strategy

## Advanced Usage

### Customize Feature Engineering
Edit the `create_features()` method in `SimpleFeatureEngineer` class:
```python
def create_features(self, df):
    # Add your custom features here
    df['custom_feature'] = ...
    return df
```

### Adjust Position Sizing
Modify the `calculate_position()` method in `SimplePositionSizer`:
```python
def calculate_position(self, predicted_return):
    # Customize position sizing logic
    position = ...
    return np.clip(position, 0.0, 2.0)
```

### Add New Models
Add to the `train()` method in `SimplePredictor`:
```python
# Add your model
from sklearn.ensemble import ExtraTreesRegressor
model = ExtraTreesRegressor(...)
model.fit(X_scaled, y)
self.models.append(('extra_trees', model, 0.2))
```

## Performance Optimization

### For Faster Training
1. Reduce training data size:
   ```python
   train_subset = train.tail(2000)  # Use last 2000 samples
   ```

2. Reduce features:
   ```python
   selected_features = selected_features[:50]  # Top 50 features
   ```

3. Simplify models:
   ```python
   n_estimators=50  # Instead of 100
   ```

### For Better Accuracy
1. Use more training data
2. Add more features
3. Increase model complexity
4. Tune hyperparameters with cross-validation

## Competition Timeline

- **Entry Deadline**: December 8, 2025
- **Final Submission**: December 15, 2025
- **Forecasting Phase**: December 15, 2025 - June 16, 2026

## Tips for Success

1. **Focus on Robustness**: Models that generalize well beat overfit models
2. **Manage Risk**: Conservative strategies often outperform aggressive ones
3. **Test Thoroughly**: Use `test_submission.py` before submitting
4. **Monitor Volatility**: Stay within the 120% constraint
5. **Keep It Simple**: Simple models often work better in production

## Getting Help

- Check `README.md` for detailed documentation
- Review `eda_analysis.py` for data insights
- Run `backtest.py` to understand performance
- Use `test_submission.py` to debug issues

## Next Steps

1. ✅ Run EDA to understand the data
2. ✅ Test submission locally
3. ✅ Run backtest to validate strategy
4. ✅ Optimize hyperparameters
5. ✅ Submit to Kaggle
6. ✅ Monitor leaderboard during forecasting phase

Good luck! 🚀
