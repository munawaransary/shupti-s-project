# Hull Tactical Market Prediction

## Competition Overview

This project tackles the challenge of predicting S&P 500 excess returns while managing volatility constraints, testing the Efficient Market Hypothesis (EMH) through machine learning.

**Competition Goal**: Build a model that predicts excess returns and implements a betting strategy to outperform the S&P 500 while staying within a 120% volatility constraint.

**Prize Pool**: $100,000 total
- 1st Place: $50,000
- 2nd Place: $25,000
- 3rd Place: $10,000
- 4th-6th Place: $5,000 each

## Project Structure

```
hull-tactical-market-prediction/
├── train.csv                 # Training data with historical market features
├── test.csv                  # Test data structure
├── kaggle_evaluation/        # Evaluation API
├── submission.py             # Main submission script
├── eda_analysis.py          # Exploratory data analysis
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Approach

### 1. Feature Engineering
- **Lag Features**: Create lagged versions of key features (1, 2, 5 days)
- **Rolling Statistics**: Calculate rolling means, std, min, max over multiple windows (5, 10, 20, 60 days)
- **Technical Indicators**: RSI-like indicators, moving average crossovers
- **Interaction Features**: Market × Volatility interactions
- **Feature Categories**:
  - M*: Market Dynamics/Technical features
  - E*: Macro Economic features
  - I*: Interest Rate features
  - P*: Price/Valuation features
  - V*: Volatility features
  - S*: Sentiment features
  - MOM*: Momentum features
  - D*: Dummy/Binary features

### 2. Model Architecture

**Ensemble Approach** combining multiple models:
- **LightGBM** (30% weight): Fast gradient boosting with leaf-wise growth
- **XGBoost** (30% weight): Robust gradient boosting with depth-wise growth
- **CatBoost** (20% weight): Handles categorical features well
- **Gradient Boosting** (10% weight): Scikit-learn's stable implementation
- **Ridge Regression** (10% weight): Linear baseline for stability

### 3. Position Sizing Strategy

Dynamic position sizing based on:
- **Predicted Returns**: Kelly-inspired sizing (conservative)
- **Volatility Adjustment**: Reduce exposure in high volatility regimes
- **Risk Management**: Constrain positions between 0% and 200%
- **Adaptive Learning**: Update volatility estimates with new data

### 4. Risk Management

- **Volatility Constraint**: Maximum 120% of market volatility
- **Position Limits**: 0% to 200% allocation (0x to 2x leverage)
- **Rolling Volatility**: 60-day lookback for volatility estimation
- **Conservative Sizing**: Prefer smaller positions in uncertain conditions

## Data Description

### Training Data (train.csv)
- **date_id**: Trading day identifier
- **Features**: 90+ market, economic, and technical features
- **forward_returns**: Next day S&P 500 returns
- **risk_free_rate**: Federal funds rate
- **market_forward_excess_returns**: Target variable (returns relative to expectations)

### Test Data (test.csv)
- Same features as training
- **is_scored**: Whether row is included in evaluation
- **lagged_forward_returns**: Previous day returns (1-day lag)
- **lagged_risk_free_rate**: Previous day risk-free rate
- **lagged_market_forward_excess_returns**: Previous day excess returns

## Evaluation Metric

Modified Sharpe Ratio that:
- Penalizes strategies with significantly more volatility than the market
- Penalizes strategies that fail to outperform market returns
- Rewards consistent excess returns with controlled risk

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Exploratory Data Analysis
```bash
python eda_analysis.py
```

This will:
- Analyze training data statistics
- Identify missing value patterns
- Calculate feature correlations
- Generate summary reports in `eda_output/`

### Train and Submit Model
```bash
python submission.py
```

This will:
- Load training data
- Engineer features
- Train ensemble models
- Run inference server for evaluation

### For Kaggle Submission
The `submission.py` script is designed to work with Kaggle's evaluation API:
1. Upload as a notebook to Kaggle
2. Ensure internet is disabled
3. Set runtime to CPU or GPU (max 8 hours)
4. Submit through the notebook interface

## Key Features

### 1. Robust Feature Engineering
- Handles missing values gracefully
- Creates temporal features (lags, rolling stats)
- Generates technical indicators
- Builds interaction features

### 2. Ensemble Learning
- Multiple model types for diversity
- Weighted averaging for stability
- Time series cross-validation
- Prevents overfitting through regularization

### 3. Adaptive Position Sizing
- Dynamic allocation based on predictions
- Volatility-aware risk management
- Conservative Kelly criterion
- Real-time volatility tracking

### 4. Production-Ready Code
- Modular design with clear separation of concerns
- Comprehensive error handling
- Efficient memory usage
- Compatible with Kaggle's evaluation API

## Strategy Rationale

### Why This Approach Challenges EMH

1. **Machine Learning Edge**: Modern ML can find non-linear patterns that traditional models miss
2. **Feature Engineering**: Combines multiple data sources in ways not typically exploited
3. **Ensemble Diversity**: Different model types capture different market regimes
4. **Adaptive Sizing**: Dynamically adjusts to changing market conditions
5. **Risk Management**: Sophisticated volatility control beyond simple buy-and-hold

### Expected Performance

- **Target Sharpe Ratio**: > 1.0 (after volatility adjustment)
- **Volatility Constraint**: ≤ 120% of market volatility
- **Win Rate**: Aim for > 52% directional accuracy
- **Risk-Adjusted Returns**: Outperform S&P 500 on risk-adjusted basis

## Potential Improvements

1. **Alternative Data**: Incorporate sentiment from news, social media
2. **Deep Learning**: LSTM/Transformer models for sequence modeling
3. **Regime Detection**: Explicit modeling of market regimes (bull/bear/sideways)
4. **Options Data**: Implied volatility and skew features
5. **Macro Factors**: More sophisticated economic indicators
6. **Portfolio Optimization**: Modern portfolio theory integration
7. **Transaction Costs**: Model realistic trading costs
8. **Ensemble Stacking**: Meta-learning on model predictions

## Competition Timeline

- **Start Date**: September 16, 2025
- **Entry Deadline**: December 8, 2025
- **Team Merger Deadline**: December 8, 2025
- **Final Submission**: December 15, 2025
- **Forecasting Phase**: December 15, 2025 - June 16, 2026
- **Competition End**: June 16, 2026

## Notes

- Public leaderboard scores during training phase are **not meaningful** (uses historical data)
- True evaluation happens during forecasting phase (real market data)
- Models run periodically against live market updates
- Focus on robust, generalizable strategies over overfitting to historical data

## References

- Efficient Market Hypothesis (Fama, 1970)
- Kelly Criterion for position sizing
- Time Series Cross-Validation
- Ensemble Learning Methods
- Modern Portfolio Theory

## License

This code is provided for the Hull Tactical Market Prediction competition on Kaggle.

## Author

Developed for the Hull Tactical Market Prediction competition.
