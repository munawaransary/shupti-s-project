# Command Reference Guide

Quick reference for all commands and scripts in this project.

## 🚀 Setup Commands

### Initial Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Or use automated setup
./setup.sh
```

### Virtual Environment (Optional)
```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📊 Analysis Commands

### Exploratory Data Analysis
```bash
# Basic EDA
python eda_analysis.py

# Output: eda_output/
# - top_features_correlation.csv
# - missing_values_summary.csv
# - feature_statistics.csv
```

### Advanced Analysis
```bash
# Deep feature and temporal analysis
python advanced_analysis.py

# Output: advanced_analysis_output/
# - feature_importance.png
# - temporal_patterns.png
# - category_analysis.png
# - pca_analysis.png
```

### Backtesting
```bash
# Run strategy backtest
python backtest.py

# Output: backtest_results.png
# Console: Performance metrics
```

## ✅ Testing Commands

### Run All Tests
```bash
# Comprehensive test suite
python test_submission.py

# Tests:
# - Data loading
# - Feature engineering
# - Model training
# - Prediction
# - Position sizing
# - Full pipeline
# - Memory usage
```

### Individual Test Sections
```python
# In Python REPL or script
from test_submission import *

# Run specific tests
test_data_loading()
test_feature_engineering()
test_model_training()
test_prediction()
test_position_sizing()
test_full_pipeline()
test_memory_usage()
```

## 🎯 Submission Commands

### Test Submission Locally
```bash
# Simple submission (recommended)
python simple_submission.py

# Full submission (advanced)
python submission.py

# Kaggle notebook format
python kaggle_notebook.py
```

### Validate Before Upload
```bash
# Run full validation
python test_submission.py

# Check specific aspects
python -c "from test_submission import test_prediction; test_prediction()"
```

## 🔍 Data Exploration Commands

### Quick Data Check
```bash
# View data shape
python -c "import pandas as pd; df = pd.read_csv('train.csv'); print(f'Shape: {df.shape}')"

# Check missing values
python -c "import pandas as pd; df = pd.read_csv('train.csv'); print(df.isnull().sum().sum())"

# View column names
python -c "import pandas as pd; df = pd.read_csv('train.csv'); print(df.columns.tolist())"

# Basic statistics
python -c "import pandas as pd; df = pd.read_csv('train.csv'); print(df['market_forward_excess_returns'].describe())"
```

### Interactive Exploration
```python
# Start Python REPL
python

# Load and explore
import pandas as pd
import numpy as np

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Explore
print(train.head())
print(train.info())
print(train.describe())
```

## 🛠️ Development Commands

### Create Custom Features
```python
# Edit simple_submission.py
# Modify SimpleFeatureEngineer.create_features()

# Test changes
python test_submission.py
```

### Tune Hyperparameters
```python
# Edit model parameters in simple_submission.py
# Example: Change n_estimators, learning_rate, max_depth

# Test performance
python backtest.py
```

### Add New Models
```python
# Edit SimplePredictor.train() in simple_submission.py
# Add new model to ensemble

# Validate
python test_submission.py
python backtest.py
```

## 📈 Performance Analysis Commands

### Calculate Metrics
```python
# In Python
import pandas as pd
import numpy as np

train = pd.read_csv('train.csv')
returns = train['market_forward_excess_returns'].dropna()

# Sharpe ratio
sharpe = returns.mean() / returns.std() * np.sqrt(252)
print(f"Sharpe Ratio: {sharpe:.4f}")

# Volatility
vol = returns.std() * np.sqrt(252)
print(f"Volatility: {vol:.4f}")

# Max drawdown
cumulative = returns.cumsum()
drawdown = (cumulative - cumulative.cummax()).min()
print(f"Max Drawdown: {drawdown:.4f}")
```

### Compare Strategies
```bash
# Run backtest with different configurations
python backtest.py > results_baseline.txt

# Modify parameters in simple_submission.py
# Run again
python backtest.py > results_modified.txt

# Compare
diff results_baseline.txt results_modified.txt
```

## 🔧 Debugging Commands

### Check Imports
```python
python -c "import sklearn; print('sklearn:', sklearn.__version__)"
python -c "import pandas; print('pandas:', pandas.__version__)"
python -c "import numpy; print('numpy:', numpy.__version__)"
```

### Memory Profiling
```python
# Install memory_profiler
pip install memory_profiler

# Profile script
python -m memory_profiler simple_submission.py
```

### Time Profiling
```bash
# Time execution
time python simple_submission.py

# Detailed profiling
python -m cProfile -o profile.stats simple_submission.py
python -c "import pstats; p = pstats.Stats('profile.stats'); p.sort_stats('cumulative').print_stats(20)"
```

## 📦 Package Management Commands

### List Installed Packages
```bash
pip list
pip freeze
```

### Update Packages
```bash
# Update all packages
pip install --upgrade -r requirements.txt

# Update specific package
pip install --upgrade scikit-learn
```

### Check Package Versions
```bash
pip show scikit-learn
pip show pandas
pip show numpy
```

## 🧹 Cleanup Commands

### Remove Output Files
```bash
# Remove analysis outputs
rm -rf eda_output/
rm -rf advanced_analysis_output/
rm -f backtest_results.png

# Remove Python cache
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type f -name "*.pyc" -delete
```

### Reset Environment
```bash
# Deactivate virtual environment
deactivate

# Remove virtual environment
rm -rf venv/

# Clean all outputs
rm -rf eda_output/ advanced_analysis_output/
rm -f backtest_results.png
```

## 📊 Visualization Commands

### Generate All Plots
```bash
# EDA plots (if implemented)
python eda_analysis.py

# Advanced analysis plots
python advanced_analysis.py

# Backtest plots
python backtest.py
```

### View Plots
```bash
# Linux
xdg-open backtest_results.png
xdg-open advanced_analysis_output/feature_importance.png

# Mac
open backtest_results.png

# Windows
start backtest_results.png
```

## 🔄 Git Commands (If Using Version Control)

### Initialize Repository
```bash
git init
git add .
git commit -m "Initial commit: Hull Tactical Market Prediction"
```

### Track Changes
```bash
# Check status
git status

# Add changes
git add simple_submission.py
git commit -m "Updated feature engineering"

# View history
git log --oneline
```

### Create Branches
```bash
# Create feature branch
git checkout -b feature/new-model

# Switch back to main
git checkout main

# Merge changes
git merge feature/new-model
```

## 🚀 Kaggle Submission Workflow

### Complete Workflow
```bash
# 1. Test locally
python test_submission.py

# 2. Run backtest
python backtest.py

# 3. Review results
cat backtest_results.txt  # if saved

# 4. Prepare submission file
# Copy simple_submission.py content

# 5. Upload to Kaggle
# - Create new notebook
# - Paste code
# - Set: Internet=Disabled
# - Submit
```

## 📝 Documentation Commands

### View Documentation
```bash
# Quick start
cat QUICKSTART.md

# Full README
cat README.md

# Project summary
cat PROJECT_SUMMARY.md

# This command reference
cat COMMANDS.md
```

### Search Documentation
```bash
# Find specific topic
grep -r "feature engineering" *.md

# Find in code
grep -r "def create_features" *.py
```

## 🎯 Quick Commands Summary

```bash
# Setup
pip install -r requirements.txt

# Test
python test_submission.py

# Analyze
python eda_analysis.py
python advanced_analysis.py

# Backtest
python backtest.py

# Submit
# Upload simple_submission.py to Kaggle
```

## 💡 Useful One-Liners

```bash
# Count lines of code
find . -name "*.py" -exec wc -l {} + | tail -1

# Find TODO comments
grep -rn "TODO" *.py

# Check file sizes
du -sh *

# List all Python files
find . -name "*.py" -type f

# Check Python version
python --version

# Quick data summary
python -c "import pandas as pd; print(pd.read_csv('train.csv').info())"

# Count features
python -c "import pandas as pd; print(len(pd.read_csv('train.csv').columns))"

# Check for NaN in target
python -c "import pandas as pd; df = pd.read_csv('train.csv'); print(f'NaN in target: {df[\"market_forward_excess_returns\"].isna().sum()}')"
```

## 🔍 Troubleshooting Commands

### Check Dependencies
```bash
# Verify all imports work
python -c "from simple_submission import *; print('All imports successful')"
```

### Test Individual Components
```python
# Test feature engineering
python -c "from simple_submission import SimpleFeatureEngineer; import pandas as pd; df = pd.read_csv('train.csv'); eng = SimpleFeatureEngineer(); result = eng.create_features(df.head(100)); print(f'Features created: {result.shape}')"

# Test model training
python -c "from simple_submission import SimplePredictor; import pandas as pd; df = pd.read_csv('train.csv'); pred = SimplePredictor(); pred.train(df.tail(500)); print('Model trained successfully')"
```

### Check System Resources
```bash
# Check available memory
free -h  # Linux
vm_stat  # Mac

# Check CPU
nproc  # Linux
sysctl -n hw.ncpu  # Mac

# Check disk space
df -h
```

## 📚 Help Commands

```bash
# Python help
python --help

# Package help
pip --help

# Script help (if implemented)
python simple_submission.py --help
```

---

**Quick Reference Card**

| Task | Command |
|------|---------|
| Setup | `pip install -r requirements.txt` |
| Test | `python test_submission.py` |
| Analyze | `python eda_analysis.py` |
| Backtest | `python backtest.py` |
| Submit | Upload `simple_submission.py` to Kaggle |

---

*For more information, see:*
- **QUICKSTART.md** - Getting started guide
- **README.md** - Comprehensive documentation
- **INDEX.md** - Complete file index
