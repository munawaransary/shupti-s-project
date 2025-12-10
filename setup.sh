#!/bin/bash

# Setup script for Hull Tactical Market Prediction
# This script sets up the environment and validates the installation

echo "========================================================================"
echo "Hull Tactical Market Prediction - Setup Script"
echo "========================================================================"
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

if ! command -v python &> /dev/null; then
    echo "❌ Python is not installed. Please install Python 3.8 or higher."
    exit 1
fi

echo "✓ Python is installed"
echo ""

# Create virtual environment (optional)
read -p "Do you want to create a virtual environment? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Creating virtual environment..."
    python -m venv venv
    
    # Activate virtual environment
    if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
        source venv/Scripts/activate
    else
        source venv/bin/activate
    fi
    
    echo "✓ Virtual environment created and activated"
    echo ""
fi

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ Dependencies installed successfully"
else
    echo "❌ Failed to install dependencies"
    exit 1
fi
echo ""

# Verify data files exist
echo "Checking data files..."
if [ -f "train.csv" ]; then
    echo "✓ train.csv found"
else
    echo "⚠ train.csv not found - please download from Kaggle"
fi

if [ -f "test.csv" ]; then
    echo "✓ test.csv found"
else
    echo "⚠ test.csv not found - please download from Kaggle"
fi
echo ""

# Create output directories
echo "Creating output directories..."
mkdir -p eda_output
mkdir -p backtest_output
echo "✓ Output directories created"
echo ""

# Run tests
echo "Running validation tests..."
python test_submission.py

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================================================"
    echo "✓ Setup Complete!"
    echo "========================================================================"
    echo ""
    echo "Next steps:"
    echo "1. Run EDA: python eda_analysis.py"
    echo "2. Run backtest: python backtest.py"
    echo "3. Submit to Kaggle: Upload simple_submission.py or kaggle_notebook.py"
    echo ""
    echo "For more information, see:"
    echo "- README.md for comprehensive documentation"
    echo "- QUICKSTART.md for quick start guide"
    echo "- PROJECT_SUMMARY.md for project overview"
    echo ""
else
    echo ""
    echo "========================================================================"
    echo "⚠ Setup completed with warnings"
    echo "========================================================================"
    echo ""
    echo "Some tests failed. Please review the output above."
    echo "You may still be able to proceed, but some features might not work."
    echo ""
fi
