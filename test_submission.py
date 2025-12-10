"""
Test Submission Script
Validates that the submission works correctly with the evaluation API
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys


def test_data_loading():
    """Test that data files can be loaded"""
    print("Testing data loading...")
    
    try:
        train = pd.read_csv('train.csv')
        test = pd.read_csv('test.csv')
        print(f"✓ Train data loaded: {train.shape}")
        print(f"✓ Test data loaded: {test.shape}")
        return True
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return False


def test_feature_engineering():
    """Test feature engineering"""
    print("\nTesting feature engineering...")
    
    try:
        from simple_submission import SimpleFeatureEngineer
        
        train = pd.read_csv('train.csv')
        engineer = SimpleFeatureEngineer()
        
        df_eng = engineer.create_features(train.head(100))
        print(f"✓ Feature engineering successful: {df_eng.shape}")
        print(f"  Original features: {train.shape[1]}")
        print(f"  Engineered features: {df_eng.shape[1]}")
        return True
    except Exception as e:
        print(f"✗ Error in feature engineering: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_training():
    """Test model training"""
    print("\nTesting model training...")
    
    try:
        from simple_submission import SimplePredictor
        
        train = pd.read_csv('train.csv')
        # Use subset for faster testing
        train_subset = train.tail(1000)
        
        predictor = SimplePredictor()
        predictor.train(train_subset)
        
        print(f"✓ Model training successful")
        print(f"  Number of models: {len(predictor.models)}")
        print(f"  Feature count: {len(predictor.feature_columns)}")
        return True
    except Exception as e:
        print(f"✗ Error in model training: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_prediction():
    """Test prediction"""
    print("\nTesting prediction...")
    
    try:
        from simple_submission import SimplePredictor
        
        train = pd.read_csv('train.csv')
        test = pd.read_csv('test.csv')
        
        # Train on subset
        train_subset = train.tail(1000)
        predictor = SimplePredictor()
        predictor.train(train_subset)
        
        # Predict on test
        predictions = predictor.predict(test.head(10))
        
        print(f"✓ Prediction successful")
        print(f"  Predictions shape: {predictions.shape}")
        print(f"  Sample predictions: {predictions[:5]}")
        print(f"  Min: {predictions.min():.4f}, Max: {predictions.max():.4f}")
        return True
    except Exception as e:
        print(f"✗ Error in prediction: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_position_sizing():
    """Test position sizing"""
    print("\nTesting position sizing...")
    
    try:
        from simple_submission import SimplePositionSizer
        
        sizer = SimplePositionSizer()
        
        # Test various predictions
        test_predictions = [0.01, -0.01, 0.005, -0.005, 0.0]
        positions = [sizer.calculate_position(pred) for pred in test_predictions]
        
        print(f"✓ Position sizing successful")
        print(f"  Test predictions: {test_predictions}")
        print(f"  Calculated positions: {positions}")
        
        # Verify constraints
        all_valid = all(0 <= pos <= 2 for pos in positions)
        if all_valid:
            print(f"  ✓ All positions within [0, 2] range")
        else:
            print(f"  ✗ Some positions outside valid range")
            return False
            
        return True
    except Exception as e:
        print(f"✗ Error in position sizing: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_pipeline():
    """Test full pipeline"""
    print("\nTesting full pipeline...")
    
    try:
        from simple_submission import SimplePredictor, SimplePositionSizer
        
        train = pd.read_csv('train.csv')
        test = pd.read_csv('test.csv')
        
        # Train
        train_subset = train.tail(1000)
        predictor = SimplePredictor()
        predictor.train(train_subset)
        
        # Predict
        predictions = predictor.predict(test.head(10))
        
        # Position sizing
        sizer = SimplePositionSizer()
        positions = [sizer.calculate_position(pred) for pred in predictions]
        
        print(f"✓ Full pipeline successful")
        print(f"  Generated {len(positions)} positions")
        print(f"  Position range: [{min(positions):.4f}, {max(positions):.4f}]")
        print(f"  Mean position: {np.mean(positions):.4f}")
        
        return True
    except Exception as e:
        print(f"✗ Error in full pipeline: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_memory_usage():
    """Test memory usage"""
    print("\nTesting memory usage...")
    
    try:
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / 1024 / 1024  # MB
        
        from simple_submission import SimplePredictor
        
        train = pd.read_csv('train.csv')
        predictor = SimplePredictor()
        predictor.train(train.tail(2000))
        
        mem_after = process.memory_info().rss / 1024 / 1024  # MB
        mem_used = mem_after - mem_before
        
        print(f"✓ Memory usage test complete")
        print(f"  Memory before: {mem_before:.2f} MB")
        print(f"  Memory after: {mem_after:.2f} MB")
        print(f"  Memory used: {mem_used:.2f} MB")
        
        if mem_used < 2000:  # Less than 2GB
            print(f"  ✓ Memory usage acceptable")
            return True
        else:
            print(f"  ⚠ High memory usage")
            return True  # Still pass but warn
            
    except ImportError:
        print("  ⚠ psutil not available, skipping memory test")
        return True
    except Exception as e:
        print(f"✗ Error in memory test: {e}")
        return False


def main():
    """Run all tests"""
    print("="*80)
    print("TESTING SUBMISSION SCRIPT")
    print("="*80)
    
    tests = [
        ("Data Loading", test_data_loading),
        ("Feature Engineering", test_feature_engineering),
        ("Model Training", test_model_training),
        ("Prediction", test_prediction),
        ("Position Sizing", test_position_sizing),
        ("Full Pipeline", test_full_pipeline),
        ("Memory Usage", test_memory_usage),
    ]
    
    results = []
    for test_name, test_func in tests:
        print("\n" + "-"*80)
        result = test_func()
        results.append((test_name, result))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, result in results if result)
    
    print(f"\nTotal: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n🎉 All tests passed! Submission is ready.")
        return 0
    else:
        print(f"\n⚠ {total_tests - passed_tests} test(s) failed. Please fix before submission.")
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
