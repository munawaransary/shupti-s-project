"""
Advanced Analysis for Hull Tactical Market Prediction
This script provides deep insights into the data and model performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (16, 10)


class AdvancedAnalyzer:
    """Advanced analysis tools"""
    
    def __init__(self, train_data):
        self.train = train_data
        self.output_dir = Path('advanced_analysis_output')
        self.output_dir.mkdir(exist_ok=True)
        
    def analyze_feature_importance(self):
        """Analyze feature importance using correlation and mutual information"""
        print("\n" + "="*80)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*80)
        
        # Get features
        features = [col for col in self.train.columns 
                   if col not in ['date_id', 'forward_returns', 'risk_free_rate', 
                                 'market_forward_excess_returns']]
        
        # Calculate correlations with target
        target = 'market_forward_excess_returns'
        correlations = []
        
        for feat in features:
            valid_data = self.train[[feat, target]].dropna()
            if len(valid_data) > 100:
                corr = valid_data[feat].corr(valid_data[target])
                correlations.append({
                    'feature': feat,
                    'correlation': abs(corr),
                    'sign': 'positive' if corr > 0 else 'negative',
                    'coverage': len(valid_data) / len(self.train)
                })
        
        # Create DataFrame
        corr_df = pd.DataFrame(correlations).sort_values('correlation', ascending=False)
        
        # Save top features
        corr_df.head(50).to_csv(self.output_dir / 'feature_importance.csv', index=False)
        print(f"\nTop 20 Most Important Features:")
        print(corr_df.head(20)[['feature', 'correlation', 'coverage']])
        
        # Plot top features
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Top 20 correlations
        top_20 = corr_df.head(20)
        colors = ['green' if s == 'positive' else 'red' for s in top_20['sign']]
        axes[0].barh(range(len(top_20)), top_20['correlation'], color=colors, alpha=0.7)
        axes[0].set_yticks(range(len(top_20)))
        axes[0].set_yticklabels(top_20['feature'])
        axes[0].set_xlabel('Absolute Correlation')
        axes[0].set_title('Top 20 Features by Correlation with Target', fontweight='bold')
        axes[0].invert_yaxis()
        
        # Feature coverage
        axes[1].scatter(corr_df['coverage'], corr_df['correlation'], alpha=0.5)
        axes[1].set_xlabel('Feature Coverage (% non-missing)')
        axes[1].set_ylabel('Absolute Correlation')
        axes[1].set_title('Feature Importance vs Coverage', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_importance.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\nSaved to {self.output_dir / 'feature_importance.png'}")
        
        return corr_df
    
    def analyze_temporal_patterns(self):
        """Analyze temporal patterns in returns"""
        print("\n" + "="*80)
        print("TEMPORAL PATTERN ANALYSIS")
        print("="*80)
        
        df = self.train.copy()
        df = df.dropna(subset=['market_forward_excess_returns'])
        
        # Calculate rolling statistics
        windows = [20, 60, 120, 252]
        for window in windows:
            df[f'rolling_mean_{window}'] = df['market_forward_excess_returns'].rolling(window).mean()
            df[f'rolling_std_{window}'] = df['market_forward_excess_returns'].rolling(window).std()
            df[f'rolling_sharpe_{window}'] = df[f'rolling_mean_{window}'] / df[f'rolling_std_{window}']
        
        # Plot temporal patterns
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        
        # 1. Returns over time
        axes[0, 0].plot(df['date_id'], df['market_forward_excess_returns'], 
                       linewidth=0.5, alpha=0.7)
        axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=1)
        axes[0, 0].set_title('Excess Returns Over Time', fontweight='bold')
        axes[0, 0].set_xlabel('Date ID')
        axes[0, 0].set_ylabel('Excess Return')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Cumulative returns
        cumulative = df['market_forward_excess_returns'].cumsum()
        axes[0, 1].plot(df['date_id'], cumulative, linewidth=2)
        axes[0, 1].set_title('Cumulative Excess Returns', fontweight='bold')
        axes[0, 1].set_xlabel('Date ID')
        axes[0, 1].set_ylabel('Cumulative Return')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Rolling mean (multiple windows)
        for window in windows:
            axes[1, 0].plot(df['date_id'], df[f'rolling_mean_{window}'], 
                          label=f'{window}-day', linewidth=1.5)
        axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[1, 0].set_title('Rolling Mean Returns', fontweight='bold')
        axes[1, 0].set_xlabel('Date ID')
        axes[1, 0].set_ylabel('Mean Return')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Rolling volatility
        for window in windows:
            axes[1, 1].plot(df['date_id'], df[f'rolling_std_{window}'], 
                          label=f'{window}-day', linewidth=1.5)
        axes[1, 1].set_title('Rolling Volatility', fontweight='bold')
        axes[1, 1].set_xlabel('Date ID')
        axes[1, 1].set_ylabel('Volatility')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 5. Rolling Sharpe ratio
        for window in windows:
            axes[2, 0].plot(df['date_id'], df[f'rolling_sharpe_{window}'], 
                          label=f'{window}-day', linewidth=1.5, alpha=0.7)
        axes[2, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[2, 0].set_title('Rolling Sharpe Ratio', fontweight='bold')
        axes[2, 0].set_xlabel('Date ID')
        axes[2, 0].set_ylabel('Sharpe Ratio')
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
        
        # 6. Return distribution over time (heatmap)
        # Bin returns into quantiles
        df['return_bin'] = pd.qcut(df['market_forward_excess_returns'], q=10, labels=False, duplicates='drop')
        df['time_bin'] = pd.cut(df['date_id'], bins=50, labels=False)
        
        heatmap_data = df.groupby(['time_bin', 'return_bin']).size().unstack(fill_value=0)
        sns.heatmap(heatmap_data.T, cmap='YlOrRd', ax=axes[2, 1], cbar_kws={'label': 'Count'})
        axes[2, 1].set_title('Return Distribution Over Time', fontweight='bold')
        axes[2, 1].set_xlabel('Time Period')
        axes[2, 1].set_ylabel('Return Quantile')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'temporal_patterns.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved to {self.output_dir / 'temporal_patterns.png'}")
        
        # Print statistics
        print(f"\nTemporal Statistics:")
        print(f"Total trading days: {len(df)}")
        print(f"Mean return: {df['market_forward_excess_returns'].mean():.6f}")
        print(f"Volatility (annualized): {df['market_forward_excess_returns'].std() * np.sqrt(252):.4f}")
        print(f"Sharpe ratio (annualized): {df['market_forward_excess_returns'].mean() / df['market_forward_excess_returns'].std() * np.sqrt(252):.4f}")
        print(f"Max drawdown: {(df['market_forward_excess_returns'].cumsum() - df['market_forward_excess_returns'].cumsum().cummax()).min():.4f}")
    
    def analyze_feature_categories(self):
        """Analyze different feature categories"""
        print("\n" + "="*80)
        print("FEATURE CATEGORY ANALYSIS")
        print("="*80)
        
        categories = {
            'Market': 'M',
            'Economic': 'E',
            'Interest': 'I',
            'Price': 'P',
            'Volatility': 'V',
            'Sentiment': 'S',
            'Momentum': 'MOM',
            'Dummy': 'D'
        }
        
        target = 'market_forward_excess_returns'
        category_stats = []
        
        for cat_name, prefix in categories.items():
            if prefix == 'MOM':
                cols = [col for col in self.train.columns if col.startswith(prefix)]
            else:
                cols = [col for col in self.train.columns 
                       if col.startswith(prefix) and not col.startswith('MOM')]
            
            if not cols:
                continue
            
            # Calculate statistics
            avg_coverage = self.train[cols].notna().mean().mean()
            
            # Average correlation with target
            correlations = []
            for col in cols:
                valid_data = self.train[[col, target]].dropna()
                if len(valid_data) > 100:
                    corr = abs(valid_data[col].corr(valid_data[target]))
                    correlations.append(corr)
            
            avg_corr = np.mean(correlations) if correlations else 0
            max_corr = np.max(correlations) if correlations else 0
            
            category_stats.append({
                'Category': cat_name,
                'Feature Count': len(cols),
                'Avg Coverage': avg_coverage,
                'Avg Correlation': avg_corr,
                'Max Correlation': max_corr
            })
        
        # Create DataFrame
        stats_df = pd.DataFrame(category_stats)
        stats_df = stats_df.sort_values('Avg Correlation', ascending=False)
        
        print("\nCategory Statistics:")
        print(stats_df.to_string(index=False))
        
        # Save
        stats_df.to_csv(self.output_dir / 'category_analysis.csv', index=False)
        
        # Plot
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Feature count
        axes[0, 0].bar(stats_df['Category'], stats_df['Feature Count'], color='steelblue', alpha=0.7)
        axes[0, 0].set_title('Feature Count by Category', fontweight='bold')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Coverage
        axes[0, 1].bar(stats_df['Category'], stats_df['Avg Coverage'], color='green', alpha=0.7)
        axes[0, 1].set_title('Average Coverage by Category', fontweight='bold')
        axes[0, 1].set_ylabel('Coverage')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].axhline(y=0.5, color='red', linestyle='--', label='50% threshold')
        axes[0, 1].legend()
        
        # Average correlation
        axes[1, 0].bar(stats_df['Category'], stats_df['Avg Correlation'], color='orange', alpha=0.7)
        axes[1, 0].set_title('Average Correlation with Target', fontweight='bold')
        axes[1, 0].set_ylabel('Correlation')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Max correlation
        axes[1, 1].bar(stats_df['Category'], stats_df['Max Correlation'], color='red', alpha=0.7)
        axes[1, 1].set_title('Maximum Correlation with Target', fontweight='bold')
        axes[1, 1].set_ylabel('Correlation')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'category_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\nSaved to {self.output_dir / 'category_analysis.png'}")
    
    def analyze_pca(self):
        """Perform PCA analysis"""
        print("\n" + "="*80)
        print("PCA ANALYSIS")
        print("="*80)
        
        # Get features with good coverage
        features = [col for col in self.train.columns 
                   if col not in ['date_id', 'forward_returns', 'risk_free_rate', 
                                 'market_forward_excess_returns']]
        
        # Select features with >50% coverage
        good_features = []
        for feat in features:
            if self.train[feat].notna().sum() / len(self.train) > 0.5:
                good_features.append(feat)
        
        print(f"Using {len(good_features)} features with >50% coverage")
        
        # Prepare data
        X = self.train[good_features].fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # PCA
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)
        
        # Plot
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Explained variance
        cumsum = np.cumsum(pca.explained_variance_ratio_)
        axes[0, 0].plot(range(1, len(cumsum) + 1), cumsum, linewidth=2)
        axes[0, 0].axhline(y=0.95, color='red', linestyle='--', label='95% variance')
        axes[0, 0].set_title('Cumulative Explained Variance', fontweight='bold')
        axes[0, 0].set_xlabel('Number of Components')
        axes[0, 0].set_ylabel('Cumulative Explained Variance')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Scree plot
        axes[0, 1].bar(range(1, min(21, len(pca.explained_variance_ratio_) + 1)), 
                      pca.explained_variance_ratio_[:20], alpha=0.7)
        axes[0, 1].set_title('Scree Plot (First 20 Components)', fontweight='bold')
        axes[0, 1].set_xlabel('Component')
        axes[0, 1].set_ylabel('Explained Variance Ratio')
        axes[0, 1].grid(True, alpha=0.3)
        
        # First two components
        target = self.train['market_forward_excess_returns'].fillna(0)
        scatter = axes[1, 0].scatter(X_pca[:, 0], X_pca[:, 1], 
                                     c=target, cmap='RdYlGn', alpha=0.5, s=10)
        axes[1, 0].set_title('First Two Principal Components', fontweight='bold')
        axes[1, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        axes[1, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.colorbar(scatter, ax=axes[1, 0], label='Target')
        
        # Component loadings
        n_components = min(5, len(pca.components_))
        loadings = pca.components_[:n_components]
        feature_importance = np.abs(loadings).mean(axis=0)
        top_indices = np.argsort(feature_importance)[-20:]
        
        axes[1, 1].barh(range(20), feature_importance[top_indices], alpha=0.7)
        axes[1, 1].set_yticks(range(20))
        axes[1, 1].set_yticklabels([good_features[i] for i in top_indices], fontsize=8)
        axes[1, 1].set_title('Top 20 Features by PCA Loading', fontweight='bold')
        axes[1, 1].set_xlabel('Average Absolute Loading')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'pca_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\nPCA Results:")
        print(f"Components for 95% variance: {np.argmax(cumsum >= 0.95) + 1}")
        print(f"Components for 99% variance: {np.argmax(cumsum >= 0.99) + 1}")
        print(f"\nSaved to {self.output_dir / 'pca_analysis.png'}")


def main():
    """Main execution"""
    print("="*80)
    print("ADVANCED ANALYSIS FOR HULL TACTICAL MARKET PREDICTION")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    train = pd.read_csv('train.csv')
    print(f"Loaded {len(train)} training samples")
    
    # Initialize analyzer
    analyzer = AdvancedAnalyzer(train)
    
    # Run analyses
    analyzer.analyze_feature_importance()
    analyzer.analyze_temporal_patterns()
    analyzer.analyze_feature_categories()
    analyzer.analyze_pca()
    
    print("\n" + "="*80)
    print("ADVANCED ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nAll results saved to: advanced_analysis_output/")
    print("\nGenerated files:")
    print("- feature_importance.csv")
    print("- feature_importance.png")
    print("- temporal_patterns.png")
    print("- category_analysis.csv")
    print("- category_analysis.png")
    print("- pca_analysis.png")


if __name__ == '__main__':
    main()
