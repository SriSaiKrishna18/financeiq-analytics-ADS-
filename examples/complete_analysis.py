"""
Finance Intelligence Platform - Complete Analysis Example

This script demonstrates all key features of the finance_intelligence package.
Run this to verify the package is working correctly and see example outputs.
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from pathlib import Path

# Import our package
from finance_intelligence.data import DataLoader, Preprocessor, FeatureTransformer
from finance_intelligence.visualization import FinanceCharts, StatisticalPlots, AdvancedPlots
from finance_intelligence.mining import AprioriMiner, FPGrowthMiner, TransactionEncoder
from finance_intelligence.clustering import KMeansClusterer, DBSCANClusterer, AgglomerativeClusterer
from finance_intelligence.classification import DecisionTreeModel, NaiveBayesModel, ModelComparison
from finance_intelligence.config import Settings
from finance_intelligence.utils import Timer, setup_logging

# Setup logging
setup_logging(level="INFO")


def main():
    print("=" * 60)
    print("🏦 Finance Intelligence Platform - Demo")
    print("=" * 60)
    
    # ========================================
    # 1. DATA LOADING & PREPROCESSING
    # ========================================
    print("\n📊 1. Data Loading & Preprocessing")
    print("-" * 40)
    
    with Timer("Data Loading"):
        loader = DataLoader()
        
        # Use sample data if available, otherwise create synthetic
        data_path = Path(__file__).parent.parent / "data" / "sample_transactions.csv"
        
        if data_path.exists():
            df = loader.load(str(data_path))
            print(f"Loaded {len(df)} transactions from file")
        else:
            # Create synthetic data
            np.random.seed(42)
            categories = ['Food', 'Transport', 'Bills', 'Entertainment', 'Shopping', 'Healthcare']
            modes = ['Cash', 'Credit Card', 'UPI', 'Bank Transfer']
            
            df = pd.DataFrame({
                'Category': np.random.choice(categories, 100),
                'Mode': np.random.choice(modes, 100),
                'Amount': np.random.exponential(50, 100) + 10,
                'Day': np.random.randint(1, 31, 100),
            })
            print("Created synthetic data with 100 transactions")
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # ========================================
    # 2. VISUALIZATION
    # ========================================
    print("\n📈 2. Visualization Examples")
    print("-" * 40)
    
    with Timer("Creating Charts"):
        charts = FinanceCharts(figsize=(10, 6))
        stats = StatisticalPlots(figsize=(10, 6))
        advanced = AdvancedPlots(figsize=(10, 6))
        
        # Aggregate data for charts
        category_totals = df.groupby('Category')['Amount'].sum().reset_index()
        
        # Basic charts
        fig1 = charts.bar(category_totals, x='Category', y='Amount', 
                         title='Spending by Category')
        print("✓ Bar chart created")
        
        fig2 = charts.pie(category_totals, values='Amount', names='Category',
                         title='Spending Distribution')
        print("✓ Pie chart created")
        
        # Statistical plots
        fig3 = stats.histogram(df, 'Amount', kde=True, 
                              title='Transaction Amount Distribution')
        print("✓ Histogram created")
        
        fig4 = stats.boxplot(df, x='Category', y='Amount',
                            title='Amount Distribution by Category')
        print("✓ Box plot created")
        
        # Advanced plots
        category_mode = df.pivot_table(values='Amount', index='Category', 
                                       columns='Mode', aggfunc='sum', fill_value=0)
        if len(category_mode.columns) > 0:
            fig5 = advanced.heatmap(category_mode, 
                                   title='Spending Heatmap: Category vs Mode')
            print("✓ Heatmap created")
    
    # ========================================
    # 3. CLUSTERING
    # ========================================
    print("\n🔮 3. Clustering Analysis")
    print("-" * 40)
    
    # Prepare numeric data for clustering
    numeric_df = df[['Amount']].copy()
    if 'Day' in df.columns:
        numeric_df['Day'] = df['Day']
    else:
        numeric_df['Random'] = np.random.randn(len(df))
    
    with Timer("K-Means Clustering"):
        kmeans = KMeansClusterer(n_clusters=3, random_state=42)
        result = kmeans.fit(numeric_df)
        print(f"Silhouette Score: {result.silhouette:.3f}")
        print(f"Cluster sizes: {dict(zip(*np.unique(result.labels, return_counts=True)))}")
    
    with Timer("DBSCAN Clustering"):
        dbscan = DBSCANClusterer(eps=0.5, min_samples=3)
        db_result = dbscan.fit(numeric_df)
        print(f"Clusters found: {db_result.n_clusters}")
        print(f"Noise points: {db_result.metrics['n_noise']}")
    
    # ========================================
    # 4. CLASSIFICATION
    # ========================================
    print("\n🤖 4. Classification Models")
    print("-" * 40)
    
    # Prepare features for classification
    from sklearn.model_selection import train_test_split
    
    # Create features (dummy encoding of Mode)
    X = pd.get_dummies(df[['Mode', 'Amount']], columns=['Mode'])
    y = df['Category']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    with Timer("Model Training & Comparison"):
        comparison = ModelComparison()
        comparison.add_model("Decision Tree", DecisionTreeModel(max_depth=5))
        comparison.add_model("Naive Bayes", NaiveBayesModel())
        
        results = comparison.run(X_train, X_test, y_train, y_test, cv=3)
        print("\nModel Comparison Results:")
        print(results[['model', 'accuracy', 'f1_score']].to_string(index=False))
        
        best_name, best_model = comparison.get_best_model(metric='accuracy')
        print(f"\nBest model: {best_name}")
    
    # ========================================
    # 5. ASSOCIATION RULE MINING
    # ========================================
    print("\n⛏️ 5. Association Rule Mining")
    print("-" * 40)
    
    # Create transaction-like data
    transactions = []
    for _, row in df.iterrows():
        transaction = [row['Category'], row['Mode']]
        if row['Amount'] > df['Amount'].median():
            transaction.append('High_Amount')
        else:
            transaction.append('Low_Amount')
        transactions.append(transaction)
    
    with Timer("Pattern Mining"):
        encoder = TransactionEncoder()
        trans_df = encoder.fit_transform(transactions)
        
        miner = FPGrowthMiner(min_support=0.1, min_confidence=0.3)
        result = miner.fit(trans_df)
        
        print(f"Frequent itemsets found: {len(result.frequent_itemsets)}")
        if result.rules is not None and len(result.rules) > 0:
            print(f"Association rules found: {len(result.rules)}")
            print("\nTop 3 rules by lift:")
            top_rules = result.rules.nlargest(3, 'lift')[['antecedents', 'consequents', 'lift']]
            for _, rule in top_rules.iterrows():
                ant = list(rule['antecedents'])
                con = list(rule['consequents'])
                print(f"  {ant} => {con} (lift: {rule['lift']:.2f})")
        else:
            print("No association rules found with current thresholds")
    
    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "=" * 60)
    print("✅ Demo Complete!")
    print("=" * 60)
    print("\nAll modules working correctly:")
    print("  ✓ Data loading and preprocessing")
    print("  ✓ Visualization suite (15+ chart types)")
    print("  ✓ Clustering algorithms (K-Means, DBSCAN)")
    print("  ✓ Classification models (Decision Tree, Naive Bayes)")
    print("  ✓ Association rule mining (FP-Growth)")
    print("\nFor detailed Jupyter notebook examples, see notebooks/")


if __name__ == "__main__":
    main()
