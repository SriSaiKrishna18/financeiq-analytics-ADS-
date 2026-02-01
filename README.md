# 🏦 Finance Intelligence Platform

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **Production-grade Personal Finance Analytics Platform** with advanced data visualization, association rule mining, and machine learning capabilities.

---

## ✨ Features

### 📊 Data Processing & Analysis
- **Robust Data Loading** - Support for CSV, Excel, JSON, Parquet with automatic type detection
- **Advanced Preprocessing** - Z-score, Min-Max, Decimal, and Robust normalization
- **Feature Engineering** - Aggregations, interactions, binning, and PCA dimensionality reduction
- **Missing Value Handling** - Multiple imputation strategies

### 📈 Visualization Suite (15+ Chart Types)
| Basic Charts | Statistical Plots | Advanced Visualizations |
|--------------|-------------------|------------------------|
| Bar Chart | Histogram | Radar Chart |
| Pie Chart | Box Plot | Pareto Chart |
| Scatter Plot | Violin Plot | Heatmap |
| Line Chart | Density (KDE) | Area Chart |
| Doughnut | Rug Plot | Stem Plot |
| | Swarm Plot | |

### ⛏️ Association Rule Mining
- **Apriori Algorithm** with multiple optimized variants:
  - Standard Apriori
  - Hash-based Apriori
  - Vertical Format Apriori
  - Dynamic Itemset Counting (DIC)
- **FP-Growth** for efficient pattern mining
- **Pattern Analysis** with conviction, leverage, and lift metrics

### 🔮 Clustering Algorithms
| Partitioning | Hierarchical | Density-Based |
|--------------|--------------|---------------|
| K-Means | Agglomerative (AGNES) | DBSCAN |
| K-Medoids | Divisive (DIANA) | |

- Elbow method visualization
- Silhouette analysis
- Dendrogram plotting
- Cluster profiling

### 🤖 Classification Models
- **Decision Tree** with tree visualization and feature importance
- **Naive Bayes** classifier
- **Model Comparison** framework
- **Evaluation** with confusion matrix and ROC curves

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/SriSaiKrishna18/financeiq-analytics-ADS-.git
cd financeiq-analytics-ADS-

# Install dependencies
pip install -r requirements.txt

# Or install as a package
pip install -e .
```

### Basic Usage

```python
from finance_intelligence.data import DataLoader, Preprocessor
from finance_intelligence.visualization import FinanceCharts
from finance_intelligence.mining import AprioriMiner
from finance_intelligence.clustering import KMeansClusterer

# Load and preprocess data
loader = DataLoader()
df = loader.load("data/sample_transactions.csv")
print(loader.get_summary())

# Visualize spending patterns
charts = FinanceCharts()
fig = charts.bar(df, x='Category', y='Amount', title='Spending by Category')
fig = charts.pie(df, values='Amount', names='Category', top_n=7)

# Cluster transactions
clusterer = KMeansClusterer(n_clusters=5)
result = clusterer.fit(df)
clusterer.plot_elbow(df, k_range=range(2, 11))
clusterer.plot_clusters(df)
```

---

## 📁 Project Structure

```
financeiq-analytics-ADS-/
├── 📄 README.md
├── 📄 pyproject.toml          # Modern Python packaging
├── 📄 requirements.txt
├── 📄 LICENSE
│
├── 📂 src/finance_intelligence/
│   ├── 📂 config/             # Configuration management
│   │   └── settings.py        # Centralized settings with dataclasses
│   │
│   ├── 📂 data/               # Data processing
│   │   ├── loader.py          # Multi-format data loading
│   │   ├── preprocessor.py    # Normalization & encoding
│   │   └── transformer.py     # Feature engineering
│   │
│   ├── 📂 visualization/      # Chart generation
│   │   ├── charts.py          # Basic charts (bar, pie, scatter)
│   │   ├── statistical.py     # Statistical plots (box, violin)
│   │   └── advanced.py        # Advanced (radar, pareto, heatmap)
│   │
│   ├── 📂 mining/             # Association rule mining
│   │   ├── apriori.py         # Apriori + variants
│   │   ├── fpgrowth.py        # FP-Growth algorithm
│   │   └── patterns.py        # Pattern analysis utilities
│   │
│   ├── 📂 clustering/         # Clustering algorithms
│   │   ├── partitioning.py    # K-Means, K-Medoids
│   │   ├── hierarchical.py    # Agglomerative, Divisive
│   │   └── density.py         # DBSCAN
│   │
│   ├── 📂 classification/     # ML classifiers
│   │   ├── models.py          # Decision Tree, Naive Bayes
│   │   └── evaluation.py      # Metrics & visualization
│   │
│   └── 📂 utils/              # Utilities
│       ├── logging.py         # Logging configuration
│       └── benchmarks.py      # Performance timing
│
├── 📂 data/                   # Sample datasets
│   └── sample_transactions.csv
│
└── 📂 tests/                  # Unit tests
```

---

## 📊 Algorithm Complexity Analysis

| Algorithm | Time Complexity | Space Complexity |
|-----------|----------------|------------------|
| Apriori | O(2^n × m) | O(2^n) |
| FP-Growth | O(n × m) | O(n × m) |
| K-Means | O(n × k × i × d) | O(n × d + k × d) |
| DBSCAN | O(n²) or O(n log n)* | O(n) |
| Agglomerative | O(n³) or O(n² log n) | O(n²) |
| Decision Tree | O(n × m × log n) | O(n) |

*With spatial indexing

---

## 🛠️ Configuration

```python
from finance_intelligence.config import Settings, MiningConfig, ClusteringConfig

# Custom configuration
settings = Settings(
    mining=MiningConfig(min_support=0.05, min_confidence=0.7),
    clustering=ClusteringConfig(n_clusters=7, random_state=42)
)

# Or from environment variables
# export FI_MIN_SUPPORT=0.05
# export FI_N_CLUSTERS=7
settings = Settings.from_env()
```

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=finance_intelligence --cov-report=html
```

---

## 📚 API Documentation

### DataLoader
```python
loader = DataLoader()
df = loader.load("file.csv")           # Load data
loader.validate(required_columns=['Amount'])  # Validate
loader.get_summary()                   # Get statistics
```

### Visualization
```python
from finance_intelligence.visualization import FinanceCharts, StatisticalPlots

charts = FinanceCharts(figsize=(12, 8))
charts.bar(df, x='Category', y='Amount')
charts.scatter(df, x='Date', y='Amount', hue='Category')
charts.save(fig, 'output.png')

stats = StatisticalPlots()
stats.histogram(df, 'Amount', kde=True)
stats.boxplot(df, x='Category', y='Amount')
stats.violin(df, x='Mode', y='Amount')
```

### Mining
```python
from finance_intelligence.mining import AprioriMiner, FPGrowthMiner

miner = AprioriMiner(min_support=0.01, min_confidence=0.5)
result = miner.fit(transaction_df)
print(miner.get_top_rules(n=10, sort_by='lift'))
```

### Clustering
```python
from finance_intelligence.clustering import KMeansClusterer, DBSCANClusterer

kmeans = KMeansClusterer(n_clusters=5)
result = kmeans.fit(df)
kmeans.plot_elbow(df)
kmeans.plot_clusters(df)
print(kmeans.get_cluster_profile(df))
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Sri Sai Krishna**

- GitHub: [@SriSaiKrishna18](https://github.com/SriSaiKrishna18)

---

## 🌟 Acknowledgments

- Built with [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/)
- Association rule mining powered by [mlxtend](http://rasbt.github.io/mlxtend/)

---

<p align="center">
  <sub>⭐ Star this repo if you find it helpful!</sub>
</p>
