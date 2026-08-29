# Customer Segmentation with K-Means and PCA

A comprehensive Python program for customer segmentation using RFM (Recency, Frequency, Monetary) analysis, K-Means clustering, and Principal Component Analysis (PCA) for visualization.

## Features

- **RFM Analysis**: Calculates Recency, Frequency, Monetary, and Average Monetary metrics per customer
- **K-Means Clustering**: Segments customers into meaningful groups with optimal K selection
- **PCA Visualization**: Reduces dimensionality for 2D cluster visualization (80%+ variance explained)
- **Segment Profiling**: Statistical analysis with relative performance vs overall average
- **Automatic Segment Naming**: Business-friendly labels (Champions, At Risk, Loyal Customers, etc.)
- **Rich Visualizations**: 
  - RFM distributions (original and log-transformed)
  - Optimal K analysis (Elbow, Silhouette, Calinski-Harabasz, Davies-Bouldin)
  - PCA cluster scatter plots with centroids
  - Radar charts for segment profiles
  - Box plots and pairwise scatter plots
- **Marketing Recommendations**: Actionable strategies per segment
- **Export**: CSV files for customer assignments and segment summaries

## Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Usage

### With Sample Data (Demo)
```bash
python customer_segmentation.py
```

### With Your Own Data

Prepare a CSV file with columns: `customer_id`, `transaction_date`, `amount`

```python
# In the main() function, replace:
# transactions_df = generate_sample_data(n_customers=1000, seed=42)
# With:
transactions_df = pd.read_csv('your_transactions.csv')
# Ensure transaction_date is parsed as datetime:
transactions_df['transaction_date'] = pd.to_datetime(transactions_df['transaction_date'])
```

## Output Files

| File | Description |
|------|-------------|
| `customer_segmentation_customer_assignments.csv` | Each customer with their cluster and segment name |
| `customer_segmentation_segment_summary.csv` | Segment-level statistics (count, avg RFM, revenue share) |
| `rfm_distributions.png` | RFM metric distributions |
| `optimal_k_analysis.png` | Elbow method and clustering metrics |
| `pca_clusters.png` | PCA visualization with centroids |
| `segment_profiles.png` | Radar chart and box plots per segment |
| `pairwise_rfm.png` | Pairwise RFM relationships by segment |

## Segment Definitions

The program automatically assigns segment names based on RFM patterns:

| Segment | Recency | Frequency | Monetary | Strategy |
|---------|---------|-----------|----------|----------|
| Champions | Low | High | High | Reward & Retain |
| Loyal Customers | Low | High | Medium | Upsell & Cross-sell |
| Big Spenders | Medium | Low | High | Maximize Value |
| Potential Loyalists | Low | Medium | Medium | Nurture & Engage |
| Promising | Low | Low | Low | Activate |
| At Risk | High | Medium | Medium | Win-back |
| Lost Customers | High | Low | Low | Re-acquire or Let Go |
| New Customers | Low | Low | Low | Onboard & Educate |

## Project Structure

```
customer-segmentation/
├── customer_segmentation.py   # Main pipeline
├── .gitignore
└── README.md
```

## Requirements

- Python 3.8+
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn

## License

MIT License - Feel free to use and modify for your projects.

## Author

Arbaftab - [GitHub](https://github.com/Arbaftab)
