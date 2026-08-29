"""
Customer Segmentation using K-Means Clustering and PCA
========================================================
This program performs customer segmentation using:
1. RFM (Recency, Frequency, Monetary) Analysis
2. K-Means Clustering for segment identification
3. PCA for dimensionality reduction and visualization
4. Segment profiling and interpretation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def generate_sample_data(n_customers=1000, seed=42):
    """
    Generate synthetic customer transaction data for demonstration.
    In practice, load your actual data using pd.read_csv() or pd.read_excel()
    """
    np.random.seed(seed)
    
    # Generate customer IDs
    customer_ids = [f'CUST_{i:05d}' for i in range(1, n_customers + 1)]
    
    # Generate transaction dates (last 365 days)
    end_date = pd.Timestamp('2024-12-31')
    start_date = end_date - pd.Timedelta(days=365)
    
    # Number of transactions per customer (Poisson distribution)
    n_transactions = np.random.poisson(lam=15, size=n_customers)
    n_transactions = np.clip(n_transactions, 1, 50)  # At least 1 transaction
    
    data = []
    for i, cust_id in enumerate(customer_ids):
        n_tx = n_transactions[i]
        # Transaction dates
        tx_dates = np.random.choice(
            pd.date_range(start_date, end_date, freq='D'), 
            size=n_tx, 
            replace=False
        )
        tx_dates = np.sort(tx_dates)
        
        # Transaction amounts (log-normal distribution)
        amounts = np.random.lognormal(mean=3.5, sigma=0.8, size=n_tx)
        amounts = np.round(amounts, 2)
        
        for date, amount in zip(tx_dates, amounts):
            data.append({
                'customer_id': cust_id,
                'transaction_date': date,
                'amount': amount
            })
    
    df = pd.DataFrame(data)
    return df


def calculate_rfm(df, snapshot_date=None):
    """
    Calculate RFM metrics for each customer.
    
    Parameters:
    -----------
    df : DataFrame with columns ['customer_id', 'transaction_date', 'amount']
    snapshot_date : The date to calculate recency from (default: max date in data + 1 day)
    
    Returns:
    --------
    rfm_df : DataFrame with RFM metrics per customer
    """
    if snapshot_date is None:
        snapshot_date = df['transaction_date'].max() + pd.Timedelta(days=1)
    
    rfm = df.groupby('customer_id').agg(
        recency=('transaction_date', lambda x: (snapshot_date - x.max()).days),
        frequency=('transaction_date', 'count'),
        monetary=('amount', 'sum')
    ).reset_index()
    
    rfm.columns = ['customer_id', 'recency', 'frequency', 'monetary']
    
    # Add average monetary value
    avg_monetary = df.groupby('customer_id')['amount'].mean().reset_index()
    avg_monetary.columns = ['customer_id', 'avg_monetary']
    rfm = rfm.merge(avg_monetary, on='customer_id')
    
    return rfm


def plot_rfm_distributions(rfm_df, figsize=(15, 10)):
    """Plot distributions of RFM metrics."""
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    # Original distributions
    axes[0, 0].hist(rfm_df['recency'], bins=50, edgecolor='black', alpha=0.7, color='skyblue')
    axes[0, 0].set_title('Recency Distribution (Days)')
    axes[0, 0].set_xlabel('Days since last purchase')
    axes[0, 0].set_ylabel('Number of Customers')
    
    axes[0, 1].hist(rfm_df['frequency'], bins=50, edgecolor='black', alpha=0.7, color='lightgreen')
    axes[0, 1].set_title('Frequency Distribution')
    axes[0, 1].set_xlabel('Number of Transactions')
    axes[0, 1].set_ylabel('Number of Customers')
    
    axes[0, 2].hist(rfm_df['monetary'], bins=50, edgecolor='black', alpha=0.7, color='salmon')
    axes[0, 2].set_title('Monetary Distribution')
    axes[0, 2].set_xlabel('Total Spend ($)')
    axes[0, 2].set_ylabel('Number of Customers')
    
    # Log-transformed distributions
    axes[1, 0].hist(np.log1p(rfm_df['recency']), bins=50, edgecolor='black', alpha=0.7, color='skyblue')
    axes[1, 0].set_title('Log(Recency + 1) Distribution')
    axes[1, 0].set_xlabel('Log(Days since last purchase)')
    
    axes[1, 1].hist(np.log1p(rfm_df['frequency']), bins=50, edgecolor='black', alpha=0.7, color='lightgreen')
    axes[1, 1].set_title('Log(Frequency + 1) Distribution')
    axes[1, 1].set_xlabel('Log(Number of Transactions)')
    
    axes[1, 2].hist(np.log1p(rfm_df['monetary']), bins=50, edgecolor='black', alpha=0.7, color='salmon')
    axes[1, 2].set_title('Log(Monetary + 1) Distribution')
    axes[1, 2].set_xlabel('Log(Total Spend)')
    
    plt.tight_layout()
    plt.savefig('rfm_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()


def find_optimal_k(X_scaled, max_k=10):
    """
    Find optimal number of clusters using multiple metrics.
    """
    k_range = range(2, max_k + 1)
    inertias = []
    silhouettes = []
    ch_scores = []
    db_scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
        ch_scores.append(calinski_harabasz_score(X_scaled, labels))
        db_scores.append(davies_bouldin_score(X_scaled, labels))
    
    # Plot metrics
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].plot(k_range, inertias, 'bo-', markersize=8)
    axes[0, 0].set_xlabel('Number of Clusters (k)')
    axes[0, 0].set_ylabel('Inertia')
    axes[0, 0].set_title('Elbow Method')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(k_range, silhouettes, 'ro-', markersize=8)
    axes[0, 1].set_xlabel('Number of Clusters (k)')
    axes[0, 1].set_ylabel('Silhouette Score')
    axes[0, 1].set_title('Silhouette Analysis (Higher = Better)')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(k_range, ch_scores, 'go-', markersize=8)
    axes[1, 0].set_xlabel('Number of Clusters (k)')
    axes[1, 0].set_ylabel('Calinski-Harabasz Score')
    axes[1, 0].set_title('Calinski-Harabasz (Higher = Better)')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(k_range, db_scores, 'mo-', markersize=8)
    axes[1, 1].set_xlabel('Number of Clusters (k)')
    axes[1, 1].set_ylabel('Davies-Bouldin Score')
    axes[1, 1].set_title('Davies-Bouldin (Lower = Better)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('optimal_k_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print results
    results_df = pd.DataFrame({
        'k': list(k_range),
        'inertia': inertias,
        'silhouette': silhouettes,
        'calinski_harabasz': ch_scores,
        'davies_bouldin': db_scores
    })
    
    print("\n=== Optimal K Analysis ===")
    print(results_df.to_string(index=False))
    
    # Recommend best k based on silhouette score
    best_k_silhouette = k_range[np.argmax(silhouettes)]
    best_k_ch = k_range[np.argmax(ch_scores)]
    best_k_db = k_range[np.argmin(db_scores)]
    
    print(f"\nRecommended k by Silhouette: {best_k_silhouette}")
    print(f"Recommended k by Calinski-Harabasz: {best_k_ch}")
    print(f"Recommended k by Davies-Bouldin: {best_k_db}")
    
    return results_df


def perform_kmeans_clustering(X_scaled, n_clusters=4, random_state=42):
    """
    Perform K-Means clustering on scaled RFM data.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Calculate metrics
    silhouette = silhouette_score(X_scaled, clusters)
    ch_score = calinski_harabasz_score(X_scaled, clusters)
    db_score = davies_bouldin_score(X_scaled, clusters)
    
    print(f"\n=== K-Means Clustering Results (k={n_clusters}) ===")
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Calinski-Harabasz Score: {ch_score:.2f}")
    print(f"Davies-Bouldin Score: {db_score:.4f}")
    print(f"Inertia: {kmeans.inertia_:.2f}")
    
    return kmeans, clusters


def apply_pca(X_scaled, n_components=2):
    """
    Apply PCA for dimensionality reduction and visualization.
    """
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"\n=== PCA Results ===")
    print(f"Explained Variance Ratio: {pca.explained_variance_ratio_}")
    print(f"Cumulative Explained Variance: {np.cumsum(pca.explained_variance_ratio_)}")
    print(f"Total Explained Variance (first {n_components} components): {np.sum(pca.explained_variance_ratio_):.2%}")
    
    # Feature loadings
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f'PC{i+1}' for i in range(n_components)],
        index=['Recency', 'Frequency', 'Monetary', 'Avg_Monetary']
    )
    print("\nPCA Component Loadings:")
    print(loadings.round(4))
    
    return pca, X_pca, loadings


def plot_pca_clusters(X_pca, clusters, pca, centroids_pca=None, figsize=(12, 10)):
    """
    Visualize clusters in PCA space.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # 1. Scatter plot of clusters
    scatter = axes[0, 0].scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', 
                                  alpha=0.6, s=30, edgecolors='w', linewidth=0.5)
    if centroids_pca is not None:
        axes[0, 0].scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
                           c='red', marker='X', s=300, label='Centroids', edgecolors='black', linewidth=2)
        axes[0, 0].legend()
    axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    axes[0, 0].set_title('Customer Segments in PCA Space')
    plt.colorbar(scatter, ax=axes[0, 0], label='Cluster')
    
    # 2. Cluster sizes
    cluster_counts = pd.Series(clusters).value_counts().sort_index()
    axes[0, 1].bar(cluster_counts.index, cluster_counts.values, color=plt.cm.viridis(np.linspace(0, 1, len(cluster_counts))))
    axes[0, 1].set_xlabel('Cluster')
    axes[0, 1].set_ylabel('Number of Customers')
    axes[0, 1].set_title('Cluster Sizes')
    axes[0, 1].set_xticks(cluster_counts.index)
    
    # 3. Explained variance
    axes[1, 0].bar(range(1, len(pca.explained_variance_ratio_) + 1), 
                   pca.explained_variance_ratio_, color='steelblue', alpha=0.7)
    axes[1, 0].plot(range(1, len(pca.explained_variance_ratio_) + 1), 
                    np.cumsum(pca.explained_variance_ratio_), 'ro-', label='Cumulative')
    axes[1, 0].set_xlabel('Principal Component')
    axes[1, 0].set_ylabel('Explained Variance Ratio')
    axes[1, 0].set_title('PCA Explained Variance')
    axes[1, 0].legend()
    axes[1, 0].set_xticks(range(1, len(pca.explained_variance_ratio_) + 1))
    
    # 4. Feature loadings heatmap
    loadings_df = pd.DataFrame(
        pca.components_.T,
        columns=[f'PC{i+1}' for i in range(pca.n_components_)],
        index=['Recency', 'Frequency', 'Monetary', 'Avg_Monetary']
    )
    sns.heatmap(loadings_df, annot=True, cmap='RdBu_r', center=0, ax=axes[1, 1], cbar_kws={'label': 'Loading'})
    axes[1, 1].set_title('PCA Feature Loadings')
    
    plt.tight_layout()
    plt.savefig('pca_clusters.png', dpi=300, bbox_inches='tight')
    plt.show()


def profile_segments(rfm_df, clusters, feature_cols=['recency', 'frequency', 'monetary', 'avg_monetary']):
    """
    Create detailed profiles for each segment.
    """
    rfm_df = rfm_df.copy()
    rfm_df['cluster'] = clusters
    
    # Overall statistics
    print("\n=== Overall RFM Statistics ===")
    print(rfm_df[feature_cols].describe().round(2))
    
    # Segment profiles
    segment_profile = rfm_df.groupby('cluster')[feature_cols].agg(['mean', 'median', 'std', 'count']).round(2)
    print("\n=== Segment Profiles (Mean ± Std) ===")
    for cluster in sorted(rfm_df['cluster'].unique()):
        subset = rfm_df[rfm_df['cluster'] == cluster]
        print(f"\n--- Cluster {cluster} (n={len(subset)}) ---")
        for col in feature_cols:
            mean_val = subset[col].mean()
            std_val = subset[col].std()
            median_val = subset[col].median()
            print(f"  {col}: Mean={mean_val:.2f} ± {std_val:.2f}, Median={median_val:.2f}")
    
    # Relative comparison (vs overall mean)
    overall_means = rfm_df[feature_cols].mean()
    print("\n=== Relative Performance vs Overall Average ===")
    for cluster in sorted(rfm_df['cluster'].unique()):
        subset = rfm_df[rfm_df['cluster'] == cluster]
        print(f"\nCluster {cluster}:")
        for col in feature_cols:
            rel_diff = ((subset[col].mean() - overall_means[col]) / overall_means[col]) * 100
            direction = "▲" if rel_diff > 0 else "▼"
            print(f"  {col}: {rel_diff:+.1f}% {direction}")
    
    return rfm_df, segment_profile


def name_segments(rfm_df, clusters):
    """
    Assign meaningful names to segments based on RFM characteristics.
    """
    rfm_df = rfm_df.copy()
    rfm_df['cluster'] = clusters
    
    # Calculate segment characteristics
    segment_stats = rfm_df.groupby('cluster')[['recency', 'frequency', 'monetary']].mean()
    
    # Normalize for comparison
    segment_norm = (segment_stats - segment_stats.mean()) / segment_stats.std()
    
    segment_names = {}
    for cluster in segment_stats.index:
        recency_z = segment_norm.loc[cluster, 'recency']
        frequency_z = segment_norm.loc[cluster, 'frequency']
        monetary_z = segment_norm.loc[cluster, 'monetary']
        
        # Determine segment name based on RFM pattern
        if recency_z < -0.5 and frequency_z > 0.5 and monetary_z > 0.5:
            name = "Champions"
        elif recency_z < -0.5 and frequency_z > 0 and monetary_z > 0:
            name = "Loyal Customers"
        elif recency_z < 0 and frequency_z < 0 and monetary_z > 0.5:
            name = "Big Spenders"
        elif recency_z > 0.5 and frequency_z > 0.5 and monetary_z > 0:
            name = "Potential Loyalists"
        elif recency_z > 0.5 and frequency_z < -0.5 and monetary_z < -0.5:
            name = "At Risk"
        elif recency_z > 1 and frequency_z < -0.5 and monetary_z < -0.5:
            name = "Lost Customers"
        elif recency_z < -0.5 and frequency_z < -0.5 and monetary_z < -0.5:
            name = "New Customers"
        elif recency_z > 0 and frequency_z > 0 and monetary_z < 0:
            name = "Promising"
        else:
            name = f"Segment {cluster}"
        
        segment_names[cluster] = name
    
    rfm_df['segment_name'] = rfm_df['cluster'].map(segment_names)
    
    print("\n=== Segment Names ===")
    for cluster, name in segment_names.items():
        count = (rfm_df['cluster'] == cluster).sum()
        pct = count / len(rfm_df) * 100
        print(f"  Cluster {cluster}: {name} ({count} customers, {pct:.1f}%)")
    
    return rfm_df, segment_names


def plot_segment_profiles(rfm_df, segment_names, figsize=(18, 12)):
    """
    Visualize segment profiles with radar charts and box plots.
    """
    feature_cols = ['recency', 'frequency', 'monetary', 'avg_monetary']
    clusters = sorted(rfm_df['cluster'].unique())
    n_clusters = len(clusters)
    
    fig = plt.figure(figsize=figsize)
    
    # 1. Radar chart (normalized)
    ax1 = plt.subplot(3, 2, 1, projection='polar')
    
    # Normalize features for radar chart
    rfm_norm = rfm_df.copy()
    for col in feature_cols:
        min_val = rfm_norm[col].min()
        max_val = rfm_norm[col].max()
        rfm_norm[col] = (rfm_norm[col] - min_val) / (max_val - min_val)
    
    angles = np.linspace(0, 2 * np.pi, len(feature_cols), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    for cluster in clusters:
        subset = rfm_norm[rfm_norm['cluster'] == cluster]
        values = subset[feature_cols].mean().tolist()
        values += values[:1]
        ax1.plot(angles, values, 'o-', linewidth=2, label=segment_names[cluster], alpha=0.8)
        ax1.fill(angles, values, alpha=0.1)
    
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels([col.replace('_', ' ').title() for col in feature_cols])
    ax1.set_ylim(0, 1)
    ax1.set_title('Segment Profiles (Normalized)', pad=20)
    ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    # 2. Box plots for each RFM metric
    for i, col in enumerate(feature_cols):
        ax = plt.subplot(3, 2, i + 2)
        data_to_plot = [rfm_df[rfm_df['cluster'] == c][col].values for c in clusters]
        bp = ax.boxplot(data_to_plot, tick_labels=[segment_names[c] for c in clusters], patch_artist=True)
        colors = plt.cm.viridis(np.linspace(0, 1, n_clusters))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(f'{col.replace("_", " ").title()} by Segment')
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('segment_profiles.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_pairwise_rfm(rfm_df, segment_names, figsize=(12, 10)):
    """
    Create pairwise scatter plots of RFM metrics colored by segment.
    """
    feature_cols = ['recency', 'frequency', 'monetary']
    clusters = sorted(rfm_df['cluster'].unique())
    
    fig, axes = plt.subplots(len(feature_cols), len(feature_cols), figsize=figsize)
    
    for i, col_x in enumerate(feature_cols):
        for j, col_y in enumerate(feature_cols):
            ax = axes[i, j]
            
            if i == j:
                # Diagonal: histogram
                for cluster in clusters:
                    subset = rfm_df[rfm_df['cluster'] == cluster]
                    ax.hist(subset[col_x], bins=30, alpha=0.5, label=segment_names[cluster], density=True)
                ax.set_xlabel(col_x.replace('_', ' ').title())
                ax.set_ylabel('Density')
                if i == 0:
                    ax.legend(fontsize=8)
            else:
                # Off-diagonal: scatter
                for cluster in clusters:
                    subset = rfm_df[rfm_df['cluster'] == cluster]
                    ax.scatter(subset[col_x], subset[col_y], alpha=0.5, s=20, 
                              label=segment_names[cluster] if i == 0 and j == 1 else "")
                ax.set_xlabel(col_x.replace('_', ' ').title())
                ax.set_ylabel(col_y.replace('_', ' ').title())
    
    plt.suptitle('Pairwise RFM Relationships by Segment', y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig('pairwise_rfm.png', dpi=300, bbox_inches='tight')
    plt.show()


def generate_marketing_recommendations(rfm_df, segment_names):
    """
    Generate actionable marketing recommendations for each segment.
    """
    recommendations = {
        'Champions': {
            'strategy': 'Reward & Retain',
            'actions': [
                'Exclusive VIP programs and early access to new products',
                'Personalized thank you notes and birthday rewards',
                'Referral programs with premium incentives',
                'Invite to beta test new features/products'
            ]
        },
        'Loyal Customers': {
            'strategy': 'Upsell & Cross-sell',
            'actions': [
                'Loyalty tier upgrades with enhanced benefits',
                'Product recommendations based on purchase history',
                'Bundle offers and subscription discounts',
                'Regular engagement through personalized emails'
            ]
        },
        'Big Spenders': {
            'strategy': 'Maximize Value',
            'actions': [
                'Premium product recommendations and custom offerings',
                'Dedicated account manager or concierge service',
                'Invite-only events and exclusive previews',
                'Volume-based pricing or enterprise plans'
            ]
        },
        'Potential Loyalists': {
            'strategy': 'Nurture & Engage',
            'actions': [
                'Welcome series with educational content',
                'First-purchase follow-up and satisfaction survey',
                'Limited-time offers to encourage second purchase',
                'Social proof and customer testimonials'
            ]
        },
        'Promising': {
            'strategy': 'Activate',
            'actions': [
                'Targeted re-engagement campaigns',
                'Special "we miss you" offers with urgency',
                'Product recommendations based on browsing history',
                'Simplified checkout and guest checkout options'
            ]
        },
        'At Risk': {
            'strategy': 'Win-back',
            'actions': [
                'Aggressive win-back campaigns with significant discounts',
                'Personal outreach from customer success team',
                'Survey to understand churn reasons',
                'Simplified return/reactivation process'
            ]
        },
        'Lost Customers': {
            'strategy': 'Re-acquire or Let Go',
            'actions': [
                'Final "last chance" offer with strong incentive',
                'Feedback survey to learn why they left',
                'Low-cost retargeting ads',
                'Focus resources on higher-potential segments'
            ]
        },
        'New Customers': {
            'strategy': 'Onboard & Educate',
            'actions': [
                'Comprehensive onboarding sequence',
                'Product tutorials and getting-started guides',
                'First-purchase incentive for repeat business',
                'Proactive customer support check-ins'
            ]
        }
    }
    
    print("\n" + "="*80)
    print("MARKETING RECOMMENDATIONS BY SEGMENT")
    print("="*80)
    
    for cluster in sorted(rfm_df['cluster'].unique()):
        name = segment_names[cluster]
        count = (rfm_df['cluster'] == cluster).sum()
        pct = count / len(rfm_df) * 100
        rec = recommendations.get(name, {'strategy': 'Custom Strategy', 'actions': ['Analyze segment characteristics and develop targeted approach']})
        
        print(f"\n{'─'*80}")
        print(f"📊 {name} (Cluster {cluster}) - {count} customers ({pct:.1f}%)")
        print(f"   Strategy: {rec['strategy']}")
        print(f"   Recommended Actions:")
        for action in rec['actions']:
            print(f"      • {action}")
    
    return recommendations


def save_results(rfm_df, segment_names, output_prefix='customer_segmentation'):
    """
    Save segmentation results to CSV files.
    """
    # Save customer-level assignments
    output_cols = ['customer_id', 'recency', 'frequency', 'monetary', 'avg_monetary', 
                   'cluster', 'segment_name']
    rfm_df[output_cols].to_csv(f'{output_prefix}_customer_assignments.csv', index=False)
    
    # Save segment summary
    summary = rfm_df.groupby(['cluster', 'segment_name']).agg(
        customer_count=('customer_id', 'count'),
        avg_recency=('recency', 'mean'),
        avg_frequency=('frequency', 'mean'),
        avg_monetary=('monetary', 'mean'),
        avg_avg_monetary=('avg_monetary', 'mean'),
        total_revenue=('monetary', 'sum')
    ).round(2).reset_index()
    
    summary['revenue_share_pct'] = (summary['total_revenue'] / summary['total_revenue'].sum() * 100).round(2)
    summary.to_csv(f'{output_prefix}_segment_summary.csv', index=False)
    
    print(f"\n✅ Results saved:")
    print(f"   - {output_prefix}_customer_assignments.csv")
    print(f"   - {output_prefix}_segment_summary.csv")
    
    return summary


def main():
    """
    Main execution pipeline for customer segmentation.
    """
    print("="*80)
    print("CUSTOMER SEGMENTATION PIPELINE")
    print("Using RFM Analysis + K-Means Clustering + PCA")
    print("="*80)
    
    # ============================================================
    # STEP 1: Load or Generate Data
    # ============================================================
    print("\n📊 STEP 1: Loading Data...")
    
    # Option A: Generate sample data (for demonstration)
    # Replace this with: df = pd.read_csv('your_transactions.csv')
    transactions_df = generate_sample_data(n_customers=1000, seed=42)
    print(f"   Generated {len(transactions_df)} transactions for {transactions_df['customer_id'].nunique()} customers")
    print(f"   Date range: {transactions_df['transaction_date'].min()} to {transactions_df['transaction_date'].max()}")
    print(f"   Total revenue: ${transactions_df['amount'].sum():,.2f}")
    
    # ============================================================
    # STEP 2: Calculate RFM Metrics
    # ============================================================
    print("\n📈 STEP 2: Calculating RFM Metrics...")
    rfm_df = calculate_rfm(transactions_df)
    print(f"   Calculated RFM for {len(rfm_df)} customers")
    print(f"   Recency range: {rfm_df['recency'].min()} - {rfm_df['recency'].max()} days")
    print(f"   Frequency range: {rfm_df['frequency'].min()} - {rfm_df['frequency'].max()} transactions")
    print(f"   Monetary range: ${rfm_df['monetary'].min():.2f} - ${rfm_df['monetary'].max():.2f}")
    
    # Plot RFM distributions
    plot_rfm_distributions(rfm_df)
    
    # ============================================================
    # STEP 3: Prepare Features for Clustering
    # ============================================================
    print("\n🔧 STEP 3: Preparing Features...")
    feature_cols = ['recency', 'frequency', 'monetary', 'avg_monetary']
    X = rfm_df[feature_cols].values
    
    # Log transform to handle skewness
    X_log = np.log1p(X)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)
    
    print(f"   Features: {feature_cols}")
    print(f"   Applied log1p transform + StandardScaler")
    
    # ============================================================
    # STEP 4: Find Optimal Number of Clusters
    # ============================================================
    print("\n🎯 STEP 4: Finding Optimal Number of Clusters...")
    k_results = find_optimal_k(X_scaled, max_k=10)
    
    # For this example, we'll use k=4 (common for RFM segmentation)
    # In practice, choose based on the analysis above
    optimal_k = 4
    print(f"\n   Using k = {optimal_k} for segmentation")
    
    # ============================================================
    # STEP 5: Perform K-Means Clustering
    # ============================================================
    print("\n🎯 STEP 5: Performing K-Means Clustering...")
    kmeans, clusters = perform_kmeans_clustering(X_scaled, n_clusters=optimal_k)
    
    # ============================================================
    # STEP 6: Apply PCA for Visualization
    # ============================================================
    print("\n📐 STEP 6: Applying PCA for Visualization...")
    pca, X_pca, loadings = apply_pca(X_scaled, n_components=2)
    
    # Transform centroids to PCA space
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    
    # Plot PCA clusters
    plot_pca_clusters(X_pca, clusters, pca, centroids_pca)
    
    # ============================================================
    # STEP 7: Profile Segments
    # ============================================================
    print("\n📋 STEP 7: Profiling Segments...")
    rfm_df, segment_profile = profile_segments(rfm_df, clusters, feature_cols)
    
    # ============================================================
    # STEP 8: Name Segments
    # ============================================================
    print("\n🏷️ STEP 8: Assigning Segment Names...")
    rfm_df, segment_names = name_segments(rfm_df, clusters)
    
    # ============================================================
    # STEP 9: Visualize Segment Profiles
    # ============================================================
    print("\n📊 STEP 9: Visualizing Segment Profiles...")
    plot_segment_profiles(rfm_df, segment_names)
    plot_pairwise_rfm(rfm_df, segment_names)
    
    # ============================================================
    # STEP 10: Generate Recommendations
    # ============================================================
    print("\n💡 STEP 10: Generating Marketing Recommendations...")
    recommendations = generate_marketing_recommendations(rfm_df, segment_names)
    
    # ============================================================
    # STEP 11: Save Results
    # ============================================================
    print("\n💾 STEP 11: Saving Results...")
    summary = save_results(rfm_df, segment_names)
    
    print("\n" + "="*80)
    print("✅ CUSTOMER SEGMENTATION COMPLETE!")
    print("="*80)
    print(f"\nSegment Summary:")
    print(summary.to_string(index=False))
    
    return rfm_df, kmeans, pca, segment_names, recommendations


if __name__ == "__main__":
    # Run the complete pipeline
    rfm_df, kmeans_model, pca_model, segment_names, recommendations = main()
    
    # Example: How to use the model on new data
    print("\n" + "="*80)
    print("EXAMPLE: Predicting Segment for New Customers")
    print("="*80)
    
    # New customer example
    new_customers = pd.DataFrame({
        'customer_id': ['NEW_001', 'NEW_002', 'NEW_003'],
        'recency': [5, 120, 15],
        'frequency': [3, 1, 10],
        'monetary': [150.0, 25.0, 500.0],
        'avg_monetary': [50.0, 25.0, 50.0]
    })
    
    # Apply same transformations
    feature_cols = ['recency', 'frequency', 'monetary', 'avg_monetary']
    X_new = np.log1p(new_customers[feature_cols].values)
    # Note: In production, use the SAME scaler fitted on training data
    scaler = StandardScaler()
    # Re-fit on training data (in practice, save/load the fitted scaler)
    rfm_train = rfm_df[feature_cols].values
    scaler.fit(np.log1p(rfm_train))
    X_new_scaled = scaler.transform(X_new)
    
    # Predict clusters
    new_clusters = kmeans_model.predict(X_new_scaled)
    new_customers['cluster'] = new_clusters
    new_customers['segment_name'] = new_customers['cluster'].map(segment_names)
    
    print("\nNew Customer Predictions:")
    print(new_customers[['customer_id', 'recency', 'frequency', 'monetary', 'cluster', 'segment_name']].to_string(index=False))