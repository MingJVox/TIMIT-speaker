"""
可视化模块
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 服务器无 GUI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def visualize_clustering_pca(all_means, cluster_labels, save_path):
    """PCA 降维可视化"""
    pca = PCA(n_components=2)
    means_2d = pca.fit_transform(all_means)
    
    plt.figure(figsize=(14, 10))
    scatter = plt.scatter(means_2d[:, 0], means_2d[:, 1], c=cluster_labels, cmap='tab20', alpha=0.6, s=20)
    plt.colorbar(scatter, label='Cluster ID')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.title('GMM Means Clustering (PCA Projection)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ PCA visualization saved: {save_path}")

def plot_cluster_analysis(cluster_df, save_path):
    """聚类分析图"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    cluster_type_counts = cluster_df['cluster_type'].value_counts()
    axes[0, 0].bar(cluster_type_counts.index, cluster_type_counts.values)
    axes[0, 0].set_title('Cluster Type Distribution')
    axes[0, 0].set_ylabel('Count')
    
    axes[0, 1].hist(cluster_df['phoneme_purity'], bins=20, edgecolor='black')
    axes[0, 1].set_title('Phoneme Purity Distribution')
    axes[0, 1].set_xlabel('Purity')
    axes[0, 1].set_ylabel('Count')
    
    axes[1, 0].hist(cluster_df['n_unique_speakers'], bins=30, edgecolor='black')
    axes[1, 0].set_title('Unique Speakers per Cluster')
    axes[1, 0].set_xlabel('Number of Unique Speakers')
    axes[1, 0].set_ylabel('Count')
    
    top_phonemes = cluster_df['top_phoneme'].value_counts().head(10)
    axes[1, 1].barh(top_phonemes.index, top_phonemes.values)
    axes[1, 1].set_title('Top 10 Dominant Phonemes')
    axes[1, 1].set_xlabel('Count')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Cluster analysis plot saved: {save_path}")

def plot_variance_ratio(variance_ratio, save_path):
    """MFCC 方差比率图"""
    plt.figure(figsize=(12, 6))
    mfcc_dims = np.arange(1, len(variance_ratio) + 1)
    colors = ['#d62728' if r > np.median(variance_ratio) else '#1f77b4' for r in variance_ratio]
    plt.bar(mfcc_dims, variance_ratio, color=colors, edgecolor='black')
    plt.axhline(np.median(variance_ratio), color='green', linestyle='--', label='Median')
    plt.xlabel('MFCC Dimension')
    plt.ylabel('Inter / Intra Variance Ratio')
    plt.title('Speaker Discriminability per MFCC Dimension')
    plt.xticks(mfcc_dims)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Variance ratio plot saved: {save_path}")

def plot_phoneme_speaker_heatmap(cluster_labels, speaker_ids, component_phonemes, save_path):
    """Phoneme vs Speaker 热力图"""
    import random
    unique_phonemes = sorted(set(component_phonemes))
    unique_speakers = sorted(set(speaker_ids))
    
    if len(unique_speakers) > 50:
        unique_speakers = random.sample(unique_speakers, 50)
    
    matrix = np.zeros((len(unique_phonemes), len(unique_speakers)))
    for ph, spk in zip(component_phonemes, speaker_ids):
        if spk in unique_speakers:
            ph_idx = unique_phonemes.index(ph)
            spk_idx = unique_speakers.index(spk)
            matrix[ph_idx, spk_idx] += 1
    
    plt.figure(figsize=(16, 10))
    sns.heatmap(matrix, xticklabels=unique_speakers, yticklabels=unique_phonemes,
                cmap='YlOrRd', cbar_kws={'label': 'Count'})
    plt.xlabel('Speakers (sampled)')
    plt.ylabel('Phonemes')
    plt.title('GMM Component Distribution: Phoneme vs Speaker')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Heatmap saved: {save_path}")
