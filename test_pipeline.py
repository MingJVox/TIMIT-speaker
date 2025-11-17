"""
测试脚本 - 只处理 10 个说话人
"""
import os
import sys
import pandas as pd
import numpy as np

# ==================== 测试配置 ====================
DATA_ROOT = "/data/minjin/TIMIT/TIMIT_data/data/TRAIN"
PROJECT_ROOT = "/data/minjin/TIMIT"
TEST_OUTPUT = os.path.join(PROJECT_ROOT, "test_results")

FEATURE_OUTPUT = os.path.join(TEST_OUTPUT, "features")
GMM_OUTPUT = os.path.join(TEST_OUTPUT, "gmms")
ANALYSIS_OUTPUT = os.path.join(TEST_OUTPUT, "analysis")

N_MFCC = 13
SAMPLE_RATE = 16000
HOP_LENGTH = 160
WIN_LENGTH = 400
N_COMPONENTS = 32
COVARIANCE_TYPE = 'diag'
N_CLUSTERS = 60
N_JOBS = 8
TEST_N_SPEAKERS = 10

def create_directories():
    for dir_path in [FEATURE_OUTPUT, GMM_OUTPUT, ANALYSIS_OUTPUT]:
        os.makedirs(dir_path, exist_ok=True)

# ==================== 导入模块 ====================
from feature_extraction import extract_features_per_speaker
from train_gmm import train_gmm_per_speaker
from gmm_analysis import load_all_gmms, cross_speaker_clustering, acoustic_dim_variance
from visualization import (visualize_clustering_pca, plot_cluster_analysis,
                           plot_variance_ratio, plot_phoneme_speaker_heatmap)

print("🧪" * 30)
print("TESTING MODE - 10 speakers only")
print("🧪" * 30)

# ==================== 主流程 ====================
print("=" * 60)
print("GMM Speaker-Phoneme Analysis Pipeline (TEST)")
print("=" * 60)

create_directories()

print("\n📊 Step 1: Extracting MFCC features...")
extract_features_per_speaker(DATA_ROOT, FEATURE_OUTPUT, N_MFCC, SAMPLE_RATE, 
                             HOP_LENGTH, WIN_LENGTH, N_JOBS, test_mode=True, test_n=TEST_N_SPEAKERS)

print("\n🤖 Step 2: Training GMM per speaker...")
train_gmm_per_speaker(FEATURE_OUTPUT, GMM_OUTPUT, N_COMPONENTS, COVARIANCE_TYPE, N_JOBS)

print("\n📂 Step 3: Loading GMM models...")
gmm_list = load_all_gmms(GMM_OUTPUT)
if len(gmm_list) == 0:
    print("❌ No GMM models found!")
    sys.exit(1)

print("\n🔍 Step 4: Cross-speaker clustering...")
cluster_labels, speaker_ids, all_means, component_phonemes, cluster_df = cross_speaker_clustering(gmm_list, N_CLUSTERS)
cluster_df.to_csv(os.path.join(ANALYSIS_OUTPUT, 'cluster_analysis.csv'), index=False)
print(f"✅ Cluster CSV saved: {ANALYSIS_OUTPUT}/cluster_analysis.csv")

visualize_clustering_pca(all_means, cluster_labels, os.path.join(ANALYSIS_OUTPUT, 'cluster_pca.png'))
plot_cluster_analysis(cluster_df, os.path.join(ANALYSIS_OUTPUT, 'cluster_statistics.png'))
plot_phoneme_speaker_heatmap(cluster_labels, speaker_ids, component_phonemes, 
                             os.path.join(ANALYSIS_OUTPUT, 'phoneme_speaker_heatmap.png'))

print("\n📈 Step 5: MFCC variance analysis...")
inter_var, intra_var, variance_ratio = acoustic_dim_variance(gmm_list)
variance_df = pd.DataFrame({
    'MFCC_Dimension': np.arange(1, N_MFCC + 1),
    'Inter_Variance': inter_var,
    'Intra_Variance': intra_var,
    'Variance_Ratio': variance_ratio
})
variance_df.to_csv(os.path.join(ANALYSIS_OUTPUT, 'mfcc_variance.csv'), index=False)
print(f"✅ Variance CSV saved: {ANALYSIS_OUTPUT}/mfcc_variance.csv")
plot_variance_ratio(variance_ratio, os.path.join(ANALYSIS_OUTPUT, 'mfcc_variance_ratio.png'))

print("\n" + "=" * 60)
print("✅ TEST Pipeline completed!")
print(f"📁 Results: {ANALYSIS_OUTPUT}")
print("=" * 60)

print("\n📊 Key Findings:")
print(f"- Total GMM components: {len(all_means)}")
print(f"- Phoneme-specific clusters: {(cluster_df['cluster_type'] == 'Phoneme-specific').sum()}")
print(f"- Speaker-specific clusters: {(cluster_df['cluster_type'] == 'Speaker-specific').sum()}")
print(f"- Most discriminative MFCC: Dimension {variance_ratio.argmax() + 1} (ratio={variance_ratio.max():.2f})")
