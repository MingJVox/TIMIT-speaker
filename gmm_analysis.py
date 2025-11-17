"""
GMM 分析模块
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from collections import Counter

def load_all_gmms(gmm_dir):
    """加载所有 GMM"""
    gmm_files = [os.path.join(gmm_dir, f) for f in os.listdir(gmm_dir) if f.endswith("_gmm.pkl")]
    gmms = []
    for f in gmm_files:
        with open(f, 'rb') as fp:
            gmms.append(pickle.load(fp))
    print(f"Loaded {len(gmms)} GMM models")
    return gmms

def cross_speaker_clustering(gmm_list, n_clusters=60):
    """路径 A: 跨说话人聚类"""
    all_means = []
    speaker_ids = []
    component_phonemes = []
    
    for g in gmm_list:
        n_comp = g['gmm'].means_.shape[0]
        all_means.append(g['gmm'].means_)
        speaker_ids.extend([g['speaker']] * n_comp)
        component_phonemes.extend(g['component_phonemes'])
    
    all_means = np.vstack(all_means)
    print(f"Clustering {all_means.shape[0]} GMM components into {n_clusters} clusters...")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(all_means)
    
    cluster_analysis = []
    for cluster_id in range(n_clusters):
        mask = cluster_labels == cluster_id
        cluster_speakers = np.array(speaker_ids)[mask]
        cluster_phs = np.array(component_phonemes)[mask]
        
        n_unique_speakers = len(set(cluster_speakers))
        n_components_in_cluster = mask.sum()
        
        ph_dist = Counter(cluster_phs)
        top_phoneme, top_ph_count = ph_dist.most_common(1)[0] if ph_dist else ('UNK', 0)
        phoneme_purity = top_ph_count / n_components_in_cluster if n_components_in_cluster > 0 else 0
        
        if n_unique_speakers < 50 and phoneme_purity < 0.3:
            cluster_type = "Speaker-specific"
        elif n_unique_speakers > 100 and phoneme_purity > 0.5:
            cluster_type = "Phoneme-specific"
        else:
            cluster_type = "Mixed"
        
        cluster_analysis.append({
            'cluster_id': cluster_id,
            'n_components': n_components_in_cluster,
            'n_unique_speakers': n_unique_speakers,
            'top_phoneme': top_phoneme,
            'phoneme_purity': phoneme_purity,
            'cluster_type': cluster_type,
            'phoneme_distribution': dict(ph_dist.most_common(5))
        })
    
    cluster_df = pd.DataFrame(cluster_analysis)
    return cluster_labels, speaker_ids, all_means, component_phonemes, cluster_df

def acoustic_dim_variance(gmm_list):
    """路径 B: MFCC 方差分析"""
    all_means = []
    for g in gmm_list:
        all_means.append(g['gmm'].means_)
    all_means = np.array(all_means)
    
    speaker_means = np.mean(all_means, axis=1)
    inter_var = np.var(speaker_means, axis=0)
    
    speaker_vars = np.var(all_means, axis=1)
    intra_var = np.mean(speaker_vars, axis=0)
    
    variance_ratio = inter_var / (intra_var + 1e-8)
    return inter_var, intra_var, variance_ratio
