"""
GMM 训练模块
"""
import os
import pickle
import numpy as np
from sklearn.mixture import GaussianMixture
from joblib import Parallel, delayed
from tqdm import tqdm
from collections import Counter

def train_gmm_single(features_file, output_dir, n_components=32, covariance_type='diag'):
    """为单个说话人训练 GMM"""
    with open(features_file, 'rb') as fp:
        data = pickle.load(fp)
    
    speaker_id = data['speaker']
    X = np.vstack(data['mfcc'])
    
    phonemes = []
    for ph_list in data['phoneme']:
        phonemes.extend(ph_list)
    phonemes = np.array(phonemes)
    
    min_len = min(len(X), len(phonemes))
    X = X[:min_len]
    phonemes = phonemes[:min_len]
    
    gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type, 
                         max_iter=100, random_state=42)
    gmm.fit(X)
    
    posteriors = gmm.predict_proba(X)
    component_phonemes = []
    component_phoneme_dist = []
    
    for c in range(n_components):
        top_indices = np.argsort(posteriors[:, c])[-500:]
        top_phonemes = phonemes[top_indices]
        ph_count = Counter(top_phonemes)
        most_common_ph = ph_count.most_common(1)[0][0] if ph_count else 'UNK'
        component_phonemes.append(most_common_ph)
        component_phoneme_dist.append(dict(ph_count))
    
    save_data = {
        'speaker': speaker_id,
        'gmm': gmm,
        'component_phonemes': component_phonemes,
        'component_phoneme_dist': component_phoneme_dist
    }
    
    save_path = os.path.join(output_dir, f"{speaker_id}_gmm.pkl")
    with open(save_path, 'wb') as fp:
        pickle.dump(save_data, fp)

def train_gmm_per_speaker(features_dir, output_dir, n_components=32, covariance_type='diag', n_jobs=4):
    """为所有说话人训练 GMM"""
    os.makedirs(output_dir, exist_ok=True)
    feature_files = [os.path.join(features_dir, f) for f in os.listdir(features_dir) if f.endswith("_features.pkl")]
    print(f"Training GMM for {len(feature_files)} speakers...")
    Parallel(n_jobs=n_jobs)(
        delayed(train_gmm_single)(f, output_dir, n_components, covariance_type)
        for f in tqdm(feature_files, desc="Training GMMs")
    )
    print(f"✅ GMMs saved to {output_dir}")
