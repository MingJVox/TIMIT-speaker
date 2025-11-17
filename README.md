# TIMIT Speaker-Phoneme Analysis with GMM

A Python toolkit for analyzing what Gaussian Mixture Models learn when trained on speaker data: phoneme patterns vs. speaker characteristics.

Built on the TIMIT corpus with frame-level phoneme alignment.

---

## 🎯 Overview

This project investigates whether GMM-based speaker models primarily encode:
- **Speaker identity** (who is speaking), or
- **Phoneme content** (what is being said)

Through cross-speaker clustering and MFCC variance decomposition, we quantify the information encoded in each dimension and acoustic pattern.

---

## 📦 Requirements
```bash
numpy==1.24.3
scipy==1.11.1
scikit-learn==1.3.0
librosa==0.10.0
soundfile==0.12.1
matplotlib==3.7.2
seaborn==0.12.2
joblib==1.3.2
tqdm==4.65.0
pandas==2.0.3
plotly  # Optional: for interactive visualization
```

**Python Version:** 3.9+

---

## 🚀 Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/MingJVox/TIMIT-speaker.git
cd TIMIT-speaker
```

---

### 2. Setup Environment
```bash
# Create virtual environment
python3 -m venv gmm_env
source gmm_env/bin/activate  # On Windows: gmm_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

### 3. Configure Dataset Path

Edit `config.py`:
```python
# Point to your TIMIT TRAIN directory
DATA_ROOT = "/path/to/TIMIT/data/TRAIN"

# Adjust computational parameters
N_JOBS = 8  # Number of CPU cores
```

**Expected TIMIT structure:**
```
TIMIT/data/TRAIN/
├── DR1/
│   ├── FCJF0/
│   │   ├── SA1.WAV
│   │   ├── SA1.PHN
│   │   └── ...
│   └── ...
├── DR2/
└── ...
```

---

### 4. Run Pipeline

**Quick test (10 speakers):**
```bash
python test_pipeline.py
```

**Full experiment (462 speakers):**
```bash
python train.py
```

**SLURM submission:**
```bash
sbatch run_gmm.sh
```

---

## 📂 Project Structure
```
.
├── README.md
├── requirements.txt
├── .gitignore
├── config.py                       # Experiment configuration
├── utils/
│   ├── __init__.py
│   └── phoneme_mapper.py           # TIMIT 61→39 phoneme mapping
├── feature_extraction.py           # MFCC extraction + phoneme alignment
├── train_gmm.py                    # Per-speaker GMM training
├── gmm_analysis.py                 # Clustering + variance analysis
├── visualization.py                # Static plots (matplotlib)
├── visualization_interactive.py    # Interactive plots (plotly)
├── train.py                        # Main pipeline
├── test_pipeline.py                # Quick test (10 speakers)
└── run_gmm.sh                      # SLURM submission script
```

**Generated directories (not in repo):**
```
features/           # Extracted MFCC + phoneme labels
speaker_gmms/       # Trained GMM models
analysis_results/   # Final outputs (CSV + plots)
test_results/       # Test outputs
```

---

## 🔧 Pipeline Details

### Stage 1: Feature Extraction

Extracts 13-dim MFCC with frame-level phoneme alignment:
```python
extract_features_per_speaker(
    data_root=DATA_ROOT,
    output_dir="./features",
    n_mfcc=13,
    sr=16000,
    hop_length=160,  # 10ms
    win_length=400,  # 25ms
    n_jobs=8
)
```

**Output:** `features/{speaker_id}_features.pkl`
- `mfcc`: List of arrays `(n_frames, 13)`
- `phoneme`: List of frame-level phoneme labels

---

### Stage 2: GMM Training

Trains one GMM (32 components) per speaker:
```python
train_gmm_per_speaker(
    features_dir="./features",
    output_dir="./speaker_gmms",
    n_components=32,
    covariance_type='diag',
    n_jobs=8
)
```

**Output:** `speaker_gmms/{speaker_id}_gmm.pkl`
- GMM parameters: means, covariances, weights
- Dominant phoneme per component

---

### Stage 3: Analysis

**A. Cross-Speaker Clustering**

Clusters all GMM means to identify phoneme vs. speaker organization:
```python
cluster_labels, speaker_ids, all_means, component_phonemes, cluster_df = \
    cross_speaker_clustering(gmm_list, n_clusters=60)
```

**B. MFCC Variance Decomposition**

Computes inter/intra-speaker variance per dimension:
```python
inter_var, intra_var, variance_ratio = acoustic_dim_variance(gmm_list)
```

**Outputs:** `analysis_results/`
- `cluster_analysis.csv`: Cluster statistics
- `mfcc_variance.csv`: Variance per MFCC dimension
- `cluster_pca.png`: PCA projection
- `cluster_statistics.png`: Cluster distributions
- `mfcc_variance_ratio.png`: Variance ratio bar chart
- `phoneme_speaker_heatmap.png`: Phoneme-speaker matrix
- `cluster_pca_interactive.html`: Interactive PCA (requires browser)

---

## 📊 Output Files

### `cluster_analysis.csv`
```csv
cluster_id,n_components,n_unique_speakers,top_phoneme,phoneme_purity,cluster_type
0,246,187,aa,0.73,Phoneme-specific
1,189,142,sil,1.0,Phoneme-specific
...
```

**Columns:**
- `cluster_id`: Cluster index
- `n_components`: Number of GMM components in cluster
- `n_unique_speakers`: Number of different speakers
- `top_phoneme`: Most frequent phoneme
- `phoneme_purity`: Ratio of top phoneme
- `cluster_type`: Phoneme-specific / Mixed / Speaker-specific

---

### `mfcc_variance.csv`
```csv
MFCC_Dimension,Inter_Variance,Intra_Variance,Variance_Ratio
1,564.26,13613.78,0.041
2,68.56,3962.29,0.017
...
12,9.50,122.81,0.077
```

**Interpretation:**
- **High ratio**: Dimension discriminates speakers (inter > intra)
- **Low ratio**: Dimension encodes phoneme content (intra > inter)

---

## 🎨 Visualization

### Static Plots
```python
from visualization import (
    visualize_clustering_pca,
    plot_cluster_analysis,
    plot_variance_ratio,
    plot_phoneme_speaker_heatmap
)

# PCA projection
visualize_clustering_pca(all_means, cluster_labels, "pca.png")

# Variance ratio bar chart
plot_variance_ratio(variance_ratio, "variance.png")
```

---

### Interactive Visualization
```python
from visualization_interactive import visualize_clustering_interactive

# Generates interactive HTML with hover info
visualize_clustering_interactive(
    all_means, cluster_labels, speaker_ids,
    component_phonemes, cluster_df,
    save_path="pca_interactive.html"
)
```

Open `pca_interactive.html` in a web browser for interactive exploration.

---

## ⚙️ Configuration

### Key Parameters in `config.py`
```python
# Dataset
DATA_ROOT = "/path/to/TIMIT/data/TRAIN"

# Features
N_MFCC = 13
SAMPLE_RATE = 16000
HOP_LENGTH = 160   # 10ms frame shift
WIN_LENGTH = 400   # 25ms window

# GMM
N_COMPONENTS = 32  # Gaussians per speaker
COVARIANCE_TYPE = 'diag'

# Analysis
N_CLUSTERS = 60    # K-Means clusters

# Computation
N_JOBS = 8         # Parallel workers
```

---

### SLURM Configuration (`run_gmm.sh`)
```bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
```

Adjust based on your cluster resources.

---

## 🛠️ Extending the Toolkit

### Add Delta Features

Modify `feature_extraction.py`:
```python
import librosa.feature

# After extracting MFCC
delta = librosa.feature.delta(mfcc)
delta_delta = librosa.feature.delta(mfcc, order=2)
features = np.concatenate([mfcc, delta, delta_delta], axis=0)
```

Update `N_MFCC = 39` in `config.py`.

---

### Custom Analysis Functions

Add to `gmm_analysis.py`:
```python
def custom_analysis(gmm_list):
    """Your custom analysis."""
    # Implementation here
    pass
```

Call in `train.py`:
```python
custom_results = custom_analysis(gmm_list)
```

---

## 📋 Technical Notes

- **Phoneme Mapping:** Automatically maps TIMIT's 61 phonemes to 39 standard phonemes
- **Memory Requirements:** ~16GB RAM for 462 speakers
- **Runtime:** ~4-6 hours on 16 cores (full TIMIT TRAIN)
- **Tested On:** Ubuntu 24, Python 3.9

---

## 🐛 Troubleshooting

### Issue: "No module named 'librosa'"
```bash
pip install librosa soundfile
```

---

### Issue: "TIMIT directory not found"

Check `config.py` and ensure `DATA_ROOT` points to the correct path with structure:
```
TRAIN/DR*/SPEAKER/*.WAV
TRAIN/DR*/SPEAKER/*.PHN
```

---

### Issue: SLURM job fails

Check logs in `logs/gmm_*.out` and adjust memory/time in `run_gmm.sh`.

---

## 📄 License

MIT License - See [LICENSE](LICENSE) for details.

---

## 📧 Contact

For questions or issues, please open a GitHub issue or contact:

**Ming**  

---

## 🙏 Acknowledgments

- **TIMIT Corpus** by NIST
- **Habra Cluster**, University of Zurich
- Open-source libraries: scikit-learn, librosa, matplotlib, plotly


