import os

DATA_ROOT = "/path/to/TIMIT/data/TRAIN"  # Update this path

# 输出目录（也改到 /data/minjin/TIMIT）

PROJECT_ROOT = "/path/to/project"  # Update this path

FEATURE_OUTPUT = os.path.join(PROJECT_ROOT, "features")

GMM_OUTPUT = os.path.join(PROJECT_ROOT, "speaker_gmms")

ANALYSIS_OUTPUT = os.path.join(PROJECT_ROOT, "analysis_results")

TEST_OUTPUT = os.path.join(PROJECT_ROOT, "test_results")

N_MFCC = 13

SAMPLE_RATE = 16000

HOP_LENGTH = 160

WIN_LENGTH = 400



N_COMPONENTS = 32

COVARIANCE_TYPE = 'diag'

N_CLUSTERS = 60



N_JOBS = 8

TEST_MODE = False

TEST_N_SPEAKERS = 10


import os

def create_directories():
    # 确保这里缩进是4个空格，且没有混用制表符
    for dir_path in [FEATURE_OUTPUT, GMM_OUTPUT, ANALYSIS_OUTPUT, TEST_OUTPUT]:
        os.makedirs(dir_path, exist_ok=True)
