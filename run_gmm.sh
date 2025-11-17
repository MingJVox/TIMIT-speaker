#!/bin/bash

echo "=========================================="
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "=========================================="

cd /data/minjin/TIMIT
source gmm_env/bin/activate

python --version
echo "Starting full pipeline (462 speakers)..."

time python train.py

echo "=========================================="
echo "Job finished: $(date)"
echo "=========================================="
