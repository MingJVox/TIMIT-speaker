"""
特征提取模块 - 处理 TIMIT 的 DR*/SPEAKER/ 两层结构
"""
import os
import numpy as np
import librosa
import pickle
from tqdm import tqdm
from joblib import Parallel, delayed
from utils.phoneme_mapper import map_phoneme

def parse_phn_file(phn_file, n_frames, hop_length=160):
    """解析 .PHN 文件，返回每帧的 phoneme 标签"""
    if not os.path.exists(phn_file):
        return ['UNK'] * n_frames
    
    frame_phonemes = []
    with open(phn_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            start_sample, end_sample, phoneme = int(parts[0]), int(parts[1]), parts[2]
            
            start_frame = start_sample // hop_length
            end_frame = end_sample // hop_length
            phoneme_39 = map_phoneme(phoneme)
            frame_phonemes.extend([phoneme_39] * (end_frame - start_frame))
    
    # 处理长度不匹配
    if len(frame_phonemes) < n_frames:
        frame_phonemes.extend([frame_phonemes[-1] if frame_phonemes else 'sil'] * (n_frames - len(frame_phonemes)))
    elif len(frame_phonemes) > n_frames:
        frame_phonemes = frame_phonemes[:n_frames]
    
    return frame_phonemes

def extract_mfcc_with_phoneme(wav_file, phn_file, n_mfcc=13, sr=16000, hop_length=160, win_length=400):
    """提取 MFCC 并对齐 phoneme"""
    y, _ = librosa.load(wav_file, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length, n_fft=win_length)
    mfcc = mfcc.T  # (n_frames, n_mfcc)
    phonemes = parse_phn_file(phn_file, n_frames=mfcc.shape[0], hop_length=hop_length)
    return mfcc, phonemes

def process_speaker(spk_full_path, spk_id, output_dir, n_mfcc, sr, hop_length, win_length):
    """处理单个说话人"""
    wav_files = [f for f in os.listdir(spk_full_path) if f.endswith('.WAV')]
    
    if not wav_files:
        return
    
    all_mfcc = []
    all_phonemes = []
    
    for wav_file in wav_files:
        wav_path = os.path.join(spk_full_path, wav_file)
        phn_path = wav_path.replace('.WAV', '.PHN')
        
        try:
            mfcc, phonemes = extract_mfcc_with_phoneme(wav_path, phn_path, n_mfcc, sr, hop_length, win_length)
            all_mfcc.append(mfcc)
            all_phonemes.append(phonemes)
        except Exception as e:
            print(f"Error processing {wav_path}: {e}")
            continue
    
    if not all_mfcc:
        return
    
    save_data = {'mfcc': all_mfcc, 'phoneme': all_phonemes, 'speaker': spk_id}
    save_path = os.path.join(output_dir, f"{spk_id}_features.pkl")
    with open(save_path, 'wb') as fp:
        pickle.dump(save_data, fp)

def extract_features_per_speaker(data_root, output_dir, n_mfcc=13, sr=16000, 
                                 hop_length=160, win_length=400, n_jobs=4, test_mode=False, test_n=10):
    """提取所有说话人特征（处理 DR*/SPEAKER/ 结构）"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 收集所有说话人路径: data_root/DR*/SPEAKER/
    speaker_paths = []
    for dr_dir in sorted(os.listdir(data_root)):
        dr_path = os.path.join(data_root, dr_dir)
        if not os.path.isdir(dr_path) or not dr_dir.startswith('DR'):
            continue
        for spk in sorted(os.listdir(dr_path)):
            spk_path = os.path.join(dr_path, spk)
            if os.path.isdir(spk_path):
                speaker_paths.append((spk_path, f"{dr_dir}_{spk}"))
    
    if test_mode:
        speaker_paths = speaker_paths[:test_n]
        print(f"🧪 TEST MODE: Processing {len(speaker_paths)} speakers")
    else:
        print(f"Processing {len(speaker_paths)} speakers")
    
    Parallel(n_jobs=n_jobs)(
        delayed(process_speaker)(spk_path, spk_id, output_dir, n_mfcc, sr, hop_length, win_length)
        for spk_path, spk_id in tqdm(speaker_paths, desc="Extracting features")
    )
    
    print(f"✅ Features saved to {output_dir}")
