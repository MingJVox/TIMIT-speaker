"""快速测试数据"""
import os
from config import DATA_ROOT

print(f"DATA_ROOT: {DATA_ROOT}")
print(f"Exists: {os.path.exists(DATA_ROOT)}")

if os.path.exists(DATA_ROOT):
    drs = [d for d in os.listdir(DATA_ROOT) if d.startswith('DR')]
    print(f"Found {len(drs)} DR directories: {drs}")
    
    if drs:
        first_dr = os.path.join(DATA_ROOT, drs[0])
        speakers = os.listdir(first_dr)[:3]
        print(f"Sample speakers in {drs[0]}: {speakers}")
        
        if speakers:
            spk_path = os.path.join(first_dr, speakers[0])
            files = os.listdir(spk_path)[:5]
            print(f"Sample files: {files}")
