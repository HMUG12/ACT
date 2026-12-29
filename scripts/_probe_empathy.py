"""临时探测5：解压并查看 EmpatheticDialogues CSV 结构"""
import os
import sys
import tarfile

tar_path = os.path.join(os.environ.get("MEMORA_DATA", "F:\\memora_data"), "raw", "empatheticdialogues.tar.gz")
print("tar 内文件:", tarfile.open(tar_path).getnames()[:10])

extract_dir = os.path.join(os.environ.get("MEMORA_DATA", "F:\\memora_data"), "raw", "empatheticdialogues")
os.makedirs(extract_dir, exist_ok=True)
with tarfile.open(tar_path) as tf:
    tf.extractall(extract_dir)

import glob
for f in glob.glob(os.path.join(extract_dir, "**", "*.csv"), recursive=True):
    print("CSV:", f)
    with open(f, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            print(f"  {line.rstrip()[:300]}")
            if i >= 3:
                break
