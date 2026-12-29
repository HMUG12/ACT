"""下载 nanosarvam 源文件（绕过 git 的 SSL 网络问题）
用法: python scripts/fetch_nanosarvam.py
"""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/cneuralnetwork/nanosarvam/master/"
FILES = ["model.py", "train.py", "requirements.txt", "README.md"]
DEST = os.path.join("src", "nanosarvam")

os.makedirs(DEST, exist_ok=True)
for name in FILES:
    url = BASE + name
    path = os.path.join(DEST, name)
    urllib.request.urlretrieve(url, path)
    size = os.path.getsize(path)
    print(f"OK {name} ({size} bytes)")

print("done")
