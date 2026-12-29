"""Memora 环境自检脚本
用法: python scripts/check_env.py
输出: 硬件 / 软件 / 关键依赖 / 显存基线 一键检测

已知问题：Windows 下 torch 与 pyarrow/pandas 存在 DLL 加载顺序冲突
  - 症状：先 import torch 再 import pandas/datasets 会触发 0xC0000005 崩溃
  - 规避：本脚本（及项目入口）必须先 import pandas 再 import torch
"""
import os
import platform
import shutil
import sys
import importlib

# 兼容性修复：先加载 pandas/pyarrow，规避与 torch 的 DLL 冲突
import pandas  # noqa: F401


def check_dep(name):
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "?")
        return f"{name}=={ver}"
    except ImportError:
        return f"{name}: 未安装"


def main():
    print("=" * 60)
    print("Memora 环境自检报告")
    print("=" * 60)

    # 硬件
    print("\n[硬件]")
    print(f"  系统: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  Python: {sys.version.split()[0]}")
    total, _, free = shutil.disk_usage(".")
    print(f"  项目盘(E)剩余: {free / 1024**3:.1f} GB")

    # 磁盘方案验证（Q-REAL-001 / PD 终裁 #REAL-009）
    print("\n[磁盘方案验证]")
    for drive, label in [(r"F:\\", "F盘(数据盘)")]:
        try:
            _, _, f = shutil.disk_usage(drive)
            print(f"  {label}: 剩余 {f / 1024**3:.1f} GB "
                  f"({'达标(>=100GB)' if f / 1024**3 >= 100 else '不达标'})")
        except Exception as e:
            print(f"  {label}: 不可访问 ({e})")
    for d in [r"F:\hf_cache", r"F:\memora_data"]:
        print(f"  {'OK' if os.path.isdir(d) else 'MISSING'}: {d}")
    hf_home = os.environ.get("HF_HOME", "")
    print(f"  HF_HOME: {'OK -> ' + hf_home if hf_home else '未设置（新开终端后生效）'}")

    # GPU
    print("\n[GPU]")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  型号: {torch.cuda.get_device_name(0)}")
            print(f"  显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
            free, _ = torch.cuda.mem_get_info(0)
            print(f"  剩余显存: {free / 1024**3:.2f} GB")
            print(f"  CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}")
        else:
            print("  CUDA 不可用!")
    except ImportError:
        print("  torch 未安装!")

    # 关键依赖
    print("\n[关键依赖]")
    for pkg in ["pandas", "torch", "transformers", "datasets", "accelerate", "peft",
                "trl", "bitsandbytes", "numpy", "einops", "faiss"]:
        print(f"  {check_dep(pkg)}")

    # 导入顺序兼容性验证
    print("\n[导入顺序兼容性]")
    try:
        import datasets
        import transformers
        print("  pandas->torch->datasets->transformers: OK")
    except Exception as e:
        print(f"  FAIL: {e}")

    # GPU 冒烟
    print("\n[GPU 冒烟测试]")
    try:
        import torch
        x = torch.randn(512, 512, device="cuda")
        y = (x @ x.T).sum().item()
        del x
        torch.cuda.empty_cache()
        print(f"  张量运算: OK ({y:.2f})")
    except Exception as e:
        print(f"  张量运算: FAIL ({e})")

    print("\n" + "=" * 60)
    print("环境检查完成")


if __name__ == "__main__":
    main()
