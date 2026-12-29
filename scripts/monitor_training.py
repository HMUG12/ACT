"""CP4 训练资源监控（PB，T4.3 配套）

周期采集 GPU 利用率与显存占用，写入 CSV 日志，供 CP4 训练期间记录
显存峰值 / 资源占用（RTX A2000 8GB 约束校验）。

用法:
  python scripts/monitor_training.py --interval 5 --count 120     # 每 5s 采一次，共 120 次
  python scripts/monitor_training.py --interval 5 --duration 3600 # 或按时长（秒）
"""
import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MEMORA_DATA = "F:\\memora_data"
LOG_DIR = Path(MEMORA_DATA) / "logs"


def nvidia_smi_query() -> dict | None:
    """采集 GPU 状态；无 GPU/命令失败返回 None。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        parts = out.split(",")
        return {
            "gpu_util_pct": int(parts[0].strip()),
            "mem_used_mb": int(parts[1].strip()),
            "mem_total_mb": int(parts[2].strip()),
            "temp_c": int(parts[3].strip()),
        }
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description="CP4 训练资源监控")
    p.add_argument("--interval", type=float, default=5.0, help="采样间隔（秒）")
    p.add_argument("--count", type=int, default=0, help="采样次数（0=无限，配合 --duration）")
    p.add_argument("--duration", type=float, default=0, help="总时长（秒，0=无限）")
    args = p.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"training_monitor_{ts}.csv"

    n = args.count or float("inf")
    deadline = time.time() + args.duration if args.duration > 0 else float("inf")

    peak_util, peak_mem = 0, 0
    samples = 0
    print(f"监控开始 → {log_path}（间隔 {args.interval}s）")
    print("按下 Ctrl+C 停止")

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "gpu_util_pct", "mem_used_mb", "mem_total_mb", "temp_c"])
        try:
            while samples < n and time.time() < deadline:
                g = nvidia_smi_query()
                ts_row = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if g is None:
                    writer.writerow([ts_row, "", "", "", ""])
                    print(f"{ts_row}  [无 GPU/命令失败]")
                else:
                    writer.writerow([ts_row, g["gpu_util_pct"], g["mem_used_mb"], g["mem_total_mb"], g["temp_c"]])
                    peak_util = max(peak_util, g["gpu_util_pct"])
                    peak_mem = max(peak_mem, g["mem_used_mb"])
                    line = (f"{ts_row}  util={g['gpu_util_pct']:>3}%  "
                            f"mem={g['mem_used_mb']:>6}MB / {g['mem_total_mb']}MB  temp={g['temp_c']}C")
                    print(line, flush=True)
                f.flush()
                samples += 1
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n手动停止")

    if samples:
        print("-" * 60)
        print(f"采样 {samples} 次 | 峰值 GPU 利用率 {peak_util}% | 峰值显存 {peak_mem}MB")
        print(f"日志已保存 {log_path}")
    else:
        print("无采样，退出")


if __name__ == "__main__":
    main()
