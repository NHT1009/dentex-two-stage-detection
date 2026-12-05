"""
run_all.py — Chạy tự động toàn bộ pipeline: 01 -> 02 (3 detector) -> 02b -> 03 (3 classifier) -> 04.

  python run_all.py                 # chạy tất cả, BỎ QUA các bước đã hoàn thành (resume được)
  python run_all.py --force 03_swinv2 04_eval   # chạy lại các bước chỉ định
  python run_all.py --only 02_yolo26            # chỉ chạy 1 bước
  python run_all.py --status                    # xem tiến độ

Tính năng
  * Log từng bước: logs/<bước>.log ; trạng thái: logs/run_state.json ; tổng hợp: logs/run_all.log
  * Tự xử lý "CUDA out of memory": giảm batch_size một nửa, nhân đôi grad_accum (giữ batch hiệu dụng), thử lại tối đa 3 lần
  * Một mô hình lỗi KHÔNG làm dừng các mô hình khác
  * Giữ Windows không sleep trong lúc train (SetThreadExecutionState); vẫn nên cắm sạc
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # Windows console = cp1252 -> force UTF-8 for Vietnamese messages
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
STATE = LOGS / "run_state.json"
PY = sys.executable

EP1 = "40"  # số epoch cho mỗi mô hình Giai đoạn 1 (YOLO26, RF-DETR, D-FINE)
EP2 = "30"  # số epoch cho mỗi mô hình Giai đoạn 2 (ConvNeXt-V2, SwinV2, CAFormer)

# name, script, args, batch_size, grad_accum, needs
STEPS = [
    ("01_prepare", "01_prepare_data.py", [], None, None, []),
    ("02_yolo26", "02_train_stage1.py", ["--model", "yolo26", "--epochs", EP1], 4, None, ["01_prepare"]),
    ("02_rfdetr", "02_train_stage1.py", ["--model", "rfdetr", "--epochs", EP1], 2, 8, ["01_prepare"]),
    ("02_dfine", "02_train_stage1.py", ["--model", "dfine", "--epochs", EP1], 2, 4, ["01_prepare"]),
    ("02b_mine", "02b_mine_healthy_crops.py", [], None, None, ["02_yolo26|02_rfdetr|02_dfine"]),
    ("03_convnextv2", "03_train_stage2.py", ["--model", "convnextv2", "--epochs", EP2], 32, 1, ["02b_mine"]),
    ("03_swinv2", "03_train_stage2.py", ["--model", "swinv2", "--grad_ckpt", "--epochs", EP2], 8, 4, ["02b_mine"]),
    ("03_caformer", "03_train_stage2.py", ["--model", "caformer", "--epochs", EP2], 16, 2, ["02b_mine"]),
    ("04_eval", "04_evaluate_end2end.py", [], None, None,
     ["02_yolo26|02_rfdetr|02_dfine", "03_convnextv2|03_swinv2|03_caformer"]),
]
OOM_MARKERS = ("out of memory", "outofmemoryerror", "cuda error: out of memory", "cublas_status_alloc_failed")


def log(msg: str):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / "run_all.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(st: dict):
    LOGS.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")


def keep_awake(on: bool):
    if os.name != "nt":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def needs_ok(needs, st) -> bool:
    return all(any(st.get(n, {}).get("status") == "done" for n in alt.split("|")) for alt in needs)


def run_step(name, script, args, bs, accum, st) -> bool:
    logf = LOGS / f"{name}.log"
    for attempt in range(4):
        cmd = [PY, "-u", str(ROOT / script), *args]
        if bs:
            cmd += ["--batch_size", str(bs)]
        if accum:
            cmd += ["--grad_accum", str(accum)]
        log(f"START {name} (lần {attempt + 1}): {' '.join(cmd[2:])}  -> log: {logf.relative_to(ROOT)}")
        st[name] = {"status": "running", "started": datetime.now().isoformat(timespec="seconds"),
                    "cmd": " ".join(cmd[2:]), "attempt": attempt + 1}
        save_state(st)
        t0 = time.time()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        with open(logf, "a", encoding="utf-8", errors="replace") as f:
            f.write(f"\n===== {datetime.now()} | {' '.join(cmd)} =====\n")
            f.flush()
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
        mins = (time.time() - t0) / 60
        if rc == 0:
            st[name].update(status="done", minutes=round(mins, 1), finished=datetime.now().isoformat(timespec="seconds"))
            save_state(st)
            log(f"DONE  {name} sau {mins:.1f} phút")
            return True
        tail = logf.read_text(encoding="utf-8", errors="replace")[-6000:].lower()
        if any(m in tail for m in OOM_MARKERS) and bs and bs > 1:
            bs = max(1, bs // 2)
            accum = (accum or 1) * 2
            log(f"OOM   {name}: tràn VRAM -> thử lại với batch_size={bs}, grad_accum={accum}")
            continue
        st[name].update(status="failed", returncode=rc, minutes=round(mins, 1))
        save_state(st)
        log(f"FAIL  {name} (mã lỗi {rc}) sau {mins:.1f} phút — xem {logf.relative_to(ROOT)}")
        return False
    st[name].update(status="failed", reason="OOM sau 3 lần giảm batch")
    save_state(st)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", nargs="*", default=[], help="tên bước cần chạy lại")
    ap.add_argument("--only", nargs="*", default=None, help="chỉ chạy các bước này")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    st = load_state()
    if args.status:
        for name, *_ in STEPS:
            s = st.get(name, {})
            print(f"{name:15s} {s.get('status', 'pending'):8s} {s.get('minutes', ''):>7} phút  {s.get('cmd', '')}")
        return

    keep_awake(True)
    log(f"===== run_all bắt đầu | python: {PY}")
    try:
        for name, script, sargs, bs, accum, needs in STEPS:
            if args.only is not None and name not in args.only:
                continue
            if st.get(name, {}).get("status") == "done" and name not in args.force:
                log(f"SKIP  {name} (đã xong)")
                continue
            if not needs_ok(needs, st):
                log(f"SKIP  {name}: bước phụ thuộc chưa thành công ({needs})")
                st[name] = {"status": "blocked"}
                save_state(st)
                continue
            ok = run_step(name, script, sargs, bs, accum, st)
            if not ok and name == "01_prepare":
                log("Dừng: chuẩn bị dữ liệu thất bại.")
                break
    finally:
        keep_awake(False)
    log("===== run_all kết thúc. Tóm tắt:")
    for name, *_ in STEPS:
        s = st.get(name, {})
        log(f"   {name:15s} {s.get('status', 'pending'):8s} {s.get('minutes', '')}")


if __name__ == "__main__":
    main()
