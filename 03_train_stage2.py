"""
03_train_stage2.py — Stage 2: single-tooth pathology classification (timm backbones).

Classes: Healthy, Caries, Deep Caries, Periapical Lesion, Impacted.

Three paradigms:
  --model convnextv2 : ConvNeXt-V2 Tiny (pure modern ConvNet, FCMAE pre-training)     224 px
  --model swinv2     : SwinV2-Base window12to16 192->256 (hierarchical ViT)            256 px
  --model caformer   : CAFormer-S36 (MetaFormer hybrid: conv token-mixer + attention)   224 px
  (extra)  eva02     : EVA-02 Tiny/14 336 (MIM ViT)                                      336 px
Override any of them with --timm_name.

Imbalance: Focal Loss (gamma=2) with per-class alpha = inverse-sqrt frequency
(or --loss wce for class-weighted cross-entropy).
Augmentation (medically safe): CLAHE, mild rotation/scale/translation (+-10 deg), brightness/
contrast/gamma, horizontal flip (pathology is side-agnostic at crop level). No vertical flip,
no colour jitter, no elastic warps.

Logs Accuracy, Macro-F1, Weighted-F1, Macro AUC-ROC (+ params, latency) of the best checkpoint on
the VALIDATION crops to results/stage2_benchmark.csv.

Examples (6 GB GPU):
  python 03_train_stage2.py --model convnextv2 --epochs 40 --batch_size 32
  python 03_train_stage2.py --model swinv2 --epochs 40 --batch_size 8 --grad_accum 4 --grad_ckpt
  python 03_train_stage2.py --model caformer --epochs 40 --batch_size 16 --grad_accum 2
"""
from __future__ import annotations

import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dental_utils import (require_cuda, DATA_STAGE2, RESULTS, ROOT, RUNS, STAGE2_CLASSES, append_csv, count_params_m,
                          get_device, load_json, measure_latency, read_image, DISEASE_GT_JSON)

MODELS = {
    "convnextv2": ("convnextv2_tiny.fcmae_ft_in22k_in1k", 224, 32, 1, 2e-4),
    "swinv2": ("swinv2_base_window12to16_192to256.ms_in22k_ft_in1k", 256, 8, 4, 5e-5),
    "caformer": ("caformer_s36.sail_in22k_ft_in1k", 224, 16, 2, 1e-4),
    "eva02": ("eva02_tiny_patch14_336.mim_in22k_ft_in1k", 336, 16, 2, 1e-4),
}


# --------------------------------------------------------------------------------------
class CropDataset:
    def __init__(self, df: pd.DataFrame, img_size: int, mean, std, train: bool):
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        self.paths = [str(ROOT / p) for p in df["path"]]
        self.labels = df["label_idx"].astype(int).to_numpy()
        aug = []
        if train:
            aug = [
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
                A.Affine(rotate=(-10, 10), scale=(0.92, 1.08), translate_percent=(-0.04, 0.04), p=0.7),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                A.RandomGamma(gamma_limit=(85, 115), p=0.3),
                A.HorizontalFlip(p=0.5),
                A.GaussianBlur(blur_limit=(3, 3), p=0.1),
            ]
        self.tf = A.Compose(aug + [A.Resize(img_size, img_size, interpolation=cv2.INTER_AREA),
                                   A.Normalize(mean=mean, std=std), ToTensorV2()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(read_image(self.paths[i]), cv2.COLOR_BGR2RGB)
        return self.tf(image=img)["image"], int(self.labels[i])


class FocalLoss:
    def __init__(self, alpha, gamma: float = 2.0):
        import torch
        self.alpha = torch.as_tensor(alpha, dtype=torch.float32)
        self.gamma = gamma

    def __call__(self, logits, target):
        import torch.nn.functional as F
        logp = F.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        p_t = logp_t.exp()
        a = self.alpha.to(logits.device)[target]
        return (-a * (1 - p_t) ** self.gamma * logp_t).mean()


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    y_pred = probs.argmax(1)
    labels = list(range(num_classes))
    aucs = []
    for c in labels:
        pos = (y_true == c)
        if 0 < pos.sum() < len(y_true):
            aucs.append(roc_auc_score(pos.astype(int), probs[:, c]))
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
            "macro_auc": float(np.mean(aucs)) if aucs else float("nan")}


def predict(model, loader, device):
    import torch
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                out = model(x.to(device, non_blocking=True))
            probs.append(torch.softmax(out.float(), 1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def save_confusion(y, probs, classes, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, probs.argmax(1), labels=list(range(len(classes))))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax,
                vmin=0, vmax=1, cbar_kws={"label": "row-normalised"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def build_model(timm_name: str, num_classes: int, img_size: int, pretrained: bool = True):
    import timm
    kw = {}
    if timm_name.startswith(("swin", "eva", "vit", "deit")):
        kw["img_size"] = img_size
    try:
        model = timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes, drop_path_rate=0.1, **kw)
    except Exception as e:  # noqa: BLE001
        if kw:
            print(f"[stage2] img_size override not supported ({e}); using pretrained default size")
            kw = {}
            model = timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes, drop_path_rate=0.1)
        else:
            raise
    return model, kw


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--timm_name", default=None)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--loss", choices=["focal", "wce"], default="focal")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (saves VRAM)")
    ap.add_argument("--allow_no_healthy", action="store_true",
                    help="train even if 02b (Healthy mining) was not run (4 disease classes only)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    require_cuda()

    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    timm_default, img_default, bs_default, acc_default, lr_default = MODELS[args.model]
    timm_name = args.timm_name or timm_default
    img_size = args.img_size or img_default
    bs = args.batch_size or bs_default
    accum = args.grad_accum or acc_default
    lr = args.lr or lr_default
    name = args.name or args.model
    device = get_device(args.device)
    out_dir = RUNS / "stage2" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(DATA_STAGE2 / "train.csv")
    va_df = pd.read_csv(DATA_STAGE2 / "val.csv")
    if (tr_df["label"] == "Healthy").sum() == 0 and not args.allow_no_healthy:
        raise SystemExit("No 'Healthy' crops found. Run 02b_mine_healthy_crops.py first "
                         "(or pass --allow_no_healthy for a 4-class disease-only model).")
    classes = STAGE2_CLASSES
    K = len(classes)
    counts = np.bincount(tr_df["label_idx"], minlength=K).astype(float)
    print(f"[stage2] train class counts: {dict(zip(classes, counts.astype(int)))}")
    print(f"[stage2] val   class counts: {dict(zip(classes, np.bincount(va_df['label_idx'], minlength=K)))}")
    w = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1) / K) ** 0.5, 0.0)
    w = w / w[counts > 0].mean()
    print(f"[stage2] class weights (alpha): {np.round(w, 3).tolist()}")

    model, create_kwargs = build_model(timm_name, K, img_size)
    if args.grad_ckpt and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    model.to(device)
    cfg = model.pretrained_cfg
    mean, std = list(cfg.get("mean", (0.485, 0.456, 0.406))), list(cfg.get("std", (0.229, 0.224, 0.225)))

    tr_ds = CropDataset(tr_df, img_size, mean, std, train=True)
    va_ds = CropDataset(va_df, img_size, mean, std, train=False)
    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=args.workers, pin_memory=True,
                       drop_last=True, persistent_workers=args.workers > 0)
    va_dl = DataLoader(va_ds, batch_size=bs * 2, shuffle=False, num_workers=args.workers, pin_memory=True,
                       persistent_workers=args.workers > 0)

    if args.loss == "focal":
        crit = FocalLoss(w, args.gamma)
    else:
        ce = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
        crit = lambda lo, y: ce(lo.float(), y)  # noqa: E731

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    steps = args.epochs * max(1, len(tr_dl) // accum)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    ckpt_path = out_dir / "best.pt"
    best, best_epoch, bad = -1.0, 0, 0
    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for it, (x, y) in enumerate(tr_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                loss = crit(model(x), y) / accum
            scaler.scale(loss).backward()
            if (it + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            tot += loss.item() * accum
        yv, pv = predict(model, va_dl, device)
        m = compute_metrics(yv, pv, K)
        history.append({"epoch": epoch, "train_loss": tot / max(len(tr_dl), 1), **m})
        print(f"[stage2] ep {epoch:3d} loss {tot / max(len(tr_dl), 1):.4f} | val acc {m['accuracy']:.4f} "
              f"mF1 {m['macro_f1']:.4f} wF1 {m['weighted_f1']:.4f} AUC {m['macro_auc']:.4f} ({time.time() - t0:.0f}s)")
        if m["macro_f1"] > best:
            best, best_epoch, bad = m["macro_f1"], epoch, 0
            gtinfo = load_json(DISEASE_GT_JSON)
            torch.save({"state_dict": model.state_dict(), "timm_name": timm_name, "img_size": img_size,
                        "classes": classes, "mean": mean, "std": std, "create_kwargs": create_kwargs,
                        "pad_ratio": gtinfo["pad_ratio"], "crop_size": gtinfo["crop_size"], "epoch": epoch},
                       ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[stage2] early stopping at epoch {epoch} (best epoch {best_epoch})")
                break
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    train_min = (time.time() - t_start) / 60

    # ---------- final validation of the best checkpoint ----------
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    yv, pv = predict(model, va_dl, device)
    m = compute_metrics(yv, pv, K)
    from sklearn.metrics import classification_report
    rep = classification_report(yv, pv.argmax(1), labels=list(range(K)), target_names=classes, digits=4,
                                zero_division=0)
    (out_dir / "val_classification_report.txt").write_text(rep, encoding="utf-8")
    print(rep)
    save_confusion(yv, pv, classes, RESULTS / f"stage2_confusion_val_{name}.png", f"{name} — validation")

    x0 = torch.randn(1, 3, img_size, img_size, device=device)

    def _fwd(_):
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device == "cuda"):
            model(x0)
    lat = measure_latency(_fwd, [None], warmup=10, runs=100)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "model": args.model, "timm_name": timm_name,
           "weights": str(ckpt_path), "img_size": img_size, "epochs_run": len(history), "best_epoch": best_epoch,
           "loss": args.loss, "batch_size": bs, "grad_accum": accum, "split": "val",
           "Accuracy": round(m["accuracy"], 4), "Macro_F1": round(m["macro_f1"], 4),
           "Weighted_F1": round(m["weighted_f1"], 4), "Macro_AUC": round(m["macro_auc"], 4),
           "Params_M": round(count_params_m(model), 2), "Latency_ms": round(lat, 2),
           "train_minutes": round(train_min, 1),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    print("\n" + "\n".join(f"  {k:>12}: {v}" for k, v in row.items()))
    append_csv(RESULTS / "stage2_benchmark.csv", row)


if __name__ == "__main__":
    main()
