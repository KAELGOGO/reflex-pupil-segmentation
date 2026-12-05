"""
train.py - REFLEX pupil segmentation training sweep (Role 1: Data & Model).

Runs the experiment matrix on the processed arrays (data/processed/human_128.npz),
selects the best model on validation Dice, evaluates on the test set once, exports
best.pt + best.onnx for the backend, and writes metrics, figures and a results table.

Usage (from anywhere; paths are resolved from this file):
    python src/train.py              # full sweep on GPU
    python src/train.py --smoke      # quick end-to-end check (1-2 min)
    python src/train.py --epochs 40 --batch 32

Builds on reflex_data.py (load_processed, make_torch_dataset, Augmenter, dice_iou,
equivalent_diameter) - nothing in that module is reimplemented here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import DiceLoss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import reflex_data as rd  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
SEED = 42

# Experiment matrix (team plan): classic U-Net from scratch (baseline), U-Net + ResNet18 random
# weights, + ResNet18 ImageNet, + MobileNetV2 ImageNet; ResNet34-ImageNet added to test a bigger
# encoder. The best main model (by val Dice) gets the two ablations (no augmentation, no phone effect).
EXPERIMENTS = [
    {"name": "unet_plain_scratch", "encoder": "plain", "weights": None, "aug": "full"},
    {"name": "unet_resnet18_scratch", "encoder": "resnet18", "weights": None, "aug": "full"},
    {"name": "unet_resnet18_imagenet", "encoder": "resnet18", "weights": "imagenet", "aug": "full"},
    {"name": "unet_mobilenet_v2_imagenet", "encoder": "mobilenet_v2", "weights": "imagenet", "aug": "full"},
    {"name": "unet_resnet34_imagenet", "encoder": "resnet34", "weights": "imagenet", "aug": "full"},
]
ABLATIONS = [
    {"suffix": "_noaug", "aug": "none", "label": "no augmentation"},
    {"suffix": "_nophone", "aug": "nophone", "label": "no phone effect"},
]


def seed_all(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_augmenter(kind: str):
    if kind == "full":
        return rd.Augmenter()
    if kind == "nophone":
        return rd.Augmenter(phone=False)
    return None  # "none"


class PlainUNet(nn.Module):
    """Classic U-Net (Ronneberger et al., 2015) with padding + BatchNorm; no backbone, random init."""

    def __init__(self, ch=(64, 128, 256, 512, 1024)):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.down = nn.ModuleList([block(i, o) for i, o in zip((1,) + ch[:-1], ch)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(o, i, 2, stride=2) for i, o in zip(ch[:-1], ch[1:])][::-1])
        self.dec = nn.ModuleList([block(2 * i, i) for i in ch[:-1]][::-1])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.down):
            x = b(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = nn.functional.max_pool2d(x, 2)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.head(x)


def build_model(encoder: str, weights):
    if encoder == "plain":
        return PlainUNet()
    # in_channels=1: smp adapts the (ImageNet) first conv to a single channel.
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=1, classes=1)


def count_params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def predict_masks(model, X, mean, std, device, batch=64):
    """Forward the raw uint8 frames (no augmentation) -> predicted binary masks (N,H,W) uint8."""
    model.eval()
    out = np.empty((len(X), X.shape[1], X.shape[2]), np.uint8)
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        t = torch.from_numpy(rd.normalize(xb, mean, std)).unsqueeze(1).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(t)
        out[i:i + batch] = (torch.sigmoid(logits).squeeze(1).float().cpu().numpy() > 0.5).astype(np.uint8)
    return out


def evaluate(model, split, mean, std, device):
    """Full metric set on one split. Pupil frames: gt mask non-empty; closed: gt empty."""
    X, Y, sub = split["X"], split["Y"], split["sub"]
    pred = predict_masks(model, X, mean, std, device)
    dice, iou = rd.dice_iou(pred, Y)
    has_pupil = Y.reshape(len(Y), -1).sum(1) > 0
    closed = ~has_pupil
    # diameter error on pupil frames
    diam_err = np.abs(rd.equivalent_diameter(pred) - rd.equivalent_diameter(Y))
    # Dice per subject on pupil frames
    per_sub = {}
    for s in np.unique(sub):
        m = has_pupil & (sub == s)
        if m.any():
            per_sub[int(s)] = float(dice[m].mean())
    pred_area = pred.reshape(len(pred), -1).sum(1)
    return {
        "dice_pupil": float(dice[has_pupil].mean()) if has_pupil.any() else float("nan"),
        "iou_pupil": float(iou[has_pupil].mean()) if has_pupil.any() else float("nan"),
        "fpr_closed": float((pred_area[closed] > 0).mean()) if closed.any() else float("nan"),
        "diam_err_px": float(diam_err[has_pupil].mean()) if has_pupil.any() else float("nan"),
        "dice_per_subject": per_sub,
        "n_pupil": int(has_pupil.sum()),
        "n_closed": int(closed.sum()),
        "_dice": dice, "_pred": pred, "_has_pupil": has_pupil,  # kept in memory for figures
    }


def train_one(cfg, data, mean, std, device, epochs, batch, lr, patience, smoke):
    seed_all()
    aug = make_augmenter(cfg["aug"])
    tr = data["train"]
    train_ds = rd.make_torch_dataset(tr["X"], tr["Y"], mean, std, augment=aug)
    # num_workers=0: the Dataset is a closure class (not picklable on Windows spawn),
    # and the frames are tiny and already in RAM, so a worker pool is not worth it.
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0,
                          pin_memory=device.type == "cuda", drop_last=True)

    model = build_model(cfg["encoder"], cfg["weights"]).to(device)
    dice_loss = DiceLoss(mode="binary")
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    hist = {"train_loss": [], "val_dice": []}
    best = {"val_dice": -1.0, "state": None, "epoch": -1}
    bad = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(xb)
                loss = dice_loss(logits, yb) + bce(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * xb.size(0)
        sched.step()
        val = evaluate(model, data["val"], mean, std, device)
        hist["train_loss"].append(running / max(len(train_dl.dataset), 1))
        hist["val_dice"].append(val["dice_pupil"])
        improved = val["dice_pupil"] > best["val_dice"]
        if improved:
            best = {"val_dice": val["dice_pupil"],
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "epoch": ep}
            bad = 0
        else:
            bad += 1
        print(f"  [{cfg['name']}] epoch {ep + 1}/{epochs} "
              f"loss {hist['train_loss'][-1]:.4f} val_dice {val['dice_pupil']:.4f}"
              f"{'  *' if improved else ''}", flush=True)
        if smoke or bad >= patience:
            break
    train_time = time.time() - t0
    model.load_state_dict(best["state"])
    return model, best, hist, train_time


def fig_curves(histories, path):
    plt.figure(figsize=(9, 4))
    plt.subplot(1, 2, 1)
    for name, h in histories.items():
        plt.plot(h["train_loss"], label=name)
    plt.title("Train loss"); plt.xlabel("epoch"); plt.legend(fontsize=7)
    plt.subplot(1, 2, 2)
    for name, h in histories.items():
        plt.plot(h["val_dice"], label=name)
    plt.title("Val Dice (pupil frames)"); plt.xlabel("epoch"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def fig_results_bar(rows, path):
    names = [r["name"] for r in rows]
    plt.figure(figsize=(8, 4))
    x = np.arange(len(names))
    plt.bar(x - 0.2, [r["test"]["dice_pupil"] for r in rows], 0.4, label="test Dice")
    plt.bar(x + 0.2, [r["test"]["iou_pupil"] for r in rows], 0.4, label="test IoU")
    plt.xticks(x, names, rotation=30, ha="right", fontsize=7)
    plt.ylim(0, 1.15); plt.legend(ncol=2, loc="upper center"); plt.title("Test Dice / IoU (pupil frames)")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def fig_per_subject(per_sub, path, title="Dice per subject (test)"):
    subs = sorted(per_sub)
    plt.figure(figsize=(6, 3.5))
    plt.bar([str(s) for s in subs], [per_sub[s] for s in subs])
    plt.ylim(0, 1); plt.ylabel("test Dice"); plt.xlabel("subject")
    plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def fig_examples(split, ev, path):
    X, Y = split["X"], split["Y"]
    pupil_idx = np.where(ev["_has_pupil"])[0]
    order = pupil_idx[np.argsort(ev["_dice"][pupil_idx])]
    worst, best = order[:4], order[-4:][::-1]
    pick = list(best) + list(worst)
    titles = [f"best d={ev['_dice'][i]:.2f}" for i in best] + [f"worst d={ev['_dice'][i]:.2f}" for i in worst]
    plt.figure(figsize=(12, 3.2))
    for col, (i, ttl) in enumerate(zip(pick, titles)):
        ax = plt.subplot(1, 8, col + 1)
        ax.imshow(X[i], cmap="gray")
        ax.contour(Y[i], levels=[0.5], colors="lime", linewidths=1.0)      # ground truth
        ax.contour(ev["_pred"][i], levels=[0.5], colors="red", linewidths=1.0)  # prediction
        ax.set_title(ttl, fontsize=8); ax.axis("off")
    plt.suptitle("green = ground truth, red = prediction", fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def export_onnx(model, device, path):
    model.eval()
    dummy = torch.zeros(1, 1, rd.IMG_SIZE, rd.IMG_SIZE, device=device)
    torch.onnx.export(model, dummy, str(path), input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    # verify against torch on a random input; reference runs on a CPU copy so GPU TF32 noise is not counted
    import copy
    import onnxruntime as ort
    x = torch.randn(2, 1, rd.IMG_SIZE, rd.IMG_SIZE)
    with torch.no_grad():
        ref = copy.deepcopy(model).float().cpu().eval()(x).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"input": x.numpy()})[0]
    return float(np.abs(ref - got).max())


def write_results_csv(rows):
    import csv
    with open(REPORTS / "results_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "encoder", "weights", "params_M", "val_dice", "test_dice", "test_iou", "fpr_closed",
                    "diam_err_px", "best_epoch", "epochs_run", "train_time_s", "sec_per_epoch"])
        for r in rows:
            t = r["test"]
            w.writerow([r["name"], r["encoder"], r["weights"], r["params_M"], r["val_dice"],
                        round(t["dice_pupil"], 4), round(t["iou_pupil"], 4), round(t["fpr_closed"], 4),
                        round(t["diam_err_px"], 2), r["best_epoch"], r["epochs_run"], r["train_time_s"],
                        round(r["train_time_s"] / r["epochs_run"], 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, tiny subset, skip ablations")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    cfg = json.loads((PROCESSED / "preprocess_config.json").read_text())
    mean, std = cfg["mean"], cfg["std"]
    print(f"device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) "
          f"mean={mean} std={std}", flush=True)

    data = rd.load_processed(PROCESSED)
    for s in ("train", "val", "test"):
        print(f"  {s}: {len(data[s]['X'])} frames, subjects {sorted(set(data[s]['sub'].tolist()))}", flush=True)

    if args.smoke:  # shrink to a fast end-to-end check
        for s in ("train", "val", "test"):
            data[s] = {k: v[:64] for k, v in data[s].items()}
        experiments = EXPERIMENTS[:1]
        ablations = []
        epochs = 1
    else:
        experiments, ablations, epochs = EXPERIMENTS, ABLATIONS, args.epochs

    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    rows, histories, trained = [], {}, {}

    for cfg_exp in experiments:
        print(f"\n=== {cfg_exp['name']} ===", flush=True)
        model, best, hist, tt = train_one(cfg_exp, data, mean, std, device,
                                           epochs, args.batch, args.lr, args.patience, args.smoke)
        test = evaluate(model, data["test"], mean, std, device)
        params = count_params_m(model)
        torch.save({"state_dict": model.state_dict(), "config": cfg_exp,
                    "val_dice": best["val_dice"], "mean": mean, "std": std}, MODELS / f"{cfg_exp['name']}.pt")
        row = {"name": cfg_exp["name"], "encoder": cfg_exp["encoder"],
               "weights": cfg_exp["weights"] or "random", "params_M": round(params, 2),
               "val_dice": round(best["val_dice"], 4), "best_epoch": best["epoch"] + 1,
               "train_time_s": round(tt, 1), "epochs_run": len(hist["val_dice"]),
               "test": {k: v for k, v in test.items() if not k.startswith("_")}}
        rows.append(row); histories[cfg_exp["name"]] = hist; trained[cfg_exp["name"]] = (model, test)
        print(f"  -> test Dice {test['dice_pupil']:.4f} IoU {test['iou_pupil']:.4f} "
              f"FPR_closed {test['fpr_closed']:.3f} diam_err {test['diam_err_px']:.2f}px", flush=True)

    # best of the main experiments by val Dice -> run ablations with the same encoder/weights
    best_row = max(rows, key=lambda r: r["val_dice"])
    best_cfg = next(e for e in experiments if e["name"] == best_row["name"])
    print(f"\nBest main model: {best_row['name']} (val Dice {best_row['val_dice']})", flush=True)

    for ab in ablations:
        cfg_ab = {**best_cfg, "name": best_cfg["name"] + ab["suffix"], "aug": ab["aug"]}
        print(f"\n=== {cfg_ab['name']} ({ab['label']}) ===", flush=True)
        model, best, hist, tt = train_one(cfg_ab, data, mean, std, device,
                                           epochs, args.batch, args.lr, args.patience, args.smoke)
        test = evaluate(model, data["test"], mean, std, device)
        torch.save({"state_dict": model.state_dict(), "config": cfg_ab,
                    "val_dice": best["val_dice"], "mean": mean, "std": std}, MODELS / f"{cfg_ab['name']}.pt")
        rows.append({"name": cfg_ab["name"], "encoder": cfg_ab["encoder"],
                     "weights": cfg_ab["weights"] or "random", "params_M": round(count_params_m(model), 2),
                     "val_dice": round(best["val_dice"], 4), "best_epoch": best["epoch"] + 1,
                     "train_time_s": round(tt, 1), "epochs_run": len(hist["val_dice"]), "ablation": ab["label"],
                     "test": {k: v for k, v in test.items() if not k.startswith("_")}})
        histories[cfg_ab["name"]] = hist
        print(f"  -> test Dice {test['dice_pupil']:.4f}", flush=True)

    # best.pt + best.onnx from the chosen main model
    best_model, best_test = trained[best_row["name"]]
    torch.save({"state_dict": best_model.state_dict(), "config": best_cfg,
                "val_dice": best_row["val_dice"], "test": {k: v for k, v in best_test.items() if not k.startswith("_")},
                "mean": mean, "std": std, "img_size": rd.IMG_SIZE,
                "input": "grayscale uint8 128x128 -> x/255 -> (x-mean)/std, shape (1,1,128,128)",
                "output": "1 logit per pixel; sigmoid>0.5 = pupil"}, MODELS / "best.pt")
    onnx_diff = export_onnx(best_model, device, MODELS / "best.onnx") if not args.smoke else None

    # figures
    fig_curves(histories, FIGS / "training_curves.png")
    fig_results_bar(rows, FIGS / "results_bar.png")
    fig_per_subject(best_test["dice_per_subject"], FIGS / "dice_per_subject.png")
    fig_examples(data["test"], best_test, FIGS / "examples_best_worst.png")

    # machine-readable outputs
    (REPORTS / "metrics.json").write_text(json.dumps(
        {"best_model": best_row["name"], "onnx_max_abs_diff_vs_torch": onnx_diff, "rows": rows}, indent=2))
    write_results_csv(rows)

    print(f"\nDONE. best={best_row['name']} test Dice {best_test['dice_pupil']:.4f}. "
          f"onnx max|diff| vs torch = {onnx_diff}. Files in models/ and reports/.", flush=True)


if __name__ == "__main__":
    main()
