"""Side-by-side test-set comparison: U-Net ResNet18 (val-selected) vs U-Net MobileNetV2.

Picks frames fairly (typical, where each model wins, closed eyes, hardest) so the figure
is not cherry-picked. Output: reports/figures/compare_resnet18_vs_mobilenet.png
"""
import csv

import numpy as np
import torch
import matplotlib.pyplot as plt

import train as T
import reflex_data as rd

MODELS = {"ResNet18": "unet_resnet18_imagenet", "MobileNetV2": "unet_mobilenet_v2_imagenet"}


def load(name, device):
    ck = torch.load(T.MODELS / f"{name}.pt", map_location=device, weights_only=False)
    m = T.build_model(ck["config"]["encoder"], None).to(device)
    m.load_state_dict(ck["state_dict"])
    return m, ck["mean"], ck["std"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = rd.load_processed(T.PROCESSED)["test"]
    X, Y = test["X"], test["Y"]
    has = Y.reshape(len(Y), -1).sum(1) > 0

    preds, dice = {}, {}
    for label, name in MODELS.items():
        m, mean, std = load(name, device)
        preds[label] = T.predict_masks(m, X, mean, std, device)
        dice[label] = rd.dice_iou(preds[label], Y)[0]

    # self-check: must reproduce the test Dice in results_table.csv (right checkpoints loaded)
    table = {r["model"]: float(r["test_dice"]) for r in csv.DictReader(open(T.REPORTS / "results_table.csv"))}
    for label, name in MODELS.items():
        got = dice[label][has].mean()
        assert abs(got - table[name]) < 2e-3, (name, got, table[name])
        print(f"{label}: test Dice {got:.4f} (table {table[name]:.4f})")

    dr, dm = dice["ResNet18"], dice["MobileNetV2"]
    pi, ci = np.where(has)[0], np.where(~has)[0]
    area = {k: v.reshape(len(v), -1).sum(1) for k, v in preds.items()}

    picks = []  # (index, column header)
    avg = (dr + dm) / 2
    med = pi[np.argsort(np.abs(avg[pi] - np.median(avg[pi])))[:2]]
    picks += [(i, "typical") for i in med]
    picks += [(i, "MobileNet better") for i in pi[np.argsort(dr[pi] - dm[pi])][:2]]
    picks += [(i, "ResNet better") for i in pi[np.argsort(dm[pi] - dr[pi])][:2]]
    r_fp = ci[(area["ResNet18"][ci] > 0) & (area["MobileNetV2"][ci] == 0)][:2]
    m_fp = ci[(area["MobileNetV2"][ci] > 0) & (area["ResNet18"][ci] == 0)][:1]
    picks += [(i, "closed eye") for i in list(r_fp) + list(m_fp)]
    picks += [(pi[np.argmin(avg[pi])], "hardest")]

    rows = [("Input", None, None), ("Ground truth", Y, "lime"),
            ("ResNet18", preds["ResNet18"], "red"), ("MobileNetV2", preds["MobileNetV2"], "red")]
    n = len(picks)
    fig, axes = plt.subplots(4, n, figsize=(1.6 * n, 7))
    for c, (i, head) in enumerate(picks):
        for r, (rname, masks, color) in enumerate(rows):
            ax = axes[r, c]
            ax.imshow(X[i], cmap="gray", vmin=0, vmax=255)
            if masks is not None:
                ax.imshow(np.ma.masked_where(masks[i] == 0, masks[i]), cmap=plt.matplotlib.colors.ListedColormap([color]), alpha=0.45)
            if r == 0:
                ax.set_title(f"{head}\nsub {test['sub'][i]}", fontsize=8)
            elif r >= 2:
                d = dr[i] if rname == "ResNet18" else dm[i]
                txt = f"Dice {d:.2f}" if has[i] else ("empty OK" if area[rname][i] == 0 else "FALSE PUPIL")
                ax.set_title(txt, fontsize=8, color="black" if has[i] or area[rname][i] == 0 else "red")
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(rname, fontsize=9)
    fig.suptitle("Test set (subjects never seen in training). Green = human label, red = model prediction.", fontsize=10)
    fig.tight_layout()
    out = T.FIGS / "compare_resnet18_vs_mobilenet.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    print("closed frames:", len(ci), "| ResNet18 FP:", int((area["ResNet18"][ci] > 0).sum()),
          "| MobileNetV2 FP:", int((area["MobileNetV2"][ci] > 0).sum()))
    print("saved", out)


if __name__ == "__main__":
    main()
