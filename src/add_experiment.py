"""Train one experiment from train.EXPERIMENTS without retraining the others, then refresh
metrics.json, results_table.csv, results_bar.png and training_curves.png (older curves come from train.log).
Usage: python add_experiment.py unet_plain_scratch | tee -a ../reports/train.log
"""
import json
import sys

import torch

import train as T
import reflex_data as rd


def histories_from_log():
    hist = {}
    for line in (T.REPORTS / "train.log").read_text(encoding="utf-8").splitlines():
        if "] epoch " not in line or " val_dice " not in line:
            continue
        name = line.split("[", 1)[1].split("]", 1)[0]
        w = line.split()
        h = hist.setdefault(name, {"train_loss": [], "val_dice": []})
        h["train_loss"].append(float(w[w.index("loss") + 1]))
        h["val_dice"].append(float(w[w.index("val_dice") + 1]))
    return hist


def main(name):
    cfg_exp = next(e for e in T.EXPERIMENTS if e["name"] == name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    pc = json.loads((T.PROCESSED / "preprocess_config.json").read_text())
    mean, std = pc["mean"], pc["std"]
    data = rd.load_processed(T.PROCESSED)
    metrics = json.loads((T.REPORTS / "metrics.json").read_text())
    hist_log = histories_from_log()  # read before this run's lines are appended to the log

    print(f"\n=== {name} ===", flush=True)
    model, best, hist, tt = T.train_one(cfg_exp, data, mean, std, device, 35, 32, 1e-3, 8, False)
    test = T.evaluate(model, data["test"], mean, std, device)
    torch.save({"state_dict": model.state_dict(), "config": cfg_exp, "val_dice": best["val_dice"],
                "mean": mean, "std": std}, T.MODELS / f"{name}.pt")
    row = {"name": name, "encoder": cfg_exp["encoder"], "weights": cfg_exp["weights"] or "random",
           "params_M": round(T.count_params_m(model), 2), "val_dice": round(best["val_dice"], 4),
           "best_epoch": best["epoch"] + 1, "train_time_s": round(tt, 1), "epochs_run": len(hist["val_dice"]),
           "test": {k: v for k, v in test.items() if not k.startswith("_")}}

    rows = [r for r in metrics["rows"] if r["name"] != name]
    for r in rows:
        r.setdefault("epochs_run", len(hist_log[r["name"]]["val_dice"]))
    rows.insert([e["name"] for e in T.EXPERIMENTS].index(name), row)
    metrics["rows"] = rows
    best_val = max(r["val_dice"] for r in rows if "ablation" not in r)
    if row["val_dice"] >= best_val:
        print("WARNING: this run has the highest val Dice, so the protocol's best model / ablations would change", flush=True)
    (T.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    T.write_results_csv(rows)
    T.fig_results_bar(rows, T.FIGS / "results_bar.png")
    T.fig_curves({r["name"]: hist if r["name"] == name else hist_log[r["name"]] for r in rows},
                 T.FIGS / "training_curves.png")
    t = row["test"]
    print(f"  -> {name}: {row['params_M']}M params, val Dice {row['val_dice']}, test Dice {t['dice_pupil']:.4f} "
          f"IoU {t['iou_pupil']:.4f} FPR_closed {t['fpr_closed']:.3f} diam_err {t['diam_err_px']:.2f}px, "
          f"{row['epochs_run']} epochs, {tt / row['epochs_run']:.1f} s/epoch", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
