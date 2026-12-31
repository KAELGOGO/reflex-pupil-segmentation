"""Promote one trained checkpoint to the shipped models/best.pt + best.onnx.

train.py picks best.* by validation Dice (protocol). The deployed model is a separate decision
(size for on-device use, fewer false pupils on closed eyes), recorded here and in metrics.json.
Also redraws the per-subject and example figures for the deployed model.
Usage: python promote.py [checkpoint_name]
"""
import json
import sys

import torch

import train as T
import reflex_data as rd

REASON = ("Deployment choice: validation Dice of the ImageNet models was within 0.010; "
          "MobileNetV2 is 2.2x smaller and had fewer false pupils on closed eyes. "
          "Chosen after the test results were seen, so its test score is slightly optimistic.")


def verify_onnx_cpu(model, X, mean, std):
    """ONNX vs torch, both fp32 on CPU, on real frames -> (max |logit diff|, mask pixels that differ)."""
    import numpy as np
    import onnxruntime as ort
    m = model.cpu().eval()
    sess = ort.InferenceSession(str(T.MODELS / "best.onnx"), providers=["CPUExecutionProvider"])
    x = rd.normalize(X, mean, std)[:, None]
    with torch.no_grad():
        ref = np.concatenate([m(torch.from_numpy(x[i:i + 64])).numpy() for i in range(0, len(x), 64)])
    got = np.concatenate([sess.run(["logits"], {"input": x[i:i + 64]})[0] for i in range(0, len(x), 64)])
    return float(np.abs(ref - got).max()), int(((ref > 0) != (got > 0)).sum())


def main(name="unet_mobilenet_v2_imagenet"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(T.MODELS / f"{name}.pt", map_location=device, weights_only=False)
    model = T.build_model(ck["config"]["encoder"], None).to(device)
    model.load_state_dict(ck["state_dict"])
    mean, std = ck["mean"], ck["std"]

    data = rd.load_processed(T.PROCESSED)
    test = T.evaluate(model, data["test"], mean, std, device)
    metrics = json.loads((T.REPORTS / "metrics.json").read_text())
    row = next(r for r in metrics["rows"] if r["name"] == name)
    # self-check: same checkpoint as the training run
    assert abs(test["dice_pupil"] - row["test"]["dice_pupil"]) < 1e-3, (test["dice_pupil"], row["test"]["dice_pupil"])

    clean = {k: v for k, v in test.items() if not k.startswith("_")}
    torch.save({"state_dict": model.state_dict(), "config": ck["config"], "val_dice": ck["val_dice"],
                "test": clean, "mean": mean, "std": std, "img_size": rd.IMG_SIZE,
                "input": "grayscale uint8 128x128 -> x/255 -> (x-mean)/std, shape (1,1,128,128)",
                "output": "1 logit per pixel; sigmoid>0.5 = pupil", "selection": REASON}, T.MODELS / "best.pt")
    T.export_onnx(model, device, T.MODELS / "best.onnx")  # built-in check uses random input; re-check on real frames below
    diff, bad_px = verify_onnx_cpu(model, data["test"]["X"], mean, std)
    # bad_px is reported, not asserted: a pixel with a logit near 0 can flip on rounding alone
    assert diff < 1e-2, f"ONNX differs from torch on CPU: max {diff}, mask pixels {bad_px}"

    T.fig_per_subject(test["dice_per_subject"], T.FIGS / "dice_per_subject.png",
                      f"Dice per subject (test, deployed {ck['config']['encoder']})")
    T.fig_examples(data["test"], test, T.FIGS / "examples_best_worst.png")

    metrics.update({"deployed_model": name, "deployed_reason": REASON, "deployed_onnx_check": f"CPU fp32, {len(data['test']['X'])} test frames: max |logit diff| {diff:.5f}, {bad_px} mask pixels differ"})
    (T.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"best.pt/best.onnx <- {name} | params {T.count_params_m(model):.2f}M | test Dice {test['dice_pupil']:.4f} "
          f"IoU {test['iou_pupil']:.4f} FPR_closed {test['fpr_closed']:.3f} diam_err {test['diam_err_px']:.2f}px | "
          f"onnx CPU diff {diff:.5f}, mask px differ {bad_px}\nper subject: {test['dice_per_subject']} | pupil {test['n_pupil']} closed {test['n_closed']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
