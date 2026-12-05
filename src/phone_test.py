"""Quick test of the trained models on real phone video (no ground truth, so no Dice).

Eye crop: template-tracks one eye from a hand-picked reference frame; square crop = 2x iris
diameter (same rule as BACKEND_CONTRACT), resized to 128. Runs ResNet18 / MobileNetV2 on the
gray and red channel. Diameter in mm uses the iris as a ruler (average visible iris ~11.7 mm).
Outputs reports/figures/phone_test/*.png (contain eye crops of the person recorded).
"""
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

import train as T
import reflex_data as rd
from compare_models import load, MODELS

VIDEO_DIR = T.ROOT.parents[1]          # .../Reflex
OUT = T.FIGS / "phone_test"
IRIS_MM = 11.7
MIN_SCORE = 0.6                        # template-match score below this = eye not found / blink
MIN_BRIGHT = 40                        # mean gray of the eye crop (0-255); darker = camera sees nothing
# shortcut: eye position + iris size picked by hand per clip; use MediaPipe iris landmarks for new clips.
CLIPS = {
    "Kelvin_A": dict(ref_t=4.0, eye=(130, 412), iris=42),
    "Kelvin_B": dict(ref_t=14.0, eye=(118, 393), iris=43),
}


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps, frames = cap.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    assert frames, f"cannot read {path}"
    return frames, fps


def track(frames, fps, ref_t, eye, iris):
    ref = cv2.cvtColor(frames[int(ref_t * fps)], cv2.COLOR_BGR2GRAY)
    tw, th = int(1.8 * iris), int(1.2 * iris)
    x, y = eye
    tpl = ref[y - th // 2:y - th // 2 + th, x - tw // 2:x - tw // 2 + tw]
    # search only near the reference eye, so the other eye / nostril can't win; if the head moves
    # further than this the score drops and the frame is marked invalid (fail safe)
    win = 2 * iris
    x0, y0 = max(0, x - tw // 2 - win), max(0, y - th // 2 - win)
    centers, scores = [], []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[y0:y - th // 2 + th + win, x0:x - tw // 2 + tw + win]
        _, s, _, loc = cv2.minMaxLoc(cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED))
        centers.append((x0 + loc[0] + tw // 2, y0 + loc[1] + th // 2))
        scores.append(s)
    return np.array(centers), np.array(scores)


def crop(f, c, side):
    p = cv2.copyMakeBorder(f, side, side, side, side, cv2.BORDER_REPLICATE)
    x0, y0 = c[0] - side // 2 + side, c[1] - side // 2 + side
    return p[y0:y0 + side, x0:x0 + side]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {k: load(v, device) for k, v in MODELS.items()}
    ref_example = rd.load_processed(T.PROCESSED)["test"]["X"][0]

    results = {}
    for clip, cfg in CLIPS.items():
        frames, fps = read_frames(VIDEO_DIR / f"{clip}.mp4")
        centers, scores = track(frames, fps, **cfg)
        side = 2 * cfg["iris"]
        crops = [crop(f, c, side) for f, c in zip(frames, centers)]
        crop_bright = np.array([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).mean() for c in crops])
        valid = (scores >= MIN_SCORE) & (crop_bright >= MIN_BRIGHT)
        bright = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean() for f in frames])
        X = {ch: np.stack([rd.preprocess_eye_crop(c, 128, channel=ch) for c in crops]) for ch in ("gray", "red")}
        preds = {}
        for mname, (m, mean, std) in models.items():
            for ch in ("gray", "red"):
                pr = T.predict_masks(m, X[ch], mean, std, device)
                d_mm = rd.equivalent_diameter(pr) * (side / 128) / cfg["iris"] * IRIS_MM
                preds[(mname, ch)] = (pr, d_mm)
        results[clip] = dict(fps=fps, valid=valid, scores=scores, bright=bright, X=X, preds=preds)

        print(f"\n== clip {clip[-1]}: {len(frames)} frames @ {fps:.1f} fps, eye tracked in {valid.mean():.0%} "
              f"(score>={MIN_SCORE}, crop brightness>={MIN_BRIGHT}), iris {cfg['iris']} px in source video")
        for (mname, ch), (pr, d) in preds.items():
            det = (pr.reshape(len(pr), -1).sum(1) > 0) & valid
            dv = d[det]
            med = f"{np.median(dv):.1f} mm (IQR {np.percentile(dv, 25):.1f}-{np.percentile(dv, 75):.1f})" if len(dv) else "-"
            dark = (crop_bright < MIN_BRIGHT) & (pr.reshape(len(pr), -1).sum(1) > 0)
            dark_txt = (f" | rejected dark frames: pupil 'found' in {dark.sum()}/{(crop_bright < MIN_BRIGHT).sum()}, "
                        f"median {np.median(d[dark]):.1f} mm") if dark.any() else ""
            print(f"  {mname:11s} {ch:4s}: pupil found in {det.sum() / max(valid.sum(), 1):6.1%} of tracked frames, diameter {med}{dark_txt}")

    # figure 1: crops + predictions on sampled tracked frames
    picks = []
    for clip, r in results.items():
        idx = np.where(r["valid"])[0]
        if clip == "Kelvin_B":                      # bright part only (dim part is black)
            idx = idx[r["bright"][idx] > 60]
        picks += [(clip, i) for i in idx[np.linspace(0, len(idx) - 1, 5).astype(int)]] if len(idx) else []
    rows = [("input (gray)", None, "gray"), ("ResNet18 gray", "ResNet18", "gray"), ("MobileNetV2 gray", "MobileNetV2", "gray"),
            ("ResNet18 red", "ResNet18", "red"), ("MobileNetV2 red", "MobileNetV2", "red")]
    n = len(picks) + 1
    fig, ax = plt.subplots(len(rows), n, figsize=(1.55 * n, 1.6 * len(rows) + 0.6))
    for r_i, (rname, mname, ch) in enumerate(rows):
        a = ax[r_i, 0]
        a.imshow(ref_example, cmap="gray", vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([])
        a.set_ylabel(rname, fontsize=8)
        if r_i == 0:
            a.set_title("training data\n(infrared)", fontsize=8)
        for c_i, (clip, i) in enumerate(picks, start=1):
            res = results[clip]
            a = ax[r_i, c_i]
            a.imshow(res["X"][ch][i], cmap="gray", vmin=0, vmax=255)
            if mname:
                pr, d = res["preds"][(mname, ch)]
                if pr[i].any():
                    a.imshow(np.ma.masked_where(pr[i] == 0, pr[i]), cmap=plt.matplotlib.colors.ListedColormap(["red"]), alpha=0.5)
                    a.set_title(f"{d[i]:.1f} mm", fontsize=7)
                else:
                    a.set_title("nothing", fontsize=7)
            elif r_i == 0:
                a.set_title(f"{clip[-1]} t={i / res['fps']:.1f}s", fontsize=8)
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Phone video vs trained models (red = predicted pupil). No ground truth: judge by eye.", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "phone_examples.png", dpi=130); plt.close(fig)

    # figure 2: diameter over time
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 3 * len(results)), squeeze=False)
    for a, (clip, r) in zip(axes[:, 0], results.items()):
        t = np.arange(len(r["valid"])) / r["fps"]
        for (mname, ch), (pr, d) in r["preds"].items():
            y = np.where(r["valid"] & (pr.reshape(len(pr), -1).sum(1) > 0), d, np.nan)
            a.plot(t, y, ".", ms=3, label=f"{mname} {ch}")
        a2 = a.twinx(); a2.plot(t, r["bright"], color="gray", alpha=0.4, lw=1); a2.set_ylabel("frame brightness", fontsize=7, color="gray")
        a.set_title(f"clip {clip[-1]}", fontsize=9); a.set_ylabel("pupil diameter (mm)"); a.set_xlabel("time (s)")
        a.set_ylim(0, 10); a.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "phone_diameter_over_time.png", dpi=130); plt.close(fig)
    onset_check(results.get("Kelvin_B"))
    print("\nsaved figures to", OUT)

def onset_check(r, key=("MobileNetV2", "gray")):
    """Light-onset clip: diameter right after the light vs 1-3 s later, frame-to-frame jitter, onset strip figure."""
    if r is None:
        return
    pr, d = r["preds"][key]
    fps = r["fps"]
    on = int(np.argmax(np.diff(r["bright"]) > 20)) + 1          # first frame after the light jumps on
    ok = r["valid"] & (pr.reshape(len(pr), -1).sum(1) > 0)
    i = np.where(ok)[0]
    jump = np.abs(np.diff(d[i]))[np.diff(i) == 1]
    early = d[i[(i >= on) & (i < on + int(0.25 * fps))]]
    late = d[i[(i >= on + int(1 * fps)) & (i < on + int(3 * fps))]]
    print()
    print(f"== light onset ({key[0]} {key[1]}): light on at t={on / fps:.2f}s")
    print(f"  first 0.25 s: {np.round(early, 1)} mm (mean {early.mean():.2f}) | 1-3 s later: mean {late.mean():.2f} SD {late.std():.2f} mm")
    print(f"  frame-to-frame |change| ({1000 / fps:.0f} ms): median {np.median(jump):.2f}, 90th pct {np.percentile(jump, 90):.2f}, max {jump.max():.2f} mm")
    idx = list(range(on, on + 40, 2))
    fig, ax = plt.subplots(2, len(idx) // 2, figsize=(1.3 * len(idx) // 2, 3.2))
    for k, a in zip(idx, ax.ravel()):
        a.imshow(cv2.equalizeHist(r["X"][key[1]][k]), cmap="gray")
        if pr[k].any():
            a.contour(pr[k], levels=[0.5], colors="red", linewidths=0.8)
        a.set_title(f"+{(k - on) / fps * 1000:.0f} ms  {d[k]:.1f}", fontsize=6)
        a.axis("off")
    fig.suptitle(f"After light onset ({key[0]}, contrast stretched). Title: time since light on, diameter mm", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phone_light_onset.png", dpi=150)
    plt.close(fig)



if __name__ == "__main__":
    main()
