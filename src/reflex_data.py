"""
reflex_data.py - data utilities for the REFLEX pupil-segmentation model.

Dataset
    R. Mazziotti et al., "Human and Mouse Eyes for Pupil Semantic Segmentation",
    Zenodo, 2021. doi:10.5281/zenodo.4488164. License: CC BY 4.0.

Used by
    notebooks/01_eda.ipynb            (EDA)
    notebooks/02_preprocessing.ipynb  (cleaning, split, arrays, augmentation)
    the training notebook             (PupilSegDataset, Augmenter, metrics)
    the backend at inference time     (preprocess_eye_crop + normalize ONLY)

Only numpy, pandas and opencv are needed. torch is imported lazily, so the EDA
and preprocessing notebooks run without it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ZENODO_URL = "https://zenodo.org/api/records/4488164/files/NN_human_mouse_eyes.zip/content"
ZIP_NAME = "NN_human_mouse_eyes.zip"
ZIP_MD5 = "ea9c8f53a285c08c9789d97280ad39ec"
DATASET_DIR = "NN_human_mouse_eyes"

HUMAN_EXP = "h"          # exp value for human eyes ('hf' and '2p' are mouse)
IMG_SIZE = 128           # human frames are already 128x128 eye crops
SEED = 42

# Subject-level split, chosen by search_subject_splits() in 02_preprocessing.ipynb:
# closest to 70/15/15 of the kept frames, val/test share of closed-eye frames close
# to the overall share, and the test set includes a subject from the crop_* setup.
SPLIT_SUBJECTS = {
    "train": [42, 43, 44, 48],
    "val": [49, 50],
    "test": [46, 51, 52, 53],
}

# Frames with an empty mask although the pupil is clearly visible (checked by eye).
# The 'suspect_empty' rule below already drops them; listed here for the report.
KNOWN_MISSING_LABELS = ["H-crop_img0036.jpg", "H-crop_s5_0154.jpg"]

# Guideline for the backend: in the training crops the iris diameter is about
# half of the crop width (median 64 px of 128). Crop a square of about
# CROP_TO_IRIS_RATIO x iris diameter around the iris centre, then resize to IMG_SIZE.
CROP_TO_IRIS_RATIO = 2.0


# ---------------------------------------------------------------------------
# Paths and download
# ---------------------------------------------------------------------------
def get_paths(root: str | Path) -> dict[str, Path]:
    """All project paths, relative to the project root (the folder holding data/ and src/)."""
    root = Path(root)
    raw = root / "data" / "raw"
    ds = raw / DATASET_DIR
    return {
        "root": root,
        "raw": raw,
        "zip": raw / ZIP_NAME,
        "dataset": ds,
        "frames": ds / "fullFrames",
        "masks": ds / "annotation" / "png",
        "csv": ds / "annotation" / "annotations.csv",
        "interim": root / "data" / "interim",
        "processed": root / "data" / "processed",
        "figures": root / "reports" / "figures",
    }


def _md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def ensure_dataset(root: str | Path, download: bool = True) -> dict[str, Path]:
    """Make sure the dataset is extracted under data/raw. Downloads it from Zenodo if missing."""
    p = get_paths(root)
    if p["csv"].exists():
        return p
    p["raw"].mkdir(parents=True, exist_ok=True)
    if not p["zip"].exists():
        if not download:
            raise FileNotFoundError(f"{p['zip']} not found and download=False")
        print(f"Downloading {ZIP_NAME} (246 MB) from Zenodo ...")
        urllib.request.urlretrieve(ZENODO_URL, p["zip"])
    md5 = _md5(p["zip"])
    if md5 != ZIP_MD5:
        raise ValueError(f"MD5 mismatch for {p['zip']}: {md5} != {ZIP_MD5}. Delete it and retry.")
    with zipfile.ZipFile(p["zip"]) as z:
        for name in z.namelist():  # refuse absolute paths or '..' before extracting
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise ValueError(f"Unsafe path in zip: {name}")
        z.extractall(p["raw"])
    return p


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def series_of(filename: str) -> str:
    """Recording series of a human frame.

    'crop_img', 'crop_s2' ... 'crop_s6' : pre-cropped sequences (subjects 42, 43, 44, 46)
    'ts'                                : frames named H-_<frame>_<YYYYmmddHHMMSS>.jpg
                                          (subjects 44, 48-53, recorded 2020-11-20)
    """
    stem = filename.rsplit(".", 1)[0]
    m = re.match(r"H-crop_(s\d+|img)_?\d+$", stem)
    if m:
        return "crop_" + m.group(1)
    if re.match(r"H-_\d+_\d{14}$", stem):
        return "ts"
    return "other"


def load_annotations(root: str | Path) -> pd.DataFrame:
    """annotations.csv for all experiments (human + mouse)."""
    return pd.read_csv(get_paths(root)["csv"])


def load_human_annotations(root: str | Path) -> pd.DataFrame:
    """Human rows only, plus series / frame number / timestamp parsed from the filename."""
    df = load_annotations(root)
    h = df[df["exp"] == HUMAN_EXP].copy().reset_index(drop=True)
    h["series"] = h["filename"].map(series_of)
    h["seq"] = np.where(h["series"] == "ts", "ts_" + h["sub"].astype(str), h["series"])
    fr = h["filename"].str.extract(r"^H-_(\d+)_\d{14}\.jpg$|(\d+)\.jpg$")
    h["frame_no"] = fr[0].fillna(fr[1]).astype(int)
    ts = h["filename"].str.extract(r"_(\d{14})\.jpg")[0]
    h["timestamp"] = pd.to_datetime(ts, format="%Y%m%d%H%M%S", errors="coerce")
    return h


# ---------------------------------------------------------------------------
# Image and mask I/O
# ---------------------------------------------------------------------------
def load_image(frames_dir: Path, filename: str) -> np.ndarray:
    """Grayscale frame as uint8 (H, W). Frames are stored as .jpg (not .png as the Zenodo page says)."""
    img = cv2.imread(str(Path(frames_dir) / filename), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(Path(frames_dir) / filename)
    return img


def load_mask(masks_dir: Path, filename: str) -> np.ndarray:
    """Binary pupil mask as uint8 {0, 1} (H, W). The pupil is stored in the RED channel (0/255)."""
    stem = filename.rsplit(".", 1)[0]
    m = cv2.imread(str(Path(masks_dir) / f"{stem}.png"), cv2.IMREAD_COLOR)  # BGR order
    if m is None:
        raise FileNotFoundError(Path(masks_dir) / f"{stem}.png")
    return (m[..., 2] > 127).astype(np.uint8)


# ---------------------------------------------------------------------------
# Per-image statistics (EDA)
# ---------------------------------------------------------------------------
def image_stats(img: np.ndarray, mask: np.ndarray) -> dict:
    """Brightness, sharpness and pupil-shape statistics for one frame."""
    H, W = mask.shape
    d = {
        "img_mean": float(img.mean()),
        "img_std": float(img.std()),
        "sat_frac": float((img >= 250).mean()),
        "lap_var": float(cv2.Laplacian(img, cv2.CV_64F).var()),  # sharpness
        "area": int(mask.sum()),
    }
    n, _, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    d["n_components"] = n - 1
    if d["area"] == 0:
        return d
    ys, xs = np.nonzero(mask)
    d.update(
        cx=float(xs.mean()), cy=float(ys.mean()),
        eq_diam=float(2 * np.sqrt(d["area"] / np.pi)),
        touch_border=int(xs.min() == 0 or ys.min() == 0 or xs.max() == W - 1 or ys.max() == H - 1),
        pupil_mean=float(img[mask > 0].mean()),
        rest_mean=float(img[mask == 0].mean()),
    )
    ring = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) - mask
    d["ring_mean"] = float(img[ring > 0].mean())
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    per = cv2.arcLength(c, True)
    d["circularity"] = float(4 * np.pi * cv2.contourArea(c) / (per ** 2 + 1e-9))
    return d


def compute_stats(h: pd.DataFrame, root: str | Path) -> pd.DataFrame:
    """image_stats for every row of h (takes ~30 s for the 4285 human frames)."""
    p = get_paths(root)
    rows = [image_stats(load_image(p["frames"], f), load_mask(p["masks"], f)) for f in h["filename"]]
    return pd.concat([h.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ---------------------------------------------------------------------------
# Label policy and split
# ---------------------------------------------------------------------------
def apply_label_policy(h: pd.DataFrame) -> pd.DataFrame:
    """Decide which frames are used, from the mask itself (not the blink/eye flags).

    pupil          mask not empty                         -> keep
    closed         mask empty, 'ts' series                -> keep as a 'no pupil' example
                   (checked by eye: almost all are closed or nearly closed eyes)
    suspect_empty  mask empty, 'crop_*' series            -> drop
                   (checked by eye: about 100 of these 153 show a clearly visible pupil,
                   so an empty mask would teach the model to miss real pupils)
    """
    h = h.copy()
    if "area" not in h:
        raise KeyError("Run compute_stats first (needs the 'area' column).")
    empty = h["area"] == 0
    crop = h["series"].str.startswith("crop")
    h["label_status"] = np.select([~empty, empty & ~crop], ["pupil", "closed"], default="suspect_empty")
    h["keep"] = h["label_status"] != "suspect_empty"
    h["has_pupil"] = (~empty).astype(int)
    return h


def search_subject_splits(kept: pd.DataFrame, target=(0.70, 0.15, 0.15), min_subjects: int = 2) -> pd.DataFrame:
    """Score every way of putting the subjects into train/val/test (3^10 = 59,049 options).

    score = |share - target| summed over the three splits
          + 0.5 * |closed-eye share in val/test - overall closed-eye share|
          + 0.05 if no crop_* subject is in test
    Lower is better. Needs the columns sub, series, label_status (after apply_label_policy).
    """
    import itertools
    s = kept.groupby("sub").agg(n=("filename", "size"),
                                closed=("label_status", lambda x: int((x == "closed").sum())),
                                crop=("series", lambda x: bool(x.str.startswith("crop").any())))
    subs, n, closed, crop = list(s.index), s["n"].to_numpy(), s["closed"].to_numpy(), s["crop"].to_numpy()
    N, overall = n.sum(), closed.sum() / n.sum()
    rows = []
    for a in itertools.product(range(3), repeat=len(subs)):
        a = np.array(a)
        if (a == 1).sum() < min_subjects or (a == 2).sum() < min_subjects:
            continue
        cnt = np.array([n[a == k].sum() for k in range(3)])
        if (cnt == 0).any():
            continue
        share = cnt / N
        cl = [closed[a == k].sum() / cnt[k] for k in range(3)]
        score = (np.abs(share - np.array(target)).sum() + 0.5 * (abs(cl[1] - overall) + abs(cl[2] - overall))
                 + (0 if crop[a == 2].any() else 0.05))
        rows.append({"score": round(float(score), 4),
                     "train": [subs[i] for i in np.where(a == 0)[0]],
                     "val": [subs[i] for i in np.where(a == 1)[0]],
                     "test": [subs[i] for i in np.where(a == 2)[0]],
                     "share_train/val/test": tuple(np.round(share, 3)),
                     "closed_train/val/test": tuple(np.round(cl, 3))})
    return pd.DataFrame(rows).sort_values("score", kind="stable").reset_index(drop=True)


def assign_split(h: pd.DataFrame, split_subjects: dict | None = None) -> pd.DataFrame:
    """Add a 'split' column (train/val/test) by subject, so no person is in two splits."""
    split_subjects = split_subjects or SPLIT_SUBJECTS
    lookup = {s: name for name, subs in split_subjects.items() for s in subs}
    h = h.copy()
    h["split"] = h["sub"].map(lookup)
    missing = h.loc[h["split"].isna(), "sub"].unique()
    if len(missing):
        raise ValueError(f"Subjects without a split: {missing}")
    return h


# ---------------------------------------------------------------------------
# Preprocessing (shared by training and the backend)
# ---------------------------------------------------------------------------
def preprocess_eye_crop(crop: np.ndarray, size: int = IMG_SIZE, channel: str = "gray") -> np.ndarray:
    """Eye crop (gray, BGR or BGRA, any size) -> uint8 (size, size) grayscale.

    channel='gray' : standard luminance conversion (what the training data looks like).
    channel='red'  : red channel only. For phone RGB video of dark (brown) irises the red
                     channel is the closest to infrared and gives more pupil/iris contrast.
                     Try both on your own eye videos and keep the better one.
    """
    if crop.ndim == 3:
        if channel == "red":
            crop = crop[..., 2]
        else:
            crop = cv2.cvtColor(crop[..., :3], cv2.COLOR_BGR2GRAY)
    if crop.dtype != np.uint8:
        crop = np.clip(crop, 0, 255).astype(np.uint8)
    if crop.shape != (size, size):
        interp = cv2.INTER_AREA if max(crop.shape) > size else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (size, size), interpolation=interp)
    return crop


def normalize(img_u8: np.ndarray, mean: float, std: float) -> np.ndarray:
    """uint8 image -> float32 model input: scale to 0-1, then standardise with the TRAIN mean/std."""
    return ((img_u8.astype(np.float32) / 255.0) - mean) / std


def build_arrays(h: pd.DataFrame, root: str | Path, size: int = IMG_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Stack frames and masks of h into X uint8 (N, size, size) and Y uint8 {0,1} (N, size, size)."""
    p = get_paths(root)
    X = np.empty((len(h), size, size), np.uint8)
    Y = np.empty((len(h), size, size), np.uint8)
    for i, f in enumerate(h["filename"]):
        img, m = load_image(p["frames"], f), load_mask(p["masks"], f)
        X[i] = preprocess_eye_crop(img, size)
        Y[i] = m if m.shape == (size, size) else cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return X, Y


def save_processed(out_dir: Path, X: np.ndarray, Y: np.ndarray, meta: pd.DataFrame, config: dict) -> None:
    """Write the arrays (one compressed .npz), the per-frame table and the preprocessing config."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"human_{X.shape[1]}.npz", X=X, Y=Y,
                        filename=meta["filename"].to_numpy(dtype=str),
                        split=meta["split"].to_numpy(dtype=str),
                        sub=meta["sub"].to_numpy())
    meta.to_csv(out_dir / "frames.csv", index=False)
    with open(out_dir / "preprocess_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_processed(processed_dir: str | Path, size: int = IMG_SIZE) -> dict[str, dict[str, np.ndarray]]:
    """{'train': {'X','Y','filename','sub'}, 'val': ..., 'test': ...} from the saved .npz."""
    z = np.load(Path(processed_dir) / f"human_{size}.npz")
    out = {}
    for s in ("train", "val", "test"):
        idx = z["split"] == s
        out[s] = {k: z[k][idx] for k in ("X", "Y", "filename", "sub")}
    return out


# ---------------------------------------------------------------------------
# Augmentation (training set only)
# ---------------------------------------------------------------------------
def _affine(img, mask, rng, max_rot=15, scale=(0.7, 1.2), max_shift=0.08):
    # scale down to 0.7: the crop_* subjects (most of train) are zoomed in ~1.3x more than
    # the ts subjects (iris ~80 px vs ~60 px), and val/test are mostly ts subjects.
    H, W = img.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-max_rot, max_rot), rng.uniform(*scale))
    M[:, 2] += rng.uniform(-max_shift, max_shift, 2) * (W, H)
    # Reflect at the border for both image and mask so they stay consistent
    # (a black constant border would look like a pupil).
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return img, mask


def _photometric(img, rng):
    x = img.astype(np.float32)
    x = (x - x.mean()) * rng.uniform(0.75, 1.25) + x.mean() + rng.uniform(-25, 25)  # contrast, brightness
    x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** rng.uniform(0.7, 1.5)              # gamma
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
    return np.clip(x, 0, 255).astype(np.uint8)


def _add_glint(x, rng, mask):
    """Bright specular spot, like the reflection of a phone flashlight on the cornea."""
    H, W = x.shape
    if mask.any() and rng.random() < 0.6:   # often on or next to the pupil
        ys, xs = np.nonzero(mask)
        cx, cy = xs.mean() + rng.normal(0, 4), ys.mean() + rng.normal(0, 4)
    else:
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
    r = rng.uniform(1.5, 5.0)
    yy, xx = np.mgrid[0:H, 0:W]
    spot = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2)))
    return np.maximum(x, spot * rng.uniform(200, 255))


def phone_effect(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Make an infrared lab frame look more like a phone video frame converted to grayscale.

    Each effect is applied with its own probability. The mask is not changed: a glint on the
    pupil is still pupil (the dataset masks also include the IR glints inside the pupil).
    """
    H, W = img.shape
    x = img.astype(np.float32)
    if rng.random() < 0.5:   # weaker pupil/iris contrast, as with dark irises under visible light
        x = (x - x.mean()) * rng.uniform(0.5, 0.85) + x.mean()
    if rng.random() < 0.4:   # uneven light from a flashlight held at an angle
        a = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:H, 0:W]
        ramp = ((xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a)) / (W / 2)
        x = x + ramp * rng.uniform(10, 35)
    if rng.random() < 0.5:   # lower effective resolution (eye far from the camera, digital zoom)
        f = rng.uniform(0.35, 0.7)
        small = cv2.resize(x, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:   # hand shake
        k = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        R = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        kernel = cv2.warpAffine(kernel, R, (k, k))
        x = cv2.filter2D(x, -1, kernel / max(kernel.sum(), 1e-6))
    if rng.random() < 0.5:   # flash reflection
        for _ in range(int(rng.integers(1, 3))):
            x = _add_glint(x, rng, mask)
    if rng.random() < 0.5:   # sensor noise in dim light
        x = x + rng.normal(0, rng.uniform(3, 12), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:   # video compression
        ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 76))])
        if ok:
            x = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return x


class Augmenter:
    """Train-time augmentation: flip + affine (image and mask), photometric, phone-style effect.

    Use the flags for the ablations in the team plan:
        Augmenter()                      full augmentation
        Augmenter(phone=False)           without the phone-style effect
        None (no augmenter at all)       without augmentation
    """

    def __init__(self, geometric: bool = True, photometric: bool = True, phone: bool = True,
                 p_phone: float = 0.5):
        self.geometric, self.photometric, self.phone, self.p_phone = geometric, photometric, phone, p_phone

    def __call__(self, img: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
        if self.geometric:
            if rng.random() < 0.5:      # left/right eye
                img, mask = img[:, ::-1], mask[:, ::-1]
            img, mask = _affine(np.ascontiguousarray(img), np.ascontiguousarray(mask), rng)
        if self.photometric:
            img = _photometric(img, rng)
        if self.phone and rng.random() < self.p_phone:
            img = phone_effect(img, mask, rng)
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)


# ---------------------------------------------------------------------------
# PyTorch dataset
# ---------------------------------------------------------------------------
def make_torch_dataset(X: np.ndarray, Y: np.ndarray, mean: float, std: float,
                       augment: Augmenter | None = None, seed: int = SEED):
    """torch Dataset returning (image float32 (1,H,W) normalised, mask float32 (1,H,W) in {0,1})."""
    import torch
    from torch.utils.data import Dataset, get_worker_info

    class PupilSegDataset(Dataset):
        def __init__(self):
            self._rng = None

        def __len__(self):
            return len(X)

        def _get_rng(self):
            if self._rng is None:   # one generator per DataLoader worker
                wi = get_worker_info()
                s = torch.initial_seed() % 2 ** 32 if wi is not None else seed
                self._rng = np.random.default_rng(s)
            return self._rng

        def __getitem__(self, i):
            img, m = X[i], Y[i]
            if augment is not None:
                img, m = augment(img, m, self._get_rng())
            x = torch.from_numpy(normalize(img, mean, std))[None]
            y = torch.from_numpy(m.astype(np.float32))[None]
            return x, y

    return PupilSegDataset()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-image Dice and IoU for binary masks of shape (N, H, W).

    Convention for closed-eye frames: if both prediction and ground truth are empty the score
    is 1; if only one of them is empty the score is 0. Report Dice on 'pupil' frames and the
    false-positive rate on 'closed' frames separately as well, so blinks don't inflate the mean.
    """
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum(axis=(1, 2)).astype(float)
    ps, gs = pred.sum(axis=(1, 2)).astype(float), gt.sum(axis=(1, 2)).astype(float)
    union = ps + gs - inter
    both_empty = (ps + gs) == 0
    dice = np.where(both_empty, 1.0, 2 * inter / np.maximum(ps + gs, 1))
    iou = np.where(both_empty, 1.0, inter / np.maximum(union, 1))
    return dice, iou


def equivalent_diameter(mask: np.ndarray) -> np.ndarray:
    """Diameter (px) of a circle with the same area as the mask; (N, H, W) -> (N,)."""
    area = mask.reshape(mask.shape[0], -1).sum(axis=1)
    return 2 * np.sqrt(area / np.pi)
