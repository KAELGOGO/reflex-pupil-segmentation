# Model handoff — Role 1 → Role 2 (Backend)

Files in `models/`:
- `best.pt` — deployed model: **U-Net + MobileNetV2** (ImageNet init), 6.6M params. PyTorch `state_dict` + metadata
  (config, val/test metrics, mean/std, input/output, reason for the choice).
- `best.onnx` — same weights, ONNX opset 17, dynamic batch, 26 MB. Checked against PyTorch (fp32, CPU) on 621 test
  frames: max |logit diff| 0.0006, no mask pixel differs.
- Per-experiment checkpoints (`unet_*.pt`) if you want to compare models.

**How you get them:** `*.pt` and `*.onnx` are excluded from git (`.gitignore`, file size), so they are not in the
repository. Role 1 sends them to you directly. Ask Role 1 if you have a copy dated before Dec 5.

## Changed on Dec 5
`best.*` used to be U-Net + ResNet18 (57 MB). If you already have that version, replace both files.
Input/output names, shapes and preprocessing are unchanged, so no code change is needed.

## Which model and why
Test set (4 people never seen in training): Dice 0.898, IoU 0.839, false pupil on 5% of closed-eye frames,
diameter error 1.25 px (in the 128 crop). The protocol's pick was ResNet18 (best validation Dice; test Dice 0.891,
false pupil on 14% of closed-eye frames). We ship MobileNetV2 because it is 2.2× smaller and guesses less on closed
eyes. This choice was made **after** seeing the test results, and all models are within noise of each other
(details in `reports/METHODOLOGY_RESULTS.md`).

## Input contract (identical to `data/processed/preprocess_config.json`)
1. Get a square eye crop centred on the iris, side ≈ `2.0 × iris diameter` (for example from MediaPipe Face Mesh
   iris landmarks, `refine_landmarks=True`).
2. **The crop must be in OpenCV BGR order.** MediaPipe, browsers and PIL give RGB: convert first with
   `crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)`, otherwise the gray weights are wrong and `channel="red"` reads blue.
3. `img = reflex_data.preprocess_eye_crop(crop, 128)` → grayscale uint8 128×128.
   `channel="red"` gave no clear benefit in our phone test; keep gray unless your own tests show otherwise.
4. `x = reflex_data.normalize(img, mean=0.45437, std=0.127302)` → float32.
5. Tensor shape **(1, 1, 128, 128)**.

## Output
- 1 logit per pixel, shape (1, 1, 128, 128). `sigmoid(logit) > 0.5` → pupil. Empty mask = no pupil found.
- Pupil diameter in the 128 crop: `d128 = 2 * sqrt(mask.sum() / pi)`.
- In mm, using the iris as a ruler (visible iris ≈ 11.7 mm): with crop side = 2 × iris,
  `d_mm ≈ d128 * 2 * 11.7 / 128`.

## PyTorch load example
```python
import sys, torch
sys.path.insert(0, "src")
import train  # build_model handles both smp encoders and the classic U-Net ("plain")
ckpt = torch.load("models/best.pt", map_location="cpu", weights_only=False)
m = train.build_model(ckpt["config"]["encoder"], None)
m.load_state_dict(ckpt["state_dict"]); m.eval()
```

## ONNX (recommended for the API — no smp dependency)
```python
import onnxruntime as ort, numpy as np
sess = ort.InferenceSession("models/best.onnx", providers=["CPUExecutionProvider"])
logits = sess.run(["logits"], {"input": x.astype(np.float32)})[0]  # x: (N,1,128,128)
pupil = 1 / (1 + np.exp(-logits)) > 0.5
```

## Must do in the app (from our tests)
1. **Reject too-dark frames.** If the mean gray of the 128 crop is below ~40 (0–255), do not use the frame. On the
   near-black frames of our phone clip this model "found" a pupil in 160 of 231 frames (median 3.4 mm).
2. **Treat an empty mask as a gap**, not as 0 mm. Skip it; do not report it.
3. **Optional minimum area: 40 px** in the 128 crop. Chosen on the validation set, it removes about a third to a half of the
   false pupils on closed eyes (val 3/8, test 3/6) and loses very few real pupils (val 2/538, test 1/509). It does not
   remove all of them, so also do step 4.
4. **Smooth over time**, e.g. a median of 5 consecutive frames (~0.2 s). Single frames jump by a median 0.26 mm and up to 2.9 mm.
5. **Measure under the light.** In visible light, a dark iris and its pupil look the same in the dark. Take the
   "before" diameter from the first ~0.2 s after the flash turns on (the pupil reacts after roughly 200–300 ms),
   **skipping the first ~80 ms while the camera exposure settles**, then the constriction. Record at ≥30 fps
   (60 is better) with the flash on. This is a hypothesis: our clips could not confirm it.
6. **Use full-resolution video** from the camera. Copying video through messaging apps shrinks it to ~480 px wide and
   the iris to ~40 px.

## Status and limits
- Phone test (1 person, 2 clips, compressed, no labels): in room light the pupil was not found. After a lamp, the model
  gave a blob of median ~3.2 mm whose size jumps between frames, and no light response could be shown.
  Details in `reports/METHODOLOGY_RESULTS.md`, figures in `reports/figures/phone_test/`, numbers in `reports/phone_test.log`.
- Trained on infrared lab frames; brown irises under white light are the hard case. Test on your own videos early.
- Not for PLR timing by itself: the model segments one frame at a time. Latency/constriction numbers come from the
  per-frame curve in the app repository's `ml/plr.py` (team plan).
