# REFLEX — Methodology & Results (Role 1 draft)

Draft of the Methodology, Results, and the accuracy part of Discussion. All numbers come from training on an
NVIDIA RTX 3060 (12 GB) and can be regenerated with the scripts in `src/` (`train.py` for the main sweep,
`add_experiment.py` for the classic U-Net row, `compare_models.py`, `promote.py`, `phone_test.py`); GPU
non-determinism (`cudnn.benchmark`) means a re-run gives slightly different numbers. Figures are in
`reports/figures/` and are cited here by file name; the Report lead assigns the final figure numbers.
References in brackets refer to the list at the end.

## Methodology

### Dataset
We use the human subset of the *Human and Mouse Eyes for Pupil Semantic Segmentation* dataset [1], from the
MEYE pupillometry project [2], published on Zenodo under CC BY 4.0. Human frames (`exp == "h"`) are 4,285
images from 10 subjects, already cropped to 128×128 grayscale eye regions recorded under 850 nm infrared
light. Pupil masks are stored in the red channel (binarised at 127). The mouse data was not used. We did not
find an ethics-approval or consent statement for the human recordings in the dataset record or in the parts
of [2] we read; the data is public and identifies no one by name, but eye images are biometric data, so we use
it only for this coursework and do not redistribute it.

**Exploratory analysis** (`notebooks/01_eda.ipynb`, with NumPy [3], pandas [4] and Matplotlib [5]; figures in `reports/figures/eda/`).
- **Sizes and subjects.** All frames are 128×128 and the eye box covers the whole image. Frames are spread
  unevenly over the 10 subjects: 63% come from subjects 42, 43 and 44 (`eda_images_per_subject`). The set has
  755 frames flagged as blinks and 618 empty masks. One frame per subject with its mask is shown in
  `eda_samples_with_masks`.
- **The pupil is small.** Median equivalent diameter 23 px (IQR 18–25 px, range 4–34 px; `eda_pupil_diameter`),
  and it sits in a narrow band of the crop (`eda_pupil_position_heatmap`).
- **Class imbalance.** Pupil pixels are 2.0% of all pixels (median 2.5% of a frame that has a pupil;
  `eda_class_imbalance`). Mitigation: Dice loss [6], and Dice/IoU computed per image.
- **Why infrared makes it easy.** The pupil is the darkest region (median gray level 42, vs 74 for the ring of
  iris around it and 122 for the rest; `eda_brightness_pupil_vs_rest`). This does not hold for dark irises
  under visible light, which is the main risk for the phone app.
- **Redundancy.** Consecutive frames of one recording are near-duplicates (median correlation 0.85–0.99 per
  series, vs 0.26 for random frames of different people; `eda_frame_redundancy`). Mitigation: split by subject.
- **Label quality.** Each image was labelled by one of five annotators, with polygons in some series and
  ellipses in others, and a few very small masks miss most of the pupil (`eda_label_tiny_masks`). A Dice of
  1.0 is therefore not attainable.
- **Crop scale.** The median iris diameter is 64 px of the 128 px crop, which sets the crop rule used by the
  app: a square of side ≈ 2× the iris diameter, for example from MediaPipe iris landmarks [7].

### Labelling policy
Masks, not the dataset's `blink`/`eye` flags, define the label: a non-empty mask is a pupil frame; an empty
mask in the time-series (`ts`) recordings is a genuine closed eye and is kept as a negative example. Empty
masks in the pre-cropped (`crop_*`) recordings were dropped: a by-eye check found ~100 of these 153 frames
show a clearly visible pupil (`eda_label_empty_mask_examples`, `eda_label_empty_mask_sequences`,
`eda_label_all_crop_empty_masks`), so treating them as "no pupil" would teach the model to miss real pupils.
The team plan suggested keeping all blink frames as "no pupil" examples; the masks show that would mislabel
these frames. After cleaning, 4,132 frames remain (3,667 pupil, 465 closed; 153 dropped).

### Preprocessing
Frames are kept at native 128×128: they are already eye crops, and 128 is divisible by 32 for the encoders.
The team plan suggested resizing to 192×192; that would only upscale the same pixels and make training
~2.25× slower. Pixels are scaled to [0,1] and standardised with the training-set statistics (mean 0.4544,
std 0.1273). Random frames of each split after preprocessing: `eda/prep_sanity_check`.

### Split
Split **by subject** so no person appears in two splits (consecutive frames of one person are near-identical;
a random split would leak and inflate scores): train = {42, 43, 44, 48} (2,848 frames, 68.9%),
val = {49, 50} (663, 16.0%), test = {46, 51, 52, 53} (621, 15.0%). With 10 subjects of very different
sizes, the assignment was chosen by scoring all 59,049 ways to place the subjects, with at least two subjects in
validation and in test. The score adds the distance from the planned 70/15/15 shares, half the gap between the
closed-eye share of validation/test and that of the whole set, and a small penalty if no `crop_*` subject is in
test. The best-scoring assignment is used; it keeps a `crop_*` subject (46) in the test set.

### Augmentation (training set only)
Horizontal flip; affine (rotation ±15°, shift ±8%, scale 0.7–1.2×, reduced because the `crop_*` recordings
that make up most of the training frames are more zoomed-in than the `ts` recordings that make up validation
and three of the four test subjects); photometric (contrast, brightness, gamma, blur); and a "phone effect"
that imitates visible-light phone video (reduced pupil/iris contrast, uneven lighting, lower effective
resolution, motion blur, specular glints, sensor noise, JPEG compression). Masks follow the geometric
transforms; photometric and phone effects leave the mask unchanged. The transforms use OpenCV [8]. Examples:
`eda/prep_augmentation`.

### Model and training
Five main models, following the team plan: (1) a classic U-Net [9] trained from scratch as the baseline
(64–1024 channels, padded convolutions with BatchNorm, 31M parameters), and U-Nets from
`segmentation_models_pytorch` [10] with (2) a ResNet18 encoder [11], random weights, (3) ResNet18, ImageNet [12]
weights, (4) MobileNetV2 [13], ImageNet weights (light enough for phones), and (5) ResNet34 [11], ImageNet
weights (added to test whether a bigger encoder helps). All take a single input channel and give one output
logit per pixel. Implementation in PyTorch [14]. Loss = Dice loss [6] + binary cross-entropy (Dice handles
the class imbalance). AdamW [15] (lr 1e-3, weight decay 1e-4), cosine learning-rate schedule [16], mixed
precision, batch 32, up to 35 epochs with early stopping (patience 8) on validation Dice. The two ablations
(no augmentation, no phone effect) were run on the main model with the best validation Dice. The classic
U-Net was trained after the others with the identical pipeline, seed and settings. Model selection used
**validation Dice only**; the test set was scored once per model at the end.

**Deployed model.** Separately from this protocol, the model shipped to the app is U-Net MobileNetV2 (reasons
in Results). That decision was taken after the test results were known, so its test score is a slightly
optimistic estimate.

### Metrics
Dice and IoU are computed per image and averaged over **pupil frames only**; closed-eye frames are scored
separately by the **false-positive rate** (the fraction of closed-eye frames where the model predicts any
pupil). We also report **Dice per subject** (test has only 4 people, so the mean hides variance) and the
**equivalent-diameter error** in pixels (diameter of a circle with the mask's area).

### Real phone video check
Phone video has no ground-truth masks, so this is a qualitative sanity check, not a benchmark. The clips were used
only to test the trained model, never to train or label it, in line with the lecturer's public-data-only rule. One team
member recorded two clips of their own eyes with a phone front camera: (A) normal room light, looking at the
lens, 19 s; (B) a dark room, then a desk lamp switched on, 21 s. The clips were copied from the phone to the
training computer, and the copy arrived compressed (478×850 px, ~25 fps, iris only ~42 px wide), as is typical
when video is sent through a messaging app. The recordings stay with the member who made them, are not published,
and only eye crops appear in figures. One eye was tracked by
template matching from a hand-picked reference frame (search limited to the area around that eye; frames with
a weak match, or with a mean crop brightness below 40/255, were rejected), cropped square at 2× the iris
diameter, and resized to 128×128 (OpenCV [8]). ResNet18 and MobileNetV2 were run on the gray and on the red channel.
Diameter in mm uses the iris as a ruler, assuming a visible iris diameter of about 11.7 mm [17]. Console
output of this run: `reports/phone_test.log`.

## Results

### Main experiments and ablations
Test reported once. Bold = best value per column. (`reports/results_table.csv`, `results_bar`, `training_curves`.)

| Model | Encoder | Weights | Params (M) | Val Dice | Test Dice | Test IoU | FPR (closed) | Diam. err (px) | s / epoch |
|---|---|---|---|---|---|---|---|---|---|
| U-Net, classic (baseline) | — | random | 31.0 | 0.923 | **0.903** | **0.844** | 0.098 | **1.15** | 18.9 |
| U-Net | ResNet18 | random | 14.3 | 0.919 | 0.887 | 0.819 | 0.143 | 1.46 | 6.9 |
| U-Net (val-selected) | ResNet18 | ImageNet | 14.3 | **0.924** | 0.891 | 0.823 | 0.143 | 1.47 | 6.8 |
| U-Net (deployed) | MobileNetV2 | ImageNet | **6.6** | 0.917 | 0.898 | 0.839 | 0.054 | 1.25 | 7.7 |
| U-Net | ResNet34 | ImageNet | 24.4 | 0.914 | 0.891 | 0.826 | 0.089 | 1.41 | 8.2 |
| ablation: no augmentation | ResNet18 | ImageNet | 14.3 | 0.919 | 0.895 | 0.836 | **0.045** | 1.24 | **4.5** |
| ablation: no phone effect | ResNet18 | ImageNet | 14.3 | 0.918 | 0.895 | 0.833 | 0.071 | 1.27 | 5.9 |

Seconds per epoch include the validation pass (batch 32, mixed precision); early stopping ended runs after
12 to 20 epochs. The ablations were run on the val-selected ResNet18, not on the deployed MobileNetV2.

### Deployed model
Validation Dice of the five main models lies within 0.010 (0.914–0.924), less than the epoch-to-epoch swing of
a single model (see Discussion). We deploy MobileNetV2 because it has 2.2× fewer parameters than ResNet18
(6.6M vs 14.3M; ONNX file 26 MB vs 57 MB) and 4.7× fewer than the classic U-Net, and it predicts the fewest
false pupils on closed eyes among the main models (6 of 112 frames, vs 16 for ResNet18 and 11 for the classic
U-Net). ONNX export check (ONNX Runtime [18], fp32 on CPU, 621 test frames): max |logit difference| vs PyTorch 0.0006, no mask
pixel differs.

### Per-subject (test)
Deployed MobileNetV2: 46 = 0.97, 51 = 0.89, 52 = 0.90, 53 = 0.88 (`dice_per_subject`).
Val-selected ResNet18: 46 = 0.97, 51 = 0.89, 52 = 0.88, 53 = 0.86. 509 pupil and 112 closed frames.
The spread (0.86–0.97) over only 4 people shows the test mean has real variance.

### Qualitative
- `examples_best_worst` (deployed model; green = ground truth, red = prediction): the best test frames reach
  Dice 0.99; the four worst (Dice 0.00) are all very small pupils under a drooping eyelid, where the model
  predicts nothing.
- `compare_resnet18_vs_mobilenet`: the same test frames for both models, picked by rule (typical, each
  model's wins, closed eyes, hardest). On typical frames both reach Dice 0.94–0.95. ResNet18 finds more small or
  partly covered pupils but also marks pupils on closed eyes; MobileNetV2 leaves uncertain frames empty. Two of
  the "closed" frames look half-open, so part of ResNet18's 14% false-positive rate may be label noise.

### Real phone video (qualitative)
Figures `phone_test/phone_examples`, `phone_test/phone_diameter_over_time`, `phone_test/phone_light_onset`.
- **Clip A, room light:** in the crops the pupil cannot be told apart from the dark-brown iris, even by eye.
  The models mostly predict nothing (MobileNetV2, gray: a pupil in 8.5% of tracked frames, usually a blob
  under 1 mm on a reflection). Tracking in this clip is approximate: in some blink frames the tracker locks
  onto the eyebrow.
- **Clip B, dark part:** the frames are near black. They were rejected by the brightness check, but on these
  231 frames MobileNetV2 still "found" a pupil in 160 (gray; median 3.4 mm), while ResNet18 predicted nothing.
  The model chosen for its caution on closed eyes is the one that invents pupils on black, out-of-distribution
  input.
- **Clip B, after the lamp:** MobileNetV2 (gray) marks a blob in the centre of the iris in 95.5% of tracked
  frames, median 3.2 mm (IQR 2.9–3.5), a plausible size for a lit room. The blob is not round, and its size
  jumps between frames 40 ms apart (median 0.26 mm, 90th percentile 0.72 mm, max 2.9 mm), far more than a real
  pupil changes in 40 ms.
- **No light response can be claimed.** The mean diameter is higher in the first 0.25 s after the lamp
  (4.55 mm over 6 frames) than 1–3 s later (3.23 ± 0.45 mm), the direction a pupil reflex would produce. But
  the frame-to-frame jitter is of the same size, the series moves both ways (3.7, 2.5, 3.2, 4.3 mm between
  +242 and +484 ms; 4.4 mm at +1533 ms), the camera may still be adjusting focus or white balance after the
  light, and it is one trial without ground truth.
- **Red vs gray channel:** no clear benefit. ResNet18 on red gave smaller, more scattered blobs; MobileNetV2 on
  red behaved like gray.

## Discussion (accuracy)

- **Pretrained encoders did not improve accuracy.** The classic U-Net trained from scratch reached the best
  test Dice (0.903), IoU (0.844) and diameter error (1.15 px), and ImageNet weights beat random weights for the
  ResNet18 U-Net by only ~0.004 test Dice. Single-channel infrared eye crops look nothing like ImageNet
  photos, and 2,848 training frames of a simple, high-contrast target are enough to learn the features from
  scratch. ImageNet weights mainly made the ResNet18 U-Net reach its best epoch sooner (epoch 5 vs 11). The
  price of the classic U-Net is size and speed: 31M parameters and ~2.5× the time per epoch.
- **The ranking between models is not reliable.** Validation Dice of one model swings by up to ~0.12 between
  consecutive epochs (ResNet18-ImageNet 0.783 → 0.898, MobileNetV2 0.906 → 0.790; `training_curves`), while
  the five main models differ by only 0.010 on validation and 0.016 on test. With one training run per model,
  two validation subjects and four test subjects, differences of this size should not be read as one model
  being better. Several seeds per model, or cross-validation by subject, would be needed to rank them.
- **Deployment choice.** The protocol picks ResNet18 (highest validation Dice) and the classic U-Net scores
  best on test, but all models are within the noise above, so we ship the smallest, MobileNetV2. On the test
  set it leaves uncertain frames empty instead of guessing, which suits a pupil-reflex curve: a false pupil
  during a blink looks like a fake constriction, while an empty frame is a gap that can be dropped. The costs
  are that it misses some very small pupils and, on the near-black phone frames, it invents pupils where
  ResNet18 does not, so the app's dark-frame check is essential.
- **No measurable effect of augmentation on this test set.** The two ablations differ from the full model by
  at most 0.005 test Dice, within the noise above, and their validation Dice was slightly lower. They had fewer
  false pupils on closed eyes (5 and 8 of 112 vs 16), but these frames come from few subjects, so this is
  uncertain too. The phone effect is meant for phone video, which this test set cannot measure, and the
  ablation models were not run on the phone clips, so its value is untested.
- **Closed-eye false positives remain.** The deployed model predicts a pupil on 5% of closed-eye frames. A
  minimum-area rule helps only partly: false-pupil areas (6–98 px) overlap with small real pupils. A threshold
  of 40 px, chosen on the validation set, removes 3 of 8 false pupils there and loses 2 of 538 real ones; on
  the test set it removes 3 of 6 and loses 1 of 509. The app should combine it with temporal smoothing.
- **Phone video confirms the domain gap as the main risk**, and gives four requirements for the app:
  1. Reject frames that are too dark: the deployed model invents pupils on near-black frames.
  2. Smooth the diameter over time (for example a median over 5 frames, ~0.2 s), since single frames jump.
  3. Measure under the light. With a visible-light camera, the pupil of a dark iris cannot be seen in the dark,
     so the "before" size cannot be taken before the flash. Because the pupil reacts to light only after a
     latency of roughly 200–300 ms [19], the first frames after the flash should still show the unconstricted
     pupil, now lit. This needs ≥30 fps (60 is better), a bright light close to the eye such as the phone flash,
     and skipping the first ~80 ms while the camera exposure settles. It is a hypothesis our clips could not
     confirm.
  4. Record at full resolution, close to the eye; sending video through a messaging app typically compresses it (our copies
     arrived at 478 px wide, leaving ~42 px for the iris).
- **Bias, explainability, privacy.** The training data is 10 people filmed under infrared light, so the model has
  not seen the dark irises under white light that most Indonesian users have; our phone check shows exactly this
  case is the weak one, so accuracy may be lower for darker irises. The output is a mask drawn on the eye, which a
  user or examiner can check by eye, but the network gives no reason when it is wrong (for example the invented
  pupils on black frames). Phone recordings show the face, so ours stay with the member who recorded them and are not
  published, only eye crops appear in figures, and the app should process video without storing it unless the user agrees.
- **Limitations.** Only 10 subjects (4 in test); the mean carries large variance, hence the per-subject table.
  Masks are single-annotator with visible noise, so a Dice near 1.0 is not attainable. The dataset is infrared lab
  video, so scores here are optimistic for white-light phone cameras, and it has no light-flash stimulus, so it
  validates pupil *segmentation* only, not the pupillary light reflex timing. The phone check is one person, one
  trial, compressed video and no ground truth.
- **Future work.** The lecturer approved public datasets only, so this project does not collect or label its own
  data. A follow-up project, with the lecturer's or an ethics board's approval and the participants' consent, could
  record full-resolution, flash-lit phone clips of several people. If a human can see the pupil in them, labelling
  some frames and fine-tuning (holding one person out for testing) is the most direct way to close the
  infrared-to-phone gap. If not, a standard phone camera is not enough for dark irises without a flash or infrared
  light, and the app's claims must say so.

## References (IEEE)
[17] and [19] were added from memory and must be checked against the originals before submission.

[1] R. Mazziotti *et al.*, "Human and mouse eyes for pupil semantic segmentation," Zenodo, Feb. 2021, doi: 10.5281/zenodo.4488164.
[2] R. Mazziotti, F. Carrara, A. Viglione, L. Lupori, L. Lo Verde, A. Benedetto, G. Ricci, G. Sagona, G. Amato, and T. Pizzorusso, "MEYE: Web app for translational and real-time pupillometry," *eNeuro*, vol. 8, no. 5, Art. no. ENEURO.0122-21.2021, 2021, doi: 10.1523/ENEURO.0122-21.2021.
[3] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.
[4] W. McKinney, "Data structures for statistical computing in Python," in *Proc. 9th Python in Science Conf.*, 2010, pp. 56–61.
[5] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Comput. Sci. Eng.*, vol. 9, no. 3, pp. 90–95, 2007.
[6] F. Milletari, N. Navab, and S.-A. Ahmadi, "V-Net: Fully convolutional neural networks for volumetric medical image segmentation," in *Proc. 3DV*, 2016, pp. 565–571.
[7] C. Lugaresi *et al.*, "MediaPipe: A framework for building perception pipelines," arXiv:1906.08172, 2019.
[8] G. Bradski, "The OpenCV library," *Dr. Dobb's Journal of Software Tools*, 2000.
[9] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc. MICCAI*, 2015, pp. 234–241.
[10] P. Iakubovskii, "Segmentation Models Pytorch," GitHub, 2019. [Online]. Available: https://github.com/qubvel/segmentation_models.pytorch
[11] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. CVPR*, 2016, pp. 770–778.
[12] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. CVPR*, 2009, pp. 248–255.
[13] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. CVPR*, 2018, pp. 4510–4520.
[14] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. NeurIPS*, 2019.
[15] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
[16] I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in *Proc. ICLR*, 2017.
[17] F. Rüfer, A. Schröder, and C. Erb, "White-to-white corneal diameter: Normal values in healthy humans obtained with the Orbscan II topography system," *Cornea*, vol. 24, no. 3, pp. 259–261, 2005.
[18] ONNX Runtime developers, "ONNX Runtime," 2021. [Online]. Available: https://onnxruntime.ai
[19] C. J. Ellis, "The pupillary light reflex in normal subjects," *Br. J. Ophthalmol.*, vol. 65, no. 11, pp. 754–759, 1981.
