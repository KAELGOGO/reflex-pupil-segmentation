# REFLEX — pupil segmentation (data & model)

Data and model work for **REFLEX**, a group final project for COMP6826001 Deep Learning (BINUS University):
a phone app that checks the pupillary light reflex. This repository trains and evaluates U-Net models that mark
the pupil in a 128×128 eye crop, and documents how the app should use the chosen model.

## Results (test set: 4 subjects never seen in training)

| Model | Params | Test Dice | Test IoU | False pupil on closed eyes |
|---|---|---|---|---|
| U-Net, classic, from scratch (baseline) | 31.0 M | 0.903 | 0.844 | 9.8% |
| U-Net + ResNet18, ImageNet (best on validation) | 14.3 M | 0.891 | 0.823 | 14.3% |
| **U-Net + MobileNetV2, ImageNet (deployed)** | **6.6 M** | 0.898 | 0.839 | **5.4%** |

The differences between models are within the run-to-run noise of this small dataset, so the deployed model was
chosen for size and fewer false pupils. A test on real phone video shows the main risk: under visible light the
pupil of a dark iris is hard to see. Full tables, ablations, phone-video check and limitations:
[`reports/METHODOLOGY_RESULTS.md`](reports/METHODOLOGY_RESULTS.md).

## Layout

| Path | Content |
|---|---|
| `src/reflex_data.py` | data loading, label policy, subject split, preprocessing, augmentation, metrics |
| `src/train.py` | trains the experiment matrix and the ablations, writes tables and figures |
| `src/add_experiment.py` | trains one extra experiment and updates the tables (used for the classic U-Net) |
| `src/promote.py` | exports the deployed model to `models/best.pt` and `models/best.onnx` and checks the ONNX file |
| `src/compare_models.py` | side-by-side test figure of two models |
| `src/phone_test.py` | qualitative check on your own phone clips (clips are not included) |
| `notebooks/` | `01_eda` (exploratory analysis), `02_preprocessing` (cleaning, split, arrays) |
| `data/processed/preprocess_config.json` | model input contract (size, mean/std, crop rule, split) |
| `models/BACKEND_CONTRACT.md` | how the app loads the model and the rules it must follow |
| `reports/` | report draft, metrics, logs, figures |

## Reproduce

```bash
pip install -r requirements-data.txt
# 1. notebooks/01_eda.ipynb, then notebooks/02_preprocessing.ipynb
#    (downloads the dataset from Zenodo into data/raw/ and writes data/processed/human_128.npz)
cd src
python train.py                            # main experiments + ablations
python add_experiment.py unet_plain_scratch | tee -a ../reports/train.log
python promote.py                          # deployed model -> models/best.pt, models/best.onnx
python compare_models.py
```

GPU non-determinism means a re-run gives slightly different numbers. The dataset, the processed arrays and the
model files (`*.pt`, `*.onnx`) are not in git; ask the team for `best.pt` / `best.onnx`.

## Data and credits

- Dataset: R. Mazziotti *et al.*, "Human and Mouse Eyes for Pupil Semantic Segmentation", Zenodo, 2021,
  doi:10.5281/zenodo.4488164, CC BY 4.0 (human subset only; not redistributed here). From the MEYE project
  (Mazziotti *et al.*, eNeuro 2021).
- Libraries: PyTorch, segmentation_models_pytorch, OpenCV, ONNX / ONNX Runtime, NumPy, pandas, Matplotlib.
- Full reference list: end of `reports/METHODOLOGY_RESULTS.md`.
