# Catatan Dataset REFLEX (Role 1: Data & Model)

Dataset: R. Mazziotti *et al.*, *Human and Mouse Eyes for Pupil Semantic Segmentation*, Zenodo, 2021, doi:10.5281/zenodo.4488164, CC BY 4.0. File `NN_human_mouse_eyes.zip` (246 MB, MD5 `ea9c8f53a285c08c9789d97280ad39ec`). Dataset ini dari proyek **MEYE** (web app pupillometry, eNeuro 2021), cocok untuk Related Work.

## Isi folder

| Path | Isi |
|---|---|
| `data/raw/` | zip + hasil ekstrak (jangan di-commit) |
| `src/reflex_data.py` | semua fungsi data: load, label policy, split, preprocessing, augmentasi, Dataset PyTorch, metrik |
| `notebooks/01_eda.ipynb` | EDA lengkap + temuan (sudah dijalankan, output tersimpan) |
| `notebooks/02_preprocessing.ipynb` | cleaning, split, array siap latih, demo augmentasi |
| `data/processed/human_128.npz` | `X`, `Y` (4.132 frame, 128×128), `filename`, `split`, `sub` — 38 MB |
| `data/processed/preprocess_config.json` | kontrak input model untuk Backend (ukuran, mean/std, aturan crop) |
| `data/processed/frames.csv`, `frames_all.csv` | tabel per frame (yang dipakai / semua + alasan dibuang) |
| `reports/figures/eda/` | Fig. 1–12 + S1 untuk laporan (EDA dan preprocessing; hasil training di `reports/figures/`) |

## Angka utama (untuk bagian Dataset di laporan)

- Data manusia = `exp == "h"`: **4.285 gambar, 10 orang** (subjek 42–53). Data tikus (`hf`, `2p`, 7.612 gambar) tidak dipakai.
- Semua gambar manusia **sudah crop mata 128×128**, grayscale, cahaya inframerah 850 nm, disimpan sebagai .jpg.
- Mask: pupil di channel merah (0/255) → biner {0,1}. Pupil hanya **2,0%** dari semua piksel; diameter median **23 px** (4–34 px).
- Kecerahan median: pupil 42, tepi iris 74, sisa gambar 122 (skala 0–255).
- Setelah cleaning: **4.132 frame** (3.667 dengan pupil, 465 mata tertutup), 153 dibuang.
- Split per orang: **train** 42, 43, 44, 48 (2.848 frame, 68,9%) · **val** 49, 50 (663, 16,0%) · **test** 46, 51, 52, 53 (621, 15,0%).
- Normalisasi: `x/255`, lalu `(x − 0,4544) / 0,1273` (mean/std train).

## ⚠️ Peringatan (urut dari yang paling penting)

1. **Label "blink" banyak yang salah.** Dari 153 frame mask-kosong di seri `crop_*` (subjek 42, 43, 44), sekitar **100 menunjukkan pupil yang jelas terlihat** (Fig. 8, 9, S1). Kolom `blink`/`eye` juga tidak konsisten dengan mask: 140 frame `blink=1` punya mask pupil, dan 2 frame `eye=0` menunjukkan pupil. → Instruksi team plan *"keep blink frames as no-pupil examples"* **harus diganti** menjadi: pakai mask itu sendiri; mask kosong dari seri `ts` (mata benar-benar tertutup) jadi contoh negatif; mask kosong dari seri `crop_*` dibuang. Ini sudah diterapkan. Hitungan "~100" berasal dari cek visual; sebaiknya satu orang tim mengecek ulang Fig. S1.
2. **Hanya 10 orang, dan 63% gambar berasal dari 3 orang.** Test set hanya berisi 4 orang, jadi angka test punya variansi besar. Laporkan **Dice per orang** di tabel hasil, bukan hanya rata-rata.
3. **Pergeseran ukuran pupil train → test.** Median diameter pupil: train 24 px, val 18,6 px, test 15,3 px (seri `crop_*` lebih zoom). Skor test akan cenderung pesimistis. Ini sebenarnya sesuai kasus nyata (pupil mengecil setelah flash), jadi jadikan bahan *worst-case analysis*. Augmentasi scale sudah diturunkan sampai 0,7×.
4. **Domain gap IR → kamera HP (risiko terbesar untuk aplikasi).** Data latih memakai cahaya IR, di mana iris terlihat lebih terang. Di kamera HP dengan cahaya putih, iris coklat gelap (umum di Indonesia) hampir sama gelapnya dengan pupil. Model bisa bagus di test set tapi buruk di video HP. → Tes model baseline pada **video mata sendiri sedini mungkin** (Rabu/Kamis, jangan tunggu Jumat); coba `channel="red"` vs `"gray"` di `preprocess_eye_crop`; bahas terbuka di Discussion.
5. **Dataset tidak bisa memvalidasi PLR.** Frame direkam ~1,4–2,4 fps tanpa stimulus flash. Latensi pupil (~200–300 ms) butuh video ≥30 fps. Dataset ini hanya melatih segmentasi; nilai latensi/konstriksi harus dibandingkan dengan literatur (tugas Report lead) dan video sendiri.
6. **Jangan resize ke 192×192.** Gambar sudah crop 128×128 (`roi` = seluruh gambar), jadi resize hanya memperbesar tanpa info baru dan membuat training ~2,25× lebih lambat. 128 habis dibagi 32, aman untuk encoder ResNet18/MobileNetV2.
7. **Jangan split acak per gambar.** Frame berurutan hampir identik (korelasi 0,85–0,99 vs 0,26 untuk orang berbeda). Split acak = leakage dan skor palsu tinggi.
8. **Class imbalance.** Pupil cuma ~2% piksel; *pixel accuracy* 98% bisa didapat dengan menebak "tidak ada pupil". Pakai Dice/IoU dan loss Dice + BCE.
9. **Label noise.** Satu anotator per gambar, gaya poligon vs elips, dan beberapa mask kecil jelas lebih kecil dari pupilnya (Fig. 10). Dice maksimal realistis < 1,0. Bahas di Discussion.
10. **Lisensi CC BY 4.0:** wajib sitasi di laporan dan README. Jangan commit data (`data/raw`, `*.npz`) ke GitHub (lihat `.gitignore`).

## Saran untuk training (besok)

- Muat data dengan `rd.load_processed("data/processed")` dan `rd.make_torch_dataset(...)` (contoh lengkap di akhir notebook 02).
- `smp.Unet(encoder, in_channels=1, classes=1)`; loss `DiceLoss("binary") + BCEWithLogitsLoss`.
- Ablation sudah disiapkan: `Augmenter()` (lengkap), `Augmenter(phone=False)` (tanpa phone effect), `augment=None` (tanpa augmentasi).
- Evaluasi: `rd.dice_iou` per gambar → rata-rata di frame berpupil, **false positive rate** di frame mata tertutup, Dice per orang, dan error diameter (`rd.equivalent_diameter`).
- Model pilih berdasarkan **val**, test hanya dipakai sekali di akhir.
- Gambar kecil (128 px, ~2.800 frame train): satu epoch di T4 kemungkinan hanya beberapa detik, jadi 4 eksperimen + 2 ablation muat dalam satu sore. Kalau ada sisa waktu, jalankan GroupKFold per orang pada model terbaik untuk cek stabilitas.
- Training sudah jalan lokal di **RTX 3060 (12 GB)** dengan PyTorch 2.6 + CUDA 12.4 (catatan lama soal RTX 5070 / PyTorch CPU ternyata salah). Hasil: `reports/METHODOLOGY_RESULTS.md`.

## Untuk Backend (kirim ke teman Role 2)

Model siap pakai, cara load, dan aturan wajib di aplikasi ada di **`models/BACKEND_CONTRACT.md`** (model deploy: U-Net MobileNetV2).

Lihat `data/processed/preprocess_config.json`. Intinya:
1. Deteksi iris (misalnya MediaPipe Face Mesh dengan `refine_landmarks=True`).
2. Crop persegi berpusat di iris, sisi ≈ **2 × diameter iris** (data latih: iris ≈ 64 px dari 128 px).
3. `img = rd.preprocess_eye_crop(crop, 128)` → `x = rd.normalize(img, mean, std)` → tensor `(1, 1, 128, 128)`.
4. Output: 1 logit per piksel, `sigmoid > 0.5` = pupil. Diameter = `2 * sqrt(area / pi)`.

## Usulan perubahan team plan

| Team plan | Usulan | Alasan |
|---|---|---|
| Keep blink frames as "no pupil" | Pakai mask; buang mask kosong seri `crop_*` | ~100 dari 153 menunjukkan pupil |
| Crop ke eye box, resize 192×192 | Tetap 128×128, tanpa crop | Sudah crop 128; 192 hanya upscale |
| Split 70/15/15 per orang | Split di atas (68,9/16,0/15,0) | 10 orang dengan jumlah frame timpang |
