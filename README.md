# svi-rideable-filter

Is this street-view panorama on a street a cyclist can ride?

Street-view collections taken from cars contain many panoramas that are not
on a rideable street: elevated expressways, tunnels, car parks, courtyards.
If you pair panoramas with road segments for cycling research, those images
are noise. This repository gives you:

1. **A ready-made filter** that scores any equirectangular panorama as
   rideable or not (`rideable.py`).
2. **A reusable pipeline** for new questions on the same images: cache the
   image embeddings once, then train and apply your own small classifier from
   a few hundred labels in seconds, without a GPU (`embed.py`, `train_head.py`,
   `score.py`).

| rideable (kept) | not rideable (dropped) |
|---|---|
| ordinary street at ground level | on an elevated road or bridge deck |
| street under a viaduct (still ground level) | in a tunnel or underpass |
| | not on a street: courtyard, car park, garage, indoor |

The filter only decides *where the camera stood*. It says nothing about
cycling facilities, traffic or comfort.

---

## 1. Install

Python 3.10+ (tested on 3.11).

```bash
git clone https://github.com/zhengpei-xu/svi-rideable-filter.git
cd svi-rideable-filter
pip install -r requirements.txt
```

If `pip` picks the wrong PyTorch build for your machine, install PyTorch first
([pytorch.org](https://pytorch.org/get-started/locally/)). The code uses an
Apple GPU (MPS) or an NVIDIA GPU (CUDA) when available, otherwise the CPU.
The first run downloads the DINOv2-base backbone (about 350 MB) from Hugging Face.

Speed: about 50 panoramas/s on an Apple M-series GPU, about 6/s on CPU.

## 2. Quick start

Score a folder (searched recursively) or a zip archive. A zip is read in place,
with no extraction:

```bash
python rideable.py --source my_panos/ --out scores.csv
python rideable.py --source pack.zip --prefix city/2024/ --out scores.csv
```

In Python:

```python
from rideable import RideableFilter

f = RideableFilter()                       # loads weights/head_rideable_v1
p = f.score([open("pano.jpg", "rb").read()])
print(p, p >= f.threshold)                 # e.g. [0.9958] [ True]
```

### Output columns

| column | meaning |
|---|---|
| `key` | path relative to the folder, or member name inside the zip |
| `pid` | file name without extension (use it to join your metadata) |
| `read_ok` | 0 if the image could not be decoded |
| `p_rideable` | probability that the panorama is on a rideable street (0–1) |
| `rideable` | `p_rideable >= threshold` and `read_ok == 1` |

### Input requirements

- **Equirectangular panoramas**, 2:1 aspect ratio, horizon on the middle row
  (the usual format of Baidu, Google, Tencent and Mapillary 360° images).
- Any heading convention. The four views cover the full circle and are pooled,
  so it does not matter where yaw 0 points.
- Only pitch −45°…+45° is used, so canvases with black top and bottom bands
  (cropped panoramas) work too.
- Ordinary (non-360°) photos are **not** supported.

### Choosing the threshold

The default threshold of 0.5 keeps about 94% of central-Shanghai panoramas.
Scores are mostly close to 0 or 1. Use `--threshold` to trade the two errors:

- **Higher threshold** (e.g. 0.8): removes more noise and drops more good panoramas.
- **Lower threshold** (e.g. 0.2): keeps almost every good panorama and lets more noise through.
- If you can check some images by eye, check those with `p_rideable` between
  0.3 and 0.7. About 3% of panoramas fall there, and most errors are among them.

## 3. Large collections: cache embeddings once

Reading and embedding images is the only slow step. For large collections, or
if you will score the same images more than once, build a **feature store**:

```bash
python embed.py --source pack.zip --out store/                 # slow, resumable
python score.py --store store/ --out scores.csv                # seconds
```

- The store takes about 12 KB per panorama (143k panoramas = 1.7 GB).
- `embed.py` writes in shards and skips finished images. If it is interrupted,
  run the same command again to continue.
- `--keys keys.txt` limits it to a list of keys, one per line.

Store layout:

```
store/index.csv        row, key, pid, read_ok, shard
store/cls_00000.npy    float16 [n, 4, 768]  DINOv2 CLS token of each view
store/spec.json        backbone, revision, views, fov, size
```

## 4. Train your own head (reuse for a new question)

The same embeddings describe the whole scene, so they can also answer other
binary questions about the panoramas, for example:
- Is a separated cycle lane visible?
- Is the street tree-lined?
- Would a cautious cyclist feel safe here?

The rideable head was trained this way.

1. **Label** a few hundred panoramas in a CSV, one row per panorama:

   ```csv
   pid,label,road
   121.4663818_31.29320887,0,Inner Ring Rd
   121.5410942_31.20108272,1,Huashan Rd
   ```

   - `pid` must match the store's `pid` (file name without extension). Use
     `--id-col key` to match the full key instead.
   - `label` is 1 for the class you keep and 0 otherwise.
   - A group column such as `road` is optional but recommended. Images of one
     group stay in the same cross-validation fold, so near-duplicate
     neighbours cannot inflate the scores.

2. **Train** (CPU, seconds):

   ```bash
   python train_head.py --store store/ --labels my_labels.csv \
       --label-col label --group-col road --out weights/head_mytask
   ```

   - It picks the regularisation strength C by 5-fold cross-validated ROC AUC.
   - It reports the share of negatives removed and of positives lost at the threshold.
   - It refits on all labels and saves `weights/head_mytask.npz` + `.json`.

3. **Apply**:

   ```bash
   python score.py --store store/ --head weights/head_mytask --name mytask --out mytask.csv
   ```

   or `RideableFilter("weights/head_mytask")` in Python.

Tips:
- **How many labels:** a few hundred is usually enough for a clear visual
  distinction. The rideable head used 1,000 labels (302 negatives).
- **Rare classes:** label extra candidates of the rare class, but report
  accuracy on a separate random sample.
- **Blind test:** cross-validation is for choosing C. For a number you can
  publish, keep a blind, randomly drawn test set that is never used for fitting.
- **Reproduce the released head** (needs the original Baidu images):
  ```bash
  python train_head.py --store <leaf-on store> --labels labels/training_set_head_v1.csv \
      --label-col keep_label --group-col road_group --out weights/check
  ```
  This reproduces the released head to within 1e-6.

## 5. How it works

```
panorama ──► 4 perspective views ──► DINOv2-base (frozen) ──► CLS token per view
             (90° FOV, yaw 0/90/        facebook/dinov2-base       [4 × 768]
              180/270, pitch 0,                                       │
              224 × 224 px)                                    mean + max over views
                                                                  [1536]
                                                                      │
                                         standardise ─► logistic regression ─► p
```

- **Backbone:** [DINOv2-base](https://huggingface.co/facebook/dinov2-base), a
  self-supervised vision transformer (86M parameters, Apache-2.0), used as is.
  Its revision is pinned in `backbone.py`.
- **Views:** a 90° square view at pitch 0 reaches at most 45° up or down, so
  cropped and full panoramas give the same input.
- **Head:** standardisation plus L2-regularised logistic regression (C = 0.01,
  class-balanced), stored as plain numpy arrays (`.npz`, 36 KB) with a `.json`
  card. Loading it needs numpy only: no pickle, no scikit-learn.

## 6. Performance of the released head

**Training data.** 1,000 Baidu panoramas from central Shanghai (inside the
Inner Ring and a 1 km buffer), captured 2013–2023 and labelled by hand: 698
rideable, 302 not. They are listed in `labels/training_set_head_v1.csv`
(Baidu panorama ids, labels, road groups; no images).

**Blind test.** A head trained on 700 of the labels was tested on a separate,
stratified random sample of 300 panoramas from the buffer. Inverse-probability
weights make the numbers hold for the whole collection:

| | this head | YOLOv8s-cls fine-tuned on the same 700 |
|---|---:|---:|
| noise removed (share of non-rideable dropped) | 75% (95% CI 55–95%) | 80% |
| noise left (share of non-rideable among kept) | 1.8% | 1.5% |
| good panoramas lost | **0.6%** | 3.8% |
| panoramas kept | 94.5% | – |

- The YOLO baseline also used a metadata rule (camera elevation and road
  names). Its default centre crop saw only about a quarter of each panorama.
- The released head was refitted on all 1,000 labels. Road-grouped 5-fold CV:
  AUC 0.98, 91% of noise removed, 3.9% of good panoramas lost.

**Applied** to 59,646 leaf-on and 143,421 recent Baidu panoramas of central
Shanghai, it kept 93.4% and 94.6% respectively.

## 7. Limits

- It has been trained and tested only on **Baidu car-mounted panoramas of
  central Shanghai**. Other cities, providers and camera platforms (backpack,
  bicycle) are untested. Elsewhere, check a random sample by eye before trusting
  it, or label a few hundred images and train your own head (section 4).
- The test set holds few negatives, so the noise-removal estimate is
  uncertain: one heavily weighted image moves the confidence interval.
- The most common error seen so far is a false reject: a ground street running
  right beside a ramp's noise barrier. False keeps have not been examined
  systematically.

## 8. Files

| file | purpose |
|---|---|
| `rideable.py` | one-shot scoring (images → CSV) and the `RideableFilter` class |
| `embed.py` | build or resume a feature store (images → embeddings) |
| `score.py` | apply a head to a feature store |
| `train_head.py` | train a new head from labels on a feature store |
| `backbone.py` | image sources (folder / zip), view preprocessing, DINOv2 wrapper |
| `views.py` | equirectangular → perspective projection |
| `head.py` | feature pooling and the numpy logistic head (load / save / predict) |
| `weights/head_rideable_v1.{npz,json}` | the released rideable head |
| `labels/training_set_head_v1.csv` | its 1,000 training labels |

## Licence

MIT (see `LICENSE`). The DINOv2 weights are downloaded from Hugging Face under
their own Apache-2.0 licence. No street-view imagery is included: use only
imagery you have the right to process.

If you use this in research, please cite the repository:
Xu, Z. (2026). *svi-rideable-filter: a rideable-scene filter for street-view
panoramas*. https://github.com/zhengpei-xu/svi-rideable-filter
