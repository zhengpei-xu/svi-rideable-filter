# svi-rideable-filter

A small classifier that decides whether a street-view panorama was taken on a
**ground-level street a cyclist can ride**. Use it to drop noise before pairing
panoramas with road segments. It says nothing about cycling facilities.

| rideable | not rideable |
|---|---|
| open street; street under a viaduct (still ground level) | elevated deck / bridge deck; tunnel or underpass; courtyard, garage, indoor, off-street |

## Use

```bash
pip install -r requirements.txt
python rideable.py --source panos/ --out scores.csv            # folder
python rideable.py --source pack.zip --prefix a/b/ --out scores.csv   # zip, read in place
```

```python
from rideable import RideableFilter
f = RideableFilter("weights/head_rideable_v1.npz")
p = f.score([open("pano.jpg", "rb").read()])   # p_rideable; rideable if p >= 0.5
```

Input: equirectangular panoramas (2:1, horizon on the middle row). Only pitch
−45°…+45° is used, so canvases with black top/bottom bands work too. The
backbone (about 350 MB) downloads from Hugging Face on first use. About 50 panoramas/s on an
Apple M-series GPU (MPS); CUDA and CPU also work.

## Model

- **Backbone**: frozen [DINOv2-base](https://huggingface.co/facebook/dinov2-base)
  (Apache-2.0), revision pinned in `rideable.py`.
- **Views**: 4 perspective views per panorama (90° FOV, yaw 0/90/180/270,
  pitch 0, 224 px).
- **Features**: CLS token per view, mean- and max-pooled over the views (1536-d,
  rotation-invariant, so the panorama's yaw convention does not matter).
- **Head**: StandardScaler + logistic regression (C = 0.01, class-balanced),
  threshold 0.5. Stored as plain numpy arrays in `weights/head_rideable_v1.npz`
  (no pickle, no scikit-learn needed). The training settings are in `weights/head_rideable_v1.json`.

## Training data

1,000 Baidu panoramas from central Shanghai (inner ring and its 1 km buffer),
captured 2013–2023 in the leaf-on season and labelled by hand: 698 rideable, 302 not.
`labels/training_set_head_v1.csv` lists the Baidu panorama ids, labels and road
groups. No imagery is included.

## Evaluation

The model was first trained on 700 labels and then tested on a separate **blind,
stratified sample of 300** panoramas from the buffer, with inverse-probability
weights so that the numbers describe the whole pack:

| | DINOv2 head (this model) | YOLOv8s-cls baseline |
|---|---:|---:|
| noise removed | 75% (95% CI 55–95%) | 80% |
| noise left after filtering | 1.8% | 1.5% |
| good panoramas lost | **0.6%** | 3.8% |
| panoramas kept | 94.5% | – |

The baseline also used a metadata veto. Its default centre-crop saw only about a quarter
of the panorama. The released head was then refitted on all 1,000 labels
(road-grouped 5-fold CV: 91% of noise removed, 3.9% of good panoramas lost).

Applied to 59,646 leaf-on and 143,421 recent Baidu panoramas of central Shanghai, it keeps 93–95%.

## Limits

- It has only been trained and tested on Baidu vehicle-mounted panoramas of central Shanghai.
  Other cities, providers or cameras (backpack, bike) are untested.
- The confidence interval for noise removal is wide: the test has few
  negatives, and one heavily weighted item moves it.
- Most errors are ground roads running right beside a ramp barrier (false
  rejects) and decks with low barriers (false keeps). Panoramas with p between 0.3 and 0.7 are
  the ones to check by eye.

## License

Not chosen yet (private repository).
