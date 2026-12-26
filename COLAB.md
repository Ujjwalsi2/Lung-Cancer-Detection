# Train on Google Colab (free GPU)

Trains all three models on Colab's free T4 GPU, then you download the weights and
publish them as a GitHub Release for `lungscan.py setup-weights`.

## 1. Open Colab

Go to https://colab.research.google.com → **New notebook** → Runtime → Change runtime type → **T4 GPU**.

## 2. Cell 1 — clone the repo and install deps

```python
!git clone https://github.com/Ujjwalsi2/Lung-Cancer-Detection.git
%cd Lung-Cancer-Detection
!pip install -q -r requirements.txt
```

(First run takes ~5 min; TensorFlow is preinstalled on Colab.)

## 3. Cell 2 — upload the dataset

Upload `data/base-data.zip` from your local repo (177 MB, already prepared).

```python
from google.colab import files
uploaded = files.upload()   # pick base-data.zip
```

Then extract it into `data/base/`:

```python
import zipfile, os
zip_path = [n for n in uploaded if n.endswith('.zip')][0]
os.makedirs('data/base', exist_ok=True)
with zipfile.ZipFile(zip_path) as z:
    z.extractall('data/base')
!ls data/base && ls data/base/benign | wc -l
# expect: benign malignant normal, and 1200
```

## 4. Cell 3 — train

```python
!python train.py --models cnn efficientnetb0 resnet50 --epochs 15
```

~1–2 hours on T4 for all three. Early stopping may cut it shorter. Watch for
`models/<name>-<timestamp>.keras` + `.json` being written at the end of each model.

If Colab disconnects mid-run, re-run cell 3 — finished models are kept, but the
script retrains everything in one invocation, so prefer `--models cnn` first if
you're unsure about session limits.

## 5. Cell 4 — download the weights

```python
!zip -r models.zip models
from google.colab import files
files.download('models.zip')
```

## 6. Publish the GitHub Release (on your machine)

1. Unzip `models.zip` → you get `models/` containing 6 files
   (`<arch>-<timestamp>.keras` + `.json` for cnn, efficientnetb0, resnet50)
2. GitHub repo → **Releases → Draft a new release**
3. Tag: `weights-v1`, attach **all 6 files**, publish
4. Test: `python scripts/lungscan.py setup-weights` → should download them

## Notes

- Class names are `benign`, `malignant`, `normal` — that's what the model outputs.
- Weights trained on Colab's TF version work with any recent TF (Keras 3 `.keras`
  format is portable); buyers install `tensorflow>=2.16` anyway.
- Keep `models/` out of git — it's already gitignored. The Release assets are
  the distribution channel.
