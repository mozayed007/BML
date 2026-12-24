# Bundled Datasets

All datasets in this directory are compact, offline-ready, openly licensed classic machine learning, statistical, time series, vision, and audio datasets used by `packages/examples/` (`bml.examples`). They require no network access, no Kaggle API credentials, and no Python runtime when running Blood binaries.

Total directory size is under `500 KB`.

| Path | Rows / Files | Schema | License | Source & Attribution | Used by |
| --- | --- | --- | --- | --- | --- |
| `datasets/iris.csv` | 150 rows | `sepal_length,sepal_width,petal_length,petal_width,species` (`setosa`, `versicolor`, `virginica`) | CC0 / Public Domain (UCI / Kaggle Iris) | R. A. Fisher (1936), *The use of multiple measurements in taxonomic problems*; UCI Machine Learning Repository; popular on Kaggle (`uciml/iris`); exported via `sklearn.datasets.load_iris` (BSD-3-Clause). | `bml.frame`, `bml.ml` |
| `datasets/diabetes.csv` | 442 rows | `age,sex,bmi,bp,s1,s2,s3,s4,s5,s6,target` (unscaled physical units) | BSD-3-Clause / Open academic dataset | Bradley Efron, Trevor Hastie, Iain Johnstone, and Robert Tibshirani (2004), *Least Angle Regression*; commonly distributed on Kaggle and scikit-learn (`sklearn.datasets.load_diabetes(scaled=False)`). | `bml.ml`, `bml.statsmodels` |
| `datasets/wine.csv` | 178 rows | 13 chemical features + integer `class` (`0`, `1`, `2`) | CC BY 4.0 / Open UCI dataset | S. Aeberhard, D. Coomans, and O. de Vel (1991), UCI Wine Recognition dataset (popular on Kaggle); exported via `sklearn.datasets.load_wine` (BSD-3-Clause). | `bml.torch` |
| `datasets/air_passengers.csv` | 144 rows | `date` (`YYYY-MM-01`, 1949-01 to 1960-12), `passengers` (monthly count) | Public Domain / Classic textbook series | G. E. P. Box and G. M. Jenkins (1970), *Time Series Analysis: Forecasting and Control*, Series G (popular on Kaggle as *Air Passengers*). | `bml.frame`, `bml.statsmodels` |
| `datasets/digits/` | 60 PGM (`P5`) 8x8 grayscale images + `labels.csv` | 20 samples each for digits `0`, `1`, `2` (`digits_00.pgm`..`digits_59.pgm`, `filename,label`) | CC BY 4.0 (UCI Optical Recognition of Handwritten Digits) | E. Alpaydin and C. Kaynak (1998), UCI Pen-Based / Optical Recognition of Handwritten Digits (popular on Kaggle); exported via `sklearn.datasets.load_digits` (BSD-3-Clause). | `bml.vision`, `bml.torch` |
| `datasets/audio/` | 12 mono 8 kHz PCM16 WAV clips (0.25 s each) + `labels.csv` | 4 clips each across `tone_440` (`0`), `chirp_200_1600` (`1`), `am_880` (`2`) (`clip_00.wav`..`clip_11.wav`, `filename,label,class_name`) | CC0 / Project-generated synthetic acoustic signals | Generated deterministically inside this repository (pure sine, linear chirp, and AM-modulated carrier) so WAV fixtures stay tiny, license-clean, and offline-ready without bundling large raw audio corpora. | `bml.audio`, `bml.sci`, `bml.torch` |

## Licensing note

The Blood AI repository itself is MIT-licensed ([LICENSE](../LICENSE)). Bundled classic datasets remain under their respective original licenses listed above; scikit-learn exports are used strictly for format conversion into plain CSV and Netpbm PGM files.

## Loading in Blood

`bml.examples` loads these files directly using Blood's `std.sys.Fs` capability and parses them with pure-Blood codecs:

- CSV: `bml.frame.DataFrame.from_csv`
- PGM images: `bml.vision.decode_pgm`
- PCM16 WAV audio: `bml.audio.decode_wav_pcm16`

Run all real-dataset workflows with:

```sh
blood --db /tmp/bml-dev-db build bml.examples.main -o artifacts/bml-examples
./artifacts/bml-examples
```
