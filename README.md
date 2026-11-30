# TE-GCN

This repository implements the TE-GCN model described in *Community structure-aware temporal emotional graph convolution for misinformation propagation prediction*. TE-GCN combines GI2Vec community embeddings, BERT-based community polarisation and interaction-level temporal decay to predict the next six hours of propagation for each cascade.

## Repository contents

- [`main.py`](main.py) and [`tegcn/`](tegcn/) provide the model, training, and evaluation code.
- [`preprocess/`](preprocess/) contains PHEME preparation, Weibo split generation, and split auditing tools.
- [`docs/`](docs/) contains the [PHEME data guide](docs/pheme-data-preparation.md) and the [bilingual sentiment annotation guidelines](docs/annotation-guidelines.md).

The [PHEME discussion selector](preprocess/select_related_pheme_context.py) records why discussions are linked. The [six-hour split script](preprocess/split_formal_experiment.py) checks target-window coverage and groups samples by prediction cutoff.

## Requirements

Use Python 3.10 or later. Install the dependencies and BERT support from the repository root.

```bash
python -m pip install -e ".[bert]"
```

Use `python -m pip install -e .` if you already have text valence scores. For GPU training, install a CUDA-enabled PyTorch build and pass `--device cuda:0`.

## Datasets

Topics A and B use Weibo. Topics C and D use Sydney siege and Charlie Hebdo from [PHEME](https://doi.org/10.6084/m9.figshare.6392078.v1). The repository provides preparation scripts. Dataset files are prepared locally or supplied separately. Store each prepared topic in its own directory, such as `data/C/`.

- `profiles.csv` contains `user_id,gender,followees,followers`. Gender values are `female`, `male` or `unknown`.
- `events.jsonl` has one record per event with `event_id`, `cascade_id`, `timestamp`, `kind` and `actor`. Supply `source` and `target` for interactions. Supported kinds are `post`, `repost`, `comment` and `like`. Include `text` when available. Times are UTC Unix seconds.
- `samples.csv` contains `cascade_id,cutoff,target`. Use an observed cascade at each eligible cutoff and count its new interactions over the next six hours.
- `splits.csv` optionally assigns each cutoff to `train`, `validation` or `test` with the columns `cutoff,split`. The default is a chronological 7:2:1 split by cutoff group.

Store processed Weibo inputs in `data/A/` and `data/B/`. See the [annotation guidelines](docs/annotation-guidelines.md#sentiment-annotation) for the human sentiment validation protocol.

### Weibo split generation

Use the prepared `samples.csv` for each Weibo topic, after applying the dataset-provided false or rumour annotations described in Section 5.1. From the repository root, run:

```bash
python -m preprocess.split_weibo A
python -m preprocess.split_weibo B
```

The script groups samples by six-hour cutoff and assigns whole cutoff groups chronologically using the 7:2:1 rule. It writes `splits.csv` beside the input and reports the sample and cutoff counts computed for each partition. Use `--samples` for another input path and `--output` for another destination.

## Run a prepared PHEME topic

Place the prepared study inputs and split manifest in `data/C/` for Sydney siege or `data/D/` for Charlie Hebdo. For a prepared topic with precomputed valence scores, run:

```bash
python main.py --data data/C --split-file data/C/splits.csv --valence-file data/C/valence.csv --output outputs/C
```

Replace `C` with `D` in the paths for Charlie Hebdo. The command writes `summary.json`, `predictions.csv` and `cutoffs.csv` to the specified output directory. Use a new directory for each run.

When running the code, use the study's prepared inputs, its split manifest with `--split-file`, and the corresponding experiment settings with `--config`. Pass the corresponding fine-tuned BERT checkpoint or use `--valence-file` with precomputed scores in a CSV with columns `event_id,valence`. Use `python main.py --help` for custom input paths and sentiment label indices.

## Model and evaluation

- [GI2Vec](tegcn/structure.py) computes relevance, identifies Louvain communities and generates community-conditioned random walks. The [data module](tegcn/data.py) computes user sensitivity.
- [Community valence](tegcn/emotion.py) and [TE-GCN](tegcn/model.py) handle text scoring, temporal graph construction, convolution and mean pooling.
- [Training and evaluation](tegcn/experiment.py) uses the training set to fit the normalisation parameters. MAE and RMSE use the normalised scale. MAPE uses original counts for test targets greater than zero and is saved as `null` when there are none.

The [default configuration](tegcn/config.py) uses two GCN layers, 128-dimensional GI2Vec vectors, Adam with a learning rate of 0.002, mini-batches of four and 40 epochs per seed. The reference seeds are 0 to 9.

