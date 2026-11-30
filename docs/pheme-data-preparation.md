# PHEME inputs and temporal splits

Topic C is the Sydney siege and Topic D is Charlie Hebdo. Both topics use the [PHEME Veracity corpus](https://doi.org/10.6084/m9.figshare.6392078.v1).

- Topic C (Sydney siege): 15 to 19 December 2014, inclusive, in Sydney local time (UTC+11).
- Topic D (Charlie Hebdo): 7 to 22 January 2015, inclusive, in Paris local time (UTC+1).

## Discussion context and prediction sources

**Topic graph.** Select discussions about specific misinformation claims from PHEME and [PHEME-Aug](https://doi.org/10.5281/zenodo.3269768). The context includes false rumours and verified true reports linked to the same discussion. Merge duplicate posts by post ID and use only records observed before the cutoff. Reply edges run from the author of the source or parent post to the author of the reply. The [discussion selector](../preprocess/select_related_pheme_context.py) records the evidence for each link. For example, in the Sydney audit, a reply in the false-claim thread `544279103864860674` linked to the verified true post `544277526248304640`, which reported a flag in the café window.

**Prediction samples.** Eligible sources are rumour posts marked false or remaining unverified. At a six-hour cutoff, a source post must already have a qualifying reply, and the following six hours must be fully covered. The target counts new replies in that interval. All samples sharing a cutoff stay together in the chronological 7:2:1 training, validation and test split.

Sydney has 16 valid cutoffs (2 test cutoffs), and Charlie Hebdo has 57 valid cutoffs (6 test cutoffs).

The public-data audit includes `544294402366394369` for Sydney (a claim about the number of hostages) and `552986187364065281` for Charlie Hebdo (a claim attributing a tribute drawing to Banksy). PHEME marks both claims false.

## Prepared inputs

Place the prepared inputs for each topic in `data/C/` or `data/D/`. The [dataset section](../README.md#datasets) lists the schemas for `events.jsonl`, `profiles.csv`, `samples.csv` and `splits.csv`.

Each sample identifies a cascade and a prediction cutoff in UTC Unix seconds. Its target counts new qualifying interactions during the six-hour window starting at that cutoff. Each cutoff belongs to one partition. Use the corresponding `splits.csv` to preserve the train, validation and test assignments when running a study evaluation.

For each topic with a valid split, the split script writes `samples.csv` and `splits.csv` in the evaluator's input format. Place them beside the topic's prepared `profiles.csv` and `events.jsonl`, and pass `splits.csv` with `--split-file`. The per-split `train.csv`, `validation.csv` and `test.csv` files are also available for inspection.

## Check the original veracity labels

```bash
python -m preprocess.split_formal_experiment --pheme data/all-rnr-annotated-threads --pheme-aug data/aug-rnr-data_filtered.tar.bz2 --pheme-original-sources-only --allow-observed-coverage --out ../pheme-original-label-audit
```

For an exploratory check, `--allow-observed-coverage` uses the first and last observed timestamps as bounds. Provide verified collection intervals with `--coverage` when available. The audit writes the chronological split files and reports the observed sample and cutoff counts.

## Audit the study manifests

Run the audit from the repository root:

```bash
python -m preprocess.audit_splits data/C data/D --include-membership > pheme-study-audit.json
```

The report gives the sample and cutoff counts for each topic.

When a joined `sample_manifest.csv` is supplied, the checker verifies that it covers the same samples, cutoffs, targets, and splits. Keep it with the report to show the source archive and veracity label for each sample. Use the retained `events.jsonl` from the same run to identify discussions used as graph context. See the [PHEME run instructions](../README.md#run-a-prepared-pheme-topic) to pass the study manifests to the evaluator.
