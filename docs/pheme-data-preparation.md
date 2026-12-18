# PHEME inputs and temporal splits

Topic C is the Sydney siege and Topic D is Charlie Hebdo. Both topics use the [PHEME Veracity corpus](https://doi.org/10.6084/m9.figshare.6392078.v1).

- Topic C (Sydney siege): 15 to 19 December 2014, inclusive, in Sydney local time (UTC+11).
- Topic D (Charlie Hebdo): 7 to 22 January 2015, inclusive, in Paris local time (UTC+1).

## Discussion context and prediction sources

**Topic graph.** Select discussions about specific misinformation claims from PHEME and [PHEME-Aug](https://doi.org/10.5281/zenodo.3269768). The context includes false rumours and verified true reports linked to the same discussion. Merge duplicate posts by post ID and use only records observed before the cutoff. Reply edges run from the author of the source or parent post to the author of the reply. For example, in the Sydney audit, a reply in the false-claim thread `544279103864860674` linked to the verified true post `544277526248304640`, which reported a flag in the café window.

**Prediction samples.** Eligible sources are rumour posts marked false or remaining unverified. Each sample needs a prior eligible reply and continuous coverage from publication through the target window. Use the cascade's coverage when recorded and the topic's coverage otherwise. The target counts new replies in the six hours starting at the cutoff. All samples sharing a cutoff stay together in the chronological 7:2:1 training, validation and test split.

Sydney has 16 valid cutoffs (2 test cutoffs), and Charlie Hebdo has 57 valid cutoffs (6 test cutoffs).

The public-data audit includes `544294402366394369` for Sydney (a claim about the number of hostages) and `552986187364065281` for Charlie Hebdo (a claim attributing a tribute drawing to Banksy). PHEME marks both claims false.

## Prepared inputs

Use the same prepared events for sampling and training. Put the topic folders under `data/` or specify their parent folder with `--prepared-data` when sampling. The [dataset section](../README.md#datasets) lists the input formats.

Place `linked_true_posts.csv` beside `events.jsonl` for context times. Listed replies still count toward their sampled cascades. Mark context-only records with `context_only: true`. Use UTC Unix seconds for inline `available_at`.

The target counts new replies in the six hours starting at each cutoff. Store replies as `comment` in `events.jsonl`. Leave `source` empty when the parent author is unknown. Use `splits.csv` for cutoff assignments.

Place the prepared `samples.csv` and `splits.csv` beside `profiles.csv` and `events.jsonl`, and pass `splits.csv` with `--split-file`.

Use the retained `events.jsonl` from the same run to identify discussions used as graph context. See the [PHEME run instructions](../README.md#run-a-prepared-pheme-topic) to pass the study manifests to the evaluator.
