# Shared PCC segmentation check

Each pair uses the same documents, XLM-R input tokens, target parsing checkpoint, and gold references. The native run predicts EDU boundaries with the target checkpoint's own segmenter. The PCC run predicts boundaries with released UniRST's PCC segmenter and supplies those boundary indices to the same target parser. Native boundary replay checks that this interface preserves the tree before the intervention. All scores are document-pooled micro-F1 percentages.

## Paired results

Each cell gives native → PCC. The LaTeX table fits one ACL column. [Appendix table](appendix-table.tex) · [Unrounded scores](scores.json)

| Target | Checkpoint | Documents | EDU boundary | Span | Relation | Full |
|---|---|---:|---:|---:|---:|---:|
| RST-DT | Released | 38 | 97.85 → 95.82 | 73.94 → 70.14 | 54.01 → 50.52 | 52.47 → 48.88 |
| GUM | Released | 30 | 95.31 → 92.77 | 68.15 → 63.82 | 49.40 → 44.64 | 48.25 → 43.56 |
| NLDT | Released | 12 | 97.32 → 97.46 | — | — | — |
| RST-DT | Fine-tuned | 38 | 96.53 → 95.82 | 72.62 → 71.25 | 47.33 → 45.32 | 46.91 → 44.96 |
| eRST | Fine-tuned | 30 | 95.19 → 92.77 | 68.26 → 63.79 | 44.92 → 40.98 | 44.72 → 40.71 |

PCC boundaries lower Full F1 by 3.59 points for released RST-DT and 4.69 for released GUM. The fine-tuned checkpoints show losses of 1.95 and 4.01 points, respectively. Using common EDUs controls one source of variation in the downstream comparisons and can reduce agreement with the target treebank's gold analysis. The near-flat NLDT boundary result leaves the effect on Dutch trees open. These scores measure agreement with parser gold standards. The effect on downstream predictions is a separate question.

The token-index replay reproduced the native trees on all 148 checkpoint–document pairs. The public `from_edus` text round-trip matched 12 of 15 pilot cases. It raised a token-alignment error in the remaining three cases after quote or punctuation normalization, so the benchmark forces boundary indices directly into the decoder. We checked that the stock and fine models received identical PCC boundaries for both English corpora. An independent pass recalculated the table from the saved trees and boundaries. A fresh Dutch run also reproduced the score obtained by rescoring the first predictions with the verified `Seg=B-seg` markers.

## Native UniRST sanity check

| Corpus | Source | Seg | Span | Nuc | Rel | Full |
|---|---|---:|---:|---:|---:|---:|
| RST-DT | Table 5, three-seed mean | 97.8 | 75.6 | 65.1 | 55.2 | 53.5 |
| | Released checkpoint's published scores | 98.10 | 76.71 | 65.54 | 55.18 | 53.55 |
| | This run, 38 original LDC trees | 97.85 | 73.94 | 63.42 | 54.01 | 52.47 |
| GUM | Table 5, three-seed mean | 95.2 | 66.7 | 54.7 | 48.0 | 46.9 |
| | Released checkpoint's published scores | 95.28 | 67.34 | 55.55 | 48.45 | 47.40 |
| | This run, 30 readable GUM trees | 95.31 | 68.15 | 56.02 | 49.40 | 48.25 |
| NLDT | Table 5, three-seed mean | 97.6 | 59.3 | 45.3 | 33.5 | 31.7 |
| | Released checkpoint's published scores | 97.97 | 61.79 | 49.76 | 36.75 | 35.77 |
| | This run, 12 DISRPT documents | 97.32 | — | — | — | — |

The paired runs use a single released checkpoint. RST-DT matches the test IDs and metric and uses original LDC trees prepared with the upstream `.dis` reader. Its Full F1 is 1.03 points below Table 5. We have no published prepared RST-DT inputs with which to isolate the remaining difference. The 30-document GUM subset and the NLDT token-level reconstruction limit direct comparisons. [UniRST paper, §5–6](https://aclanthology.org/2025.codi-1.17.pdf#page=5) · [IsaNLP checkpoint metrics](https://github.com/tchewik/isanlp_rst/blob/cc8789f44c1341c3e7752b472634d75e81b62518/UniRST_Metrics.md)

## Data and scorer

| Target | Test documents | Gold input |
|---|---:|---|
| RST-DT | 38 of 38 | Original LDC RST-DT `TEST` `.out.dis` and `.out.edus`, matched to DISRPT 2025 by document ID. |
| GUM | 30 of 32 | GUM V11.1.0 `rst/rstweb/*.rs4`, matched to DISRPT 2025. `GUM_reddit_escape` and `GUM_reddit_monsters` have masked text in the available release. |
| NLDT | 12 of 12 | DISRPT 2025 `.conllu` words and `Seg=B-seg` markers, giving 338 EDUs. Parseval requires the original full gold trees. The shared-task relation instances supply a different target. |

DISRPT supplies the split IDs. The source corpus supplies the full trees where available. `test-manifest.json` records IDs and SHA-256 hashes. The local copies of the releases used for the benchmark came from `rst_data` and `sdp_hlv/sharedtask2025`. [DISRPT 2025](https://github.com/disrpt/sharedtask2025/tree/502127398142a368840d0bde79aa5c6dec0ab642) · [GUM V11.1.0](https://github.com/amir-zeldes/gum/tree/V11.1.0) · [LDC RST-DT](https://catalog.ldc.upenn.edu/LDC2002T07)

We use UniRST's `get_batch_metrics` and `get_micro_metrics` with `use_org_parseval=True`, as in its evaluation driver. Seg scores the predicted EDU end indices in subword coordinates, including each document's last EDU. Span matches unlabeled constituent spans, Relation also requires the relation label, and Full requires the span, relation and nuclearity. The released inference wrapper includes split entropy in its tree strings. We strip that metadata before calling the scoring code. [UniRST evaluation driver](https://github.com/tchewik/UniRST/blob/09db5988defc407d82ce2d6f6fa7a96dbeb409ec/src/evaluation/eval_universal.py)

- Released RST-DT uses the official `.dis` reader and RST-DT relation-to-class map. The `.dis` reader needs its EDU dictionary initialized first. Fine RST-DT uses the same original trees and reapplies the suffix merge and `-mn` convention documented with the checkpoint. The benchmark has no copy of the exact `rstdt_rs3_merged` training-stage conversion, so its fine relation scores use independently prepared gold.
- Released GUM uses the official coarse reader and its relation fixes. Fine eRST uses the checkpoint fork's fine reader and the V11.1.0 gold relations. The archived checkpoint identifies the GUM version and held-out selection policy. Its actual `gum_file_lists` are absent from our artifacts, so we use the DISRPT test IDs and cannot independently check that every document was held out during fine-tuning.
- Both fine checkpoints were fully fine-tuned, including segmentation. Their native arms therefore use their respective fine-tuned segmenters. The PCC arm always uses the released PCC segmenter. [Checkpoint provenance](../MODEL_PROVENANCE.md)

## Exact run setup

| Component | Version |
|---|---|
| UniRST gold reader and Parseval | `09db5988defc407d82ce2d6f6fa7a96dbeb409ec` |
| IsaNLP released inference code | `cc8789f44c1341c3e7752b472634d75e81b62518` |
| IsaNLP fine-checkpoint fork | `cb73639acef90163833c4b5043669dc1e7cf0316` |
| Released checkpoint | `tchewik/isanlp_rst_v3`, snapshot `b99b1c0f39435971b9daaa450e8476ef7b1a554a`, config `unirst` |
| Fine-checkpoint base | `tchewik/isanlp_rst_v3`, snapshot `9407970f1d9d2435b5f875a0cd14293a16646304` |
| Tokenizer | `xlm-roberta-large`, snapshot `c23d21b0620b635a76227c604d44e43a9f0ee389` |
| Runtime | Python 3.10.12, PyTorch 2.2.2+cu118, CUDA 11.8, Transformers 4.44.2, Tokenizers 0.19.1, NLTK 3.10.4, NumPy 1.26.4, HF Hub 0.26.5, SentencePiece 0.2.0, IsaNLP 0.0.7, rstconverter 2021.10.7 |
| Hardware | NVIDIA GeForce GTX 1080 Ti |

Weight SHA-256 values:

| Checkpoint | SHA-256 |
|---|---|
| Released | `1cb7f7df68db3fc996b3fa904dbf443f5bffa0ba403a6fb5f6acc2231b965b6e` |
| Fine RST-DT | `4dee63ea2b22005b937fe8301e78a4674d43bcccf34f58833a2eccb8be0609df` |
| Fine eRST | `330d4e4ece3419d2e4521e914ac3606ed04373662e75cdf5d5e9e5b2f4d421e4` |

Stage the gold data into the run directory with the following commands. The GUM argument points to the exact tagged release even when the working GUM checkout is on another tag.

```bash
mkdir -p "$GUM_V11"
git -C "$GUM_REPO" archive V11.1.0 rst/rstweb | tar -xf - -C "$GUM_V11"
python3 research/sentiment/segmentation_eval/prepare.py \
  --disrpt-data "$DISRPT_2025/data" \
  --rstdt-test "$LDC_RST_DT/data/RSTtrees-WSJ-main-1.0/TEST" \
  --gum-rstweb "$GUM_V11/rst/rstweb" --output "$RUN_DIR"
```

On the personal GPU host, `$RUN_DIR` is `/scratch/threads-of-subtlety/segmentation-pair-v1`. Put the pinned UniRST `src/` directory at `$RUN_DIR/src`, the released IsaNLP `isanlp_rst/` package at `$RUN_DIR/stock-lib/isanlp_rst`, and the benchmark scripts at `$RUN_DIR/`. The fine fork is the copy in the existing `parser-pilot/site` environment. In that run directory `nltk-data/tokenizers/punkt_tab/english` comes from `punkt_tab.zip` (SHA-256 `e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106`). The launcher selects the cached checkpoint and both package paths without changing the environment.

```bash
cd /scratch/threads-of-subtlety/segmentation-pair-v1
bash launch.sh 1 eng.erst.gum replay-pilot-gum --limit 3
bash launch.sh 1 eng.erst.gum replay-stock-gum
bash launch.sh 0 eng.rst.rstdt replay-stock-rstdt
bash launch.sh 1 nld.rst.nldt replay-stock-nldt
bash launch.sh 0 eng.rst.rstdt replay-fine-rstdt \
  --fine /scratch/threads-of-subtlety/checkpoints/rstdt
bash launch.sh 1 eng.erst.gum replay-fine-erst \
  --fine /scratch/threads-of-subtlety/checkpoints/erst
```

Use a fresh output name per run. Each run writes `predictions.jsonl`, with one record per document containing encoded boundaries, tree strings, match counts and the public-wrapper checks. `report.json` contains the pooled metrics. `rescore.py` also recalculates those metrics from saved predictions.
