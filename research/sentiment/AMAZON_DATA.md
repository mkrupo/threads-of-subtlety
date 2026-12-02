# Amazon review data: source, version and sampling

This note answers "which Amazon data, which version, and how sampled" for the
paper. Every statement is checked against the code
([prepare_amazon.py](replication/prepare_amazon.py),
[prepare_amazon_confirm.py](replication/prepare_amazon_confirm.py)) or a
committed record.

## Source and version

- **Dataset.** Amazon Reviews '23 (Hou et al., 2024, McAuley Lab).
- **Files.** The per-category raw review files
  `raw/review_categories/<category>.jsonl`, the only Amazon '23 files that
  contain review text. They were downloaded as `.jsonl.gz` from the lab server
  (`https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/`).
- **Pinned version.** After decompression, all four files are byte-identical
  to the Hugging Face release `McAuley-Lab/Amazon-Reviews-2023` at revision
  `2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e`.
  [verify_amazon_source.py](replication/verify_amazon_source.py) reruns the
  check; the [recorded result](results/amazon-source-verification-v1.json) has
  `all_match: true`. Cite this revision in the paper.
- **Not used: the k-core benchmark files.** The 0-core and 5-core folders
  (`benchmark/0core`, `benchmark/5core`) are recommendation benchmarks. Their
  columns are `user_id, parent_asin, rating, timestamp` with no review text, so
  the 0-core/5-core choice does not apply to text classification. No k-core
  filter was applied. Our own sampling rules below replace it.
- **Not used: item metadata files or the `datasets` library.** Files are
  read line by line with Python's `gzip` and `json` modules.

## Fields

- **Model input:** the review body (`text`) only. HTML entities are unescaped
  and `<br>` tags become line breaks.
- **Sampling only:** `rating` (label), `timestamp` (date filter), `user_id`
  and `parent_asin` (uniqueness and disjointness), all stored as hashes.
- **Never used:** `title`, `verified_purchase`, `helpful_vote`, `images`, and
  `asin`. Titles such as "Love it!" often state the sentiment directly, so
  leaving them out keeps the task on the review body that the RST trees
  describe.

## Sampling rules, in the order applied

| Step | Rule | Reason |
|---|---|---|
| Categories | All_Beauty, Appliances, Musical_Instruments, Software | Four different product types; fixed during exploration (see below) |
| Date | Written on or after 2022-01-01 (UTC) | The frozen CardiffNLP scorer was trained on tweets up to the end of 2021, so review texts cannot overlap its training period |
| Label | 1–2 stars negative, 4–5 stars positive; 3 stars dropped | Clear binary polarity; 3-star reviews are mixed |
| Order | Visit candidates in the order of a SHA-256 hash of (seed 42, category, reviewer, product, timestamp, text) and take the first eligible ones | A fixed, file-order-independent pseudo-random sample that anyone can reproduce |
| Length | 40–160 XLM-R content tokens | The whole review fits one parser window (limit 492), so every review gets one tree and needs no splitting. The lower bound leaves room for discourse; the median review has 8 EDUs |
| Language | fastText `lid.176` English probability ≥ 0.80 | The scorer is English-only |
| Contamination | Drop reviews whose normalized text matches a TweetEval sentiment training text | The scorer was fine-tuned on TweetEval |
| Uniqueness | At most one review per normalized text, reviewer and product, across all categories | Keeps duplicates, authors and products from appearing in both training and test folds |
| Quota | 250 (exploration) or 2,000 (confirmation) per category × polarity | Balanced classes and categories; random guessing scores 0.5 |

Categories are processed in the order listed and negatives before positives.
Because the uniqueness rule spans categories, this order decides which
reviewer or product goes to which stratum.

## Cohorts

- **Exploration.** 2,000 reviews (250 per stratum), written 2022-01-01 to
  2023-08-31; median 48 words. Used to develop every model.
  [Provenance](replication/results/amazon/cohort.json)
- **Confirmation.** 16,000 reviews (2,000 per stratum), written 2022-01-01 to
  2023-09-11; median 64 XLM-R tokens. The same rules and the same visit order
  apply. Every exploration text, reviewer and product is excluded, and an
  [independent check](results/amazon-confirm-cohort-verification-v1.json)
  finds no overlap. A quota of 2,500 could not be filled: Software positives
  ran out at 2,122. Software reviews concentrate on few products, so the
  uniqueness rules exclude most of them: 43,327 Software/positive candidates
  shared a text, reviewer or product with the exploration cohort.
  [Selection counts](results/amazon-confirm-provenance-v1.json)
- **Folds.** Five outer folds and four inner folds, stratified by category ×
  polarity, seed 42 (`corpus.build_splits`).

## Categories (decided 2026-12-02)

An agent chose All_Beauty, Appliances, Musical_Instruments and Software when
the exploration cohort was built. The repository records no selection
criterion, so the paper does not claim one. It describes the categories as
four different product types (personal care, household appliances, musical
equipment and software). It also states the fact that matters for the
confirmation: the categories, like every other sampling rule, were fixed
before any model was fitted on the confirmation cohort.

## Suggested dataset sentence for the paper

> We sample English reviews from Amazon Reviews '23 (Hou et al., 2024;
> Hugging Face revision 2b6d039) in four product categories (beauty,
> appliances, musical instruments and software), written from 2022
> onward, i.e., after the training period of the sentiment scorer. One- and
> two-star reviews are negative and four- and five-star reviews positive.
> Reviews have 40–160 subword tokens, so each receives a single RST tree.
> We keep at most one review per text, reviewer and product and balance
> category × polarity. A 2,000-review exploration sample guided model
> development. All confirmatory results use a disjoint sample of 16,000
> reviews, analysed under a plan fixed in advance.
