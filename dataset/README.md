# Datasets

## [PolyMath](https://huggingface.co/papers/2504.18428)

Each of the 18 language directories in `polymath/input/` contains `low.tsv`, `medium.tsv`, `high.tsv`, and `top.tsv`. From the repository root, run `bash scripts/get_assislan.sh` to generate `polymath/routing_results_polymath.json` under this directory.

## [MMLU-ProX-Lite](https://huggingface.co/datasets/li-lab/MMLU-ProX-Lite)

The 29 language directories in `MMLU-ProX-Lite_2col_tsv_by_lang/` each contain `test.tsv` and `validation.tsv`. The MMLU script builds its routing table from the test split on the first run.

Keep the row order aligned across languages. The router matches translations by row index.
