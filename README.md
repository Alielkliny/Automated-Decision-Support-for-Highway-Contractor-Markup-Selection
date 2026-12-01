# Bid markup model from public bid results

Chooses a bid markup for a highway contractor from historical public bid results. Every letting is paired with the firms that could bid on it, using features computed only from earlier lettings, including a rival item price book with empirical Bayes shrinkage. A rival game layer feeds structural features to a bagged quantile gradient-boosting learner of the gap to the low bid, and a bounded best-response rule sets the markup. The classical bidding models and learned comparators share the same decision layer, and a counterfactual backtest scores profit per letting.

## Scope of this repository

This repository holds the code of the method, the comparison methods and the evaluation, with the split,
protocol and settings files that the scripts read. It does not hold the input data, run outputs, figures or tables.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/10_parse_txdot.py`, `14_parse_items.py` | Parsing of the bid tabulations into lettings, bids and item prices |
| `scripts/11_features.py`, `11_features_fast.py` | Letting-by-firm candidate pool with pre-letting features (Python and Numba versions) |
| `scripts/15_pricebook.py` | Rival item price book |
| `scripts/12_models.py` | Comparison models and the counterfactual markup backtest |
| `scripts/13_framework_v2.py` | The proposed framework |
| `scripts/17_pool_summary.py` | Pooling of evaluation runs and paired tests |
| `scripts/46_run_reserve_b.sh` | End-to-end run for the second held-out period |
| `tests/` | Unit tests |

## Environment

The code was run with Python 3.13 on Windows 11. Install the packages with

```
python -m pip install -r requirements.txt
```

The versions in `requirements.txt` are those of the Python environment the code was run in.

## Input data

The input data are public and are not redistributed here. Place them as follows.

- Texas Department of Transportation state construction bid tabulations (series `sc`), saved as yearly archives under `data/raw/txdot/sc/`.

## Running the code

```
python scripts/10_parse_txdot.py --zips data/raw/txdot/sc --out-dir data/processed
python scripts/14_parse_items.py --zips data/raw/txdot/sc --processed data/processed
python scripts/11_features_fast.py --processed data/processed
python scripts/15_pricebook.py --processed data/processed
python scripts/13_framework_v2.py --processed data/processed --out-dir runs --train-end 2020-12-31 --eval-start 2021-01-01 --eval-end 2021-12-31 --tag dev
python scripts/17_pool_summary.py --pairs runs/<tag>_pairs.csv --tag <name> --out-dir runs
bash scripts/46_run_reserve_b.sh
python -m pytest -q tests
```

Run every command from the repository root. The training and evaluation dates are arguments of `13_framework_v2.py`.
