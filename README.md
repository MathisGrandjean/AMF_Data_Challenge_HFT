# High-frequency trader detection (AMF data challenge)

Mathis Grandjean, MSc in Financial Engineering, EDHEC. Machine learning course project, December 2026.

The AMF (French market regulator) wants to know which market participants are high-frequency traders. The data
comes from [ENS Challenge Data no. 50](https://challengedata.ens.fr/challenges/50): about 106,000 rows of
order-book statistics, but only 86 labelled traders, each one HFT, MIX or NON HFT.

The catch is that traders are easy to recognise. From a single row, a random forest can tell which of the 86
traders it comes from 91% of the time. So a model can score well just by remembering traders it has already
seen, which is useless for a new one. Here, every model is tested on traders that were not in its training set.

## Results

| On unseen traders | Accuracy | HFT found |
|---|---|---|
| AMF benchmark | 77.2% | 31% |
| Same forest, averaging the probabilities | 80.6% | 55% |
| LightGBM (final model) | 82.2% | 55% |

- The benchmark gets 90% on traders it knows and 77% on new ones.
- Most of the improvement in HFT detection comes from averaging the probabilities of each trader's rows, instead
  of using the 85% / 50% voting thresholds of the benchmark. Changing the algorithm matters less.
- 86 traders is a small sample. The accuracy gain over the benchmark has p = 0.037 with a permutation test, but
  p = 0.135 with a stricter one.
- 19,708 training rows are exact copies, all from 5 traders. Without them the final model is at 81.5% and the
  benchmark at 77.3%, but the gain is no longer significant (p = 0.072).

The full write-up is in [report/report.pdf](report/report.pdf).

## Running it

Download `x_train.csv`, `y_train.csv` and `x_test.csv` from the challenge page, put them in `data/`, then:

```bash
pip install numpy pandas scipy scikit-learn lightgbm xgboost matplotlib joblib jupyter
jupyter notebook hft_classifier.ipynb
```

It takes about 35 minutes on 8 cores. Two options at the top of the notebook:

- `DROP_COPIES = True` removes the duplicated rows.
- `RUN_HEAVY = True` adds the LightGBM parameter search, which takes a few hours. The 82.1% in the report comes
  from an earlier run of it.

Run with Python 3.12, scikit-learn 1.9.1, lightgbm 4.7.0 and xgboost 3.4.1.
