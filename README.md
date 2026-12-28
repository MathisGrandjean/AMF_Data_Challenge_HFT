# Who are the high-frequency traders? (AMF, Challenge Data no. 50)

Mathis Grandjean. Introduction to Machine Learning, MSc in Financial Engineering, EDHEC, 2026-2027.

**The product.** A classifier that tells a market regulator whether a participant trades at high
frequency (HFT), part of the time (MIX) or not at all (NON HFT), from its order-book behaviour alone,
and ranks participants for review. Every model is judged on traders it has never seen.

## Contents

| File | What it is |
|---|---|
| `report/report.pdf` | The report (6 pages). Source: `report/report.tex`. |
| `hft_classifier.ipynb` | All the code, in one notebook. |
| `data/` | The challenge files: `x_train.csv`, `y_train.csv`, `x_test.csv`. Source: https://challengedata.ens.fr/challenges/50 |

## The idea in four steps

1. **The trap.** From one row, a random forest names the right trader 90.7% of the time. A model can
   be right just by recognising a trader it has already seen.
2. **The evaluation.** 5-fold cross-validation by trader, repeated 10 times: all the rows of a
   trader are on the same side.
3. **The model.** LightGBM with default settings on 35 raw features and 35 relative features (the gap
   to the other traders of the same stock and day).
4. **The decision.** The probabilities of the rows of a trader are averaged. No threshold.

## Results on traders never seen

| | Accuracy [95% interval] | HFT traders found |
|---|---|---|
| AMF benchmark (random forest, then thresholds) | 77.2% [69.0, 85.1] | 31% |
| Same forest, average of the probabilities | 80.6% [72.8, 87.9] | 55% |
| **Final model** | **82.2%** [74.4, 89.3] | **55%** |

The two models rank the traders equally well (AUC of the HFT class 0.896 and 0.905): the gain comes mostly
from the decision rule. It passes a paired permutation test over the 86 traders (p = 0.037) but not a
more cautious test (p = 0.135): with 86 traders, it is likely, not proven.

19,708 rows of the training file are exact copies of another row. Without them, the levels hold (77.3% and 81.5%,
HFT recall 31% and 56%) but the gain is no longer significant at 5% (p = 0.072). Set `DROP_COPIES = True` at the top
of the notebook to run everything without the copies.

## How to run the code

```bash
pip install numpy pandas scipy scikit-learn lightgbm xgboost matplotlib joblib jupyter
jupyter notebook hft_classifier.ipynb        # then "Run all"
```

About 35 minutes on 8 cores. `RUN_HEAVY = True`, at the top of the notebook, also runs the search over the settings of LightGBM
(a few hours). Its result in the report (82.1%) comes from an earlier complete run and is not recomputed
by default. The notebook also writes `predictions_test_month.csv`, the predicted class of the 85 traders of
the test month.

Last executed with Python 3.12, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost 3.4.1.
