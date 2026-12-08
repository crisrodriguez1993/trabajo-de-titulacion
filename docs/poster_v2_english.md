<div class="header" markdown="1">

# CAN A DUAL XGBOOST MODEL GENERATE ALPHA OVER THE S&P 500? A WALK-FORWARD EVALUATION AGAINST THE VOO BENCHMARK

<p class="authors">Cristian Rodríguez</p>
<p class="affil">Master's in Artificial Intelligence · Universidad San Francisco de Quito USFQ · Advisor: Alejandro Proaño</p>

</div>

<div class="columns" markdown="1">

<div class="col col-left" markdown="1">

## 1. INTRODUCTION

Consistently beating the S&P 500 (the **VOO** ETF) is hard, and backtest results can be misleading when they are not evaluated rigorously.

A **dual XGBoost** model (a classifier of P(alpha > 0) and a regressor of alpha) with 16 stationary features and the VIX appeared to **beat VOO** in a single-split experiment. This work **audits that conclusion**:

- Does it survive the stop-loss rule, the random seed, and the data?
- Does it hold under **walk-forward** evaluation and baselines?
- Is the alpha **distinguishable from chance**?

<img src="figures_v2_en/fig1_pipeline.png" class="fig-pipeline">

**Fig. 1.** Notebook pipeline: five zones, the last one for validation.

## 5. REFERENCES

<div class="refs" markdown="1">

[1] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” *KDD*, 2016.

[2] S. Gu, B. Kelly and D. Xiu, “Empirical asset pricing via machine learning,” *Rev. Financial Studies*, 2020.

[3] M. López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018.

[4] D. Bailey et al., “Pseudo-mathematics and financial charlatanism,” *Notices AMS*, 2014.

[5] C. Harvey, Y. Liu and H. Zhu, “…and the cross-section of expected returns,” *Rev. Financial Studies*, 2016.

[6] R. Whaley, “The investor fear gauge,” *J. Portfolio Management*, 2000.

</div>

</div>

<div class="col col-mid" markdown="1">

## 2. METHODOLOGY

- **Data:** 100 S&P 500 stocks (25 Tech/Communication + 75 others), VOO, and ^VIX; 2018–2026; 221,900 observations.
- **Dual model:** the classifier and the regressor (300 trees, depth 4) must agree: Prob ≥ 0.58 **and** predicted alpha > 0. Top-5 by Prob × alpha, rebalanced every 7 sessions, 0.10% commission, VIX ≤ 32.
- **Single split (Zone 4):** 80/20 with an embargo; about 21 months of test data.
- **Walk-forward (Zone 5):** expanding window with an embargo, retrained every quarter: **24 windows, 211 rebalances** (2021–2026).
- **−5% stop-loss:** *floor* (Zone 4) = `max(ret, −5%)` on the end-of-period return; *path* = exit at the first daily close with a loss ≥ 5%.
- **Tests:** Spearman IC, block bootstrap, alpha regression vs VOO, and **Monte Carlo** (random selection with the same entry timing).

## 3. RESULTS

### 3.1 The initial experiment is not robust

| Single split 2025–2026 | Original (Colab) | Local re-run | VOO |
| :--- | :---: | :---: | :---: |
| Dual with Tech | +37.8% | +49.4% | +27.6% |
| Dual without Tech | **+77.4%** | **+21.4%** | +27.6% |

The same code gave +77.4% and +21.4% when the downloaded data changed. Across 10 seeds, the return without Tech ranges from +16.7% to +75.1% (floor) and from −2.1% to +49.3% (path).

<img src="figures_v2_en/fig_semillas.png" class="fig-wide">

**Fig. 2.** Single-split return by seed and stop-loss rule.

The **floor** is equivalent to a free *put* option that VOO does not have: the equal-weight portfolio, with no skill at all, returns +225% with the floor and +35% with a realistic stop.

</div>

<div class="col col-right" markdown="1">

### 3.2 Predictive power (walk-forward, 24 windows)

**ROC-AUC = 0.502 (with Tech) and 0.504 (without Tech)**; between 9 and 12 of 24 windows are below chance. **IC = 0.016 (t = 1.23) and 0.025 (t = 1.85)**: the model barely ranks stocks better than chance.

### 3.3 Portfolio with a realistic stop (2021–2026, $10,000)

| Strategy | Return | Sharpe | Max DD |
| :--- | :---: | :---: | :---: |
| Dual with Tech (100) | +44.0% | 0.24 | −58.4% |
| Dual without Tech (75) | +109.9% | 0.50 | −24.2% |
| Regressor only, without Tech* | +256.5% | 0.93 | −18.9% |
| Equal-weight without Tech | +38.0% | 0.18 | −15.4% |
| **VOO (buy & hold)** | **+110.3%** | **0.64** | **−22.5%** |

<img src="figures_v2_en/fig_equity.png" class="fig-wide">

**Fig. 3.** Walk-forward equity curves. The dotted line is the same strategy with the Zone 4 floor: +449%.

### 3.4 Is the alpha distinguishable from chance?

| Strategy vs VOO | Annual active | p (active) | Alpha (t) | Monte Carlo p |
| :--- | :---: | :---: | :---: | :---: |
| Dual with Tech | −1.7% | 0.89 | −4.7% (−0.40) | 0.40 |
| Dual without Tech | +1.2% | 0.85 | +1.2% (0.18) | 0.18 |
| Regressor without Tech* | +10.1% | 0.14 | +11.1% (1.62) | **< 0.001** |

\* Exploratory finding, identified after looking at several variants; the *p*-values are not corrected for multiple testing.

## 4. CONCLUSIONS

- The initial advantage **does not hold**: it depends on the stop-loss floor, the seed, and the data download.
- The dual strategy **does not beat VOO** (+44.0% and +109.9% vs +110.3%); its alpha **does not differ from zero** (p = 0.89 and 0.85) and its selection **does not beat a random one**.
- The **regressor alone without Tech** beats random selection (p < 0.001), but its advantage over VOO is **not significant** (p = 0.14): it needs out-of-sample confirmation.
- **Limitations:** survivorship-biased universe, a single historical period, no slippage or taxes.
- **Contribution:** a reproducible protocol that quantifies the biases of a backtest.

</div>

</div>
