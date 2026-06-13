# House Price Prediction

## Task Objective
Predict residential house sale prices using property features such as living area,
number of bedrooms, year built, and overall quality. The task involves data
preprocessing, training regression models, and evaluating their performance using
standard error metrics.

---

## Dataset
**Ames Housing Dataset**
- 2,930 residential property sales in Ames, Iowa
- 80 features covering size, quality, condition, location, and construction details
- Target variable: `SalePrice` (USD)
- Source: Kaggle — [Ames Housing Dataset](https://www.kaggle.com/datasets/prevek18/ames-housing-dataset)

> Note: An alternative synthetic Kaggle dataset was initially tested but discarded
> after analysis revealed near-zero correlation between all features and price,
> indicating randomly generated data with no real predictive signal.

---

## Models Applied

### 1. Linear Regression
A baseline regression model that fits a linear equation to the data.
Best suited for datasets with proportional, linear relationships between
features and target.

### 2. Gradient Boosting Regressor
An ensemble method that builds trees sequentially, each correcting the
errors of the previous. More powerful than Linear Regression for non-linear
patterns, but requires careful tuning to avoid overfitting.

**Final hyperparameters after tuning:**
```python
GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.75,
    min_samples_leaf=20,
    random_state=42
)
```

---

## Key Results and Findings

| Model | MAE | RMSE | Train MAE | Test MAE | Gap |
|---|---|---|---|---|---|
| Linear Regression | $10,432 | $12,505 | $9,251 | $10,432 | $1,181 ✅ |
| Gradient Boosting | $13,359 | $16,026 | $6,221 | $13,359 | $7,138 ⚠️ |

### Findings

- **Linear Regression won** despite being the simpler model. The Ames Housing
  dataset has strong linear relationships (larger area and higher quality directly
  drive price), which suits LR naturally.

- **Gradient Boosting overfitted** — its training MAE was far lower than its test
  MAE even after tuning, indicating it memorized training data rather than learning
  generalizable patterns.

- **Tuning reduced overfitting** but could not close the performance gap. GB's test
  MAE improved from $16,465 (default) to $13,359 (tuned) through constrained
  hyperparameters.

- **The performance ceiling for GB** on this dataset is a feature engineering
  problem, not a tuning problem. Creating interaction features (e.g. total square
  footage, house age, rooms per sqft) would likely allow GB to surpass LR.

---

## Preprocessing Steps
1. Dropped non-predictive identifier column (`Id`)
2. Filled numeric nulls with column median
3. Filled categorical nulls with column mode
4. One-hot encoded categorical features (`Location`, `Condition`, `Garage`)
   using `drop_first=True` to avoid multicollinearity
5. Applied `StandardScaler` to numeric features only — target variable
   (`SalePrice`) was intentionally excluded from scaling

---

## Evaluation Metrics

| Metric | Formula | Sensitivity to Outliers |
|---|---|---|
| MAE | Mean of absolute errors | Low — treats all errors equally |
| RMSE | Square root of mean squared errors | High — penalizes large errors heavily |

---

## Conclusion
For this dataset, **Linear Regression is the better model** due to the predominantly
linear structure of the data. Gradient Boosting is a more powerful algorithm in
general, but power without the right data characteristics leads to overfitting.
The key lesson: always compare against a simple baseline before reaching for
complex models.
