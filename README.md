# Hybrid Probabilistic Forecasting with News and Seasonality for Economic Event Risk

## Overview
This tutorial shows how to build a hybrid probabilistic forecasting pipeline for economic event risk. The idea is simple: start with a seasonal time-series baseline for event incidence, then add news text signals—embeddings and zero-shot style labels—to improve short-horizon forecasts of disruptions such as strikes, roadblocks, protests, supply bottlenecks, or policy shocks.

The workflow is inspired by the Bolivia roadblocks paper, which combines structured temporal patterns with unstructured news information. In practice, this lets economists produce forecasts that are both statistically grounded and sensitive to contemporaneous information in the news.

## Why economists should care
Economic event forecasting is often about predicting rare, high-impact disruptions rather than smooth macro variables. Traditional seasonal models can capture recurring patterns, but they miss sudden political or logistical shocks that appear first in news coverage.

This hybrid approach is useful for:
- nowcasting transport bottlenecks and trade disruptions,
- forecasting protest and strike risk,
- monitoring policy uncertainty and regulatory shocks,
- building early-warning systems for supply chains and local markets,
- improving event-risk inputs for structural or reduced-form economic analysis.

For applied economists, the key benefit is not just accuracy. It is a transparent way to combine historical dynamics with information arriving outside standard administrative data.

## Prerequisites

### Software
- Python 3.9+
- `pandas`
- `numpy`
- `scikit-learn`
- `statsmodels`

Optional:
- `sentence-transformers` for embeddings
- `transformers` for zero-shot classification
- `prophet` if you want a Prophet-style seasonal baseline

### Skills
- basic Python and pandas,
- familiarity with train/test splits in time series,
- understanding of binary classification and probability forecasts,
- comfort interpreting out-of-sample validation.

### Data
You need:
- a dated panel of event outcomes, ideally daily or weekly,
- text observations aligned to dates, such as news headlines or article snippets,
- optional covariates such as holidays, weather, fuel prices, or election dates.

## The technique in plain language

Think of the forecast as two layers:

1. **Baseline seasonal risk**  
   A time-series model learns recurring patterns in event incidence: day-of-week effects, monthly cycles, seasonal peaks, and persistence.

2. **Text-based shock adjustment**  
   News text is converted into signals that capture whether a disruptive event is being discussed.  
   - **Embeddings** summarize semantic similarity in a dense vector.
   - **Zero-shot classification** maps text into event-relevant categories like “protest,” “strike,” “transport disruption,” or “policy conflict.”

The model then combines these sources into a final probability forecast:
- the baseline captures regularity,
- the text model captures timely information,
- the combined model yields a probabilistic event-risk estimate.

For economists, this is especially attractive because it mirrors the forecasting problem you actually face: stable seasonal structure plus sudden information shocks.

## Step-by-step

### 1) Create a toy event panel and synthetic news data

Below we simulate daily event risk and associated headlines. The example is intentionally compact and runnable without heavyweight NLP libraries.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.statespace.sarimax import SARIMAX

np.random.seed(42)

# --- 1. Create daily dates ---
n = 500
dates = pd.date_range("2022-01-01", periods=n, freq="D")
df = pd.DataFrame({"date": dates})
df["dow"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month

# --- 2. Simulate a seasonal latent risk process ---
seasonal = 0.6 * np.sin(2 * np.pi * df.index / 7) + 0.4 * np.sin(2 * np.pi * df.index / 30)
trend = np.linspace(-0.2, 0.3, n)

# news shock flag: some days contain disruptive language
shock_days = np.random.binomial(1, 0.12, size=n)

# true latent risk
latent = -1.2 + seasonal + trend + 1.5 * shock_days + np.random.normal(0, 0.5, n)
prob_true = 1 / (1 + np.exp(-latent))

# binary event occurrence
df["event"] = np.random.binomial(1, prob_true)

# --- 3. Create toy headlines ---
templates = [
    "No major disruption reported in transport and markets.",
    "Local authorities report normal operations and stable supply flows.",
    "Routine activity continues with no unusual incidents.",
    "Workers announce strike threats after wage talks stall.",
    "Residents block roads amid fuel shortages and price protests.",
    "Government faces protest pressure after policy announcement.",
    "Truckers warn of transport bottlenecks and possible roadblocks.",
    "Civil groups mobilize for demonstration over living costs."
]

def make_headline(shock, event):
    if shock or event:
        return np.random.choice(templates[3:])
    return np.random.choice(templates[:3])

df["headline"] = [make_headline(s, e) for s, e in zip(shock_days, df["event"])]
df.head()
```

### 2) Build simple text features

To keep this runnable, we use a small bag-of-words representation instead of a large transformer model. In a real project, you would replace this with embeddings from a sentence transformer and optionally a zero-shot classifier.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=1,
    max_features=30
)

X_text = vectorizer.fit_transform(df["headline"])
text_feature_names = vectorizer.get_feature_names_out()
text_df = pd.DataFrame(X_text.toarray(), columns=text_feature_names)

# Add calendar features
calendar_df = pd.get_dummies(df[["dow", "month"]].astype(str), drop_first=True)

X = pd.concat([calendar_df.reset_index(drop=True), text_df.reset_index(drop=True)], axis=1)
y = df["event"].values
```

### 3) Fit a baseline seasonal model

We fit a simple seasonal logistic baseline using lagged seasonal features and calendar indicators. For a Prophet-style baseline, the goal is the same: capture recurring time structure before adding text.

```python
# Add simple lag features for a baseline model
df["lag1"] = df["event"].shift(1).fillna(0)
df["lag7"] = df["event"].shift(7).fillna(0)

baseline_X = pd.concat([
    calendar_df.reset_index(drop=True),
    df[["lag1", "lag7"]].reset_index(drop=True)
], axis=1)
```

### 4) Fit a text-augmented probabilistic classifier

We train a logistic regression model on the combined features. This gives a direct probability forecast.

```python
# Train/test split preserving time order
split = int(0.8 * n)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y[:split], y[split:]

# Baseline only
baseline_X_train, baseline_X_test = baseline_X.iloc[:split], baseline_X.iloc[split:]

baseline_model = LogisticRegression(max_iter=1000)
baseline_model.fit(baseline_X_train, y_train)
baseline_prob = baseline_model.predict_proba(baseline_X_test)[:, 1]

# Text-augmented
full_model = LogisticRegression(max_iter=1000)
full_model.fit(X_train, y_train)
full_prob = full_model.predict_proba(X_test)[:, 1]

print("Baseline AUC:", round(roc_auc_score(y_test, baseline_prob), 3))
print("Full model AUC:", round(roc_auc_score(y_test, full_prob), 3))
print("Baseline Brier:", round(brier_score_loss(y_test, baseline_prob), 3))
print("Full Brier:", round(brier_score_loss(y_test, full_prob), 3))
```

### 5) Combine a seasonal baseline with a text signal

A practical hybrid approach is to treat the time-series baseline as a prior and the text model as an update. A simple way to do this is to average probabilities on the log-odds scale.

```python
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Use the baseline model and full model on test set
base_p = baseline_prob
text_p = full_prob

# Simple hybrid combination on log-odds scale
hybrid_logit = 0.6 * logit(base_p) + 0.4 * logit(text_p)
hybrid_prob = sigmoid(hybrid_logit)

print("Hybrid AUC:", round(roc_auc_score(y_test, hybrid_prob), 3))
print("Hybrid Brier:", round(brier_score_loss(y_test, hybrid_prob), 3))
```

### 6) Walk-forward validation

Random train/test splits are usually inappropriate for forecasting because they leak future information into the past. Walk-forward validation respects time order.

```python
tscv = TimeSeriesSplit(n_splits=5)

auc_scores = []
brier_scores = []

for train_idx, test_idx in tscv.split(X):
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    model = LogisticRegression(max_iter=1000)
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]

    auc_scores.append(roc_auc_score(y_te, p))
    brier_scores.append(brier_score_loss(y_te, p))

print("Walk-forward AUC:", round(np.mean(auc_scores), 3))
print("Walk-forward Brier:", round(np.mean(brier_scores), 3))
```

### 7) Optional: seasonal baseline via time-series model

If you prefer a more Prophet-like decomposition, you can use a time-series model for the baseline component and then add text as an exogenous regressor.

```python
# Example baseline with seasonal ARIMA and exogenous text signal
# Here we create a simple text score: count of disruption-related words
keywords = ["strike", "roadblocks", "protest", "bottlenecks", "disruption", "shortages"]
df["text_score"] = df["headline"].str.lower().apply(
    lambda s: sum(word in s for word in keywords)
)

# Fit SARIMAX on the binary event series with exogenous text signal
# For demonstration, treat event as a probability-like series
model = SARIMAX(
    df["event"].astype(float),
    order=(1, 0, 0),
    seasonal_order=(1, 0, 0, 7),
    exog=df[["text_score"]],
    trend="c",
    enforce_stationarity=False,
    enforce_invertibility=False
)

res = model.fit(disp=False)
print(res.summary().tables[1])
```

This is not a perfect binary event model, but it shows the basic hybrid logic: a seasonal baseline plus exogenous text.

## Econ use case walkthrough

Suppose you want to forecast weekly transport disruption risk in a country where roadblocks, port closures, and protests affect trade flows.

A practical setup might look like this:
- **Outcome**: weekly indicator for transport disruption.
- **Baseline covariates**: seasonality, holidays, election periods, rainfall, fuel prices, and lagged event incidence.
- **Text sources**: local and national news headlines, social media summaries, ministry statements, union announcements.
- **Text signals**:
  - embeddings of daily news items,
  - zero-shot labels such as “strike,” “roadblock,” “policy conflict,” “supply disruption,”
  - counts of relevant keyword or named entities.

The forecasting workflow:
1. Fit a seasonal baseline on historical disruptions.
2. Score new text each day or week.
3. Convert text into event-risk features.
4. Combine baseline and text probabilities.
5. Validate using rolling-origin, walk-forward evaluation.
6. Use the resulting risk forecast as an input to trade, inflation, or welfare analysis.

In an applied setting, this can support:
- near-real-time monitoring of logistics risk,
- short-run trade nowcasting,
- calibration of local market supply shocks,
- anticipation of political unrest that affects economic activity.

## Pitfalls and when not to use this

This technique is powerful, but not universal.

Do not rely on it when:
- you have too few historical events to learn stable patterns,
- text coverage is sparse, biased, or delayed,
- headlines are not temporally aligned with the event of interest,
- the event process is dominated by structural breaks that history cannot inform,
- interpretability requirements exceed what text models can responsibly provide.

Key pitfalls:
- **Selection bias in news**: media attention is not the same as underlying risk.
- **Leakage**: future text accidentally entering training data is easy to miss.
- **Class imbalance**: rare events can make naive accuracy misleading.
- **Domain shift**: a model trained on one country or period may fail elsewhere.
- **Overfitting to keywords**: embeddings help, but they do not eliminate spurious correlations.
- **Causal overreach**: forecast gains do not imply causal identification.

For economists, the safest interpretation is predictive, not causal. Use the model to forecast event risk, not to infer the effect of news on unrest unless your design supports causality.

## References

- Bolivia roadblocks paper on hybrid forecasting with news and time-series structure: **arXiv preprint**.  
  Search result scan indicated the paper exists, but **code/data release was not confirmed** in the scan.
- Prophet documentation: https://facebook.github.io/prophet/
- scikit-learn logistic regression: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- statsmodels SARIMAX: https://www.statsmodels.org/stable/statespace.html
- Hugging Face zero-shot classification overview: https://huggingface.co/docs/transformers/tasks/zero_shot_classification
- Sentence Transformers: https://www.sbert.net/

If you want, I can also turn this into a version with a real transformer embedding step and a zero-shot classifier, while keeping the rest of the workflow the same.