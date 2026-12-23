import sys
import joblib
import numpy as np
import pandas as pd
from config import FEATURES, NUM_COLS

src = sys.argv[1] if len(sys.argv) > 1 else 'dataset_features.csv'
df = pd.read_csv(src, sep=';', encoding='utf-8-sig')

scaler = joblib.load('models/scaler.pkl')
reg = joblib.load('models/revenue_model.pkl')
cls = joblib.load('models/payback_model.pkl')
thr = joblib.load('models/payback_threshold.pkl')

X = df[FEATURES].copy()
X[NUM_COLS] = scaler.transform(X[NUM_COLS])

out = df[['site_id', 'title_ru', 'year', 'budget', 'budget_reliable', 'target_real']].copy()
out['revenue_fact'] = np.where(df['target_real'] == 1, df['revenue_total'], np.nan)
out['revenue_pred'] = np.expm1(reg.predict(X)).round()
out['payback_proba'] = cls.predict_proba(X)[:, 1].round(3)
out['payback_pred'] = (out['payback_proba'] >= thr).astype(int)
out['payback_fact'] = np.where(df.get('payback_real', 0) == 1, df.get('payback', np.nan), np.nan)
out['error_x'] = np.where(
    out.revenue_fact.notna(),
    np.round(np.maximum(out.revenue_pred, 1) / np.maximum(out.revenue_fact, 1), 2),
    np.nan,
)
out.to_csv('predictions.csv', sep=';', index=False, encoding='utf-8-sig')

print(f'predictions.csv: {len(out)} фильмов (порог {thr:.2f})')
print(
    out[out.target_real == 0]
    .nlargest(10, 'revenue_pred')[['title_ru', 'year', 'revenue_pred', 'payback_proba']]
    .to_string(index=False)
)
