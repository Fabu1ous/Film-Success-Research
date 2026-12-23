import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import FEATURES, NUM_COLS, RANDOM_STATE

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

df = pd.read_csv('dataset_features.csv', sep=';', encoding='utf-8-sig')

reg = df[df.target_real == 1]
bins = pd.qcut(reg['log_revenue'], 5, labels=False)
reg_tr, reg_te = train_test_split(reg, test_size=0.2, random_state=RANDOM_STATE, stratify=bins)

cls = df[df.payback_real == 1]
cls_tr, cls_te = train_test_split(cls, test_size=0.2, random_state=RANDOM_STATE, stratify=cls['payback'])

time_tr, time_te = reg[reg.year <= 2019], reg[reg.year >= 2020]

scaler = StandardScaler().fit(reg_tr[NUM_COLS])
joblib.dump(scaler, 'models/scaler.pkl')


def normalized(part):
    out = part.copy()
    out[NUM_COLS] = scaler.transform(part[NUM_COLS])
    return out


keep = [
    'site_id', 'title_ru', 'year', *FEATURES,
    'log_revenue', 'revenue_total', 'roi', 'payback', 'target_real', 'payback_real',
]
splits = [
    ('reg_train', reg_tr), ('reg_test', reg_te),
    ('cls_train', cls_tr), ('cls_test', cls_te),
    ('time_train', time_tr), ('time_test', time_te),
]
for name, part in splits:
    part[keep].to_csv(f'data/{name}.csv', sep=';', index=False, encoding='utf-8-sig')
    normalized(part)[keep].to_csv(f'data/{name}_norm.csv', sep=';', index=False, encoding='utf-8-sig')

normalized(df)[keep].to_csv('dataset_normalized.csv', sep=';', index=False, encoding='utf-8-sig')

print(f'Сборы:       train {len(reg_tr)}, test {len(reg_te)}')
print(f'Окупаемость: train {len(cls_tr)}, test {len(cls_te)} (доля окупившихся {cls.payback.mean():.2f})')
print(f'По времени:  train {len(time_tr)} (до 2019), test {len(time_te)} (2020+)')
print(normalized(reg_tr)[NUM_COLS].describe().loc[['mean', 'std']].round(2).to_string())
