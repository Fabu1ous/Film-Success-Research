import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
)
from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error, roc_auc_score, f1_score,
    accuracy_score, balanced_accuracy_score, confusion_matrix, roc_curve,
)
from config import FEATURES, GROUPS, RANDOM_STATE as RS

os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)

load = lambda name: pd.read_csv(f'data/{name}_norm.csv', sep=';', encoding='utf-8-sig')
reg_tr, reg_te = load('reg_train'), load('reg_test')
cls_tr, cls_te = load('cls_train'), load('cls_test')
time_tr, time_te = load('time_train'), load('time_test')

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
summary = {}

REG = {
    'Baseline (медиана)': DummyRegressor(strategy='median'),
    'Ridge': Ridge(alpha=1.0),
    'RandomForest': RandomForestRegressor(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=RS),
    'GradientBoosting': GradientBoostingRegressor(
        n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, random_state=RS,
    ),
}
Xtr, ytr, Xte, yte = reg_tr[FEATURES], reg_tr.log_revenue, reg_te[FEATURES], reg_te.log_revenue


def reg_metrics(y, p):
    ry, rp = np.expm1(y), np.expm1(p)
    return dict(
        R2_log=r2_score(y, p),
        MAE_log=mean_absolute_error(y, p),
        RMSE_log=mean_squared_error(y, p) ** 0.5,
        median_error_x=float(np.exp(np.median(np.abs(y - p)))),
        within_2x=float(np.mean(np.abs(y - p) <= np.log(2))),
        MAE_musd=mean_absolute_error(ry, rp) / 1e6,
    )


rows = []
kf = KFold(5, shuffle=True, random_state=RS)
for name, model in REG.items():
    cv = cross_val_score(clone(model), Xtr, ytr, cv=kf, scoring='r2')
    model.fit(Xtr, ytr)
    rows.append(dict(model=name, CV_R2_train=cv.mean(), CV_R2_std=cv.std(), **reg_metrics(yte, model.predict(Xte))))

reg_res = pd.DataFrame(rows).sort_values('R2_log', ascending=False)
best_reg_name = reg_res.iloc[0]['model']
best_reg = REG[best_reg_name]
print('Регрессия (тест):\n', reg_res.round(3).to_string(index=False))

tm = clone(best_reg).fit(time_tr[FEATURES], time_tr.log_revenue)
time_res = reg_metrics(time_te.log_revenue, tm.predict(time_te[FEATURES]))
print(f'Проверка по времени ({best_reg_name}):', {k: round(v, 3) for k, v in time_res.items()})
reg_res.to_csv('results/regression_metrics.csv', sep=';', index=False, encoding='utf-8-sig')
joblib.dump(best_reg, 'models/revenue_model.pkl')
summary['regression'] = dict(best=best_reg_name, test=reg_res.iloc[0].drop('model').to_dict(), time_split=time_res)

CLS = {
    'Baseline (большинство)': DummyClassifier(strategy='most_frequent'),
    'LogisticRegression': LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0),
    'RandomForest': RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight='balanced', n_jobs=-1, random_state=RS,
    ),
    'GradientBoosting': GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=RS,
    ),
}
cXtr, cytr, cXte, cyte = cls_tr[FEATURES], cls_tr.payback, cls_te[FEATURES], cls_te.payback
skf = StratifiedKFold(5, shuffle=True, random_state=RS)
rows = []
for name, model in CLS.items():
    cv = cross_val_score(clone(model), cXtr, cytr, cv=skf, scoring='roc_auc')
    model.fit(cXtr, cytr)
    proba = model.predict_proba(cXte)[:, 1]
    pred = model.predict(cXte)
    rows.append(dict(
        model=name,
        CV_AUC_train=cv.mean(),
        ROC_AUC=roc_auc_score(cyte, proba) if proba.std() > 0 else 0.5,
        accuracy=accuracy_score(cyte, pred),
        balanced_acc=balanced_accuracy_score(cyte, pred),
        F1_payback=f1_score(cyte, pred),
        F1_flop=f1_score(1 - cyte, 1 - pred),
    ))

cls_res = pd.DataFrame(rows).sort_values('ROC_AUC', ascending=False)
best_cls_name = cls_res.iloc[0]['model']
best_cls = CLS[best_cls_name]
print('\nКлассификация (тест):\n', cls_res.round(3).to_string(index=False))

oof = cross_val_predict(clone(best_cls), cXtr, cytr, cv=skf, method='predict_proba')[:, 1]
grid = np.arange(0.30, 0.96, 0.01)
thr = float(grid[np.argmax([balanced_accuracy_score(cytr, (oof >= t).astype(int)) for t in grid])])
pt = (best_cls.predict_proba(cXte)[:, 1] >= thr).astype(int)
thr_res = dict(
    threshold=thr,
    accuracy=accuracy_score(cyte, pt),
    balanced_acc=balanced_accuracy_score(cyte, pt),
    F1_payback=f1_score(cyte, pt),
    F1_flop=f1_score(1 - cyte, 1 - pt),
)
cm = confusion_matrix(cyte, pt)
print(f'Порог {thr:.2f}:', {k: round(v, 3) for k, v in thr_res.items()})
print('Матрица ошибок:\n', cm)

joblib.dump(thr, 'models/payback_threshold.pkl')
cls_res.to_csv('results/classification_metrics.csv', sep=';', index=False, encoding='utf-8-sig')
joblib.dump(best_cls, 'models/payback_model.pkl')
summary['classification'] = dict(
    best=best_cls_name, test=cls_res.iloc[0].drop('model').to_dict(),
    tuned_threshold=thr_res, confusion_matrix=cm.tolist(),
)


def group_perm_importance(model, X, y, score, n_rep=30):
    rng = np.random.default_rng(RS)
    base = score(model, X, y)
    out = {}
    for g, cols in GROUPS.items():
        drops = []
        for _ in range(n_rep):
            Xp = X.copy()
            idx = rng.permutation(len(X))
            Xp[cols] = X[cols].values[idx]
            drops.append(base - score(model, Xp, y))
        out[g] = (np.mean(drops), np.std(drops))
    return out


r2 = lambda m, X, y: r2_score(y, m.predict(X))
auc = lambda m, X, y: roc_auc_score(y, m.predict_proba(X)[:, 1])
imp_reg = group_perm_importance(best_reg, Xte, yte, r2)
imp_cls = group_perm_importance(best_cls, cXte, cyte, auc)

X_all = pd.concat([Xtr, Xte])
y_all = pd.concat([ytr, yte])


def cv_r2(cols):
    return cross_val_score(clone(best_reg), X_all[cols], y_all, cv=kf, scoring='r2').mean()


full = cv_r2(FEATURES)
H8_SET = ['Жанр', 'Франшиза', 'Возрастной рейтинг (прокси)', 'Известность режиссёра', 'Известность актёров']
h8_cols = sum([GROUPS[g] for g in H8_SET], [])
ablation = {
    'Все признаки': full,
    'Без бюджета': cv_r2([c for c in FEATURES if c not in GROUPS['Бюджет']]),
    'Без «жанр+франшиза+рейтинг+известность»': cv_r2([c for c in FEATURES if c not in h8_cols]),
    'Только бюджет': cv_r2(GROUPS['Бюджет']),
    'Только «жанр+франшиза+рейтинг+известность»': cv_r2(h8_cols),
}

rng = np.random.default_rng(RS)
base = r2(best_reg, Xte, yte)
d = []
for _ in range(30):
    Xp = Xte.copy()
    idx = rng.permutation(len(Xte))
    Xp[h8_cols] = Xte[h8_cols].values[idx]
    d.append(base - r2(best_reg, Xp, yte))
imp_reg['[H8] Жанр+франшиза+рейтинг+известность вместе'] = (np.mean(d), np.std(d))

imp = pd.DataFrame({
    'group': list(imp_reg),
    'dR2_revenue': [v[0] for v in imp_reg.values()],
    'dR2_std': [v[1] for v in imp_reg.values()],
})
imp['dAUC_payback'] = imp.group.map({k: v[0] for k, v in imp_cls.items()})
imp = imp.sort_values('dR2_revenue', ascending=False)
imp.to_csv('results/factor_importance.csv', sep=';', index=False, encoding='utf-8-sig')
abl = pd.Series(ablation, name='CV_R2')
abl.to_csv('results/h8_ablation.csv', sep=';', encoding='utf-8-sig')

print('\nВажность групп:\n', imp.round(3).to_string(index=False))
print('\nH8 ablation (5-fold CV):\n', abl.round(3).to_string())

h8_conf = (ablation['Все признаки'] - ablation['Без «жанр+франшиза+рейтинг+известность»']) > (
    ablation['Все признаки'] - ablation['Без бюджета']
)
summary['H8'] = dict(
    ablation=ablation, confirmed=bool(h8_conf),
    perm_budget=imp_reg['Бюджет'][0],
    perm_h8=imp_reg['[H8] Жанр+франшиза+рейтинг+известность вместе'][0],
)
summary['importance_regression'] = {k: v[0] for k, v in imp_reg.items()}
summary['importance_payback'] = {k: v[0] for k, v in imp_cls.items()}
with open('results/summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=float)

if hasattr(best_reg, 'feature_importances_'):
    pd.Series(best_reg.feature_importances_, index=FEATURES).sort_values(ascending=False).to_csv(
        'results/feature_importance_revenue.csv', sep=';', encoding='utf-8-sig',
    )

p = best_reg.predict(Xte)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(np.expm1(yte) / 1e6, np.expm1(p) / 1e6, s=10, alpha=0.5, color='#2c6fbb')
lim = [0.001, 4000]
ax.plot(lim, lim, color='#999', lw=1)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel('Факт, млн $')
ax.set_ylabel('Прогноз, млн $')
ax.set_title(f'Прогноз сборов ({best_reg_name}), тест\nR² (лог) = {r2_score(yte, p):.2f}')
plt.tight_layout()
plt.savefig('figures/revenue_pred_vs_fact.png', dpi=130)
plt.close()

g = imp[~imp.group.str.startswith('[H8]')].sort_values('dR2_revenue')
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].barh(g.group, g.dR2_revenue, xerr=g.dR2_std, color='#2c6fbb')
axes[0].set_title('Сборы: падение R² при перемешивании группы')
axes[1].barh(g.group, g.dAUC_payback, color='#8aa9cf')
axes[1].set_title('Окупаемость: падение ROC-AUC')
plt.tight_layout()
plt.savefig('figures/factor_importance.png', dpi=130)
plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
colors = ['#c0392b' if 'Без' in i else '#2c6fbb' for i in abl.index[::-1]]
ax.barh(abl.index[::-1], abl.values[::-1], color=colors)
ax.set_xlabel('R² (5-fold CV)')
ax.set_title('H8: качество прогноза при удалении групп признаков')
plt.tight_layout()
plt.savefig('figures/h8_ablation.png', dpi=130)
plt.close()

fpr, tpr, _ = roc_curve(cyte, best_cls.predict_proba(cXte)[:, 1])
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr, tpr, color='#2c6fbb')
ax.plot([0, 1], [0, 1], color='#999', lw=1)
ax.set_title(f'ROC окупаемости ({best_cls_name})\nAUC = {roc_auc_score(cyte, best_cls.predict_proba(cXte)[:, 1]):.2f}')
ax.set_xlabel('Доля ложных срабатываний')
ax.set_ylabel('Доля верных срабатываний')
plt.tight_layout()
plt.savefig('figures/payback_roc.png', dpi=130)
plt.close()

print('\nМодели сохранены: models/revenue_model.pkl, models/payback_model.pkl')
