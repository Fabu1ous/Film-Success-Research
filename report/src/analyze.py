import json
import joblib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier, RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (r2_score, mean_absolute_error, roc_auc_score, average_precision_score,
                             balanced_accuracy_score, accuracy_score, f1_score, confusion_matrix,
                             precision_score, recall_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from prepare_data import ROOT, FEATURES, NUMERIC, H8, prepare


SEED = 42
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'reports/figures'


def pipeline(model, columns):
    numeric = [c for c in columns if c in NUMERIC]
    other = [c for c in columns if c not in NUMERIC]
    preparation = ColumnTransformer([
        ('numeric', Pipeline([('fill', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric),
        ('other', 'passthrough', other),
    ])
    return Pipeline([('prepare', preparation), ('model', clone(model))])


def regression_metrics(y, pred):
    return {'r2': float(r2_score(y, pred)), 'mae_log': float(mean_absolute_error(y, pred)),
            'mae_million': float(mean_absolute_error(np.expm1(y), np.expm1(pred)) / 1e6),
            'median_factor': float(np.exp(np.median(np.abs(y - pred)))),
            'within_2x': float(np.mean(np.abs(y - pred) <= np.log(2)))}


def classification_metrics(y, scores, threshold):
    predicted = scores >= threshold
    return {'auc': float(roc_auc_score(y, scores)), 'average_precision': float(average_precision_score(y, scores)),
            'accuracy': float(accuracy_score(y, predicted)), 'balanced_accuracy': float(balanced_accuracy_score(y, predicted)),
            'precision': float(precision_score(y, predicted, zero_division=0)), 'recall': float(recall_score(y, predicted)),
            'f1_positive': float(f1_score(y, predicted, zero_division=0)),
            'f1_negative': float(f1_score(y, predicted, pos_label=0, zero_division=0)),
            'confusion': confusion_matrix(y, predicted, labels=[0, 1]).tolist()}


def hypotheses(frame):
    real = frame[frame.target_real & frame.year.le(2025)]
    pairs = real[real.payback_real]
    results = []

    def compare(name, a, b, field):
        av, bv = a[field], b[field]
        test = stats.mannwhitneyu(av, bv, alternative='greater')
        results.append({'id': name, 'n_a': len(a), 'n_b': len(b), 'median_a': float(av.median()),
                        'median_b': float(bv.median()), 'p': float(test.pvalue)})

    compare('H1', pairs[pairs.g_horror.eq(1)], pairs[pairs.g_horror.eq(0)], 'roi')
    both = real[real.dir_prev_films.gt(0) & real.act_prev_films.gt(0)]
    values = both[['dir_prev_logrev', 'act_prev_logrev', 'log_revenue']].to_numpy()
    director = float(stats.spearmanr(values[:, 0], values[:, 2]).statistic)
    actor = float(stats.spearmanr(values[:, 1], values[:, 2]).statistic)
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(2000):
        sample = values[rng.integers(0, len(values), len(values))]
        director_corr = stats.spearmanr(sample[:, 0], sample[:, 2]).statistic
        actor_corr = stats.spearmanr(sample[:, 1], sample[:, 2]).statistic
        differences.append(director_corr - actor_corr)
    results.append({'id': 'H2', 'n_a': len(both), 'n_b': len(both), 'median_a': director, 'median_b': actor,
                    'ci': [float(v) for v in np.quantile(differences, [.025, .975])]})
    compare('H3', real[real.age_proxy.eq(0)], real[real.age_proxy.eq(2)], 'revenue_total')
    compare('H4', real[real.is_franchise.eq(1)], real[real.is_franchise.eq(0)], 'revenue_total')
    compare('H5', real[real.is_major.eq(1)], real[real.is_major.eq(0)], 'revenue_total')
    season = real[real.month_missing.eq(0) & (~real.release_month.eq(11) | real.release_day.notna())]
    compare('H6', season[season.is_season.eq(1)], season[season.is_season.eq(0)], 'revenue_total')
    compare('H7', real[real.year.ge(2016)], real[real.year.lt(2016)], 'revenue_total')
    ordered = sorted([r for r in results if 'p' in r], key=lambda r: r['p'])
    adjusted = 0.
    for i, row in enumerate(ordered):
        adjusted = max(adjusted, min(1., (len(ordered) - i) * row['p']))
        row['p_holm'] = adjusted
    controlled = pairs.copy()
    controlled['recent'] = controlled.year.ge(2016).astype(int)
    factors = {'H3': 'age_proxy', 'H4': 'is_franchise', 'H5': 'is_major', 'H6': 'is_season', 'H7': 'recent'}
    for row in results:
        factor = factors.get(row['id'])
        if factor:
            data = controlled
            if factor == 'is_season':
                data = controlled[controlled.month_missing.eq(0) & (~controlled.release_month.eq(11) | controlled.release_day.notna())]
            fit = sm.OLS(data.log_revenue, sm.add_constant(data[[factor, 'log_budget']])).fit(cov_type='HC3')
            row['adjusted_ratio'] = float(np.exp(fit.params[factor]))
            row['adjusted_ci'] = [float(np.exp(v)) for v in fit.conf_int().loc[factor]]
            row['adjusted_n'] = len(data)
    return results


def main():
    raw, frame = prepare()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    processed = ROOT / 'data/processed'
    processed.mkdir(exist_ok=True)
    frame.to_csv(processed / 'films.csv', index=False, encoding='utf-8-sig')
    eligible = frame[frame.payback_real & frame.year.le(2025)].copy()
    description = frame[frame.target_real & frame.year.le(2025)]
    genre_rows = []
    for column in [c for c in FEATURES if c.startswith('g_')]:
        subset = eligible[eligible[column].eq(1)]
        genre_rows.append({'genre': column, 'n': len(subset), 'median_ratio': float(subset.roi.median()),
                           'positive_share': float(subset.payback.mean()), 'median_revenue': float(subset.revenue_total.median())})
    month_rows = [{'month': int(month), 'n': len(group), 'median_revenue': float(group.revenue_total.median())}
                  for month, group in description.groupby('release_month')]

    train = eligible[eligible.year.le(2017)]
    validation = eligible[eligible.year.between(2018, 2019)]
    test = eligible[eligible.year.between(2020, 2025)]
    assert len(train) + len(validation) + len(test) == len(eligible)
    assert all(part.payback.nunique() == 2 for part in (train, validation, test))

    reg = {'Median': DummyRegressor(strategy='median'), 'Ridge': Ridge(alpha=1),
           'RandomForest': RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=SEED, n_jobs=1),
           'GradientBoosting': GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=.05, random_state=SEED)}

    cls = {'Majority': DummyClassifier(strategy='most_frequent'),
           'LogisticRegression': LogisticRegression(class_weight='balanced', max_iter=2000),
           'RandomForest': RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight='balanced', random_state=SEED, n_jobs=1),
           'GradientBoosting': GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=.05, random_state=SEED)}
    reg_rows, cls_rows = [], []
    reg_fits, cls_fits = {}, {}
    for name, model in reg.items():
        fitted = pipeline(model, FEATURES).fit(train[FEATURES], train.log_revenue)
        reg_fits[name] = fitted
        reg_rows.append({'model': name, 'validation_r2': float(r2_score(validation.log_revenue, fitted.predict(validation[FEATURES])))})
    best_reg = max(reg_rows, key=lambda row: row['validation_r2'])['model']
    for row in reg_rows:
        row.update(regression_metrics(test.log_revenue, reg_fits[row['model']].predict(test[FEATURES])))

    for name, model in cls.items():
        fitted = pipeline(model, FEATURES).fit(train[FEATURES], train.payback.astype(int))
        cls_fits[name] = fitted
        scores = fitted.predict_proba(validation[FEATURES])[:, 1]
        cls_rows.append({'model': name, 'validation_auc': float(roc_auc_score(validation.payback, scores))})
    best_cls = max(cls_rows, key=lambda row: row['validation_auc'])['model']
    model = cls_fits[best_cls]
    scores = model.predict_proba(validation[FEATURES])[:, 1]
    grid = np.arange(.05, .96, .01)
    threshold = float(max(grid, key=lambda t: (balanced_accuracy_score(validation.payback, scores >= t), -abs(t - .5))))
    for row in cls_rows:
        name = row['model']
        test_scores = cls_fits[name].predict_proba(test[FEATURES])[:, 1]
        cutoff = threshold if name == best_cls else 0.5
        row.update(classification_metrics(test.payback.astype(int), test_scores, cutoff))

    groups = {'all': FEATURES, 'budget_only': ['log_budget'], 'nonprice_block_only': H8,
              'without_budget': [c for c in FEATURES if c != 'log_budget'],
              'without_nonprice_block': [c for c in FEATURES if c not in H8]}
    ablation = []
    for name, columns in groups.items():
        r = pipeline(reg[best_reg], columns).fit(train[columns], train.log_revenue)
        c = pipeline(cls[best_cls], columns).fit(train[columns], train.payback.astype(int))
        ablation.append({'group': name, 'n_features': len(columns),
                         'validation_r2': float(r2_score(validation.log_revenue, r.predict(validation[columns]))),
                         'validation_auc': float(roc_auc_score(validation.payback, c.predict_proba(validation[columns])[:, 1])),
                         'test_r2': float(r2_score(test.log_revenue, r.predict(test[columns]))),
                         'test_auc': float(roc_auc_score(test.payback, c.predict_proba(test[columns])[:, 1]))})

    result = {'raw_n': len(raw), 'raw_columns': len(raw.columns), 'year_range': [int(frame.year.min()), int(frame.year.max())],
              'missing': {k: int(v) for k,v in raw.isna().sum().items()}, 'complete_revenue': int(frame.target_real.sum()),
              'complete_budget_revenue': int(frame.payback_real.sum()), 'excluded_2026': int((frame.payback_real & frame.year.eq(2026)).sum()),
              'splits': {name: {'n': len(part), 'positive': int(part.payback.sum())} for name, part in [('train',train),('validation',validation),('test',test)]},
              'spearman_budget_revenue': float(stats.spearmanr(eligible.budget, eligible.revenue_total).statistic),
              'median_revenue': float(eligible.revenue_total.median()), 'median_ratio': float(eligible.roi.median()),
              'positive_share': float(eligible.payback.mean()), 'hypotheses': hypotheses(frame),
              'genre_summary': genre_rows, 'month_summary': month_rows,
              'descriptive_revenue': {'n': len(description), 'median': float(description.revenue_total.median()),
                                      'q25': float(description.revenue_total.quantile(.25)), 'q75': float(description.revenue_total.quantile(.75)),
                                      'mean': float(description.revenue_total.mean()), 'max': float(description.revenue_total.max())},
              'regression': reg_rows, 'classification': cls_rows, 'best_regression': best_reg, 'best_classification': best_cls,
              'threshold': threshold, 'ablation': ablation}
    for task, fitted, metrics in [
        ('regression', reg_fits[best_reg], regression_metrics(train.log_revenue, reg_fits[best_reg].predict(train[FEATURES]))),
        ('classification', cls_fits[best_cls], classification_metrics(train.payback.astype(int), cls_fits[best_cls].predict_proba(train[FEATURES])[:, 1], threshold)),
    ]:
        names = fitted.named_steps['prepare'].get_feature_names_out()
        result[task + '_train'] = metrics
        values = getattr(fitted.named_steps['model'], 'feature_importances_', None)
        if values is not None:
            importance = sorted(zip(names, values), key=lambda item: -item[1])
            result[task + '_importance'] = {name.split('__', 1)[1]: float(value) for name, value in importance}
    (RESULTS / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

    models = ROOT / 'models'
    models.mkdir(exist_ok=True)
    joblib.dump({'regression': reg_fits[best_reg], 'classification': cls_fits[best_cls],
                 'threshold': threshold, 'features': FEATURES}, models / 'models.joblib')
    pred = reg_fits[best_reg].predict(test[FEATURES])
    probs = cls_fits[best_cls].predict_proba(test[FEATURES])[:, 1]
    pd.DataFrame({'site_id': test.site_id, 'year': test.year, 'revenue': test.revenue_total,
                  'prediction': np.expm1(pred), 'label': test.payback, 'score': probs,
                  'predicted_label': (probs >= threshold).astype(int)}).to_csv(RESULTS / 'test_predictions.csv', index=False)
    plots(raw, eligible, test, pred, probs, threshold, ablation, genre_rows, month_rows)
    print('Фильмов для обучения, валидации и теста:', len(train), len(validation), len(test))
    print('Регрессия:', best_reg)
    print(pd.DataFrame(reg_rows)[['model', 'validation_r2', 'r2', 'mae_million']].round(3).to_string(index=False))
    print('Классификация:', best_cls, 'порог', round(threshold, 2))
    print(pd.DataFrame(cls_rows)[['model', 'validation_auc', 'auc', 'balanced_accuracy']].round(3).to_string(index=False))


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=180)
    plt.close(fig)


def plots(raw, eligible, test, pred, probs, threshold, ablation, genre_rows, month_rows):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    plot_completeness(raw)
    plot_budget(eligible)
    plot_predictions(test, pred, probs, threshold)
    plot_roc(test.payback, probs)
    plot_features(ablation)
    plot_genres(genre_rows)
    plot_months(month_rows)


def plot_completeness(raw):
    fig, ax = plt.subplots(figsize=(8, 4))
    items = ['budget', 'revenue_world', 'revenue_usa', 'release_month', 'film_length_min']
    labels = ['Бюджет', 'revenue_world', 'revenue_usa', 'Месяц', 'Длительность']
    shares = raw[items].notna().mean() * 100
    ax.barh(labels, shares, color='#336b95')
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel('Заполнено, % от ' + f'{len(raw):,}'.replace(',', ' '))
    for i, value in enumerate(shares):
        ax.text(value + 1, i, f'{value:.1f}%', va='center')
    save_plot(fig, 'completeness.png')


def plot_budget(eligible):
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.log10(eligible.budget)
    y = np.log10(eligible.revenue_total)
    ax.scatter(x, y, s=10, alpha=0.27, color='#336b95')
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.plot([lo, hi], [lo + np.log10(2), hi + np.log10(2)], '--', color='#b97234', label='Сборы = 2 бюджета')
    ax.set_xlabel('log10(бюджет)')
    ax.set_ylabel('log10(сумма сборов)')
    ax.legend()
    save_plot(fig, 'budget.png')


def plot_predictions(test, pred, probs, threshold):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    actual = test.log_revenue
    lo, hi = min(actual.min(), pred.min()), max(actual.max(), pred.max())
    axes[0].scatter(actual, pred, s=14, alpha=0.5, color='#336b95')
    axes[0].plot([lo, hi], [lo, hi], '--', color='#b97234')
    axes[0].set(xlabel='Факт, ln(1 + сборы)', ylabel='Прогноз, ln(1 + сборы)', title='Регрессия на тестовой выборке')
    cm = confusion_matrix(test.payback.astype(int), probs >= threshold, labels=[0, 1])
    axes[1].imshow(cm, cmap='Blues')
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xlabel='Прогноз', ylabel='Факт', title='Классификация: тест')
    for i in range(2):
        for j in range(2):
            color = 'white' if cm[i, j] > cm.max() * 0.55 else 'black'
            axes[1].text(j, i, str(cm[i, j]), ha='center', va='center', color=color, fontsize=15)
    save_plot(fig, 'test.png')


def plot_roc(labels, probs):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fpr, tpr, _ = roc_curve(labels, probs)
    ax.plot(fpr, tpr, color='#336b95', label=f'AUC = {roc_auc_score(labels, probs):.3f}')
    ax.plot([0, 1], [0, 1], '--', color='gray')
    ax.set(xlabel='Доля ложноположительных', ylabel='Доля истинно положительных', title='ROC на тесте 2020–2025')
    ax.legend()
    save_plot(fig, 'roc.png')


def plot_features(ablation):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    labels = ['Все признаки', 'Только бюджет', 'Только H8', 'Без бюджета', 'Без H8']
    indexes = np.arange(len(ablation))
    for ax, key, title in [(axes[0], 'test_r2', 'R² логарифма сборов'), (axes[1], 'test_auc', 'ROC-AUC')]:
        ax.barh(indexes, [r[key] for r in ablation], color='#336b95')
        ax.set_yticks(indexes, labels)
        ax.set_title(title)
        ax.axvline(0 if key == 'test_r2' else 0.5, color='gray', ls='--')
    axes[0].invert_yaxis()
    save_plot(fig, 'h8.png')


def plot_genres(genre_rows):
    genres_ru = {'action':'Боевик','adventure':'Приключения','animation':'Мультфильм','biography':'Биография','comedy':'Комедия',
                 'crime':'Криминал','detective':'Детектив','drama':'Драма','family':'Семейный','fantasy':'Фэнтези',
                 'history':'История','horror':'Ужасы','music':'Музыка','musical':'Мюзикл','romance':'Мелодрама',
                 'scifi':'Фантастика','sport':'Спорт','thriller':'Триллер','war':'Военный'}
    items = sorted(genre_rows, key=lambda row: row['median_ratio'])
    fig, ax = plt.subplots(figsize=(8, 6.6))
    ax.barh([genres_ru[r['genre'][2:]] + f" (n={r['n']})" for r in items], [r['median_ratio'] for r in items], color='#336b95')
    ax.axvline(2, color='#b97234', ls='--')
    ax.set_xlabel('Медианное отношение сборов к бюджету')
    save_plot(fig, 'genres.png')


def plot_months(month_rows):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar([r['month'] for r in month_rows], [r['median_revenue'] / 1e6 for r in month_rows], color='#336b95')
    ax.set_xticks(range(1, 13))
    ax.set_xlabel('Месяц выхода')
    ax.set_ylabel('Медианные сборы, млн')
    save_plot(fig, 'months.png')


if __name__ == '__main__':
    main()
