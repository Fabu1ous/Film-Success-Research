import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.model_selection import RandomizedSearchCV

from analyze import RESULTS, SEED, pipeline
from prepare_data import FEATURES, prepare


def expanding_windows():
    blocks = []
    splits = []
    windows = []
    offset = 0
    for first in (2006, 2009, 2012, 2015):
        _, frame = prepare(history_until=first - 1)
        block = frame[frame.payback_real & frame.year.le(first + 2)]
        train = np.flatnonzero(block.year.lt(first)) + offset
        valid = np.flatnonzero(block.year.ge(first)) + offset
        splits.append((train, valid))
        windows.append([first - 1, first, first + 2, len(train), len(valid)])
        blocks.append(block)
        offset += len(block)
    columns = ['train_end', 'valid_start', 'valid_end', 'train_n', 'valid_n']
    pd.DataFrame(windows, columns=columns).to_csv(RESULTS / 'windows.csv', index=False)
    return pd.concat(blocks, ignore_index=True), splits


def main():
    RESULTS.mkdir(exist_ok=True)
    data, splits = expanding_windows()
    forest = dict(n_estimators=200, min_samples_leaf=3, random_state=SEED)
    boost = dict(n_estimators=200, max_depth=3, learning_rate=.05, random_state=SEED)
    models = [
        (RandomForestRegressor(**forest), 'log_revenue', 'r2'),
        (GradientBoostingRegressor(**boost), 'log_revenue', 'r2'),
        (RandomForestClassifier(**forest, class_weight='balanced'), 'payback', 'roc_auc'),
        (GradientBoostingClassifier(**boost), 'payback', 'roc_auc'),
    ]
    results = []
    for estimator, target, metric in models:
        is_forest = isinstance(estimator, (RandomForestRegressor, RandomForestClassifier))
        grid = dict(model__n_estimators=[100, 200], model__min_samples_leaf=[1, 3, 8])
        grid['model__max_depth'] = [6, 12, None] if is_forest else [2, 3, 4]
        if not is_forest:
            grid['model__learning_rate'] = [.03, .05, .1]
        values = data[target].astype(int if target == 'payback' else float)
        for stage, space, count in [('original', {}, 1), ('search', grid, 8)]:
            search = RandomizedSearchCV(
                pipeline(estimator, FEATURES), space, n_iter=count, scoring=metric,
                cv=splits, refit=False, random_state=SEED, error_score='raise',
            )
            search.fit(data[FEATURES], values)
            for i, params in enumerate(search.cv_results_['params']):
                fitted_params = search.estimator.get_params() | params
                row = dict(model=type(estimator).__name__, stage=stage, metric=metric)
                for key in grid:
                    row[key.removeprefix('model__')] = str(fitted_params[key])
                for fold in range(len(splits)):
                    row[f'fold_{fold + 1}'] = search.cv_results_[f'split{fold}_test_score'][i]
                row['mean'] = search.cv_results_['mean_test_score'][i]
                row['std'] = search.cv_results_['std_test_score'][i]
                row['best_in_stage'] = i == search.best_index_
                results.append(row)
    pd.DataFrame(results).to_csv(RESULTS / 'time_validation.csv', index=False)


if __name__ == '__main__':
    main()
