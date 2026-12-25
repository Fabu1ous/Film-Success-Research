import joblib
import numpy as np

from prepare_data import ROOT, prepare


def main():
    bundle = joblib.load(ROOT / 'models/models.joblib')
    _, frame = prepare()
    candidates = frame[frame.budget_reliable & ~frame.target_real].copy()
    values = candidates[bundle['features']]
    output = candidates[['site_id', 'title_ru', 'year', 'budget']].copy()
    output['estimated_revenue'] = np.maximum(0, np.expm1(bundle['regression'].predict(values)))
    output['score'] = bundle['classification'].predict_proba(values)[:, 1]
    output['predicted_label'] = (output.score >= bundle['threshold']).astype(int)
    output.to_csv(ROOT / 'results/unreported_revenue_predictions.csv', index=False, encoding='utf-8-sig')
    print(len(output), 'predictions')


if __name__ == '__main__':
    main()
