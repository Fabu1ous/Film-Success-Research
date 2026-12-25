import argparse
import json
from pathlib import Path

import pandas as pd
from scipy import stats

from prepare_data import ROOT, prepare


SUBSET = ROOT / 'data/tmdb_comparison.csv'
COLUMNS = ['release_year', 'genres', 'budget_amount', 'gross_amount']


def load_tmdb(path):
    if path.is_dir():
        movies = pd.read_csv(path / 'movies.csv', usecols=['movie_id', *COLUMNS[:3]])
        gross = pd.read_csv(path / 'box_office.csv', usecols=['movie_id', 'gross_amount'])
        films = movies.merge(gross, on='movie_id', validate='one_to_one')
        if len(films) != len(movies) or len(films) != len(gross):
            raise ValueError('Не у всех фильмов совпадают идентификаторы в двух таблицах')
    else:
        films = pd.read_csv(path, usecols=COLUMNS, low_memory=False)

    period = films.release_year.between(1980, 2025)
    complete = (films.budget_amount > 0) & (films.gross_amount > 0)
    return films.loc[period & complete, COLUMNS]


def summarize(frame, budget, gross, horror):
    ratio = frame[gross] / frame[budget]
    known = frame.genres.fillna('').str.strip().ne('')
    first = ratio[known & horror]
    second = ratio[known & ~horror]
    correlation = stats.spearmanr(frame[budget], frame[gross])
    test = stats.mannwhitneyu(first, second, alternative='greater')
    return {
        'n': len(frame),
        'spearman': float(correlation.statistic),
        'genre_unknown_n': int((~known).sum()),
        'horror_n': len(first),
        'other_n': len(second),
        'horror_median': float(first.median()),
        'other_median': float(second.median()),
        'h1_p': float(test.pvalue),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path, nargs='?', default=SUBSET,
                        help='CSV с фильмами либо папка с movies.csv и box_office.csv')
    parser.add_argument('--save-subset', action='store_true', help='Обновить таблицу сравнения')
    args = parser.parse_args()

    _, kp = prepare()
    kp = kp[kp.payback_real & kp.year.between(1980, 2025)]
    tmdb = load_tmdb(args.source)
    genres = tmdb.genres.fillna('').str.split(' | ', regex=False)
    horror = genres.map(lambda items: 'ужасы' in items)
    result = {
        'period': [1980, 2025],
        'kinopoisk': summarize(kp, 'budget', 'revenue_total', kp.g_horror.eq(1)),
        'tmdb': summarize(tmdb, 'budget_amount', 'gross_amount', horror),
    }

    if args.save_subset:
        tmdb.to_csv(SUBSET, index=False)
    folder = ROOT / 'results'
    folder.mkdir(exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (folder / 'tmdb_comparison.json').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
