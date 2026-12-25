from pathlib import Path
import html
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GENRES = {
    'боевик': 'action', 'приключения': 'adventure', 'мультфильм': 'animation',
    'биография': 'biography', 'комедия': 'comedy', 'криминал': 'crime',
    'детектив': 'detective', 'драма': 'drama', 'семейный': 'family',
    'фэнтези': 'fantasy', 'история': 'history', 'ужасы': 'horror',
    'музыка': 'music', 'мюзикл': 'musical', 'мелодрама': 'romance',
    'фантастика': 'scifi', 'спорт': 'sport', 'триллер': 'thriller', 'военный': 'war',
}
MAJORS = (r'Disney|Pixar|Marvel Studios|Lucasfilm|20th Century|Twentieth Century|'
          r'Warner Bros|New Line|DC Comics|DC Entertainment|Universal Pictures|'
          r'Illumination|Focus Features|DreamWorks|Paramount|Columbia Pictures|'
          r'Sony Pictures|TriStar|Screen Gems|Metro-Goldwyn-Mayer|MGM|Lionsgate|Lions Gate')
NUMERIC = ['log_budget', 'year', 'film_length_min', 'n_genres', 'n_countries',
           'n_companies', 'dir_prev_films', 'dir_prev_logrev', 'act_prev_films',
           'act_prev_logrev', 'month_sin', 'month_cos']
GENRE_FEATURES = ['g_' + value for value in GENRES.values()]
BINARY = ['month_missing', 'is_usa', 'is_russia', 'is_franchise', 'is_major',
          'is_summer', 'is_holiday', 'age_proxy'] + GENRE_FEATURES
FEATURES = NUMERIC + BINARY
H8 = GENRE_FEATURES + ['n_genres', 'is_franchise', 'age_proxy', 'dir_prev_films',
                        'dir_prev_logrev', 'act_prev_films', 'act_prev_logrev']


def names_in_row(row, columns):
    names = set()
    for column in columns:
        value = row[column]
        if pd.notna(value) and str(value).strip():
            names.add(str(value).strip().casefold())
    return names


def previous_results(frame, columns, history_until):
    history = {}
    counts = pd.Series(0, index=frame.index, dtype=int)
    means = pd.Series(0., index=frame.index)
    for year, group in frame.groupby('year', sort=True):
        for i, row in group.iterrows():
            people = names_in_row(row, columns)
            past = [history[p] for p in people if p in history]
            if past:
                counts.at[i] = max(len(values) for values in past)
                means.at[i] = max(float(np.mean(values)) for values in past)
        if year <= history_until:
            for _, row in group[group.target_real].iterrows():
                people = names_in_row(row, columns)
                for person in people:
                    history.setdefault(person, []).append(float(row.log_revenue))
    return counts, means


def age_group(genres):
    if genres & {'мультфильм', 'семейный', 'детский'}:
        return 0
    if genres & {'ужасы', 'криминал', 'военный', 'триллер'}:
        return 2
    return 1


def prepare(history_until=2017):
    raw = pd.read_csv(ROOT / 'data/raw/films.csv', sep=';', encoding='utf-8-sig')
    if not raw.site_id.is_unique:
        raise ValueError('Duplicate site_id')
    df = raw.copy()
    for column in ['title_ru', 'title_orig', 'production_companies']:
        df[column] = df[column].map(lambda v: html.unescape(v) if isinstance(v, str) else v)
    df['year'] = df.release_date_world.str.extract(r'(\d{4})')[0].astype(int)
    df['release_day'] = pd.to_numeric(df.release_date_world.str.extract(r'^(\d{1,2})\s')[0], errors='coerce')
    df['is_usa'] = df.country.str.contains('США').astype(int)
    df['is_russia'] = df.country.str.contains('Россия|СССР').astype(int)
    df['budget_reliable'] = df.budget.gt(0) & ~(df.is_russia.eq(1) & df.is_usa.eq(0))
    df['target_real'] = df.revenue_world.gt(0) & df.revenue_usa.gt(0)
    df['revenue_total'] = (df.revenue_world + df.revenue_usa).where(df.target_real)
    df['payback_real'] = df.target_real & df.budget_reliable
    df['log_revenue'] = np.log1p(df.revenue_total)
    df['log_budget'] = np.log1p(df.budget.where(df.budget_reliable))
    df['roi'] = (df.revenue_total / df.budget).where(df.payback_real)
    df['payback'] = df.roi.ge(2).where(df.payback_real).astype('Int64')

    genres = df.genres.str.split(',').map(lambda values: {g.strip() for g in values})
    for genre, name in GENRES.items():
        df['g_' + name] = genres.map(lambda values: int(genre in values))
    df['n_genres'] = genres.map(len)
    df['n_countries'] = df.country.str.count(',') + 1
    df['n_companies'] = df.production_companies.str.count(',').add(1).fillna(0)
    df['is_major'] = df.production_companies.str.contains(MAJORS, case=False, na=False).astype(int)
    df['is_franchise'] = df.title_ru.str.lower().map(lambda title: int(bool(re.search(
        r'(^|\s)([2-9]|1\d|ii|iii|iv|v|vi)(\s*[:.!]|$)|часть\s|глава\s|возвращение|продолжение|перезагрузка', title))))
    df['age_proxy'] = genres.map(age_group)

    month = df.release_month
    df['month_missing'] = month.isna().astype(int)
    df['is_summer'] = month.isin([6, 7, 8]).astype(int)
    df['is_holiday'] = (month.eq(12) | (month.eq(11) & df.release_day.ge(20))).astype(int)
    df['is_season'] = (df.is_summer | df.is_holiday).astype(int)
    df['month_sin'] = np.sin(2 * np.pi * month / 12)
    df['month_cos'] = np.cos(2 * np.pi * month / 12)

    df['dir_prev_films'], df['dir_prev_logrev'] = previous_results(df, ['director'], history_until)
    df['act_prev_films'], df['act_prev_logrev'] = previous_results(df, ['actor_1', 'actor_2', 'actor_3'], history_until)
    return raw, df


if __name__ == '__main__':
    _, films = prepare()
    path = ROOT / 'data/processed'
    path.mkdir(exist_ok=True)
    films.to_csv(path / 'films.csv', index=False, encoding='utf-8-sig')
