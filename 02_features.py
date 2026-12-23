import re
import numpy as np
import pandas as pd

df = pd.read_csv('dataset_clean.csv', sep=';', encoding='utf-8-sig')

genres = df['genres'].str.split(',').apply(lambda l: [g.strip() for g in l])
all_genres = sorted({g for l in genres for g in l})
counts = pd.Series([g for l in genres for g in l]).value_counts()
keep = [g for g in all_genres if counts[g] >= 20]

GENRE_EN = {
    'комедия': 'comedy', 'ужасы': 'horror', 'боевик': 'action', 'приключения': 'adventure',
    'триллер': 'thriller', 'драма': 'drama', 'фантастика': 'scifi', 'фэнтези': 'fantasy',
    'семейный': 'family', 'мелодрама': 'romance', 'детектив': 'detective', 'криминал': 'crime',
    'мультфильм': 'animation', 'мюзикл': 'musical', 'история': 'history', 'военный': 'war',
    'биография': 'biography', 'музыка': 'music', 'спорт': 'sport',
}
for g in keep:
    df['g_' + GENRE_EN.get(g, g)] = genres.apply(lambda l: int(g in l))
df['n_genres'] = genres.str.len()
df['is_horror'] = df['g_horror']

df['is_russia'] = df['country'].str.contains('Россия|СССР').astype(int)
df['n_countries'] = df['country'].str.count(',') + 1


def base_title(t):
    t = t.lower().replace('ё', 'е')
    t = re.split(r'[:.]| — | - ', t)[0]
    t = re.sub(r'\s+([2-9]|1\d|[ivx]+)$', '', t.strip())
    return t.strip()


def has_sequel_mark(t):
    t = t.lower()
    if re.search(r'(^|\s)([2-9]|1\d|ii|iii|iv|v|vi)(\s*[:.!]|$)', t) and not re.search(r'№\s*\d', t):
        return True
    return bool(re.search(r'часть\s|глава\s|возвращение|продолжение|начало|перезагрузка', t))


df['franchise_base'] = df['title_ru'].map(base_title).str.replace(r'\s+3d+$', '', regex=True)
base_cnt = df['franchise_base'].map(df['franchise_base'].value_counts())
words = df['title_ru'].str.lower().str.replace('ё', 'е').str.findall(r'[\w-]+')
key2 = words.apply(lambda w: ' '.join(w[:2]) if len(w) >= 3 and min(len(w[0]), len(w[1])) >= 4 else None)
key2_cnt = key2.map(key2.value_counts()).fillna(0)
df['is_franchise'] = ((base_cnt >= 2) | (key2_cnt >= 2) | df['title_ru'].map(has_sequel_mark)).astype(int)

MAJORS = (
    r'Walt Disney|Disney|Pixar|Marvel Studios|Lucasfilm|20th Century|Twentieth Century|Touchstone|'
    r'Warner Bros|New Line|DC Comics|DC Entertainment|DC Studios|Universal Pictures|Illumination|Focus Features|'
    r'DreamWorks|Paramount|Columbia Pictures|Sony Pictures|TriStar|Screen Gems|Metro-Goldwyn-Mayer|MGM|Lionsgate|Lions Gate'
)
df['is_major'] = df['production_companies'].str.contains(MAJORS, case=False, regex=True).astype(int)
df['n_companies'] = np.where(df['production_companies'] == 'Неизвестно', 0, df['production_companies'].str.count(',') + 1)


def age_proxy(l):
    if any(g in l for g in ['мультфильм', 'семейный', 'детский']):
        return 0
    if any(g in l for g in ['ужасы', 'криминал', 'военный']) or 'триллер' in l:
        return 2
    return 1


df['age_proxy'] = genres.apply(age_proxy)
df['age_rating'] = 'нет данных'

m, d = df['release_month'], df['release_day']
df['is_summer'] = m.isin([6, 7, 8]).astype(int)
df['is_holiday'] = ((m == 12) | ((m == 11) & (d >= 20))).astype(int)
df['is_season'] = (df['is_summer'] | df['is_holiday']).astype(int)
df['month_sin'] = np.sin(2 * np.pi * m / 12)
df['month_cos'] = np.cos(2 * np.pi * m / 12)

df['log_revenue'] = np.log1p(df['revenue_total'])
df['log_budget'] = np.log1p(df['budget'])
df['roi'] = df['revenue_total'] / df['budget']
df['payback'] = (df['revenue_total'] >= 2 * df['budget']).astype(int)
df['payback_real'] = ((df['target_real'] == 1) & (df['budget_reliable'] == 1)).astype(int)

df['_date'] = df['year'] * 10000 + df['release_month'] * 100 + df['release_day']
order = df.sort_values(['_date', 'site_id']).index


def prior_stats(person_cols):
    hist = {}
    n_prev = pd.Series(0, index=df.index, dtype=float)
    rev_prev = pd.Series(0.0, index=df.index)
    for i in order:
        names = [df.at[i, c] for c in person_cols if df.at[i, c] != 'Неизвестно']
        cnts, means = [], []
        for nm in names:
            h = hist.get(nm, [])
            cnts.append(len(h))
            means.append(np.mean(h) if h else 0.0)
        n_prev[i] = max(cnts) if cnts else 0
        rev_prev[i] = max(means) if means else 0.0
        if df.at[i, 'target_real'] == 1:
            for nm in names:
                hist.setdefault(nm, []).append(df.at[i, 'log_revenue'])
    return n_prev, rev_prev


df['dir_prev_films'], df['dir_prev_logrev'] = prior_stats(['director'])
df['act_prev_films'], df['act_prev_logrev'] = prior_stats(['actor_1', 'actor_2', 'actor_3'])
df = df.drop(columns=['_date'])

df.to_csv('dataset_features.csv', sep=';', index=False, encoding='utf-8-sig')
print('OK', df.shape, 'NaN:', df.isna().sum().sum())
print('Франшиз:', df.is_franchise.sum(), '| мейджоров:', df.is_major.sum(), '| сезон:', df.is_season.sum())
print('age_proxy:', df.age_proxy.value_counts().to_dict())
print('Режиссёров с прошлыми фильмами:', (df.dir_prev_films > 0).sum(), '| актёров:', (df.act_prev_films > 0).sum())
print('payback_real:', df.payback_real.sum(), 'доля окупившихся:', df.loc[df.payback_real == 1, 'payback'].mean().round(3))
