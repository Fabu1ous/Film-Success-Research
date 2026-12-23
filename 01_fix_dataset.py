import html
import numpy as np
import pandas as pd

SRC = 'dataset_1000.csv'
DST = 'dataset_clean.csv'
df = pd.read_csv(SRC, sep=';', encoding='utf-8-sig')

for col in ['title_ru', 'title_orig', 'production_companies']:
    df[col] = df[col].map(lambda s: html.unescape(s) if isinstance(s, str) else s)

df['year'] = df['release_date_world'].str.extract(r'(\d{4})')[0].astype(int)
day = df['release_date_world'].str.extract(r'^(\d{1,2})\s')[0]
df['release_day'] = pd.to_numeric(day, errors='coerce')

df['main_genre'] = df['genres'].str.split(',').str[0].str.strip()
df['decade'] = (df['year'] // 10) * 10
df['is_usa'] = df['country'].str.contains('США').astype(int)

df['title_orig'] = df['title_orig'].fillna(df['title_ru'])
for col in ['actor_2', 'actor_3', 'production_companies']:
    df[col] = df[col].fillna('Неизвестно')


def fill_median(col, groups):
    for g in groups:
        df[col] = df[col].fillna(df.groupby(g)[col].transform('median'))
    df[col] = df[col].fillna(df[col].median())


df['film_length_min'] = (
    df['film_length_min']
    .fillna(df.groupby('main_genre')['film_length_min'].transform('median'))
    .fillna(df['film_length_min'].median())
    .round()
)
fill_median('rating_kp', [['main_genre', 'decade'], ['main_genre']])
fill_median('votes_kp', [['main_genre', 'decade'], ['main_genre']])
df['votes_kp'] = df['votes_kp'].round()

df['month_imputed'] = df['release_month'].isna().astype(int)
df['release_month'] = df['release_month'].fillna(df['release_month'].mode()[0]).astype(int)
df['release_day'] = df['release_day'].fillna(15).astype(int)

for col in ['budget', 'revenue_world', 'revenue_usa']:
    df[f'{col}_imputed'] = df[col].isna().astype(int)

non_us = (df['is_usa'] == 0) & df['revenue_usa'].isna()
df.loc[non_us, 'revenue_usa'] = 0
df.loc[non_us, 'revenue_usa_imputed'] = 0

known = df[(df.is_usa == 1) & df.revenue_usa.notna() & df.revenue_world.notna() & (df.revenue_usa > 0)]
ratio = known.revenue_world / known.revenue_usa
ratio_genre = ratio.groupby(known.main_genre).median()
r = df['main_genre'].map(ratio_genre).fillna(ratio.median())

m = df.revenue_world.isna() & df.revenue_usa.notna() & (df.revenue_usa > 0)
df.loc[m, 'revenue_world'] = df.loc[m, 'revenue_usa'] * r[m]

m = df.revenue_usa.isna() & df.revenue_world.notna()
df.loc[m, 'revenue_usa'] = df.loc[m, 'revenue_world'] / r[m]

for col in ['revenue_world', 'revenue_usa']:
    fill_median(col, [['main_genre', 'decade', 'is_usa'], ['main_genre', 'is_usa'], ['is_usa']])

df['revenue_total'] = df['revenue_world'] + df['revenue_usa']

ru_only = df['country'].str.contains('Россия|СССР') & (df['is_usa'] == 0)
df['budget_raw'] = df['budget'].fillna(-1)
df['budget_reliable'] = (df['budget'].notna() & ~ru_only).astype(int)
df.loc[ru_only, 'budget'] = np.nan
fill_median('budget', [['main_genre', 'decade', 'is_usa'], ['main_genre', 'is_usa'], ['is_usa']])

for col in ['budget', 'revenue_world', 'revenue_usa', 'revenue_total']:
    df[col] = df[col].round()

df['target_real'] = ((df.revenue_world_imputed == 0) & (df.revenue_usa_imputed == 0)).astype(int)

df = df.drop(columns=['decade'])
assert df.isna().sum().sum() == 0, df.isna().sum()[lambda s: s > 0]
df.to_csv(DST, sep=';', index=False, encoding='utf-8-sig')

print('OK', df.shape, '| пропусков:', df.isna().sum().sum())
print('Ненадёжных бюджетов РФ:', int((ru_only & (df.budget_imputed == 0)).sum()))
print(df[['budget_imputed', 'revenue_world_imputed', 'revenue_usa_imputed', 'month_imputed', 'target_real']].sum())
print(df[['year', 'release_month', 'budget', 'revenue_world', 'revenue_usa', 'revenue_total']].describe().T.round(0).to_string())
