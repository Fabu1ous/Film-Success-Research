import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

EDA_OUT = os.path.join('figures', 'eda')
os.makedirs(EDA_OUT, exist_ok=True)

sns.set_theme(style='whitegrid')
millions_fmt = FuncFormatter(lambda x, pos: f'{x / 1e6:,.0f}M')


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, name), dpi=130, bbox_inches='tight')
    plt.close()


df = pd.read_csv('dataset_normalized.csv', sep=';', encoding='utf-8-sig')
if 'year.1' in df.columns and np.allclose(df['year'], df['year.1'], equal_nan=True):
    df = df.drop(columns=['year.1'])

df_real = df[df['target_real'] == 1].copy()
df_payback = df[(df['target_real'] == 1) & (df['payback_real'] == 1)].copy()
df_reliable_budget = df[(df['target_real'] == 1) & (df['budget_reliable'] == 1)].copy()

print(
    f'Всего: {len(df)} | реальные сборы: {len(df_real)} | '
    f'реальная окупаемость: {len(df_payback)} | надёжный бюджет: {len(df_reliable_budget)}'
)

quality = pd.Series({
    'Пропуски': int(df.isna().sum().sum()),
    'Полные дубликаты': int(df.duplicated().sum()),
    'Дубликаты site_id': int(df['site_id'].duplicated().sum()) if 'site_id' in df.columns else np.nan,
    'target_real, %': round(df['target_real'].mean() * 100, 1),
    'payback_real, %': round(df['payback_real'].mean() * 100, 1),
    'budget_reliable, %': round(df['budget_reliable'].mean() * 100, 1),
    'month_imputed, %': round(df['month_imputed'].mean() * 100, 1),
})
print('\nКачество данных:\n', quality.to_string())

revenue = df_real['revenue_total'].dropna()
stats = revenue.describe(percentiles=[0.25, 0.5, 0.75, 0.95])
print(f'\nСборы (асимметрия {revenue.skew():.2f}):\n', stats.round(0).to_string())

p99, p95 = revenue.quantile(0.99), revenue.quantile(0.95)
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.histplot(revenue[revenue <= p99], bins=50, ax=axes[0])
axes[0].set_title('Распределение кассовых сборов (до 99-го процентиля)')
axes[0].set_xlabel('Кассовые сборы ($)')
axes[0].set_ylabel('Количество фильмов')
axes[0].xaxis.set_major_formatter(millions_fmt)

sns.histplot(revenue[revenue <= p95], bins=50, ax=axes[1])
axes[1].set_title('Распределение кассовых сборов (до 95-го процентиля)')
axes[1].set_xlabel('Кассовые сборы ($)')
axes[1].set_ylabel('Количество фильмов')
axes[1].xaxis.set_major_formatter(millions_fmt)
save_fig('01_revenue_dist.png')

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df_reliable_budget, x='log_budget', y='log_revenue', alpha=0.4)
sns.regplot(data=df_reliable_budget, x='log_budget', y='log_revenue', scatter=False, color='red')
plt.title('Зависимость сборов от бюджета (надёжный бюджет + реальные сборы)')
plt.xlabel('log_budget (norm)')
plt.ylabel('log_revenue')
save_fig('02_budget_vs_revenue.png')

budget_corr_rel = df_reliable_budget[['log_budget', 'log_revenue']].corr(method='spearman').iloc[0, 1]
print(f'\nСпирмен (надёжный бюджет, log_revenue): {budget_corr_rel:.3f}')

num_cols = [
    'log_revenue', 'log_budget', 'year', 'film_length_min',
    'n_genres', 'n_countries', 'n_companies',
    'dir_prev_films', 'dir_prev_logrev', 'act_prev_films', 'act_prev_logrev',
    'age_proxy', 'is_franchise', 'is_major', 'is_summer', 'is_holiday',
]
num_cols = [c for c in num_cols if c in df_real.columns]
corr_matrix = df_real[num_cols].corr(method='spearman')

plt.figure(figsize=(12, 9))
sns.heatmap(
    corr_matrix, annot=True, fmt='.2f', annot_kws={'size': 8},
    cmap='coolwarm', center=0, square=True, linewidths=0.3,
    cbar_kws={'shrink': 0.7},
)
plt.xticks(fontsize=9, rotation=45, ha='right')
plt.yticks(fontsize=9, rotation=0)
plt.title('Корреляционная матрица Спирмена (реальные сборы)', fontsize=12)
save_fig('03_corr_heatmap.png')

print(
    f'\nОкупаемость: {df_payback["payback"].mean() * 100:.1f}% | '
    f'медиана ROI: {df_payback["roi"].median():.2f} | '
    f'средний ROI: {df_payback["roi"].mean():.2f} | '
    f'P95 ROI: {df_payback["roi"].quantile(0.95):.2f}'
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
counts = df_payback['payback'].value_counts().sort_index()
sns.barplot(x=counts.index.astype(str), y=counts.values, ax=axes[0])
axes[0].set_title('Окупаемость (реальные данные)')
axes[0].set_xlabel('0 — нет, 1 — да')
axes[0].set_ylabel('Количество фильмов')

roi_clipped = df_payback['roi'].clip(upper=df_payback['roi'].quantile(0.95))
sns.histplot(roi_clipped, bins=40, ax=axes[1])
axes[1].set_title('Распределение ROI (до 95-го процентиля)')
axes[1].set_xlabel('ROI (сборы / бюджет)')
axes[1].set_ylabel('Количество фильмов')
save_fig('04_payback_roi.png')

genre_cols = [c for c in df.columns if c.startswith('g_')]
df_roi_rel = df_payback[df_payback['budget_reliable'] == 1].copy()
genre_rows = []
for g in genre_cols:
    sub = df_roi_rel[df_roi_rel[g] == 1]
    if len(sub) > 0:
        genre_rows.append({
            'Жанр': g.replace('g_', ''),
            'Фильмов': len(sub),
            'Окупаемость, %': sub['payback'].mean() * 100,
            'Медианный ROI': sub['roi'].median(),
            'Средний ROI': sub['roi'].mean(),
            'Медианные сборы ($)': sub['revenue_total'].median(),
        })
genre_df = pd.DataFrame(genre_rows).sort_values('Медианный ROI', ascending=False)
print('\nЖанры:\n', genre_df.round(2).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.barplot(data=genre_df, y='Жанр', x='Медианный ROI', ax=axes[0], color='steelblue')
axes[0].set_title('Медианный ROI по жанрам')
sns.barplot(
    data=genre_df.sort_values('Окупаемость, %', ascending=False),
    y='Жанр', x='Окупаемость, %', ax=axes[1], color='seagreen',
)
axes[1].set_title('Доля окупившихся фильмов по жанрам, %')
save_fig('05_genres_roi.png')

prom_cols = ['dir_prev_films', 'dir_prev_logrev', 'act_prev_films', 'act_prev_logrev']
prom_corr = pd.DataFrame({
    'Спирмен (log_revenue)': [df_real[c].corr(df_real['log_revenue'], method='spearman') for c in prom_cols],
    'Пирсон (log_revenue)': [df_real[c].corr(df_real['log_revenue'], method='pearson') for c in prom_cols],
}, index=prom_cols).sort_values('Спирмен (log_revenue)', ascending=False)
print('\nИстория режиссёра/актёров:\n', prom_corr.round(3).to_string())

r_dir = prom_corr.loc['dir_prev_logrev', 'Спирмен (log_revenue)']
r_act = prom_corr.loc['act_prev_logrev', 'Спирмен (log_revenue)']
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.regplot(data=df_real, x='dir_prev_logrev', y='log_revenue', scatter_kws={'alpha': 0.3}, line_kws={'color': 'red'}, ax=axes[0])
axes[0].set_title(f'Прошлые сборы режиссёра vs сборы (rho={r_dir:.3f})')
sns.regplot(data=df_real, x='act_prev_logrev', y='log_revenue', scatter_kws={'alpha': 0.3}, line_kws={'color': 'green'}, ax=axes[1])
axes[1].set_title(f'Прошлые сборы актёров vs сборы (rho={r_act:.3f})')
save_fig('06_fame_dir_vs_act.png')

age_summary = df_real.groupby('age_proxy').agg(
    films=('revenue_total', 'count'),
    median_rev=('revenue_total', 'median'),
    mean_rev=('revenue_total', 'mean'),
    payback_pct=('payback', lambda s: s.mean() * 100),
).reset_index()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.boxplot(data=df_real, x='age_proxy', y='log_revenue', ax=axes[0])
axes[0].set_title('log_revenue по age_proxy')
age_melt = age_summary.melt(id_vars='age_proxy', value_vars=['median_rev', 'mean_rev'], var_name='Метрика', value_name='Сборы')
sns.barplot(data=age_melt, x='age_proxy', y='Сборы', hue='Метрика', ax=axes[1])
axes[1].set_title('Медианные и средние сборы по age_proxy')
axes[1].yaxis.set_major_formatter(millions_fmt)
save_fig('07_age_proxy.png')

binary_cols = [c for c in ['is_franchise', 'is_major', 'is_summer', 'is_holiday', 'is_usa', 'is_russia'] if c in df_real.columns]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flatten(), binary_cols):
    summary = df_real.groupby(col)['revenue_total'].agg(films='count', median='median', mean='mean').reset_index()
    sns.barplot(data=summary, x=col, y='median', ax=ax)
    ax.set_title(col)
    ax.set_xlabel('0 / 1')
    ax.set_ylabel('Медианные сборы ($)')
    ax.yaxis.set_major_formatter(millions_fmt)
    for i, row in summary.iterrows():
        ax.text(i, row['median'], f"n={int(row['films'])}\nmean={row['mean']/1e6:.0f}M", ha='center', va='bottom', fontsize=8)
plt.suptitle('Сборы по бинарным признакам (реальные сборы)', fontsize=14)
save_fig('08_binary_features.png')

df_m = df_real[df_real['month_imputed'] == 0].copy()
sin_mid = (df['month_sin'].max() + df['month_sin'].min()) / 2
sin_amp = (df['month_sin'].max() - df['month_sin'].min()) / 2
cos_mid = (df['month_cos'].max() + df['month_cos'].min()) / 2
cos_amp = (df['month_cos'].max() - df['month_cos'].min()) / 2
angle_deg = np.degrees(np.arctan2((df_m['month_sin'] - sin_mid) / sin_amp, (df_m['month_cos'] - cos_mid) / cos_amp)) % 360
idx = pd.Series(np.round(angle_deg / 30).astype(int) % 12, index=df_m.index)
df_m['month'] = idx + 1 if set(idx[df_m['is_summer'] == 1].unique()) == {5, 6, 7} else idx.replace(0, 12)

month_summary = df_m.groupby('month')['revenue_total'].agg(films='count', median='median', mean='mean').reset_index()
print('\nПо месяцам:\n', month_summary.round(0).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.barplot(data=month_summary, x='month', y='median', ax=axes[0], color='steelblue')
axes[0].set_title('Медианные сборы по месяцам')
axes[0].yaxis.set_major_formatter(millions_fmt)
sns.barplot(data=month_summary, x='month', y='mean', ax=axes[1], color='darkorange')
axes[1].set_title('Средние сборы по месяцам')
axes[1].yaxis.set_major_formatter(millions_fmt)
save_fig('09_monthly_seasonality.png')

year_summary = df_real.groupby('year')['revenue_total'].agg(['count', 'median', 'mean']).reset_index().sort_values('year')
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(data=year_summary, x='year', y='median', size='count', sizes=(30, 200), ax=axes[0], legend=False)
sns.regplot(data=year_summary, x='year', y='median', scatter=False, color='red', ax=axes[0])
axes[0].set_title('Динамика медианных сборов по year')
axes[0].yaxis.set_major_formatter(millions_fmt)
sns.scatterplot(data=year_summary, x='year', y='mean', size='count', sizes=(30, 200), ax=axes[1], legend=False)
sns.regplot(data=year_summary, x='year', y='mean', scatter=False, color='green', ax=axes[1])
axes[1].set_title('Динамика средних сборов по year')
axes[1].yaxis.set_major_formatter(millions_fmt)
save_fig('10_year_dynamics.png')

exclude_cols = {
    'site_id', 'title_ru', 'log_revenue', 'revenue_total',
    'roi', 'payback', 'target_real', 'payback_real',
    'budget_reliable', 'month_imputed',
}
feature_cols = [c for c in df_real.columns if c not in exclude_cols]
corr_rows = []
for c in feature_cols:
    sub = df_reliable_budget if c == 'log_budget' else df_real
    s_corr = sub[c].corr(sub['log_revenue'], method='spearman')
    corr_rows.append({'Признак': c, 'Спирмен (r_s)': s_corr, '|Спирмен|': abs(s_corr)})

feat_rank = pd.DataFrame(corr_rows).sort_values('|Спирмен|', ascending=False)
print('\nТоп-15 по Спирмену:\n', feat_rank.head(15).round(3).to_string(index=False))

top15 = feat_rank.head(15).copy()
colors = ['#2c6fbb' if v >= 0 else '#c0392b' for v in top15['Спирмен (r_s)']]
plt.figure(figsize=(10, 6))
plt.barh(top15['Признак'][::-1], top15['Спирмен (r_s)'][::-1], color=colors[::-1])
plt.axvline(0, color='black', linewidth=0.8)
plt.title('Топ-15 факторов по корреляции Спирмена с log_revenue')
plt.xlabel('Корреляция Спирмена')
save_fig('11_top15_spearman.png')

print(f'\nГрафики EDA сохранены в {EDA_OUT}')
