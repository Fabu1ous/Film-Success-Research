import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)

df = pd.read_csv('dataset_features.csv', sep=';', encoding='utf-8-sig')
real = df[df.target_real == 1].copy()
real_b = df[df.payback_real == 1].copy()
ALPHA = 0.05
rows = []


def ols_control(data, factor):
    X = np.column_stack([np.ones(len(data)), data[factor], data['log_budget']])
    y = data['log_revenue'].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    se = np.sqrt(np.diag(resid @ resid / dof * np.linalg.inv(X.T @ X)))
    t = beta[1] / se[1]
    return beta[1], 2 * stats.t.sf(abs(t), dof)


def mwu(a, b, name, hyp, metric='revenue_total', control=None):
    p = stats.mannwhitneyu(a[metric], b[metric], alternative='greater').pvalue
    ma, mb = a[metric].median(), b[metric].median()
    rec = dict(
        hypothesis=hyp, test='Манн–Уитни (односторонний)',
        group_a=name[0], group_b=name[1],
        n_a=len(a), n_b=len(b), median_a=ma, median_b=mb,
        ratio=ma / mb, p_value=p, confirmed=bool(p < ALPHA and ma > mb),
    )
    if control is not None:
        coef, pc = ols_control(*control)
        rec.update(budget_controlled_x=np.exp(coef), budget_controlled_p=pc)
    rows.append(rec)


def fmt(x):
    return f'{x / 1e6:,.1f} млн $'


h = real_b[real_b.is_horror == 1]
o = real_b[real_b.is_horror == 0]
mwu(h, o, ('Хорроры', 'Другие жанры'), 'H1', metric='roi')
rows[-1]['note'] = (
    f'Среднее ROI: {h.roi.mean():.1f} vs {o.roi.mean():.1f}; '
    f'90-й перцентиль: {h.roi.quantile(.9):.1f} vs {o.roi.quantile(.9):.1f}; '
    f'доля окупившихся (>=2 бюджетов): {h.payback.mean():.0%} vs {o.payback.mean():.0%}'
)

both = real[(real.dir_prev_films > 0) & (real.act_prev_films > 0)]
r_d = stats.spearmanr(both.dir_prev_logrev, both.log_revenue)
r_a = stats.spearmanr(both.act_prev_logrev, both.log_revenue)
rng = np.random.default_rng(42)
diffs = []
for _ in range(2000):
    s = both.sample(len(both), replace=True, random_state=rng.integers(1e9))
    d = stats.spearmanr(s.dir_prev_logrev, s.log_revenue)[0] - stats.spearmanr(s.act_prev_logrev, s.log_revenue)[0]
    diffs.append(d)
lo, hi = np.percentile(diffs, [2.5, 97.5])
p_boot = np.mean(np.array(diffs) <= 0)
rows.append(dict(
    hypothesis='H2', test='Спирмен + бутстрап разницы',
    group_a='Режиссёр', group_b='Актёры',
    n_a=len(both), n_b=len(both),
    median_a=r_d[0], median_b=r_a[0], ratio=r_d[0] - r_a[0],
    p_value=p_boot, confirmed=bool(lo > 0),
    note=f'rho_реж={r_d[0]:.3f}, rho_акт={r_a[0]:.3f}, 95% ДИ разницы [{lo:.3f}; {hi:.3f}]',
))

g0, g1, g2 = [real[real.age_proxy == k] for k in (0, 1, 2)]
kw = stats.kruskal(g0.revenue_total, g1.revenue_total, g2.revenue_total)
rho3 = stats.spearmanr(real.age_proxy, real.revenue_total)
mwu(g0, g2, ('Семейные (0+/6+, прокси)', 'Взрослые (16+/18+, прокси)'), 'H3', control=(real_b, 'age_proxy'))
rows[-1]['note'] = (
    f'Краскел–Уоллис p={kw.pvalue:.2e}; Спирмен(рейтинг, сборы) rho={rho3[0]:.3f}; '
    f'медианы 0/1/2: {fmt(g0.revenue_total.median())} / {fmt(g1.revenue_total.median())} / '
    f'{fmt(g2.revenue_total.median())}. Рейтинг — прокси по жанрам'
)

mwu(real[real.is_franchise == 1], real[real.is_franchise == 0], ('Франшизы', 'Оригинальные'), 'H4',
    control=(real_b, 'is_franchise'))

mwu(real[real.is_major == 1], real[real.is_major == 0], ('Крупные студии', 'Независимые'), 'H5',
    control=(real_b, 'is_major'))

r6 = real[real.month_imputed == 0]
r6b = real_b[real_b.month_imputed == 0]
mwu(r6[r6.is_season == 1], r6[r6.is_season == 0], ('Лето + конец ноября–декабрь', 'Другие месяцы'), 'H6',
    control=(r6b, 'is_season'))

r7 = real[real.year <= 2025]
r7b = real_b[real_b.year <= 2025].copy()
r7b['recent'] = (r7b.year >= 2016).astype(int)
mwu(r7[r7.year >= 2016], r7[r7.year < 2016], ('2016–2025', 'до 2016'), 'H7', control=(r7b, 'recent'))
rho7 = stats.spearmanr(r7.year, r7.revenue_total)
rows[-1]['note'] = f'Спирмен(год, сборы) rho={rho7[0]:.3f}, p={rho7[1]:.2e}. Сборы номинальные'

res = pd.DataFrame(rows)
res.to_csv('results/hypotheses.csv', sep=';', index=False, encoding='utf-8-sig')
pd.set_option('display.width', 250)
print(res.drop(columns=['test']).to_string())

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def box(ax, groups, labels, title, log=True, ylabel='Сборы, $'):
    ax.boxplot(groups, tick_labels=labels, showfliers=False, medianprops=dict(color='#c0392b', lw=2))
    if log:
        ax.set_yscale('log')
    ax.set_title(title)
    ax.set_ylabel(ylabel)


fig, axes = plt.subplots(2, 3, figsize=(15, 9))
box(axes[0, 0], [h.roi, o.roi], ['Хорроры', 'Другие'], 'H1. Сборы / бюджет', ylabel='ROI (раз)')
box(axes[0, 1], [g0.revenue_total, g1.revenue_total, g2.revenue_total], ['Семейные', 'Средние', 'Взрослые'],
    'H3. Возрастной рейтинг (прокси)')
box(axes[0, 2], [real[real.is_franchise == 1].revenue_total, real[real.is_franchise == 0].revenue_total],
    ['Франшизы', 'Оригинальные'], 'H4. Франшизы')
box(axes[1, 0], [real[real.is_major == 1].revenue_total, real[real.is_major == 0].revenue_total],
    ['Мейджоры', 'Независимые'], 'H5. Студии')
box(axes[1, 1], [r6[r6.is_season == 1].revenue_total, r6[r6.is_season == 0].revenue_total],
    ['Сезон', 'Остальное'], 'H6. Сезон выхода')

grp = r7.groupby((r7.year // 5) * 5).revenue_total
med = grp.median()[grp.size() >= 15]
axes[1, 2].plot(med.index, med.values / 1e6, marker='o', color='#2c6fbb')
axes[1, 2].set_title('H7. Медианные сборы по пятилеткам')
axes[1, 2].set_ylabel('млн $')
plt.tight_layout()
plt.savefig('figures/hypotheses.png', dpi=130)
plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['Режиссёр', 'Актёры'], [r_d[0], r_a[0]], color=['#2c6fbb', '#8aa9cf'])
ax.set_title('H2. Связь прошлых сборов со сборами фильма\n(корреляция Спирмена)')
ax.set_ylabel('rho')
plt.tight_layout()
plt.savefig('figures/h2_fame.png', dpi=130)
plt.close()
print('Графики: figures/hypotheses.png, figures/h2_fame.png')
