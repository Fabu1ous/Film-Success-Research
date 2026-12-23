RANDOM_STATE = 42

GENRE_COLS = [
    'g_action', 'g_adventure', 'g_animation', 'g_biography', 'g_comedy',
    'g_crime', 'g_detective', 'g_drama', 'g_family', 'g_fantasy', 'g_history',
    'g_horror', 'g_music', 'g_musical', 'g_romance', 'g_scifi', 'g_sport',
    'g_thriller', 'g_war',
]

NUM_COLS = [
    'log_budget', 'year', 'film_length_min', 'n_genres', 'n_countries',
    'n_companies', 'dir_prev_films', 'dir_prev_logrev', 'act_prev_films',
    'act_prev_logrev', 'month_sin', 'month_cos',
]

BIN_COLS = [
    'budget_reliable', 'month_imputed', 'is_usa', 'is_russia',
    'is_franchise', 'is_major', 'is_summer', 'is_holiday', 'age_proxy',
]

FEATURES = NUM_COLS + BIN_COLS + GENRE_COLS

GROUPS = {
    'Бюджет': ['log_budget'],
    'Бюджет неизвестен (флаг)': ['budget_reliable'],
    'Жанр': GENRE_COLS + ['n_genres'],
    'Франшиза': ['is_franchise'],
    'Возрастной рейтинг (прокси)': ['age_proxy'],
    'Известность режиссёра': ['dir_prev_films', 'dir_prev_logrev'],
    'Известность актёров': ['act_prev_films', 'act_prev_logrev'],
    'Студия (мейджор)': ['is_major', 'n_companies'],
    'Дата выхода': ['year', 'month_sin', 'month_cos', 'is_summer', 'is_holiday', 'month_imputed'],
    'Страна': ['is_usa', 'is_russia', 'n_countries'],
    'Длительность': ['film_length_min'],
}
