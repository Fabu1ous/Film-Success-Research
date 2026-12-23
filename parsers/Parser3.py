import csv
import json
import os
import random
import re
import time
from bs4 import BeautifulSoup
from seleniumbase import Driver

OUTPUT_FILE = "kinopoisk_dataset_1000.csv"
TARGET_NEW_MOVIES = 1000     # Добираем ровно 1000 новых фильмов
MAX_RATING_THRESHOLD = 5.8   # Верхняя граница рейтинга Кинопоиска (низкий рейтинг)

FIELDNAMES = [
    "kinopoisk_id",
    "title_ru",
    "title_orig",
    "year",
    "country",
    "genres",
    "film_length_min",
    "rating_kp",
    "votes_kp",
    "director",
    "actor_1",
    "actor_2",
    "actor_3",
    "budget",               # Число в $
    "revenue_world",        # Число в $
    "revenue_usa",          # Число в $
    "release_date_world",
    "release_month",        # 1-12
    "production_companies"
]


def init_csv():
    """Создает CSV только если его вообще не было."""
    if not os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, mode="w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter=";")
            writer.writeheader()


def get_existing_ids() -> set:
    """Считывает все ID, уже сохраненные в датасете."""
    if not os.path.exists(OUTPUT_FILE):
        return set()
    with open(OUTPUT_FILE, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=";")
        return {row["kinopoisk_id"] for row in reader if row.get("kinopoisk_id")}


def clean_currency_to_usd(text: str):
    if not text:
        return ""
    base = text.split("=")[0]
    digits = re.sub(r"\D", "", base)
    if digits:
        val = int(digits)
        if val >= 1000:
            return val
    return ""


def parse_runtime(duration_str: str, table_time: str) -> str:
    """Корректный перевод 'X ч Y мин' в общее число минут."""
    if table_time:
        h_match = re.search(r"(\d+)\s*ч", table_time)
        m_match = re.search(r"(\d+)\s*мин", table_time)
        if h_match or m_match:
            hours = int(h_match.group(1)) if h_match else 0
            minutes = int(m_match.group(1)) if m_match else 0
            total = hours * 60 + minutes
            if total > 0:
                return str(total)

        num_match = re.search(r"(\d+)", table_time)
        if num_match:
            return num_match.group(1)

    if duration_str:
        h = re.search(r"(\d+)H", duration_str)
        m = re.search(r"(\d+)M", duration_str)
        hours = int(h.group(1)) if h else 0
        minutes = int(m.group(1)) if m else 0
        total = hours * 60 + minutes
        if total > 0:
            return str(total)

    return ""


def extract_month_from_date(date_text: str):
    if not date_text:
        return "", ""

    month_mapping = {
        "янв": 1, "фев": 2, "мар": 3, "апр": 4, "май": 5, "мая": 5,
        "июн": 6, "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12
    }

    iso_match = re.search(r"(\d{4})-(\d{2})-(\d{2})", date_text)
    if iso_match:
        return iso_match.group(0), int(iso_match.group(2))

    lower_text = date_text.lower()
    for ru_month, m_num in month_mapping.items():
        if ru_month in lower_text:
            return date_text.strip(), m_num

    return date_text.strip(), ""


def extract_table_field(soup: BeautifulSoup, label_name: str) -> str:
    table = soup.find(attrs={"data-test-id": "encyclopedic-table"})
    search_root = table if table else soup

    candidates = search_root.find_all(
        lambda t: t.name in ["div", "span", "dt", "td"] and t.get_text(strip=True) == label_name
    )

    for elem in candidates:
        sib = elem.find_next_sibling()
        if sib and sib.get_text(strip=True):
            return sib.get_text(" ", strip=True)
        if elem.parent:
            psib = elem.parent.find_next_sibling()
            if psib and psib.get_text(strip=True):
                return psib.get_text(" ", strip=True)

    return ""


def parse_studio_page(html: str) -> str:
    """Извлекает студии производства со страницы /film/{id}/studio/."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    companies = []

    for tag in soup.find_all(lambda t: t.name in ["td", "div", "b", "h2", "span"] and "производство" in t.get_text(strip=True).lower()):
        container = tag.find_parent(["tr", "div"])
        if container:
            for a in container.find_all("a", href=True):
                if "/company/" in a["href"]:
                    name = a.get_text(strip=True)
                    if name and name not in companies:
                        companies.append(name)
        if companies:
            break

    if not companies:
        text = soup.get_text(separator="\n", strip=True)
        match = re.search(r"Производство:(.*?)(?:Спецэффекты|Студия дубляжа|Прокат|Назад|$)", text, re.DOTALL | re.IGNORECASE)
        if match:
            raw_chunk = match.group(1)
            for line in raw_chunk.split("\n"):
                cleaned = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
                if cleaned and len(cleaned) > 1 and cleaned not in companies:
                    companies.append(cleaned)

    return ", ".join(companies[:4])


def parse_html_page(html: str, url: str, studios: str = "") -> dict:
    soup = BeautifulSoup(html, "html.parser")
    film_id = url.strip("/").split("/")[-1]

    json_ld_data = None
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            parsed = json.loads(script.string)
            if parsed.get("@type") in ["Movie", "TVSeries"]:
                json_ld_data = parsed
                break
        except (ValueError, TypeError):
            continue

    if not json_ld_data:
        return None

    title_ru = json_ld_data.get("name", "")
    title_orig = json_ld_data.get("alternativeHeadline", "")
    year = json_ld_data.get("dateCreated", "")

    agg_rating = json_ld_data.get("aggregateRating", {})
    rating_kp = agg_rating.get("ratingValue", "")
    votes_kp = agg_rating.get("ratingCount", "")

    genres = json_ld_data.get("genre", [])
    if isinstance(genres, str):
        genres = [genres]
    genres_str = ", ".join(genres)

    directors = []
    if "director" in json_ld_data:
        d_data = json_ld_data["director"]
        directors = [d["name"] for d in d_data] if isinstance(d_data, list) else [d_data.get("name", "")]
    main_director = directors[0] if directors else ""

    actors = []
    if "actor" in json_ld_data:
        a_data = json_ld_data["actor"]
        if isinstance(a_data, list):
            actors = [a.get("name") for a in a_data if a.get("name")]

    actor_1 = actors[0] if len(actors) > 0 else ""
    actor_2 = actors[1] if len(actors) > 1 else ""
    actor_3 = actors[2] if len(actors) > 2 else ""

    raw_country = extract_table_field(soup, "Страна")
    raw_budget = extract_table_field(soup, "Бюджет")
    raw_rev_world = extract_table_field(soup, "Сборы в мире")
    raw_rev_usa = extract_table_field(soup, "Сборы в США")
    raw_release = extract_table_field(soup, "Премьера в мире") or json_ld_data.get("datePublished", "")
    raw_time = extract_table_field(soup, "Время")

    film_length_min = parse_runtime(json_ld_data.get("duration", ""), raw_time)
    release_date_clean, release_month = extract_month_from_date(raw_release)

    return {
        "kinopoisk_id": film_id,
        "title_ru": title_ru,
        "title_orig": title_orig,
        "year": year,
        "country": raw_country,
        "genres": genres_str,
        "film_length_min": film_length_min,
        "rating_kp": rating_kp,
        "votes_kp": votes_kp,
        "director": main_director,
        "actor_1": actor_1,
        "actor_2": actor_2,
        "actor_3": actor_3,
        "budget": clean_currency_to_usd(raw_budget),
        "revenue_world": clean_currency_to_usd(raw_rev_world),
        "revenue_usa": clean_currency_to_usd(raw_rev_usa),
        "release_date_world": release_date_clean,
        "release_month": release_month,
        "production_companies": studios
    }


def fetch_html_via_browser(driver, url: str) -> str:
    js_fetch = """
        const callback = arguments[arguments.length - 1];
        const targetUrl = arguments[0];
        fetch(targetUrl, { method: 'GET', credentials: 'include' })
            .then(res => {
                if (!res.ok) { return callback(null); }
                return res.text();
            })
            .then(html => callback(html))
            .catch(() => callback(null));
    """
    try:
        return driver.execute_async_script(js_fetch, url)
    except Exception:
        return None


def get_candidate_urls(driver, existing_ids: set, target_pool=1600) -> list:
    """
    Собирает пул ссылок из глубины каталогов (страницы 7–25) по 8 жанрам,
    где традиционно сосредоточены картины со средним и низким рейтингом.
    """
    candidate_urls = []
    print(f"--- Сбор пула кандидатов из 8 жанров (глубокие страницы 7-25) ---")

    genres = [
        "horror",      # Ужасы (хорроры категории B)
        "comedy",      # Неудачные комедии
        "action",      # Боевики со слабыми оценками
        "sci-fi",      # Малобюджетная фантастика
        "thriller",    # Триллеры
        "fantasy",     # Фэнтези
        "adventure",   # Приключения
        "crime"        # Криминал
    ]

    for genre in genres:
        # Начинаем с 7 страницы, где рейтинг уже падает ниже 6.0
        for page in range(7, 26):
            if len(candidate_urls) >= target_pool:
                break

            catalog_url = f"https://www.kinopoisk.ru/lists/movies/genre--{genre}/?page={page}"
            print(f"[{genre.upper()}] Страница {page}: {catalog_url}")

            driver.uc_open_with_reconnect(catalog_url, reconnect_time=2)
            time.sleep(random.uniform(1.3, 2.0))

            if "showcaptcha" in driver.current_url or "Капча" in driver.title:
                print("--> Решите капчу вручную в окне браузера...")
                time.sleep(12)

            soup = BeautifulSoup(driver.page_source, "html.parser")
            links = soup.find_all("a", href=True)
            found_on_page = 0

            for a in links:
                href = a["href"]
                if href.startswith("/film/") and href.count("/") >= 3:
                    full_url = "https://www.kinopoisk.ru" + href.split("?")[0]
                    film_id = full_url.strip("/").split("/")[-1]

                    if film_id not in existing_ids and full_url not in candidate_urls:
                        candidate_urls.append(full_url)
                        found_on_page += 1
                        if len(candidate_urls) >= target_pool:
                            break

            print(f"  Найдено новых кандидатов: +{found_on_page} (Всего в пуле: {len(candidate_urls)})")
            if found_on_page == 0:
                break

        if len(candidate_urls) >= target_pool:
            break

    return candidate_urls


def main():
    init_csv()
    saved_ids = get_existing_ids()
    initial_count = len(saved_ids)
    print(f"Фильмов уже сохранено в базе: {initial_count}")

    driver = Driver(uc=True, headless=False)

    try:
        # 1. Собираем пул ссылок из разных жанров
        movie_urls = get_candidate_urls(driver, existing_ids=saved_ids, target_pool=1800)

        new_saved_counter = 0

        # Открываем существующий файл на дозапись (mode="a")
        with open(OUTPUT_FILE, mode="a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter=";")

            for idx, url in enumerate(movie_urls, 1):
                f_id = url.strip("/").split("/")[-1]
                if f_id in saved_ids:
                    continue

                # Скачиваем основную страницу
                html = fetch_html_via_browser(driver, url)

                if not html or "showcaptcha" in html or "captcha" in html:
                    driver.uc_open_with_reconnect(url, reconnect_time=2)
                    if "showcaptcha" in driver.current_url:
                        print("--> Решите капчу вручную...")
                        time.sleep(10)
                    html = driver.page_source

                # Первичный парсинг без студий (для быстрой проверки рейтинга)
                preliminary_data = parse_html_page(html, url, studios="")
                if not preliminary_data:
                    continue

                # ФИЛЬТР: Проверяем, что рейтинг действительно низкий
                try:
                    r_kp = float(preliminary_data.get("rating_kp", 0))
                except (ValueError, TypeError):
                    r_kp = 0.0

                # Отсекаем фильмы выше 5.8 или без рейтинга
                if not (0.5 <= r_kp <= MAX_RATING_THRESHOLD):
                    continue

                # Только для прошедших проверку фильмов подтягиваем студии
                studio_url = f"https://www.kinopoisk.ru/film/{f_id}/studio/"
                studio_html = fetch_html_via_browser(driver, studio_url)
                studios = parse_studio_page(studio_html)

                # Финальная сборка объекта
                preliminary_data["production_companies"] = studios

                writer.writerow(preliminary_data)
                f.flush()
                saved_ids.add(f_id)
                new_saved_counter += 1

                t_ru = preliminary_data["title_ru"]
                b = preliminary_data.get("budget") or "-"
                r = preliminary_data.get("revenue_world") or "-"
                g = preliminary_data.get("genres", "")[:25]
                print(f"  + [{new_saved_counter}/{TARGET_NEW_MOVIES}] {t_ru} | Рейтинг: {r_kp} | {g} | Бюджет: {b} | Сборы: {r}")

                if new_saved_counter >= TARGET_NEW_MOVIES:
                    print("\nУспешно добавлено ровно 1000 низкорейтинговых фильмов!")
                    break

                time.sleep(random.uniform(0.9, 1.4))

    finally:
        driver.quit()
        final_ids = get_existing_ids()
        print(f"\nГотово! Всего фильмов в файле {OUTPUT_FILE}: {len(final_ids)} (было {initial_count}).")


if __name__ == "__main__":
    main()