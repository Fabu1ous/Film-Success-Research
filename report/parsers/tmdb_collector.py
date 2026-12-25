from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_ROOT = "https://api.themoviedb.org/3"
SITE_ROOT = "https://www.themoviedb.org/movie"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "tmdb"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
USER_AGENT = "film-commercial-success-student-project/0.1"
REQUEST_PAUSE_SECONDS = 0.25
MAX_RETRIES = 5

MOVIE_FIELDS = [
    "movie_id",
    "title_original",
    "title_ru",
    "release_date",
    "release_year",
    "runtime_min",
    "genres",
    "production_countries",
    "original_language",
    "director",
    "cast_top",
    "production_companies",
    "budget_amount",
    "budget_currency",
    "franchise_flag",
    "vote_average",
    "vote_count",
    "is_animation",
    "source_ids",
    "collected_at",
]

BOX_OFFICE_FIELDS = [
    "movie_id",
    "territory",
    "market_scope",
    "period_type",
    "period_start",
    "period_end",
    "gross_amount",
    "gross_currency",
    "admissions",
    "source_id",
    "source_url",
    "collected_at",
]

OBSERVATION_FIELDS = [
    "movie_id",
    "field_name",
    "source_id",
    "source_url",
    "raw_value",
    "normalized_value",
    "collected_at",
    "extraction_method",
    "checked_by",
    "verification_status",
    "notes",
]


class CollectorError(RuntimeError):
    pass


class ResourceNotFoundError(CollectorError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    temporary_path.replace(path)


def api_get(token: str, path: str, params: dict[str, Any], cache_path: Path, refresh: bool) -> Any:
    if cache_path.exists() and not refresh:
        return read_json(cache_path)

    query = urlencode({key: value for key, value in params.items() if value is not None})
    url = f"{API_ROOT}/{path.lstrip('/')}?{query}" if query else f"{API_ROOT}/{path.lstrip('/')}"
    request = Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )

    for attempt in range(MAX_RETRIES + 1):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            write_json(cache_path, payload)
            time.sleep(REQUEST_PAUSE_SECONDS)
            return payload
        except HTTPError as error:
            if error.code == 401:
                raise CollectorError(
                    "TMDb отклонил токен (HTTP 401). Проверьте TMDB_BEARER_TOKEN."
                ) from error
            if error.code == 404:
                raise ResourceNotFoundError(f"TMDb не нашёл ресурс {path} (HTTP 404).") from error
            if error.code != 429 and error.code < 500:
                body = error.read().decode("utf-8", errors="replace")[:500]
                raise CollectorError(f"Ошибка TMDb HTTP {error.code}: {body}") from error
            if attempt >= MAX_RETRIES:
                raise CollectorError(f"TMDb продолжает возвращать HTTP {error.code}.") from error
            retry_after = error.headers.get("Retry-After")
            delay = min(float(retry_after), 60.0) if retry_after and retry_after.isdigit() else min(2**attempt, 30)
        except (URLError, TimeoutError, json.JSONDecodeError) as error:
            if attempt >= MAX_RETRIES:
                raise CollectorError(f"Сетевая ошибка при запросе TMDb: {error}") from error
            delay = min(2**attempt, 30)

        time.sleep(delay + random.uniform(0, 0.4))

    raise CollectorError("Не удалось получить ответ от TMDb.")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def names(items: Any, key: str = "name") -> str:
    if not isinstance(items, list):
        return ""
    return " | ".join(str(item[key]) for item in items if isinstance(item, dict) and item.get(key))


def collect_discovery(
    token: str,
    start_year: int,
    end_date: date,
    max_movies: int | None,
    region: str | None,
    refresh: bool,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    raw_dir = RAW_ROOT / "discover"
    region_key = safe_name(region or "all-regions")
    end_year = end_date.year
    year_count = end_year - start_year + 1
    if max_movies is None:
        base_quota = extra_quota = 0
    else:
        base_quota, extra_quota = divmod(max_movies, year_count)

    for year_index, year in enumerate(range(start_year, end_year + 1)):
        year_quota = None if max_movies is None else base_quota + (1 if year_index < extra_quota else 0)
        if year_quota == 0:
            continue
        page = 1
        year_candidates: list[dict[str, Any]] = []
        seen_in_year: set[int] = set()
        year_end_date = min(date(year, 12, 31), end_date)
        while year_quota is None or len(year_candidates) < year_quota:
            cache_path = raw_dir / (
                f"all_{year}_{region_key}_to_{year_end_date.isoformat()}_page_{page:03d}.json"
            )
            payload = api_get(
                token,
                "discover/movie",
                {
                    "include_adult": "false",
                    "include_video": "false",
                    "language": "ru-RU",
                    "page": page,
                    "primary_release_date.gte": f"{year}-01-01",
                    "primary_release_date.lte": year_end_date.isoformat(),
                    "region": region,
                    "with_release_type": 3 if region else None,
                    "sort_by": "vote_count.desc",
                },
                cache_path,
                refresh,
            )
            results = payload.get("results", [])
            for item in results:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                try:
                    primary_date = date.fromisoformat(item.get("release_date") or "")
                except ValueError:
                    continue
                item_id = int(item["id"])
                if primary_date.year != year or primary_date > end_date or item_id in seen_in_year:
                    continue
                seen_in_year.add(item_id)
                year_candidates.append(item)
            total_pages = int(payload.get("total_pages", 0))
            page_limit = min(total_pages, 500)
            if page >= page_limit or not results:
                if total_pages > 500 and page >= 500:
                    print(f"Внимание: TMDb ограничил выдачу для {year} годом до 500 страниц.")
                break
            page += 1

        if year_quota is not None:
            year_candidates = year_candidates[:year_quota]
        candidates.extend(year_candidates)
        print(f"Год {year}: отобрано {len(year_candidates)} фильмов.")

    unique: dict[int, dict[str, Any]] = {}
    for item in candidates:
        unique.setdefault(int(item["id"]), item)
    return list(unique.values())


def collect_details(
    token: str,
    candidates: list[dict[str, Any]],
    refresh: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    movies: list[dict[str, Any]] = []
    box_office: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    collected_at = utc_now()
    skipped_not_found = 0

    for index, candidate in enumerate(candidates, start=1):
        tmdb_id = int(candidate["id"])
        raw_path = RAW_ROOT / "details" / f"{tmdb_id}.json"
        try:
            details = api_get(
                token,
                f"movie/{tmdb_id}",
                {"language": "ru-RU", "append_to_response": "credits"},
                raw_path,
                refresh,
            )
        except ResourceNotFoundError:
            skipped_not_found += 1
            print(f"Карточка TMDb ID {tmdb_id} пропущена: ресурс не найден (HTTP 404).", flush=True)
            continue

        credits = details.get("credits") or {}
        crew = credits.get("crew") or []
        cast = credits.get("cast") or []
        directors = [person.get("name") for person in crew if person.get("job") == "Director"]
        cast_top = [person.get("name") for person in cast[:5] if person.get("name")]
        release_date = candidate.get("release_date") or details.get("release_date") or ""
        release_year = release_date[:4] if len(release_date) >= 4 else ""
        genres = names(details.get("genres"))
        is_animation = any(int(genre.get("id", -1)) == 16 for genre in details.get("genres", []))
        countries = " | ".join(
            country.get("iso_3166_1", "")
            for country in details.get("production_countries", [])
            if country.get("iso_3166_1")
        )
        companies = names(details.get("production_companies"))
        budget_raw = details.get("budget")
        revenue_raw = details.get("revenue")

        movie = {
            "movie_id": str(tmdb_id),
            "title_original": details.get("original_title") or candidate.get("original_title", ""),
            "title_ru": details.get("title") or candidate.get("title", ""),
            "release_date": release_date,
            "release_year": release_year,
            "runtime_min": details.get("runtime") or "",
            "genres": genres,
            "production_countries": countries,
            "original_language": details.get("original_language", ""),
            "director": " | ".join(directors),
            "cast_top": " | ".join(cast_top),
            "production_companies": companies,
            "budget_amount": budget_raw if budget_raw not in (None, 0) else "",
            "budget_currency": "USD" if budget_raw not in (None, 0) else "",
            "franchise_flag": bool(details.get("belongs_to_collection")),
            "vote_average": details.get("vote_average", ""),
            "vote_count": details.get("vote_count", ""),
            "is_animation": is_animation,
            "source_ids": f"tmdb:{tmdb_id}",
            "collected_at": collected_at,
        }
        movies.append(movie)

        box_office.append(
            {
                "movie_id": str(tmdb_id),
                "territory": "Worldwide",
                "market_scope": "worldwide",
                "period_type": "source_reported_total",
                "period_start": "",
                "period_end": "",
                "gross_amount": revenue_raw if revenue_raw not in (None, 0) else "",
                "gross_currency": "USD" if revenue_raw not in (None, 0) else "",
                "admissions": "",
                "source_id": "tmdb_api",
                "source_url": f"{SITE_ROOT}/{tmdb_id}",
                "collected_at": collected_at,
            }
        )

        observed = {
            "movie_id": str(tmdb_id),
            "source_id": "tmdb_api",
            "source_url": f"{SITE_ROOT}/{tmdb_id}",
            "collected_at": collected_at,
            "extraction_method": "documented_api",
            "checked_by": "",
            "verification_status": "not_manually_checked",
        }
        tracked_fields = {
            "release_date": release_date,
            "runtime_min": details.get("runtime"),
            "genres": details.get("genres"),
            "production_countries": details.get("production_countries"),
            "director": directors,
            "cast_top": cast_top,
            "budget_amount": budget_raw,
            "revenue_amount": revenue_raw,
            "vote_average": details.get("vote_average"),
            "vote_count": details.get("vote_count"),
        }
        for field_name, raw_value in tracked_fields.items():
            normalized_value: Any = raw_value
            note = ""
            if field_name in {"budget_amount", "revenue_amount"}:
                if raw_value in (None, 0):
                    normalized_value = ""
                    note = "TMDb returned 0/null; treated as unreported, not as a measured zero."
                else:
                    note = "Currency assumed USD; verify sample against source and document the assumption."
            observations.append(
                {
                    **observed,
                    "field_name": field_name,
                    "raw_value": json.dumps(raw_value, ensure_ascii=False),
                    "normalized_value": json.dumps(normalized_value, ensure_ascii=False),
                    "notes": note,
                }
            )

        if index % 25 == 0 or index == len(candidates):
            print(
                f"Карточки обработаны: {index}/{len(candidates)}; "
                f"пропущено из-за 404: {skipped_not_found}",
                flush=True,
            )

    return movies, box_office, observations, skipped_not_found


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сборщик метаданных фильмов и заявленных сборов через TMDb API."
    )
    parser.add_argument("--start-year", type=int, default=1900, help="Первый год релиза (по умолчанию: 1900).")
    parser.add_argument("--end-year", type=int, help="Последний год релиза включительно; используется, если не задан --end-date.")
    parser.add_argument("--end-date", help="Точная конечная дата релиза в формате YYYY-MM-DD; включительно.")
    parser.add_argument("--max-movies", type=int, default=0, help="Лимит фильмов; 0 означает собрать все найденные записи (по умолчанию: 0).")
    parser.add_argument(
        "--region",
        help="Необязательный двухбуквенный код рынка; при задании ограничивает выборку театральными релизами этого рынка, например US или RU.",
    )
    parser.add_argument("--refresh", action="store_true", help="Повторно запросить данные, даже если сохранён кэш.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        cutoff_date = (
            date.fromisoformat(args.end_date)
            if args.end_date
            else date(args.end_year if args.end_year is not None else 2024, 12, 31)
        )
    except ValueError:
        print("Ошибка: --end-date задаётся в формате YYYY-MM-DD.", file=sys.stderr)
        return 2
    if args.end_date and args.end_year is not None and args.end_year != cutoff_date.year:
        print("Ошибка: год в --end-year должен совпадать с годом --end-date.", file=sys.stderr)
        return 2
    if args.start_year > cutoff_date.year:
        print("Ошибка: --start-year не может быть позже конечной даты.", file=sys.stderr)
        return 2
    if args.max_movies < 0:
        print("Ошибка: --max-movies не может быть отрицательным; 0 означает без лимита.", file=sys.stderr)
        return 2
    if args.max_movies and args.max_movies < cutoff_date.year - args.start_year + 1:
        print("Ошибка: лимит фильмов должен быть не меньше числа охватываемых лет.", file=sys.stderr)
        return 2

    token = os.environ.get("TMDB_BEARER_TOKEN", "").strip()
    if not token:
        print(
            "Не задан TMDB_BEARER_TOKEN. Создайте API Read Access Token в настройках TMDb "
            "и задайте переменную окружения; не вставляйте токен в код или Git.",
            file=sys.stderr,
        )
        return 2

    try:
        candidates = collect_discovery(
            token,
            args.start_year,
            cutoff_date,
            args.max_movies or None,
            args.region,
            args.refresh,
        )
        if not candidates:
            print("TMDb не вернул фильмов для заданного периода.", file=sys.stderr)
            return 1

        movies, box_office, observations, skipped_not_found = collect_details(
            token, candidates, args.refresh
        )
        PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
        write_csv(PROCESSED_ROOT / "movies.csv", MOVIE_FIELDS, movies)
        write_csv(PROCESSED_ROOT / "box_office.csv", BOX_OFFICE_FIELDS, box_office)
        write_csv(PROCESSED_ROOT / "observations.csv", OBSERVATION_FIELDS, observations)
        write_json(
            PROCESSED_ROOT / "collection_manifest.json",
            {
                "source": "TMDb API v3",
                "collected_at": utc_now(),
                "start_year": args.start_year,
                "end_year": cutoff_date.year,
                "end_date_inclusive": cutoff_date.isoformat(),
                "region_filter": args.region or "none",
                "required_release_type": "theatrical only when a region filter is set; otherwise unrestricted",
                "max_movies": args.max_movies or "all",
                "actual_movies": len(movies),
                "selection": "all matching API records per primary release year/date cohort" if not args.max_movies else "vote_count.desc with evenly distributed per-year quota",
                "refresh": args.refresh,
                "currency_assumption": "USD for TMDb budget/revenue fields; verify manually",
            },
        )
        print(f"Готово. Фильмов собрано: {len(movies)}")
        if skipped_not_found:
            print(f"Карточек пропущено: {skipped_not_found} (TMDb HTTP 404).")
        print(f"Таблицы сохранены в: {PROCESSED_ROOT}")
        print(f"Исходные JSON-ответы и кэш сохранены в: {RAW_ROOT}")
        print("Проверьте вручную валюту, территорию и полноту сборов до анализа.")
        return 0
    except CollectorError as error:
        print(f"Сбор остановлен: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
