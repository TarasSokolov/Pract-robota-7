import csv
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import requests

INDICATOR = "NE.EXP.GNFS.ZS"
DATE_RANGE = "2015:2024"
COUNTRY = "all"

URL = f"https://api.worldbank.org/v2/country/{COUNTRY}/indicator/{INDICATOR}"
COUNTRIES_URL = "https://api.worldbank.org/v2/country"

PARAMS = {
    "date": DATE_RANGE,
    "format": "json",
    "per_page": 500,
}

JSON_FILE = "exports_2015_2024.json"
CSV_FILE = "exports_2015_2024.csv"

COUNTRY_UA = "Ukraine"
COUNTRY_US = "United States"


def get_data(api_url, query_params):
    all_records = []
    metadata = None
    page = 1

    while True:
        page_params = dict(query_params)
        page_params["page"] = page

        response = requests.get(api_url, params=page_params, timeout=30)
        print(f"Page {page} HTTP status:", response.status_code)

        if response.status_code != 200:
            raise ValueError("Помилка HTTP-запиту")

        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError("Некоректна структура відповіді API")

        page_meta, records = payload[0], payload[1]
        if not isinstance(page_meta, dict) or not isinstance(records, list):
            raise ValueError("Некоректна структура метаданих або записів")

        if metadata is None:
            metadata = dict(page_meta)

        if not records:
            break

        all_records.extend(records)

        total_pages = int(page_meta.get("pages") or 1)
        if page >= total_pages:
            break
        page += 1

    if not all_records:
        raise ValueError("Дані відсутні")

    return [metadata, all_records]


def get_country_codes(api_url):
    country_ids = set()
    page = 1

    while True:
        response = requests.get(
            api_url,
            params={"format": "json", "per_page": 500, "page": page},
            timeout=30,
        )
        if response.status_code != 200:
            raise ValueError("Помилка отримання довідника країн")

        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
            break

        for entry in payload[1]:
            if not isinstance(entry, dict):
                continue
            region = entry.get("region") or {}
            if region.get("id") != "NA":
                for field in ("id", "iso2Code"):
                    code = (entry.get(field) or "").strip().upper()
                    if code:
                        country_ids.add(code)

        meta = payload[0] if isinstance(payload[0], dict) else {}
        total_pages = int(meta.get("pages") or 1)
        if page >= total_pages:
            break
        page += 1

    if not country_ids:
        raise ValueError("Не вдалося отримати список кодів країн")

    return country_ids


def save_json(data, filename):
    with open(filename, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)


def save_csv(data, filename, country_codes):
    if (
        not isinstance(data, list)
        or len(data) < 2
        or not isinstance(data[1], list)
    ):
        raise ValueError("Некоректна структура даних для CSV")

    csv_data = []
    for item in data[1]:
        if not isinstance(item, dict):
            continue
        country_info = item.get("country") or {}
        country_id = (country_info.get("id") or "").strip().upper()
        iso3_code = (item.get("countryiso3code") or "").strip().upper()

        is_country = (country_id in country_codes) or (iso3_code in country_codes)
        if item.get("value") is not None and is_country:
            csv_data.append([
                country_info.get("value"),
                item.get("date"),
                item.get("value"),
            ])

    if not csv_data:
        raise ValueError("Немає даних для запису у CSV")

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Country",
            "Year",
            "Exports of goods and services (% of GDP)",
        ])
        writer.writerows(csv_data)


def load_exports_data(filename):
    records = {}
    with open(filename, "r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if not header:
            raise ValueError("CSV-файл порожній")

        for row in reader:
            if len(row) < 3:
                continue
            country_name = row[0].strip()
            year_str = row[1].strip()
            val_str = row[2].strip()
            if not country_name or not year_str or not val_str:
                continue
            try:
                year = int(year_str)
                value = float(val_str)
            except ValueError:
                continue

            key = country_name.lower()
            if key not in records:
                records[key] = (country_name, {})
            records[key][1][year] = value

    if not records:
        raise ValueError("У CSV-файлі не знайдено коректних числових даних")
    return records


def resolve_country_key(records, user_input):
    cleaned = user_input.strip().lower()
    aliases = {
        "usa": "united states",
        "us": "united states",
        "america": "united states",
        "америка": "united states",
        "сша": "united states",
        "україна": "ukraine",
    }
    key = aliases.get(cleaned, cleaned)
    return key if key in records else None


def build_aligned_series(records, key1, key2):
    name1, map1 = records[key1]
    name2, map2 = records[key2]
    common_years = sorted(set(map1.keys()) & set(map2.keys()))
    if not common_years:
        raise ValueError("Немає спільних років для порівняння країн")

    years = np.array(common_years, dtype=int)
    vals1 = np.array([map1[y] for y in common_years], dtype=float)
    vals2 = np.array([map2[y] for y in common_years], dtype=float)
    return years, name1, vals1, name2, vals2


def plot_line_dynamics(years, name1, vals1, name2, vals2):
    plt.figure(figsize=(8, 5))
    plt.plot(years, vals1, marker="o", label=name1)
    plt.plot(years, vals2, marker="s", label=name2)
    plt.title(f"Exports (% of GDP) dynamics: {name1} and {name2}", fontsize=14)
    plt.xlabel("Year", fontsize=12)
    plt.ylabel("Exports of goods and services (% of GDP)", fontsize=12)
    plt.xticks(years)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("diagrama_7_1.png", dpi=150)
    plt.show()


def plot_country_bar(records, country_input):
    key = resolve_country_key(records, country_input)
    if key is None:
        print(f"Країну '{country_input}' не знайдено у завантажених даних.")
        return

    name, year_map = records[key]
    sorted_years = sorted(year_map.keys())
    years = np.array(sorted_years, dtype=int)
    values = np.array([year_map[y] for y in sorted_years], dtype=float)

    x = np.arange(len(years))
    plt.figure(figsize=(8, 5))
    plt.bar(x, values, width=0.6, label=name)
    plt.title(f"Exports (% of GDP) by year: {name}", fontsize=14)
    plt.xlabel("Year", fontsize=12)
    plt.ylabel("Exports of goods and services (% of GDP)", fontsize=12)
    plt.xticks(x, years)
    plt.legend()
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig("diagrama_7_2.png", dpi=150)
    plt.show()


def plot_comparison_pie(records, key1, key2, year_input):
    try:
        target_year = int(year_input.strip())
    except ValueError:
        print("Рік має бути цілим числом (приклад 2019).")
        return

    name1, map1 = records[key1]
    name2, map2 = records[key2]
    if target_year not in map1 or target_year not in map2:
        print(f"Дані для обох країн за {target_year} рік відсутні.")
        return

    data = np.array([map1[target_year], map2[target_year]], dtype=float)
    labels = np.array([name1, name2])

    def func(pct, allvals):
        absolute = np.round(pct / 100.0 * np.sum(allvals), 2)
        return f"{pct:.1f}%\n({absolute})"

    plt.figure(figsize=(6, 6))
    _, _, autotexts = plt.pie(
        data,
        labels=labels,
        autopct=lambda pct: func(pct, data),
        startangle=90,
    )
    plt.title(f"Exports (% of GDP): {name1} vs {name2} ({target_year})", fontsize=14)
    plt.setp(autotexts, size=9, weight="bold")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig("diagrama_7_3.png", dpi=150)
    plt.show()


def main():
    try:
        need_fetch = (not os.path.exists(CSV_FILE)) or (os.path.getsize(CSV_FILE) == 0)
        if need_fetch:
            print(f"Файл {CSV_FILE} відсутній або порожній. Завантажуємо з API (2015-2024)...")
            data = get_data(URL, PARAMS)
            country_codes = get_country_codes(COUNTRIES_URL)
            save_json(data, JSON_FILE)
            print("Створено файл", JSON_FILE)
            save_csv(data, CSV_FILE, country_codes)
            print("Створено файл", CSV_FILE)

        records = load_exports_data(CSV_FILE)

        key_ua = resolve_country_key(records, COUNTRY_UA)
        key_us = resolve_country_key(records, COUNTRY_US)
        if key_ua is None or key_us is None:
            raise ValueError("Не знайдено дані для Ukraine або United States")

        years, name_ua, vals_ua, name_us, vals_us = build_aligned_series(
            records, key_ua, key_us
        )

        plot_line_dynamics(years, name_ua, vals_ua, name_us, vals_us)

        user_country = input(
            "Введіть назву країни для стовпчастої діаграми (приклад Ukraine): "
        )
        plot_country_bar(records, user_country)

        user_year = input("Введіть рік для кругової діаграми (приклад 2019): ")
        plot_comparison_pie(records, key_ua, key_us, user_year)

    except requests.exceptions.RequestException as error:
        print("Помилка HTTP-запиту:", error)
    except OSError as error:
        print("Помилка відкриття або читання файлу:", error)
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        json.JSONDecodeError,
    ) as error:
        print("Помилка оброблення даних:", error)


if __name__ == "__main__":
    main()