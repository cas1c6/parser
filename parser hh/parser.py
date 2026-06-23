from __future__ import annotations

import argparse
import collections
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import requests


API_BASE = "https://api.hh.ru"
VACANCIES_ENDPOINT = f"{API_BASE}/vacancies"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def safe_import_pandas_matplotlib():
    try:
        import pandas as pd  # type: ignore
    except Exception as exc:  # pragma: no cover - best-effort import
        print(
            f"Warning: pandas import failed ({exc}). Saving/analysis will be limited.",
            file=sys.stderr,
        )
        pd = None  # type: ignore

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:  # pragma: no cover - best-effort import
        print(
            f"Warning: matplotlib import failed ({exc}). Analysis plots disabled.",
            file=sys.stderr,
        )
        plt = None  # type: ignore

    return pd, plt


@dataclass
class Salary:
    from_amount: Optional[float]
    to_amount: Optional[float]
    currency: Optional[str]
    gross: Optional[bool]


def normalize_salary(s: Optional[Dict[str, Any]]) -> Salary:
    if not s:
        return Salary(None, None, None, None)
    return Salary(
        from_amount=s.get("from"),
        to_amount=s.get("to"),
        currency=s.get("currency"),
        gross=s.get("gross"),
    )


def extract_text(value: Optional[str]) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", value)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def request_with_throttle(
    url: str,
    params: Dict[str, Any],
    delay_seconds: float,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    http = session or requests.Session()
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    resp = http.get(url, params=params, headers=headers, timeout=30)
    time.sleep(max(0.0, delay_seconds))
    resp.raise_for_status()
    return resp.json()


def fetch_vacancies(
    query: str,
    area: Optional[int],
    pages: int,
    per_page: int = 100,
    delay_seconds: float = 1.0,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    session = requests.Session()
    for page in range(max(0, pages)):
        params: Dict[str, Any] = {
            "text": query,
            "page": page,
            "per_page": max(1, min(per_page, 100)),
            "only_with_salary": False,
        }
        if area is not None:
            params["area"] = area

        data = request_with_throttle(
            VACANCIES_ENDPOINT, params, delay_seconds, session=session
        )
        page_items = data.get("items", [])
        if not page_items:
            break
        items.extend(page_items)

        pages_total = data.get("pages")
        if isinstance(pages_total, int) and page + 1 >= pages_total:
            break

    return items


def normalize_rows(raw_items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for it in raw_items:
        salary = normalize_salary(it.get("salary"))
        snippet_req = extract_text((it.get("snippet") or {}).get("requirement"))
        snippet_resp = extract_text((it.get("snippet") or {}).get("responsibility"))
        employer = (it.get("employer") or {}).get("name")
        area_name = (it.get("area") or {}).get("name")
        schedule = (it.get("schedule") or {}).get("name")
        experience = (it.get("experience") or {}).get("name")
        employment = (it.get("employment") or {}).get("name")

        row = {
            "id": it.get("id"),
            "name": it.get("name"),
            "employer": employer,
            "area": area_name,
            "published_at": it.get("published_at"),
            "url": it.get("alternate_url") or it.get("url"),
            "salary_from": salary.from_amount,
            "salary_to": salary.to_amount,
            "salary_currency": salary.currency,
            "salary_gross": salary.gross,
            "experience": experience,
            "employment": employment,
            "schedule": schedule,
            "requirement": snippet_req,
            "responsibility": snippet_resp,
        }
        rows.append(row)
    return rows


def save_outputs(rows: List[Dict[str, Any]], out_base: str) -> None:
    pd, _ = safe_import_pandas_matplotlib()
    if not rows:
        print("No data to save.")
        return
    if pd is None:
        # Minimal CSV fallback without pandas
        csv_path = f"{out_base}.csv"
        keys = list(rows[0].keys())
        import csv

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved CSV: {csv_path}")
        print("Pandas not available; Excel export skipped.")
        return

    df = pd.DataFrame(rows)
    csv_path = f"{out_base}.csv"
    xlsx_path = f"{out_base}.xlsx"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    try:
        df.to_excel(xlsx_path, index=False)
        print(f"Saved Excel: {xlsx_path}")
    except Exception as exc:
        print(f"Excel export failed: {exc}", file=sys.stderr)
    print(f"Saved CSV: {csv_path}")


def analyze(rows: List[Dict[str, Any]], out_base: str) -> None:
    pd, plt = safe_import_pandas_matplotlib()
    if pd is None or plt is None:
        print("Analysis skipped (pandas/matplotlib not available).", file=sys.stderr)
        return
    if not rows:
        print("No data to analyze.")
        return

    df = pd.DataFrame(rows)

    def salary_midpoint(row: Dict[str, Any]) -> Optional[float]:
        lo = row.get("salary_from")
        hi = row.get("salary_to")
        if lo is not None and hi is not None:
            return (lo + hi) / 2.0
        return lo if lo is not None else hi

    df["salary_mid"] = df.apply(salary_midpoint, axis=1)
    currency_mode = (
        df["salary_currency"].dropna().mode().iat[0]
        if df["salary_currency"].dropna().size > 0
        else None
    )
    if currency_mode is not None:
        df_curr = df[df["salary_currency"] == currency_mode]
    else:
        df_curr = df

    # Plot histogram
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    df_curr["salary_mid"].dropna().astype(float).plot(kind="hist", bins=30, ax=ax1)
    ax1.set_title(f"Salary distribution ({currency_mode or 'mixed currencies'})")
    ax1.set_xlabel("Salary (mid)")
    ax1.set_ylabel("Count")
    fig1.tight_layout()
    salary_plot_path = f"{out_base}_salary_hist.png"
    fig1.savefig(salary_plot_path, dpi=150)
    plt.close(fig1)
    print(f"Saved salary histogram: {salary_plot_path}")

    # Top requirement keywords
    tokens: List[str] = []
    for txt in df["requirement"].dropna().astype(str).tolist():
        # Basic tokenization: words >= 3 letters/numbers
        for t in re.findall(r"[\p{L}\p{N}_\-\.]{3,}", txt, flags=re.UNICODE):
            tokens.append(t.lower())

    # Fallback for Python's re lacking \p{L} on some builds: split by non-word and filter
    if not tokens:
        for txt in df["requirement"].dropna().astype(str).tolist():
            for t in re.split(r"\W+", txt):
                if len(t) >= 3:
                    tokens.append(t.lower())

    stop = set(
        [
            "and",
            "the",
            "for",
            "with",
            "from",
            "that",
            "this",
            "или",
            "для",
            "и",
            "на",
            "в",
            "опыт",
            "работы",
        ]
    )
    tokens = [t for t in tokens if t not in stop]
    freq = collections.Counter(tokens).most_common(20)

    if freq:
        words, counts = zip(*freq)
        fig2, ax2 = plt.subplots(figsize=(9, 6))
        ax2.barh(words, counts)
        ax2.invert_yaxis()
        ax2.set_title("Top requirement keywords (top 20)")
        ax2.set_xlabel("Frequency")
        fig2.tight_layout()
        keywords_plot_path = f"{out_base}_keywords_top20.png"
        fig2.savefig(keywords_plot_path, dpi=150)
        plt.close(fig2)
        print(f"Saved requirement keywords chart: {keywords_plot_path}")
    else:
        print("No requirement keywords extracted.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch vacancies from hh.ru API, save, and analyze."
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Search query, e.g., 'Python разработчик'",
    )
    parser.add_argument(
        "--area",
        type=int,
        default=None,
        help="Area (region) ID, e.g., 1 for Moscow. Optional.",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=3,
        help="Number of pages to fetch (0-based pagination, per_page=100)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay (seconds) between HTTP requests (respectful crawling)",
    )
    parser.add_argument(
        "--out",
        default="vacancies",
        help="Output base file name without extension",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=100,
        help="Results per page (API max 100)",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run analysis and save plots after fetching",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        nargs="+",  # Поддержка нескольких компаний: --exclude "Компания X" "Яндекс"
        default=[],
        help="Exclude vacancies from specific companies (e.g., --exclude 'Aston' 'ИП')",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    print(
        f"Query='{args.query}', area={args.area}, pages={args.pages}, per_page={args.per_page}, delay={args.delay}s"
    )
    raw = fetch_vacancies(
        query=args.query,
        area=args.area,
        pages=args.pages,
        per_page=args.per_page,
        delay_seconds=args.delay,
    )
    print(f"Fetched {len(raw)} vacancies")

    rows = normalize_rows(raw)
    save_outputs(rows, args.out)

    if args.analyze:
        analyze(rows, args.out)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
