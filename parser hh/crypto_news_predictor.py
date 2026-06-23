from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests


def safe_imports():
    try:
        import pandas as pd  # type: ignore
    except Exception as exc:
        print(
            f"Error: pandas is required ({exc}). Install from requirements.txt.",
            file=sys.stderr,
        )
        raise

    try:
        import numpy as np  # type: ignore
    except Exception as exc:
        print(
            f"Error: numpy is required ({exc}). Install from requirements.txt.",
            file=sys.stderr,
        )
        raise

    try:
        import yfinance as yf  # type: ignore
    except Exception as exc:
        print(
            f"Error: yfinance is required ({exc}). Install from requirements.txt.",
            file=sys.stderr,
        )
        raise

    try:
        from sklearn.model_selection import TimeSeriesSplit  # type: ignore
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.metrics import accuracy_score  # type: ignore
    except Exception as exc:
        print(
            f"Error: scikit-learn is required ({exc}). Install from requirements.txt.",
            file=sys.stderr,
        )
        raise

    try:
        import nltk  # type: ignore
        from nltk.sentiment import SentimentIntensityAnalyzer  # type: ignore
    except Exception as exc:
        print(
            f"Error: nltk is required ({exc}). Install from requirements.txt.",
            file=sys.stderr,
        )
        raise

    try:
        import feedparser  # type: ignore
    except Exception as exc:
        print(
            f"Error: feedparser is required ({exc}). Install from requirements.txt.",
            file=sys.stderr,
        )
        raise

    return {
        "pd": pd,
        "np": np,
        "yf": yf,
        "TimeSeriesSplit": TimeSeriesSplit,
        "LogisticRegression": LogisticRegression,
        "accuracy_score": accuracy_score,
        "nltk": nltk,
        "SentimentIntensityAnalyzer": SentimentIntensityAnalyzer,
        "feedparser": feedparser,
    }


def ensure_vader(nltk_module: Any) -> None:
    try:
        nltk_module.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk_module.download("vader_lexicon")


@dataclass
class NewsItem:
    published_at: datetime
    title: str
    source: str


def parse_iso8601(dt: str) -> datetime:
    # Robust parsing for NewsAPI dates (already ISO8601) and RSS formats via feedparser
    try:
        return datetime.fromisoformat(dt.replace("Z", "+00:00")).astimezone(
            timezone.utc
        )
    except Exception:
        pass
    try:
        # Fallback: dateutil if available
        from dateutil import parser as du_parser  # type: ignore

        return du_parser.parse(dt).astimezone(timezone.utc)
    except Exception:
        # Last resort: current time
        return datetime.now(timezone.utc)


def fetch_news_newsapi(
    query: str,
    date_from: datetime,
    date_to: datetime,
    language: str = "en",
    page_size: int = 100,
    max_pages: int = 5,
) -> List[NewsItem]:
    api_key = os.environ.get("NEWSAPI_KEY")
    if not api_key:
        return []
    url = "https://newsapi.org/v2/everything"
    items: List[NewsItem] = []
    for page in range(1, max_pages + 1):
        params = {
            "q": query,
            "from": date_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "to": date_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "language": language,
            "pageSize": page_size,
            "page": page,
            "sortBy": "publishedAt",
        }
        headers = {"X-Api-Key": api_key}
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        if resp.status_code != 200:
            break
        data = resp.json()
        articles = data.get("articles", [])
        if not articles:
            break
        for a in articles:
            published = a.get("publishedAt")
            title = a.get("title") or ""
            source = ((a.get("source") or {}).get("name")) or "newsapi"
            if not published or not title:
                continue
            items.append(NewsItem(parse_iso8601(published), title, source))
        # Small delay to be gentle
        time.sleep(0.3)
    return items


def fetch_news_rss(queries: List[str], max_per_feed: int = 200) -> List[NewsItem]:
    # Common crypto news feeds
    feeds = [
        "https://www.coindesk.com/arc/outboundfeeds/rss/",
        "https://cointelegraph.com/rss",
        "https://news.google.com/rss/search?q=cryptocurrency&hl=en-US&gl=US&ceid=US:en",
        "https://news.google.com/rss/search?q=bitcoin&hl=en-US&gl=US&ceid=US:en",
    ]
    items: List[NewsItem] = []
    from time import mktime

    for url in feeds:
        try:
            d = safe_imports()["feedparser"].parse(url)
            for entry in d.entries[:max_per_feed]:
                title = getattr(entry, "title", "") or ""
                if not title:
                    continue
                lower = title.lower()
                if queries and not any(q.lower() in lower for q in queries):
                    continue
                # Try published_parsed -> datetime
                published_dt: Optional[datetime] = None
                if getattr(entry, "published_parsed", None):
                    published_dt = datetime.fromtimestamp(
                        mktime(entry.published_parsed), tz=timezone.utc
                    )
                elif getattr(entry, "published", None):
                    try:
                        published_dt = parse_iso8601(entry.published)
                    except Exception:
                        published_dt = None
                if not published_dt:
                    continue
                source = (
                    getattr(entry, "source", None)
                    or getattr(entry, "link", None)
                    or url
                ) or "rss"
                items.append(NewsItem(published_dt, title, str(source)))
        except Exception:
            continue
    # Sort by time ascending
    items.sort(key=lambda x: x.published_at)
    return items


def build_sentiment_series(news: List[NewsItem], tz: timezone) -> "pd.Series":
    libs = safe_imports()
    pd = libs["pd"]
    nltk = libs["nltk"]
    SentimentIntensityAnalyzer = libs["SentimentIntensityAnalyzer"]

    ensure_vader(nltk)
    sia = SentimentIntensityAnalyzer()

    if not news:
        return pd.Series(dtype=float)

    df = pd.DataFrame(
        {
            "published_at": [n.published_at.astimezone(tz) for n in news],
            "title": [n.title for n in news],
            "source": [n.source for n in news],
        }
    )
    df["sentiment"] = df["title"].astype(str).map(lambda t: sia.polarity_scores(t)["compound"])  # type: ignore
    # Aggregate per hour
    df.set_index("published_at", inplace=True)
    hourly = df["sentiment"].resample("1h").mean().fillna(0.0)
    return hourly


def download_price_series(
    ticker: str, start: datetime, end: datetime, interval: str = "1h"
) -> "pd.DataFrame":
    libs = safe_imports()
    yf = libs["yf"]
    pd = libs["pd"]
    # yfinance for intraday intervals has limitations (60 days max for 1h interval)
    # Convert timezone-aware datetimes to naive datetimes in UTC for yfinance
    start_naive = start.astimezone(timezone.utc).replace(tzinfo=None)
    end_naive = end.astimezone(timezone.utc).replace(tzinfo=None)

    days_diff = (end_naive - start_naive).days

    # For intraday intervals, yfinance requires date-only format (YYYY-MM-DD)
    # and has a 60-day limit for historical hourly data
    if interval in ["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"]:
        # Limit to 60 days for intraday intervals
        if days_diff > 60:
            # Adjust start date to 60 days before end
            start_naive = end_naive - timedelta(days=60)

        # Use date-only format (no time component) for intraday intervals
        start_str = start_naive.strftime("%Y-%m-%d")
        end_str = end_naive.strftime("%Y-%m-%d")

        try:
            df = yf.download(
                tickers=ticker,
                start=start_str,
                end=end_str,
                interval=interval,
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as exc:
            # Fallback: try using period parameter
            try:
                period_days = min(days_diff, 60)
                df = yf.download(
                    tickers=ticker,
                    period=f"{period_days}d",
                    interval=interval,
                    auto_adjust=True,
                    threads=True,
                    progress=False,
                )
                # Filter to requested range
                if not df.empty:
                    df = df.loc[df.index >= start_naive]
            except Exception:
                raise RuntimeError(
                    f"Failed to download price data for {ticker}: {exc}"
                ) from exc
    else:
        # For daily or longer intervals, use standard date format
        start_str = start_naive.strftime("%Y-%m-%d")
        end_str = end_naive.strftime("%Y-%m-%d")
        df = yf.download(
            tickers=ticker,
            start=start_str,
            end=end_str,
            interval=interval,
            auto_adjust=True,
            threads=True,
            progress=False,
        )

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise RuntimeError("Failed to download price data.")

    # Flatten MultiIndex columns if present (yfinance returns MultiIndex for single ticker)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)  # Remove ticker level, keep metric names

    # Ensure DateTimeIndex is timezone-aware (UTC) before filtering
    if df.index.tz is None:
        df.index = df.index.tz_localize(timezone.utc)
    else:
        df.index = df.index.tz_convert(timezone.utc)

    # Convert naive datetimes to timezone-aware for comparison
    start_aware = start_naive.replace(tzinfo=timezone.utc)
    end_aware = end_naive.replace(tzinfo=timezone.utc)

    # Filter to exact date range if needed
    if not df.empty and interval in [
        "1m",
        "2m",
        "5m",
        "15m",
        "30m",
        "60m",
        "90m",
        "1h",
    ]:
        df = df.loc[(df.index >= start_aware) & (df.index <= end_aware)]

    if df.empty:
        raise RuntimeError("No price data available for the specified date range.")

    return df


def prepare_ml_dataset(
    price: "pd.DataFrame", sentiment_hourly: "pd.Series"
) -> Tuple["pd.DataFrame", "pd.Series"]:
    libs = safe_imports()
    pd = libs["pd"]
    df = price.copy()
    df = df.rename(columns={"Close": "close"})
    # Compute forward return (next hour) and label up/down
    df["return"] = df["close"].pct_change()
    df["target_return_next"] = df["return"].shift(-1)
    df["target_up"] = (df["target_return_next"] > 0.0).astype(int)

    # Join sentiment aligned to same hourly index
    sent = sentiment_hourly.rename("sentiment").reindex(df.index).fillna(0.0)
    df["sentiment"] = sent
    # Simple technical features
    df["ret_1h"] = df["return"]
    df["ret_6h"] = df["close"].pct_change(6)
    df["ret_24h"] = df["close"].pct_change(24)
    df["sentiment_ma6"] = df["sentiment"].rolling(6).mean()
    df["sentiment_ma24"] = df["sentiment"].rolling(24).mean()

    df = df.dropna(subset=["target_up"]).copy()
    features = [
        "sentiment",
        "sentiment_ma6",
        "sentiment_ma24",
        "ret_1h",
        "ret_6h",
        "ret_24h",
    ]
    X = df[features].fillna(0.0)
    y = df["target_up"].astype(int)
    return X, y


def train_and_evaluate(X: "pd.DataFrame", y: "pd.Series") -> Tuple[Any, float]:
    libs = safe_imports()
    TimeSeriesSplit = libs["TimeSeriesSplit"]
    LogisticRegression = libs["LogisticRegression"]
    accuracy_score = libs["accuracy_score"]

    if X.empty or y.empty:
        raise RuntimeError("Empty dataset for training.")

    tscv = TimeSeriesSplit(n_splits=5)
    scores: List[float] = []
    model = LogisticRegression(max_iter=200, n_jobs=1)
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        scores.append(accuracy_score(y_test, pred))
    avg_acc = float(sum(scores) / len(scores)) if scores else 0.0
    # Refit on all data
    model.fit(X, y)
    return model, avg_acc


def predict_next_move(model: Any, X: "pd.DataFrame") -> Tuple[int, float]:
    # Use the latest feature row
    if X.empty:
        return 0, 0.5
    last = X.iloc[[-1]]
    proba = getattr(model, "predict_proba", None)
    if proba is not None:
        p = float(model.predict_proba(last)[0][1])
        return (1 if p >= 0.5 else 0), p
    pred = int(model.predict(last)[0])
    return pred, 0.5


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch historical crypto news (NewsAPI or RSS), compute sentiment, align with prices, "
            "train a model, and predict next hour up/down."
        )
    )
    parser.add_argument(
        "--ticker", default="BTC-USD", help="yfinance ticker, e.g., BTC-USD, ETH-USD"
    )
    parser.add_argument(
        "--query",
        default="bitcoin OR crypto",
        help="News query (NewsAPI) and RSS filter keywords",
    )
    parser.add_argument(
        "--from",
        dest="date_from",
        default=None,
        help="Start datetime (UTC), e.g., 2024-01-01T00:00:00",
    )
    parser.add_argument(
        "--to",
        dest="date_to",
        default=None,
        help="End datetime (UTC), e.g., 2024-02-01T00:00:00",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=24 * 30,
        help="If no dates given, backfill this many hours from now",
    )
    parser.add_argument("--language", default="en", help="News language for NewsAPI")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=5,
        help="Max NewsAPI pages (100 articles per page)",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    libs = safe_imports()
    pd = libs["pd"]

    args = parse_args(argv)

    now_utc = datetime.now(timezone.utc)
    if args.date_from or args.date_to:
        try:
            # Parse date_to first if provided, otherwise use current time
            if args.date_to:
                date_to = parse_iso8601(args.date_to)
            else:
                date_to = now_utc

            # Parse date_from if provided, otherwise calculate from date_to using --hours
            if args.date_from:
                date_from = parse_iso8601(args.date_from)
            else:
                date_from = date_to - timedelta(hours=max(24, args.hours))
        except Exception:
            print(
                "Invalid --from/--to format. Use ISO8601 like 2024-01-01T00:00:00",
                file=sys.stderr,
            )
            return 2
    else:
        date_to = now_utc
        date_from = now_utc - timedelta(hours=max(24, args.hours))

    if args.verbose:
        print(
            f"Fetching news for query='{args.query}' from {date_from} to {date_to} (UTC)"
        )

    # Try NewsAPI first, else fall back to RSS feeds
    news = fetch_news_newsapi(
        query=args.query,
        date_from=date_from,
        date_to=date_to,
        language=args.language,
        max_pages=max(1, args.max_pages),
    )
    if not news:
        if args.verbose:
            print("NEWSAPI_KEY not set or returned no data; falling back to RSS feeds.")
        news = fetch_news_rss(
            queries=[q.strip() for q in args.query.split(" ") if q.strip()]
        )

    if args.verbose:
        print(f"News items collected: {len(news)}")

    # Sentiment per hour (UTC)
    sentiment_hourly = build_sentiment_series(news, tz=timezone.utc)

    if args.verbose:
        print(f"Sentiment hourly points: {len(sentiment_hourly)}")

    # Price data
    # Check if period exceeds 60 days for hourly interval (yfinance limitation)
    days_diff = (date_to - date_from).days
    if days_diff > 60 and args.verbose:
        print(
            f"Warning: Hourly interval limited to 60 days by yfinance. "
            f"Using data from last 60 days only.",
            file=sys.stderr,
        )

    if args.verbose:
        print(f"Downloading price data for {args.ticker}...")
    try:
        price = download_price_series(
            args.ticker, start=date_from, end=date_to, interval="1h"
        )
    except Exception as exc:
        print(f"Failed to download price data: {exc}", file=sys.stderr)
        return 3

    # Dataset
    X, y = prepare_ml_dataset(price, sentiment_hourly)
    if X.empty or y.empty:
        print(
            "Not enough data to train. Try expanding --hours or ensure news fetched.",
            file=sys.stderr,
        )
        return 4

    # Train and evaluate
    model, cv_acc = train_and_evaluate(X, y)

    # Predict next hour move
    pred_label, pred_proba = predict_next_move(model, X)
    direction = "UP" if pred_label == 1 else "DOWN"

    # Output summary
    summary: Dict[str, Any] = {
        "ticker": args.ticker,
        "period_from": date_from.isoformat(),
        "period_to": date_to.isoformat(),
        "num_news": len(news),
        "cv_accuracy": round(cv_acc, 4),
        "latest_prediction": direction,
        "prob_up": round(pred_proba, 4),
    }

    # Pretty print
    print("Model evaluation and prediction:")
    for k, v in summary.items():
        print(f"- {k}: {v}")

    # Also save features snapshot for transparency
    try:
        snap = X.copy()
        snap["target_up"] = y
        out_path = f"features_{args.ticker.replace('-', '').lower()}.csv"
        snap.to_csv(out_path, index=True)
        if args.verbose:
            print(f"Saved feature snapshot to {out_path}")
    except Exception:
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
