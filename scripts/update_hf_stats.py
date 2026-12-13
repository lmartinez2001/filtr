"""Track daily all-time Hugging Face downloads for LouisM2001/donut and plot their evolution."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

DEFAULT_REPO_ID = "LouisM2001/donut"
DEFAULT_CSV_PATH = Path("stats/donut_downloads.csv")
DEFAULT_CHART_PATH = Path("stats/donut_downloads_chart.png")
CSV_FIELDNAMES = ("date", "downloads_all_time")


def fetch_downloads_all_time(repo_id: str = DEFAULT_REPO_ID) -> int:
    """Query Hugging Face Hub for the dataset's cumulative all-time download count."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo_id, expand=["downloadsAllTime"])
    downloads = getattr(info, "downloads_all_time", None)
    if not isinstance(downloads, int) or downloads < 0:
        raise RuntimeError(
            f"Unexpected downloads_all_time value for '{repo_id}': {downloads!r}"
        )
    return downloads


def _parse_iso_date(date_str: str) -> datetime:
    return datetime.strptime(date_str, "%Y-%m-%d")


def load_history(csv_path: Path) -> Dict[str, int]:
    """Load existing daily download records keyed by ISO date (YYYY-MM-DD)."""
    history: Dict[str, int] = {}
    if not csv_path.exists():
        return history

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_date = (row.get("date") or "").strip()
            raw_count = (row.get("downloads_all_time") or "").strip()
            if not raw_date or not raw_count:
                continue
            _parse_iso_date(raw_date)
            count = int(raw_count)
            if count < 0:
                raise ValueError(f"Negative download count for {raw_date}: {count}")
            history[raw_date] = count
    return history


def update_history(csv_path: Path, date_str: str, downloads: int) -> List[Tuple[str, int]]:
    """Upsert today's download count without daily duplicates and write sorted CSV."""
    _parse_iso_date(date_str)
    if downloads < 0:
        raise ValueError(f"downloads must be non-negative, got {downloads}.")

    history = load_history(csv_path)
    history[date_str] = int(downloads)
    records = sorted(history.items(), key=lambda item: item[0])

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_FIELDNAMES)
        writer.writerows(records)
    return records


def render_chart(
    records: Sequence[Tuple[str, int]],
    chart_path: Path,
    dataset_id: str = DEFAULT_REPO_ID,
) -> None:
    """Render a clean cumulative download evolution chart to PNG."""
    if not records:
        raise ValueError("Cannot render download chart from empty history.")

    dates = [_parse_iso_date(date_str) for date_str, _ in records]
    counts = [count for _, count in records]

    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    accent = "#2563eb"
    if len(dates) == 1:
        ax.plot(dates, counts, marker="o", markersize=8, color=accent, zorder=3)
        ax.set_xlim(dates[0] - timedelta(days=1), dates[0] + timedelta(days=1))
        y_val = counts[0]
        pad = max(int(y_val * 0.08), 10)
        ax.set_ylim(max(0, y_val - pad), y_val + pad)
    else:
        marker = "o" if len(dates) <= 35 else None
        ax.plot(
            dates,
            counts,
            color=accent,
            linewidth=2.2,
            marker=marker,
            markersize=4.5,
            zorder=3,
        )
        y_min = min(counts)
        y_max = max(counts)
        span = max(y_max - y_min, max(int(y_max * 0.05), 10))
        y_bottom = max(0, y_min - 0.15 * span)
        ax.set_ylim(y_bottom, y_max + 0.18 * span)
        ax.fill_between(dates, y_bottom, counts, color=accent, alpha=0.10, zorder=2)

    latest_date, latest_count = dates[-1], counts[-1]
    if len(dates) > 1:
        ax.plot([latest_date], [latest_count], marker="o", markersize=5.5, color=accent, zorder=4)
    ax.annotate(
        f"{latest_count:,}",
        xy=(latest_date, latest_count),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center" if len(dates) == 1 else "right",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eff6ff", "edgecolor": "#bfdbfe"},
    )

    ax.set_title(
        f"Hugging Face All-Time Downloads — {dataset_id}",
        fontsize=11.5,
        fontweight="bold",
        color="#111827",
        pad=12,
    )
    ax.set_ylabel("All-Time Downloads", fontsize=9.5, color="#374151")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(val):,}"))

    if len(dates) <= 7:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    else:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(colors="#4b5563", labelsize=8.8)

    ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#e5e7eb", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")

    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch Hugging Face all-time dataset downloads, update CSV history, and plot chart."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repo ID.")
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV_PATH, help="Output CSV history path.")
    parser.add_argument("--chart-path", type=Path, default=DEFAULT_CHART_PATH, help="Output PNG chart path.")
    parser.add_argument(
        "--date",
        default=None,
        help="Override record date (YYYY-MM-DD, defaults to current UTC date).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    date_str = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    downloads = fetch_downloads_all_time(args.repo_id)
    records = update_history(args.csv_path, date_str, downloads)
    render_chart(records, args.chart_path, dataset_id=args.repo_id)
    unit = "day" if len(records) == 1 else "days"
    print(f"Recorded {date_str}: {downloads:,} all-time downloads ({len(records)} {unit} tracked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
