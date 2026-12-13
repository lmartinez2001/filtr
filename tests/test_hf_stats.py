import pytest

from scripts.update_hf_stats import load_history, render_chart, update_history


def test_update_history_deduplicates_same_day_and_sorts_chronologically(tmp_path):
    csv_path = tmp_path / "donut_downloads.csv"

    update_history(csv_path, "2026-12-13", 100200)
    update_history(csv_path, "2026-12-11", 99800)
    records = update_history(csv_path, "2026-12-13", 100246)

    assert records == [("2026-12-11", 99800), ("2026-12-13", 100246)]
    assert load_history(csv_path) == {"2026-12-11": 99800, "2026-12-13": 100246}


def test_update_history_rejects_invalid_inputs_at_boundary(tmp_path):
    csv_path = tmp_path / "donut_downloads.csv"
    with pytest.raises(ValueError, match="non-negative"):
        update_history(csv_path, "2026-12-13", -1)
    with pytest.raises(ValueError):
        update_history(csv_path, "13-12-2026", 10)


def test_render_chart_handles_single_and_multiple_days(tmp_path):
    single_chart = tmp_path / "single.png"
    render_chart([("2026-12-13", 100246)], single_chart)
    assert single_chart.exists() and single_chart.stat().st_size > 1000

    multi_chart = tmp_path / "multi.png"
    render_chart(
        [("2026-12-11", 99800), ("2026-12-12", 100050), ("2026-12-13", 100246)],
        multi_chart,
    )
    assert multi_chart.exists() and multi_chart.stat().st_size > 1000

    with pytest.raises(ValueError, match="empty"):
        render_chart([], tmp_path / "empty.png")
