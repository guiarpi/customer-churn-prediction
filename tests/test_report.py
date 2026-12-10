"""Generated documents: formatting, claims and drift from results/summary.json."""
import pytest

from churn import config, report, results


def test_formatters():
    assert report.money(30825.48) == "$30.8k"
    assert report.money(-168798.4) == "−$168.8k"
    assert report.money(4139434.7) == "$4.14M"
    assert report.money(60) == "$60"
    assert report.dollars(1069.6) == "$1,070"
    assert report.pct(0.185642, 1) == "18.6%"
    assert report.pct(-0.54) == "−54%"
    assert report.num(5174) == "5,174"
    assert report.num(0.83985, 3) == "0.840"
    assert report.times(2.894) == "2.9x"
    with pytest.raises(ValueError):
        report.money(float("nan"))


def test_missing_value_fails_the_render():
    with pytest.raises(Exception):
        report.render_docs({"eda": {}})


@pytest.mark.skipif(not config.SUMMARY_FILE.exists(), reason="no results yet")
def test_claims_hold_for_committed_results():
    assert report.claim_checks(results.load()) == []


@pytest.mark.skipif(not config.SUMMARY_FILE.exists(), reason="no results yet")
def test_committed_documents_match_results():
    stale = report.stale_docs(report.render_docs())
    assert not stale, "run `python build_docs.py`:\n" + "\n".join(stale.values())[:3000]


def test_a_changed_verdict_is_caught():
    s = results.load()
    s["models"]["bootstrap"]["random_forest"]["diff_vs_logistic"]["lo"] = 100.0   # RF now clearly better
    assert "trees and logistic regression tie in money (bootstrap intervals span zero)" in report.claim_checks(s)


@pytest.mark.skipif(not (config.PROCESSED_DIR / "survival_active.parquet").exists(),
                    reason="needs data/processed/ from the notebooks")
def test_committed_dashboard_matches_a_fresh_build():
    import build_dashboard

    assert (config.ROOT / "docs" / "index.html").read_text() == build_dashboard.render(), \
        "run `python build_dashboard.py`"
