import copy

from ci.compare_summary import compare

BASE = {"logistic": {"test_saving": 53168.99, "threshold": 0.25, "dropped": ["a", "b"]},
        "models": {"by_model": {"random_forest": {"saving": 51849.26, "n_targeted": 676}}}}


def test_identical_and_float_noise_pass():
    fresh = copy.deepcopy(BASE)
    fresh["logistic"]["test_saving"] += 1e-3
    assert compare(BASE, fresh) == []


def test_deterministic_section_must_match():
    fresh = copy.deepcopy(BASE)
    fresh["logistic"]["test_saving"] += 50
    assert len(compare(BASE, fresh)) == 1


def test_tree_models_get_a_tolerance_but_not_unlimited():
    fresh = copy.deepcopy(BASE)
    fresh["models"]["by_model"]["random_forest"]["saving"] -= 350       # seen across machines
    fresh["models"]["by_model"]["random_forest"]["n_targeted"] = 680
    assert compare(BASE, fresh) == []
    fresh["models"]["by_model"]["random_forest"]["saving"] *= 0.8
    assert len(compare(BASE, fresh)) == 1


def test_missing_new_and_non_numeric_changes_fail():
    fresh = copy.deepcopy(BASE)
    del fresh["logistic"]["threshold"]
    fresh["logistic"]["extra"] = 1
    fresh["logistic"]["dropped"] = ["a", "c"]
    assert len(compare(BASE, fresh)) == 3
