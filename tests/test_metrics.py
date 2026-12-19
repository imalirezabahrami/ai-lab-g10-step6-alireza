import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from metrics import rmse, mae, precision_at_k, recall_at_k, mean_precision_recall, catalog_coverage


def test_rating_errors():
    actual = [4, 3, 5, 2]
    predicted = [5, 3, 3, 2]
    assert abs(mae(actual, predicted) - 0.75) < 1e-12
    assert abs(rmse(actual, predicted) - np.sqrt(5 / 4)) < 1e-12


def test_perfect_prediction():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0
    assert mae([1, 2, 3], [1, 2, 3]) == 0


def test_precision_and_recall():
    recommended = [10, 20, 30, 40, 50, 60]
    relevant = {20, 50, 60, 70}
    assert abs(precision_at_k(recommended, relevant, 5) - 2 / 5) < 1e-12
    assert abs(recall_at_k(recommended, relevant, 5) - 2 / 4) < 1e-12
    assert precision_at_k([1, 2, 3, 4, 5], {9}, 5) == 0


def test_short_recommendation_list():
    assert abs(precision_at_k([1, 2], {1, 2}, 5) - 2 / 5) < 1e-12
    assert abs(recall_at_k([1, 2], {1, 2}, 5) - 1) < 1e-12


def test_mean_over_users():
    recommendations = {1: [1, 2, 3, 4, 5], 2: [6, 7, 8, 9, 10]}
    relevant = {1: {1, 2, 99, 98}, 2: {6}, 3: set()}
    precision, recall = mean_precision_recall(recommendations, relevant, 5)
    assert abs(precision - (2 / 5 + 1 / 5) / 2) < 1e-12
    assert abs(recall - (2 / 4 + 1 / 1) / 2) < 1e-12


def test_coverage():
    recommendations = {1: [1, 2, 3, 4, 5], 2: [1, 2, 3, 4, 6]}
    assert abs(catalog_coverage(recommendations, 12, 5) - 6 / 12) < 1e-12


def test_invalid_input():
    for bad_call in (lambda: rmse([1, 2], [1]), lambda: recall_at_k([1], set(), 5), lambda: precision_at_k([1], {1}, 0)):
        try:
            bad_call()
        except ValueError:
            continue
        raise AssertionError("خطای ValueError انتظار می‌رفت")


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"همه {len(tests)} آزمون با موفقیت گذشتند.")
