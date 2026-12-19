import numpy as np


def _to_arrays(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape:
        raise ValueError("تعداد امتیازهای واقعی و پیش‌بینی‌شده برابر نیست.")
    if actual.size == 0:
        raise ValueError("برای محاسبه خطا حداقل یک امتیاز لازم است.")
    return actual, predicted


def rmse(actual, predicted):
    actual, predicted = _to_arrays(actual, predicted)
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def mae(actual, predicted):
    actual, predicted = _to_arrays(actual, predicted)
    return float(np.mean(np.abs(predicted - actual)))


def _check_k(k):
    if k <= 0:
        raise ValueError("مقدار k باید بزرگ‌تر از صفر باشد.")


def precision_at_k(recommended, relevant, k=5):
    _check_k(k)
    top = list(recommended)[:k]
    hits = len(set(top) & set(relevant))
    return hits / k


def recall_at_k(recommended, relevant, k=5):
    _check_k(k)
    relevant = set(relevant)
    if not relevant:
        raise ValueError("برای محاسبه Recall باید حداقل یک کتاب مورد علاقه وجود داشته باشد.")
    top = list(recommended)[:k]
    hits = len(set(top) & relevant)
    return hits / len(relevant)


def mean_precision_recall(recommendations, relevant_by_user, k=5):
    precisions = []
    recalls = []
    for user_id, relevant in relevant_by_user.items():
        if not relevant:
            continue
        recommended = recommendations.get(user_id, [])
        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
    if not precisions:
        raise ValueError("هیچ کاربری با کتاب مورد علاقه برای ارزیابی وجود ندارد.")
    return float(np.mean(precisions)), float(np.mean(recalls))


def catalog_coverage(recommendations, catalog_size, k=5):
    _check_k(k)
    if catalog_size <= 0:
        raise ValueError("تعداد کتاب‌های فهرست باید بزرگ‌تر از صفر باشد.")
    distinct = set()
    for recommended in recommendations.values():
        distinct.update(list(recommended)[:k])
    return len(distinct) / catalog_size
