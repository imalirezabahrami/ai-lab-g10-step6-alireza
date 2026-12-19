from pathlib import Path
import time
import numpy as np
import pandas as pd
from recommender import UserBasedRecommender
from run_step5 import load_ratings
from metrics import rmse, mae, mean_precision_recall, catalog_coverage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
SEEDS = [42, 43, 44, 45, 46]
MAX_USERS = 2500
MIN_TRAIN_RATINGS = 10
N_NEIGHBORS = 5
TOP_K = 5
LIKE_THRESHOLD = 4
RANK_USERS = 300
DIAGNOSTIC_MIN_RATINGS = 50
DIAGNOSTIC_NAME = "User-based collaborative filtering (books with 50+ ratings)"
CHUNK_SIZE = 2000


def select_users(train, test, seed):
    train_counts = train.groupby("user_id").size()
    test_users = set(test["user_id"].unique())
    eligible = train_counts[train_counts >= MIN_TRAIN_RATINGS].index
    eligible = np.array([user_id for user_id in eligible if user_id in test_users])

    if len(eligible) < 2:
        raise ValueError("تعداد کاربران دارای امتیاز کافی برای ارزیابی کم است.")

    sample_size = min(MAX_USERS, len(eligible))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(eligible, size=sample_size, replace=False))


def build_dense_arrays(recommender):
    book_position = {book_id: index for index, book_id in enumerate(recommender.book_ids)}
    shape = (len(recommender.book_ids), len(recommender.user_ids))
    rated = np.zeros(shape, dtype=bool)
    deviation = np.zeros(shape, dtype=np.float32)
    for book_id, (user_positions, ratings) in recommender.ratings_by_book.items():
        row = book_position[book_id]
        rated[row, user_positions] = True
        deviation[row, user_positions] = ratings - recommender.user_means[user_positions]
    return rated, deviation, book_position


def score_all_books(recommender, rated, deviation, fallback, user_id):
    user_position = recommender.user_index[user_id]
    similarity = recommender.similarity[user_position]
    user_count = similarity.shape[0]
    k = min(N_NEIGHBORS, user_count - 1)
    scores = np.empty(rated.shape[0], dtype=np.float64)

    for start in range(0, rated.shape[0], CHUNK_SIZE):
        stop = start + CHUNK_SIZE
        candidates = np.where(rated[start:stop], similarity[None, :], -np.inf).astype(np.float32)
        candidates[:, user_position] = -np.inf
        chosen = np.argpartition(candidates, user_count - k, axis=1)[:, user_count - k:]
        weights = np.take_along_axis(candidates, chosen, axis=1)
        weights = np.where(np.isfinite(weights), weights, 0.0)
        deviations = np.take_along_axis(deviation[start:stop], chosen, axis=1)
        weight_sum = np.abs(weights).sum(axis=1)
        numerator = (weights * deviations).sum(axis=1)
        usable = weight_sum > 1e-12
        safe_sum = np.where(usable, weight_sum, 1.0)
        raw = recommender.user_means[user_position] + numerator / safe_sum
        scores[start:stop] = np.where(usable, raw, fallback[start:stop])
    return scores


def top_books(scores, blocked, book_ids, k):
    masked = np.where(blocked, -np.inf, scores)
    best = np.argpartition(masked, len(masked) - k)[-k:]
    best = best[np.argsort(masked[best])[::-1]]
    return [int(book_ids[index]) for index in best]


def run_once(train, test, seed):
    started = time.time()
    selected_users = select_users(train, test, seed)
    train_sample = train[train["user_id"].isin(selected_users)].copy()
    test_sample = test[test["user_id"].isin(selected_users)].copy()

    recommender = UserBasedRecommender(n_neighbors=N_NEIGHBORS)
    recommender.fit(train_sample, selected_users)

    actual = test_sample["rating"].to_numpy(dtype=np.float64)
    global_prediction = np.full(len(test_sample), recommender.global_mean)
    book_prediction = np.array([
        recommender.book_means.get(int(book_id), recommender.global_mean)
        for book_id in test_sample["book_id"]
    ])
    collaborative_prediction = np.array([
        recommender.predict(user_id, book_id)
        for user_id, book_id in test_sample[["user_id", "book_id"]].itertuples(index=False, name=None)
    ])

    rows = []
    for name, prediction in [
        ("Global mean", global_prediction),
        ("Book mean", book_prediction),
        ("User-based collaborative filtering", collaborative_prediction),
    ]:
        rows.append({
            "seed": seed,
            "model": name,
            "rmse": rmse(actual, prediction),
            "mae": mae(actual, prediction),
            "precision_at_5": np.nan,
            "recall_at_5": np.nan,
            "coverage_at_5": np.nan,
            "avg_recommended_book_ratings": np.nan,
            "users": len(selected_users),
            "test_rows": len(test_sample),
            "ranked_users": 0
        })

    book_ids = np.array(recommender.book_ids)
    catalog = set(recommender.book_ids)
    liked = test_sample[
        (test_sample["rating"] >= LIKE_THRESHOLD) & test_sample["book_id"].isin(catalog)
    ]
    relevant_all = {
        int(user_id): set(group["book_id"].astype(int))
        for user_id, group in liked.groupby("user_id")
    }
    rng = np.random.default_rng(seed)
    ranked_users = np.sort(rng.choice(
        np.array(sorted(relevant_all)),
        size=min(RANK_USERS, len(relevant_all)),
        replace=False
    ))
    relevant_by_user = {int(user_id): relevant_all[int(user_id)] for user_id in ranked_users}

    rated, deviation, book_position = build_dense_arrays(recommender)
    popularity = np.array([len(recommender.ratings_by_book[int(book_id)][0]) for book_id in book_ids], dtype=np.float64)
    book_mean_scores = np.array([recommender.book_means[int(book_id)] for book_id in book_ids], dtype=np.float64)

    recommendations = {
        "Random": {},
        "Popularity": {},
        "User-based collaborative filtering": {},
        DIAGNOSTIC_NAME: {}
    }
    for user_id in ranked_users:
        user_id = int(user_id)
        blocked = np.zeros(len(book_ids), dtype=bool)
        for seen_book in recommender.seen_books[user_id]:
            blocked[book_position[seen_book]] = True

        random_scores = rng.random(len(book_ids))
        recommendations["Random"][user_id] = top_books(random_scores, blocked, book_ids, TOP_K)
        recommendations["Popularity"][user_id] = top_books(popularity + rng.random(len(book_ids)) * 1e-3, blocked, book_ids, TOP_K)
        scores = score_all_books(recommender, rated, deviation, book_mean_scores, user_id)
        recommendations["User-based collaborative filtering"][user_id] = top_books(scores, blocked, book_ids, TOP_K)
        frequent_scores = np.where(popularity >= DIAGNOSTIC_MIN_RATINGS, scores, -np.inf)
        recommendations[DIAGNOSTIC_NAME][user_id] = top_books(frequent_scores, blocked, book_ids, TOP_K)

    for name, recommended in recommendations.items():
        precision, recall = mean_precision_recall(recommended, relevant_by_user, TOP_K)
        recommended_counts = [
            popularity[book_position[book_id]]
            for books in recommended.values()
            for book_id in books
        ]
        rows.append({
            "seed": seed,
            "model": name,
            "rmse": np.nan,
            "mae": np.nan,
            "precision_at_5": precision,
            "recall_at_5": recall,
            "coverage_at_5": catalog_coverage(recommended, len(book_ids), TOP_K),
            "avg_recommended_book_ratings": float(np.mean(recommended_counts)),
            "users": len(selected_users),
            "test_rows": len(test_sample),
            "ranked_users": len(ranked_users)
        })

    print(f"بذر {seed}: {time.time() - started:.0f} ثانیه")
    return rows


def save_results(rows):
    runs = pd.DataFrame(rows)
    metric_columns = ["rmse", "mae", "precision_at_5", "recall_at_5", "coverage_at_5", "avg_recommended_book_ratings"]
    summary = runs.groupby("model", sort=False)[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary = summary.reset_index()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(REPORTS_DIR / "step6_runs.csv", index=False)
    summary.to_csv(REPORTS_DIR / "step6_summary.csv", index=False)

    print("نتیجه هر اجرا")
    print(runs.round(4).to_string(index=False))
    print("میانگین و انحراف معیار اجراها")
    print(summary.round(4).to_string(index=False))
    print("فایل‌های خروجی در پوشه reports ذخیره شدند.")


def main():
    train = load_ratings(PROCESSED_DIR / "ratings_train.csv")
    test = load_ratings(PROCESSED_DIR / "ratings_test.csv")

    rows = []
    for seed in SEEDS:
        rows.extend(run_once(train, test, seed))
    save_results(rows)


if __name__ == "__main__":
    main()
