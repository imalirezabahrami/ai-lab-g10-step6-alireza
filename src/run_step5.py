from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error
from recommender import UserBasedRecommender

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42
MAX_USERS = 2500
MIN_TRAIN_RATINGS = 10
N_NEIGHBORS = 5


def load_ratings(file_path):
    if not file_path.exists():
        raise FileNotFoundError(
            f"فایل {file_path.name} پیدا نشد. ابتدا src/prepare_data.py را اجرا کنید."
        )

    data = pd.read_csv(file_path, usecols=["user_id", "book_id", "rating"])
    for column in ["user_id", "book_id", "rating"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["user_id", "book_id", "rating"])
    data = data[data["rating"].between(1, 5)].copy()
    data["user_id"] = data["user_id"].astype("int64")
    data["book_id"] = data["book_id"].astype("int64")
    return data.drop_duplicates(["user_id", "book_id"], keep="first")


def select_users(train, test):
    train_counts = train.groupby("user_id").size()
    test_users = set(test["user_id"].unique())
    eligible = train_counts[train_counts >= MIN_TRAIN_RATINGS].index
    eligible = np.array([user_id for user_id in eligible if user_id in test_users])

    if len(eligible) < 2:
        raise ValueError("تعداد کاربران دارای امتیاز کافی برای ارزیابی کم است.")

    sample_size = min(MAX_USERS, len(eligible))
    rng = np.random.default_rng(RANDOM_STATE)
    selected = np.sort(rng.choice(eligible, size=sample_size, replace=False))
    return selected


def write_report(results, sample_users, train_rows, test_rows, coverage):
    baseline = results.loc[results["model"] == "DummyRegressor (mean)"].iloc[0]
    collaborative = results.loc[results["model"] == "User-based collaborative filtering"].iloc[0]
    difference = (baseline["rmse"] - collaborative["rmse"]) / baseline["rmse"] * 100

    if difference == 0:
        conclusion = "خطای دو مدل برابر بود."
    else:
        direction = "کمتر" if difference > 0 else "بیشتر"
        conclusion = f"RMSE فیلتر مشارکتی در این نمونه {abs(difference):.2f} درصد از مدل پایه {direction} بود."

    report = f'''# گزارش گام پنجم | ارزیابی فیلتر مشارکتی

علیرضا بهرامی | گروه ۱۰

## انتخاب کاربران

برای محدود کردن حجم ماتریس شباهت، از بین کاربرانی که دست‌کم {MIN_TRAIN_RATINGS} امتیاز آموزشی و یک امتیاز آزمون داشتند، {sample_users:,} نفر با بذر تصادفی {RANDOM_STATE} انتخاب شدند. هر دو مدل روی همان {train_rows:,} امتیاز آموزشی و {test_rows:,} امتیاز آزمون مقایسه شدند. مدل پایه در این مرحله میانگین امتیازهای آموزشی همین نمونه را به کار می‌برد.

## روش پیش‌بینی

۱. از هر امتیاز آموزشی، میانگین امتیازهای همان کاربر کم می‌شود. برای مثال، امتیاز ۴ برای کاربری با میانگین ۳ به مقدار ۱ تبدیل می‌شود.

۲. شباهت کسینوسی بین کاربران با این مقادیر محاسبه می‌شود. از میان سایر کاربرانی که به کتاب مورد نظر امتیاز داده‌اند، حداکثر {N_NEIGHBORS} نفر با بیشترین شباهت انتخاب می‌شوند.

۳. اختلاف امتیاز هر همسایه با میانگین خودش در ضریب شباهت ضرب می‌شود. مجموع حاصل‌ضرب‌ها بر مجموع قدرمطلق ضرایب تقسیم و به میانگین کاربر هدف اضافه می‌شود. امتیاز نهایی به بازه ۱ تا ۵ محدود می‌شود.

۴. اگر پیش‌بینی با کمک همسایه‌ها ممکن نباشد، مدل از میانگین امتیاز کتاب و در صورت نبود آن از میانگین کل نمونه آموزشی استفاده می‌کند.

## نتایج آزمون

| روش | MSE | RMSE |
|---|---:|---:|
| مدل پایه | {baseline['mse']:.4f} | {baseline['rmse']:.4f} |
| فیلتر مشارکتی | {collaborative['mse']:.4f} | {collaborative['rmse']:.4f} |

در {coverage:.2%} موارد آزمون، مدل از امتیاز همسایه‌ها استفاده کرد. {conclusion}

این مقایسه فقط خطای پیش‌بینی امتیاز را می‌سنجد. معیارهای `Precision@5` و `Recall@5` برای سنجش کیفیت پنج پیشنهاد اول هنوز محاسبه نشده‌اند.
'''
    (REPORTS_DIR / "step5_report.md").write_text(report, encoding="utf-8")


def main():
    train = load_ratings(PROCESSED_DIR / "ratings_train.csv")
    test = load_ratings(PROCESSED_DIR / "ratings_test.csv")
    selected_users = select_users(train, test)
    train_sample = train[train["user_id"].isin(selected_users)].copy()
    test_sample = test[test["user_id"].isin(selected_users)].copy()

    recommender = UserBasedRecommender(n_neighbors=N_NEIGHBORS)
    recommender.fit(train_sample, selected_users)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(train_sample[["user_id", "book_id"]], train_sample["rating"])
    baseline_predictions = baseline.predict(test_sample[["user_id", "book_id"]])

    collaborative_results = [
        recommender.predict_with_details(user_id, book_id)
        for user_id, book_id in test_sample[["user_id", "book_id"]].itertuples(index=False, name=None)
    ]
    collaborative_predictions = np.array([item[0] for item in collaborative_results])
    neighbor_counts = np.array([item[1] for item in collaborative_results])
    actual = test_sample["rating"].to_numpy(dtype=np.float64)

    baseline_mse = mean_squared_error(actual, baseline_predictions)
    collaborative_mse = mean_squared_error(actual, collaborative_predictions)
    results = pd.DataFrame([
        {
            "model": "DummyRegressor (mean)",
            "users": len(selected_users),
            "train_rows": len(train_sample),
            "test_rows": len(test_sample),
            "k": 0,
            "mse": baseline_mse,
            "rmse": np.sqrt(baseline_mse)
        },
        {
            "model": "User-based collaborative filtering",
            "users": len(selected_users),
            "train_rows": len(train_sample),
            "test_rows": len(test_sample),
            "k": N_NEIGHBORS,
            "mse": collaborative_mse,
            "rmse": np.sqrt(collaborative_mse)
        }
    ])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "step5_results.csv", index=False)

    books_path = RAW_DIR / "books.csv"
    if books_path.exists():
        books = pd.read_csv(books_path, usecols=["book_id", "title", "authors"])
        books = books.drop_duplicates("book_id")
        candidate_books = recommender.book_ids
    else:
        books = pd.DataFrame({"book_id": recommender.book_ids})
        books["title"] = books["book_id"].astype(str)
        books["authors"] = ""
        candidate_books = recommender.book_ids

    example_user = int(selected_users[0])
    recommendations = recommender.recommend(example_user, candidate_books, n=10)
    recommendation_frame = pd.DataFrame(
        recommendations,
        columns=["book_id", "predicted_rating"]
    )
    recommendation_frame.insert(0, "user_id", example_user)
    recommendation_frame = recommendation_frame.merge(books, on="book_id", how="left")
    recommendation_frame.to_csv(
        REPORTS_DIR / "step5_recommendations.csv",
        index=False
    )

    coverage = float(np.mean(neighbor_counts > 0))
    write_report(
        results,
        len(selected_users),
        len(train_sample),
        len(test_sample),
        coverage
    )

    print("ارزیابی گام پنجم انجام شد.")
    print(results.round(4).to_string(index=False))
    print(f"پوشش پیش‌بینی با همسایه: {coverage:.2%}")
    print(f"کاربر نمونه برای پیشنهاد: {example_user}")
    print(recommendation_frame.to_string(index=False))
    print("فایل‌های خروجی در پوشه reports ذخیره شدند.")


if __name__ == "__main__":
    main()
