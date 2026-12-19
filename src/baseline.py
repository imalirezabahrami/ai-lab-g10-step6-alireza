from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
REQUIRED_COLUMNS = ["user_id", "book_id", "rating"]


def load_ratings(file_path):
    if not file_path.exists():
        raise FileNotFoundError(
            f"فایل {file_path.name} پیدا نشد. ابتدا src/prepare_data.py را اجرا کنید."
        )

    data = pd.read_csv(file_path, usecols=REQUIRED_COLUMNS)
    if data.empty:
        raise ValueError(f"فایل {file_path.name} خالی است.")

    data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
    data = data.dropna(subset=["rating"])
    data = data[data["rating"].between(1, 5)]

    if data.empty:
        raise ValueError(f"در فایل {file_path.name} امتیاز معتبر پیدا نشد.")

    return data


def main():
    train = load_ratings(PROCESSED_DIR / "ratings_train.csv")
    test = load_ratings(PROCESSED_DIR / "ratings_test.csv")

    X_train = train[["user_id", "book_id"]]
    y_train = train["rating"]
    X_test = test[["user_id", "book_id"]]
    y_test = test["rating"]

    model = DummyRegressor(strategy="mean")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    baseline_rating = float(model.constant_.ravel()[0])

    result = pd.DataFrame([{
        "model": "DummyRegressor (mean)",
        "train_rows": len(train),
        "test_rows": len(test),
        "train_mean_rating": baseline_rating,
        "test_mse": mse
    }])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = REPORTS_DIR / "step4_baseline_results.csv"
    result.to_csv(result_path, index=False)

    print("نتیجه ارزیابی مدل پایه")
    print(f"تعداد ردیف‌های آموزش: {len(train):,}")
    print(f"تعداد ردیف‌های آزمون: {len(test):,}")
    print(f"میانگین امتیاز در داده آموزش: {baseline_rating:.4f}")
    print(f"MSE روی داده آزمون: {mse:.4f}")
    print(f"فایل نتایج ذخیره شد: {result_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
