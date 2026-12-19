from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_STATE = 42


def check_columns(data, required, file_name):
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            f"ستون‌های لازم در فایل {file_name} پیدا نشدند: {', '.join(missing)}"
        )


def clean_books():
    file_path = RAW_DIR / "books.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            "فایل books.csv در پوشه data/raw پیدا نشد."
        )

    books = pd.read_csv(file_path, low_memory=False)
    check_columns(books, ["book_id", "title"], "books.csv")

    books["book_id"] = pd.to_numeric(books["book_id"], errors="coerce")
    books = books.dropna(subset=["book_id"]).copy()
    books["book_id"] = books["book_id"].astype("int64")
    books = books.drop_duplicates(subset=["book_id"], keep="first")

    if "original_title" in books.columns:
        original_title = books["original_title"].astype("string").str.strip()
    else:
        original_title = pd.Series(pd.NA, index=books.index, dtype="string")

    books["title"] = books["title"].astype("string").str.strip()
    books["title"] = books["title"].replace("", pd.NA)
    books["title"] = books["title"].fillna(original_title)
    books["title"] = books["title"].fillna("عنوان نامشخص")

    if "authors" in books.columns:
        books["authors"] = books["authors"].astype("string").str.strip()
        books["authors"] = books["authors"].replace("", pd.NA)
        books["authors"] = books["authors"].fillna("نویسنده نامشخص")

    for column in ["average_rating", "original_publication_year"]:
        if column in books.columns:
            books[column] = pd.to_numeric(books[column], errors="coerce")

    return books.reset_index(drop=True)


def clean_ratings(books):
    file_path = RAW_DIR / "ratings.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            "فایل ratings.csv در پوشه data/raw پیدا نشد."
        )

    ratings = pd.read_csv(file_path, low_memory=False)
    check_columns(ratings, ["user_id", "book_id", "rating"], "ratings.csv")

    original_count = len(ratings)

    for column in ["user_id", "book_id", "rating"]:
        ratings[column] = pd.to_numeric(ratings[column], errors="coerce")

    ratings = ratings.dropna(subset=["user_id", "book_id", "rating"]).copy()
    ratings = ratings[
        ratings["rating"].between(1, 5)
    ].copy()
    invalid_count = original_count - len(ratings)

    ratings["user_id"] = ratings["user_id"].astype("int64")
    ratings["book_id"] = ratings["book_id"].astype("int64")
    ratings["rating"] = ratings["rating"].astype("int8")

    before_duplicates = len(ratings)
    ratings = ratings.drop_duplicates(
        subset=["user_id", "book_id"],
        keep="first"
    )
    duplicate_count = before_duplicates - len(ratings)

    valid_book_ids = set(books["book_id"])
    before_book_filter = len(ratings)
    ratings = ratings[ratings["book_id"].isin(valid_book_ids)].copy()

    removed_count = original_count - len(ratings)

    return ratings.reset_index(drop=True), {
        "original": original_count,
        "invalid": invalid_count,
        "duplicates": duplicate_count,
        "unknown_books": before_book_filter - len(ratings),
        "removed_total": removed_count
    }


def split_by_user(ratings):
    shuffled = ratings.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    group_sizes = shuffled.groupby("user_id")["book_id"].transform("size")
    test_sizes = (group_sizes * 0.2).round().astype("int64")
    test_sizes = pd.Series(
        np.minimum(
            np.maximum(test_sizes, 1),
            group_sizes - 1
        ),
        index=shuffled.index
    )
    test_sizes = test_sizes.where(group_sizes > 1, 0)

    positions = shuffled.groupby("user_id").cumcount()
    test_mask = positions < test_sizes

    train = shuffled.loc[~test_mask].copy()
    test = shuffled.loc[test_mask].copy()

    return train, test


def clean_optional_files(books):
    book_tags_path = RAW_DIR / "book_tags.csv"
    tags_path = RAW_DIR / "tags.csv"

    if book_tags_path.exists() and tags_path.exists():
        book_tags = pd.read_csv(book_tags_path, low_memory=False)
        tags = pd.read_csv(tags_path, low_memory=False)

        check_columns(
            book_tags,
            ["goodreads_book_id", "tag_id", "count"],
            "book_tags.csv"
        )
        check_columns(tags, ["tag_id", "tag_name"], "tags.csv")

        book_tags["goodreads_book_id"] = pd.to_numeric(
            book_tags["goodreads_book_id"],
            errors="coerce"
        )
        book_tags["tag_id"] = pd.to_numeric(
            book_tags["tag_id"],
            errors="coerce"
        )
        book_tags["count"] = pd.to_numeric(
            book_tags["count"],
            errors="coerce"
        )
        tags["tag_id"] = pd.to_numeric(tags["tag_id"], errors="coerce")

        book_tags = book_tags.dropna(
            subset=["goodreads_book_id", "tag_id", "count"]
        ).copy()
        tags = tags.dropna(subset=["tag_id", "tag_name"]).copy()

        book_tags["goodreads_book_id"] = book_tags[
            "goodreads_book_id"
        ].astype("int64")
        book_tags["tag_id"] = book_tags["tag_id"].astype("int64")
        tags["tag_id"] = tags["tag_id"].astype("int64")

        book_tags = book_tags.drop_duplicates(
            subset=["goodreads_book_id", "tag_id"],
            keep="first"
        )

        book_tags = book_tags.merge(
            tags[["tag_id", "tag_name"]],
            on="tag_id",
            how="left"
        )

        book_columns = [
            column for column in ["goodreads_book_id", "book_id", "title"]
            if column in books.columns
        ]

        if "goodreads_book_id" in book_columns:
            book_tags = book_tags.merge(
                books[book_columns].drop_duplicates(
                    subset=["goodreads_book_id"]
                ),
                on="goodreads_book_id",
                how="left"
            )

        book_tags["tag_name"] = book_tags["tag_name"].fillna(
            "برچسب نامشخص"
        )
        book_tags.to_csv(
            PROCESSED_DIR / "book_tags_clean.csv",
            index=False
        )

    to_read_path = RAW_DIR / "to_read.csv"

    if to_read_path.exists():
        to_read = pd.read_csv(to_read_path, low_memory=False)
        check_columns(to_read, ["user_id", "book_id"], "to_read.csv")

        for column in ["user_id", "book_id"]:
            to_read[column] = pd.to_numeric(
                to_read[column],
                errors="coerce"
            )

        to_read = to_read.dropna(subset=["user_id", "book_id"]).copy()
        to_read["user_id"] = to_read["user_id"].astype("int64")
        to_read["book_id"] = to_read["book_id"].astype("int64")
        to_read = to_read.drop_duplicates(
            subset=["user_id", "book_id"],
            keep="first"
        )
        to_read = to_read[
            to_read["book_id"].isin(set(books["book_id"]))
        ].copy()
        to_read.to_csv(
            PROCESSED_DIR / "to_read_clean.csv",
            index=False
        )


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    books = clean_books()
    ratings, cleaning_info = clean_ratings(books)
    train, test = split_by_user(ratings)

    books.to_csv(PROCESSED_DIR / "books_clean.csv", index=False)
    ratings.to_csv(PROCESSED_DIR / "ratings_clean.csv", index=False)
    train.to_csv(PROCESSED_DIR / "ratings_train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "ratings_test.csv", index=False)

    clean_optional_files(books)

    summary = pd.DataFrame([{
        "books": len(books),
        "users": ratings["user_id"].nunique(),
        "valid_ratings": len(ratings),
        "train_rows": len(train),
        "test_rows": len(test),
        "test_ratio": round(len(test) / len(ratings), 4),
        "removed_rows": cleaning_info["removed_total"]
    }])

    summary.to_csv(
        PROCESSED_DIR / "dataset_summary.csv",
        index=False
    )

    print("آماده‌سازی داده‌ها با موفقیت انجام شد.")
    print(f"تعداد کتاب‌ها: {len(books):,}")
    print(f"تعداد کاربران: {ratings['user_id'].nunique():,}")
    print(f"تعداد امتیازهای معتبر: {len(ratings):,}")
    print(f"تعداد رکوردهای آموزش: {len(train):,}")
    print(f"تعداد رکوردهای آزمون: {len(test):,}")
    print(f"نسبت داده آزمون: {len(test) / len(ratings):.2%}")
    print(f"تعداد ردیف‌های ناقص یا دارای امتیاز نامعتبر: {cleaning_info['invalid']:,}")
    print(f"تعداد ردیف‌های تکراری حذف‌شده: {cleaning_info['duplicates']:,}")
    print(f"تعداد ردیف‌های دارای شناسه کتاب نامعتبر: {cleaning_info['unknown_books']:,}")
    print(f"مجموع ردیف‌های حذف‌شده: {cleaning_info['removed_total']:,}")
    print(f"فایل‌های خروجی در مسیر {PROCESSED_DIR} ذخیره شدند.")


if __name__ == "__main__":
    main()
