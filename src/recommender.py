import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class UserBasedRecommender:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors
        self.user_index = {}
        self.user_means = np.array([])
        self.similarity = None
        self.ratings_by_book = {}
        self.seen_books = {}
        self.book_means = {}
        self.book_ids = []
        self.global_mean = 0.0

    def fit(self, ratings, user_ids):
        data = ratings[["user_id", "book_id", "rating"]].copy()
        data = data.dropna(subset=["user_id", "book_id", "rating"])
        data["user_id"] = data["user_id"].astype("int64")
        data["book_id"] = data["book_id"].astype("int64")
        data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
        data = data[data["rating"].between(1, 5)]
        data = data[data["user_id"].isin(user_ids)]
        data = data.drop_duplicates(["user_id", "book_id"], keep="first")

        available_users = set(data["user_id"])
        self.user_ids = [int(user_id) for user_id in user_ids if user_id in available_users]
        if len(self.user_ids) < 2:
            raise ValueError("برای محاسبه شباهت، حداقل دو کاربر دارای امتیاز لازم است.")

        self.user_index = {user_id: index for index, user_id in enumerate(self.user_ids)}
        self.global_mean = float(data["rating"].mean())
        means = data.groupby("user_id")["rating"].mean()
        self.user_means = means.reindex(self.user_ids).to_numpy(dtype=np.float32)
        self.book_means = data.groupby("book_id")["rating"].mean().to_dict()
        self.book_ids = sorted(data["book_id"].unique().tolist())
        book_index = {book_id: index for index, book_id in enumerate(self.book_ids)}

        row_indices = data["user_id"].map(self.user_index).to_numpy(dtype=np.int32)
        column_indices = data["book_id"].map(book_index).to_numpy(dtype=np.int32)
        centered_ratings = (
            data["rating"].to_numpy(dtype=np.float32)
            - data["user_id"].map(means).to_numpy(dtype=np.float32)
        )

        matrix = csr_matrix(
            (centered_ratings, (row_indices, column_indices)),
            shape=(len(self.user_ids), len(self.book_ids)),
            dtype=np.float32
        )
        self.similarity = cosine_similarity(matrix, dense_output=True).astype(np.float32)
        np.fill_diagonal(self.similarity, 0)

        self.ratings_by_book = {}
        for book_id, group in data.groupby("book_id", sort=False):
            self.ratings_by_book[int(book_id)] = (
                group["user_id"].map(self.user_index).to_numpy(dtype=np.int32),
                group["rating"].to_numpy(dtype=np.float32)
            )

        self.seen_books = {
            int(user_id): set(group["book_id"].astype(int))
            for user_id, group in data.groupby("user_id")
        }
        return self

    def predict_with_details(self, user_id, book_id):
        user_id = int(user_id)
        book_id = int(book_id)
        user_position = self.user_index.get(user_id)
        fallback = float(self.book_means.get(book_id, self.global_mean))

        if user_position is None:
            return fallback, 0

        book_data = self.ratings_by_book.get(book_id)
        if book_data is None:
            return fallback, 0

        raters, ratings = book_data
        other_mask = raters != user_position
        raters = raters[other_mask]
        ratings = ratings[other_mask]

        if len(raters) == 0:
            return fallback, 0

        similarities = self.similarity[user_position, raters]
        neighbor_count = min(self.n_neighbors, len(raters))
        selected = np.argsort(similarities)[::-1][:neighbor_count]
        weights = similarities[selected]
        weight_sum = np.abs(weights).sum()

        if weight_sum <= 1e-12:
            return fallback, 0

        deviations = ratings[selected] - self.user_means[raters[selected]]
        prediction = self.user_means[user_position] + np.dot(weights, deviations) / weight_sum
        return float(np.clip(prediction, 1, 5)), int(neighbor_count)

    def predict(self, user_id, book_id):
        return self.predict_with_details(user_id, book_id)[0]

    def recommend(self, user_id, book_ids, n=10):
        user_id = int(user_id)
        seen = self.seen_books.get(user_id, set())
        candidates = [int(book_id) for book_id in book_ids if int(book_id) not in seen]
        scores = [(book_id, self.predict(user_id, book_id)) for book_id in candidates]
        return sorted(scores, key=lambda item: item[1], reverse=True)[:n]
