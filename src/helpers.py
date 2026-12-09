import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer
)

from src.config import SEED, MAX_FEATURES, K


# Shared TF-IDF configuration
def tfidf():
    return TfidfVectorizer(
        lowercase=True,
        stop_words=None,
        min_df=2,
        max_df=0.95,
        max_features=MAX_FEATURES
    )


# Convert sparse matrix to dense matrix
def to_dense(X):
    return X.toarray()


# Model 1: Multinomial Naive Bayes
def make_nb():
    return Pipeline([
        ("tfidf", tfidf()),
        ("clf", MultinomialNB())
    ])


# Model 2: Truncated SVD + Logistic Regression
def make_svd(k=K):
    return Pipeline([
        ("tfidf", tfidf()),
        ("svd", TruncatedSVD(
            n_components=k,
            random_state=SEED
        )),
        ("clf", LogisticRegression(
            max_iter=1000
        ))
    ])


# Model 3: PCA + Logistic Regression
def make_pca(k=K):
    return Pipeline([
        ("tfidf", tfidf()),
        ("dense", FunctionTransformer(
            to_dense,
            accept_sparse=True
        )),
        ("scale", StandardScaler()),
        ("pca", PCA(
            n_components=k,
            random_state=SEED
        )),
        ("clf", LogisticRegression(
            max_iter=1000
        ))
    ])


# Calculate classification metrics
def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        )
    }


# Plot confusion matrix
def plot_cm(
    y_true,
    y_pred,
    title,
    ax=None,
    labels=("Negative", "Positive"),
    vmax=None
):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    if ax is None:
        ax = plt.gca()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        vmin=0,
        vmax=vmax,
        ax=ax
    )

    ax.set(
        xlabel="Predicted Label",
        ylabel="True Label",
        title=title
    )

    return cm


# Measure average training and prediction time
def time_fit_predict(
    make_model,
    X_tr,
    y_tr,
    X_te,
    repeats=3
):
    fit_times = []
    predict_times = []

    for _ in range(repeats):

        model = make_model()

        start_fit = time.perf_counter()
        model.fit(X_tr, y_tr)
        end_fit = time.perf_counter()

        start_predict = time.perf_counter()
        model.predict(X_te)
        end_predict = time.perf_counter()

        fit_times.append(end_fit - start_fit)

        predict_times.append(
            end_predict - start_predict
        )

    return (
        float(np.mean(fit_times)),
        float(np.mean(predict_times))
    )