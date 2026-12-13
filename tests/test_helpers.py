import pandas as pd

from src.config import K
from src.helpers import make_svd, scores


def test_scores_known_values():
    result = scores([0, 0, 1, 1], [0, 1, 1, 1])
    assert result["accuracy"] == 0.75
    assert result["precision"] == 2 / 3
    assert result["recall"] == 1.0


def test_svd_output_shape():
    train = pd.read_csv("data/train.csv")
    pipe = make_svd(K).fit(train.text, train.label)
    assert pipe[:-1].transform(train.text[:5]).shape == (5, K)
