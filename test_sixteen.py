import json
from pathlib import Path

import pandas as pd
import pytest

from config import Config, create_parser
from model_processors import process_sixteen
from models.sixteen import Sixteen


def test_predict_before_feedback():
    # Fixed reference values from the standalone implementation in #367.
    a, b = Sixteen(), Sixteen()
    for model in (a, b):
        model.review(1, -1, -1, 3, 2000)
        model.review(2, -1, -1, 3, 4000)
    p = a.review(1, 1, 86400, 1, 6000)
    assert p == pytest.approx(0.8193246018242859)
    assert b.review(1, 1, 86400, 4, 500) == p
    q = a.review(2, 1, 86430, 3, 2500)
    assert q == pytest.approx(0.7726657232774181)
    assert b.review(2, 1, 86430, 3, 2500) != q
    assert a.review(1, 0, 70, 3, 2100) == pytest.approx(0.8714126680695217)


@pytest.mark.parametrize("cross_day", [False, True])
def test_sixteen_scoring_rows(tmp_path: Path, cross_day: bool):
    # 24 cards with an unscored first presentation, two days and a same-day repeat.
    rows = [
        (card, days, seconds, 1 if card % 4 == 0 and days in (0, 2) else 3, 1000)
        for days, seconds in [(-1, -1), (1, 86400), (0, 60), (2, 172740)]
        for card in range(24)
    ]
    path = tmp_path / "revlogs" / "user_id=1"
    path.mkdir(parents=True)
    columns = ["card_id", "elapsed_days", "elapsed_seconds", "rating", "duration"]
    pd.DataFrame(rows, columns=columns).to_parquet(path / "data.parquet", index=False)

    args = ["--algo", "Sixteen", "--data", str(tmp_path), "--short", "--secs", "--raw"]
    if cross_day:
        args.append("--equalize_test_with_non_secs")
    config = Config(create_parser().parse_args(args))
    stats, raw = process_sixteen(1, config)
    assert raw is not None

    # Both tracks see every event, but their five test folds start at different rows.
    model = Sixteen()
    p = [model.review(*row) for row in rows]
    indices = (
        list(range(32, 48)) + list(range(72, 96)) if cross_day else list(range(36, 96))
    )
    assert stats["size"] == len(indices)
    output = json.loads(raw)
    assert output["p"] == [round(p[i], 4) for i in indices]
    assert output["y"] == [int(rows[i][3] > 1) for i in indices]
