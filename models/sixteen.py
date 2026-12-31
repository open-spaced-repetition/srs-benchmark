"""Sixteen: online logistic regression over card history and recent feedback."""

from math import exp, log, log1p


class Sixteen:
    """One model per user. Each review predicts first, then updates in log order."""

    def __init__(self) -> None:
        self.weights = [
            1.5,
            0.9,
            0.8,
            0.6,
            0.7,
            0.35,
            -0.6,
            -0.35,
            0.55,
            -0.35,
            0.45,
            0.2,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        self.cards: dict[int, tuple[float, ...]] = {}
        self.context = (0.0, 0.0, 0.0, 0.0)

    def review(
        self, card: int, days: int, seconds: int, rating: int, duration: int
    ) -> float:
        last, gap, good, bad, extra, ease, rt = self.cards.get(card, (0.0,) * 7)
        t = max(1, seconds) / 86400
        x = (
            1.0,
            -log1p(t) / 2,
            log1p(0.5 / t) / 4,
            log1p(gap) / 2,
            log1p(good),
            (last - 3) / 2,
            log1p(bad),
            log1p(extra),
            ease,
            rt,
            last == 4,
            last == 1,
            *self.context,
        )
        z = 0.0
        for w, value in zip(self.weights, x):
            z += w * value
        p = 1 / (1 + exp(-max(-30.0, min(30.0, z))))

        # Only now reveal this review's rating and response time.
        if rating not in (1, 2, 3, 4):
            return p
        passed = int(rating > 1)
        error, recent, _, _ = self.context
        if last and seconds > 0:
            error = passed - p
            recent = 0.75 * recent + error
            for i, value in enumerate(x):
                rate = 0.10 if i == 0 else 0.009 if i < 12 else 0.04
                self.weights[i] += rate * value * error
            # Keep recall non-increasing in the interval for a fixed state.
            for i in (1, 2):
                self.weights[i] = max(0.01, self.weights[i])

        # First presentations and nonpositive intervals still contribute history.
        if last and days > 0:
            gap, good, extra = days * (0.25 + 0.75 * passed), good + passed, 0
        elif last:
            extra += 1
        time = log((500 + min(60000, max(0, duration))) / 5000)
        self.context = error, recent, time, (rating - 3) / 2
        ease = 0.65 * ease + 0.35 * (rating - 3) if last else rating - 3
        rt = (rt + time) / 2 if last else time
        self.cards[card] = rating, gap, good, bad + 1 - passed, extra, ease, rt
        return p
