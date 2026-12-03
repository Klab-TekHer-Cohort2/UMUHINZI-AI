"""Word error rate helpers for speech-recognition evaluation."""

from __future__ import annotations


def _tokens(text: str) -> list[str]:
    cleaned = text.casefold().replace("'", "").replace("-", "")
    return cleaned.split()


def word_error_counts(reference: str, hypothesis: str) -> tuple[int, int, int, int]:
    """Return (substitutions, deletions, insertions, reference_word_count).

    All three edit operations cost one. The counts can be summed over many
    files to compute a corpus-level word error rate.
    """
    ref = _tokens(reference)
    hyp = _tokens(hypothesis)
    n, m = len(ref), len(hyp)

    distances = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        distances[i][0] = i
    for j in range(m + 1):
        distances[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            distances[i][j] = min(
                distances[i - 1][j] + 1,
                distances[i][j - 1] + 1,
                distances[i - 1][j - 1] + cost,
            )

    substitutions = deletions = insertions = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if distances[i][j] == distances[i - 1][j - 1] + cost:
                substitutions += cost
                i -= 1
                j -= 1
                continue
        if i > 0 and distances[i][j] == distances[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1

    return substitutions, deletions, insertions, n


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Return the word error rate as a value between 0.0 and 1.0.

    An empty reference with a non-empty hypothesis has no denominator; it is
    reported as 1.0 so bad output is never treated as perfect.
    """
    substitutions, deletions, insertions, count = word_error_counts(
        reference, hypothesis
    )
    errors = substitutions + deletions + insertions
    if count == 0:
        return 0.0 if errors == 0 else 1.0
    return errors / count


def corpus_word_error_rate(counts: list[tuple[int, int, int, int]]) -> float:
    """Combine per-file ``word_error_counts`` tuples into one overall WER."""
    errors = sum(item[0] + item[1] + item[2] for item in counts)
    words = sum(item[3] for item in counts)
    if words == 0:
        return 0.0 if errors == 0 else 1.0
    return errors / words
