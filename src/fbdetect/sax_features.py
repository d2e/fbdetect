"""
SAX (Symbolic Aggregate approXimation) discretization -- the piece of
FBDetect's actual went-away detector (SOSP'24 §5.2.2) that the original
simplified reconstruction in this repo skipped in favor of a plain
effect-size/percentile heuristic.

Paper's stated predicate: a regression is reported as true if
    NewPattern OR (SignificantRegression AND LastingTrend AND NOT RegressionGoneAway)

Paper's stated SAX parameters: N=20 buckets; a bucket/letter is "valid"
only if it holds >= X=3% of the points in the window it describes. The
paper's source text describing the exact NewPattern/SignificantRegression
formulas was truncated where we read it (mid-sentence, right as
SignificantRegression's threshold was being defined), so the
implementations below are a good-faith, clearly-documented reconstruction
of the described mechanism -- not a verified byte-for-byte match.
"""
import numpy as np
from pyts.approximation import SymbolicAggregateApproximation

N_BINS = 20
MIN_VALID_FRACTION = 0.03
INVALID_MAJORITY_THRESHOLD = 0.5


def sax_encode(x, n_bins=N_BINS):
    """Equal-width ("divides the value range into buckets") SAX encoding, returned as integer bucket indices."""
    sax = SymbolicAggregateApproximation(n_bins=n_bins, strategy="uniform")
    letters = sax.transform(np.asarray(x, dtype=float).reshape(1, -1))[0]
    return np.array([ord(c) - ord("a") for c in letters])


def valid_letters(symbols, min_frac=MIN_VALID_FRACTION):
    n = len(symbols)
    if n == 0:
        return set()
    letters, counts = np.unique(symbols, return_counts=True)
    return set(int(l) for l in letters[counts / n >= min_frac])


def detect_new_pattern(historic, post, min_frac=MIN_VALID_FRACTION, n_bins=N_BINS):
    """
    historic, post: raw value arrays (not yet SAX-encoded).

    NewPattern: post-regression pattern significantly differs from
    historical patterns (most post letters are invalid w.r.t. the historic
    valid-letter set), UNLESS the post-window average is still below the
    lowest valid historic bucket (i.e. no real cost increase despite the
    new pattern).
    """
    if len(historic) < 10 or len(post) < 10:
        return False, {"reason": "insufficient_data"}

    combined = np.concatenate([historic, post])
    symbols = sax_encode(combined, n_bins=n_bins)
    hist_sym, post_sym = symbols[: len(historic)], symbols[len(historic):]

    hist_valid = valid_letters(hist_sym, min_frac)
    if not hist_valid:
        return False, {"reason": "no_valid_historic_letters"}

    post_letters, post_counts = np.unique(post_sym, return_counts=True)
    post_valid = [int(l) for l, c in zip(post_letters, post_counts) if c / len(post_sym) >= min_frac]
    invalid_frac = sum(c for l, c in zip(post_letters, post_counts) if int(l) not in hist_valid) / len(post_sym)

    lo, hi = combined.min(), combined.max()
    bucket_width = (hi - lo) / n_bins if hi > lo else 0.0
    lowest_valid_bucket_value = lo + min(hist_valid) * bucket_width

    is_new = invalid_frac > INVALID_MAJORITY_THRESHOLD and post.mean() >= lowest_valid_bucket_value
    return bool(is_new), {
        "invalid_letter_fraction": round(float(invalid_frac), 3),
        "historic_valid_letters": sorted(hist_valid),
        "post_valid_letters": sorted(post_valid),
        "lowest_valid_bucket_value": round(float(lowest_valid_bucket_value), 3),
    }


def sax_significant_regression(historic, analysis, min_frac=MIN_VALID_FRACTION, n_bins=N_BINS):
    """
    True if the analysis window validly reaches a SAX bucket the historic
    window never validly reached, in either direction.
    """
    if len(historic) < 10 or len(analysis) < 10:
        return False

    combined = np.concatenate([historic, analysis])
    symbols = sax_encode(combined, n_bins=n_bins)
    hist_sym, analysis_sym = symbols[: len(historic)], symbols[len(historic):]

    hist_valid = valid_letters(hist_sym, min_frac)
    analysis_valid = valid_letters(analysis_sym, min_frac)
    if not hist_valid or not analysis_valid:
        return False

    return max(analysis_valid) > max(hist_valid) or min(analysis_valid) < min(hist_valid)
