"""Numerical equivalence tests for the in-house regress / downsample /
upsample / set_decomposition_algorithm helpers (drop-in replacements for
the nltools functions formerly used in py-feat).

The regress test compares against statsmodels.OLS - an independent and
well-tested reference. Other helpers are tested for shape and edge cases
since their behavior is straightforward.
"""

import numpy as np
import pandas as pd
import pytest

from feat.utils.stats import (
    regress,
    downsample,
    upsample,
    set_decomposition_algorithm,
    cluster_identities,
)
import torch


# ----------------------------- regress vs statsmodels ----------------------------


def test_regress_matches_statsmodels_single_y():
    """In-house OLS must produce identical betas, SEs, t, p, residuals
    to statsmodels.OLS on a single response variable."""
    sm = pytest.importorskip("statsmodels.api")

    rng = np.random.default_rng(0)
    n, p = 200, 4
    X = np.hstack([rng.normal(size=(n, p - 1)), np.ones((n, 1))])  # incl intercept
    y = X @ rng.normal(size=p) + rng.normal(size=n) * 0.5

    b, se, t, pv, df, res = regress(X, y, mode="ols")

    sm_model = sm.OLS(y, X).fit()
    np.testing.assert_allclose(b, sm_model.params, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(se, sm_model.bse, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(t, sm_model.tvalues, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(pv, sm_model.pvalues, atol=1e-9, rtol=1e-9)
    assert df == sm_model.df_resid
    np.testing.assert_allclose(res, sm_model.resid, atol=1e-9, rtol=1e-9)


def test_regress_matches_statsmodels_multi_y():
    """Multi-output OLS: betas/SEs/t/p must match statsmodels per column."""
    sm = pytest.importorskip("statsmodels.api")

    rng = np.random.default_rng(1)
    n, p, k = 150, 3, 4
    X = np.hstack([rng.normal(size=(n, p - 1)), np.ones((n, 1))])
    Y = X @ rng.normal(size=(p, k)) + rng.normal(size=(n, k)) * 0.5

    b, se, t, pv, df, res = regress(X, Y, mode="ols")

    for col in range(k):
        sm_model = sm.OLS(Y[:, col], X).fit()
        np.testing.assert_allclose(b[:, col], sm_model.params, atol=1e-9)
        np.testing.assert_allclose(se[:, col], sm_model.bse, atol=1e-9)
        np.testing.assert_allclose(t[:, col], sm_model.tvalues, atol=1e-9)
        np.testing.assert_allclose(pv[:, col], sm_model.pvalues, atol=1e-9)
        np.testing.assert_allclose(res[:, col], sm_model.resid, atol=1e-9)


def test_regress_pvalue_precision_for_moderately_large_t():
    """The new `t.sf()` recipe must not collapse to 0 for |t| ~ 10
    where `1 - t.cdf()` already underflows to exactly 0. Catches the
    prior precision-loss bug."""
    rng = np.random.default_rng(2)
    n = 200
    # Tune SNR so |t| ends up around 10-15.
    X = np.column_stack([rng.normal(size=n), np.ones(n)])
    y = X @ np.array([1.0, 0.0]) + rng.normal(size=n) * 0.5

    _, _, t, pv, _, _ = regress(X, y)
    assert np.all(np.isfinite(pv))
    assert np.all(pv >= 0)
    # With sf(), p-value for slope (|t|~15-20) should be ~1e-30, not 0.
    # The 1-cdf() recipe underflows above |t|=8 for double precision.
    slope_p = pv[0]
    assert slope_p > 0, "p-value collapsed to exactly 0 (precision-loss bug)"
    # Sanity: slope p-value should be tiny (highly significant).
    assert slope_p < 1e-20


# ----------------------------- regress error paths -------------------------------


def test_regress_unsupported_mode_raises():
    with pytest.raises(NotImplementedError, match="mode='robust'"):
        regress(np.ones((5, 2)), np.ones(5), mode="robust")


def test_regress_unexpected_kwargs_raises():
    with pytest.raises(TypeError, match="unexpected keyword"):
        regress(np.ones((5, 2)), np.ones(5), bogus_kwarg=42)


# ----------------------------- downsample ---------------------------------------


def test_downsample_default_samples_block_mean():
    """Default target_type='samples': target is rows per output bin
    (matches legacy nltools.stats.downsample default)."""
    df = pd.DataFrame(np.arange(60).reshape(60, 1), columns=["x"])
    out = downsample(df, sampling_freq=30, target=10)
    assert len(out) == 6
    # First output row = mean of input rows [0..9] = 4.5
    assert out.iloc[0]["x"] == 4.5
    # Last output row = mean of [50..59] = 54.5
    assert out.iloc[-1]["x"] == 54.5


def test_downsample_samples_uneven_last_bin():
    """When n_input is not a multiple of bin size, the last bin is
    shorter (matches nltools' ceil-grouping behavior, e.g. 519 -> 52
    output rows for bin size 10)."""
    df = pd.DataFrame(np.arange(519).reshape(519, 1).astype(float), columns=["x"])
    out = downsample(df, sampling_freq=30, target=10)
    assert len(out) == 52
    # Last bin has 9 rows: mean of 510..518 = 514.0
    assert out.iloc[-1]["x"] == 514.0


def test_downsample_target_type_hz():
    """target_type='hz': target is the output Hz."""
    df = pd.DataFrame(np.arange(60).reshape(60, 1), columns=["x"])
    out = downsample(df, sampling_freq=30, target=10, target_type="hz")
    # bin size = round(30/10) = 3 -> 60/3 = 20 output rows
    assert len(out) == 20
    assert out.iloc[0]["x"] == 1.0  # mean of [0,1,2]


def test_downsample_target_type_seconds():
    """target_type='seconds': target is the output bin duration."""
    df = pd.DataFrame(np.arange(60).reshape(60, 1).astype(float), columns=["x"])
    out = downsample(df, sampling_freq=30, target=0.5, target_type="seconds")
    # bin size = round(0.5 * 30) = 15 -> 60/15 = 4 output rows
    assert len(out) == 4


def test_downsample_target_equals_one_returns_copy():
    """target=1 with target_type='samples' is a no-op."""
    df = pd.DataFrame(np.arange(20).reshape(20, 1), columns=["x"])
    out = downsample(df, sampling_freq=30, target=1)
    pd.testing.assert_frame_equal(out, df)
    out.iloc[0, 0] = 999
    assert df.iloc[0, 0] == 0


def test_downsample_target_type_hz_rejects_target_above_source():
    df = pd.DataFrame(np.arange(20).reshape(20, 1), columns=["x"])
    with pytest.raises(ValueError, match="must be <="):
        downsample(df, sampling_freq=10, target=30, target_type="hz")


def test_downsample_method_median():
    """method='median' aggregates with median per bin."""
    df = pd.DataFrame([[0], [10], [100]] * 4 + [[0], [10], [100]],
                      columns=["x"]).astype(float)
    out = downsample(df, sampling_freq=30, target=3, method="median")
    # Each bin = [0, 10, 100] -> median = 10
    assert (out["x"] == 10.0).all()


# ----------------------------- upsample -----------------------------------------


def test_upsample_doubles_length_at_2x_target():
    df = pd.DataFrame(np.arange(50).reshape(50, 1).astype(float), columns=["x"])
    out = upsample(df, sampling_freq=30, target=60)
    assert len(out) == 100


def test_upsample_target_type_samples():
    df = pd.DataFrame(np.arange(50).reshape(50, 1).astype(float), columns=["x"])
    out = upsample(df, sampling_freq=30, target=200, target_type="samples")
    assert len(out) == 200


def test_upsample_invalid_target_type_raises():
    df = pd.DataFrame(np.arange(50).reshape(50, 1).astype(float), columns=["x"])
    with pytest.raises(ValueError, match="target_type"):
        upsample(df, sampling_freq=30, target=60, target_type="bogus")


# ----------------------------- set_decomposition_algorithm ----------------------


def test_decomposition_factory_returns_correct_classes():
    pca = set_decomposition_algorithm("pca", n_components=2)
    ica = set_decomposition_algorithm("ica", n_components=2)
    nmf = set_decomposition_algorithm("nnmf", n_components=2)
    fa = set_decomposition_algorithm("fa", n_components=2)
    assert type(pca).__name__ == "PCA"
    assert type(ica).__name__ == "FastICA"
    assert type(nmf).__name__ == "NMF"
    assert type(fa).__name__ == "FactorAnalysis"


def test_decomposition_factory_rejects_unknown_algorithm():
    with pytest.raises(ValueError, match="Unknown algorithm"):
        set_decomposition_algorithm("rsvd", n_components=2)


# ----------------------------- cluster_identities ----------------------------


def test_cluster_identities_single_embedding():
    emb = torch.tensor([[1.0, 0.0, 0.0]])
    assert cluster_identities(emb, threshold=0.5) == ["Person_0"]


def test_cluster_identities_two_identical_one_unique():
    """Two identical embeddings cluster together; the third clusters alone."""
    emb = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    out = cluster_identities(emb, threshold=0.5)
    # First two share cluster, third is its own.
    assert out[0] == out[1]
    assert out[0] != out[2]


def test_cluster_identities_three_distinct():
    """Orthogonal embeddings each form their own cluster."""
    emb = torch.eye(3)
    out = cluster_identities(emb, threshold=0.5)
    assert len(set(out)) == 3


def test_cluster_identities_connected_transitive_chain():
    """method='connected' is single-linkage: A-B and B-C above threshold (A-C
    below) still cluster together via transitivity (B bridges them)."""
    emb = torch.tensor(
        [
            [1.0, 0.0, 0.0],   # A
            [0.7, 0.7, 0.0],   # B (close to A and C)
            [0.0, 1.0, 0.0],   # C
        ]
    )
    out = cluster_identities(emb, threshold=0.6, method="connected")
    # cos(A,B)=cos(B,C)=0.7 > 0.6, cos(A,C)=0 — A-C linked transitively via B.
    assert out[0] == out[1] == out[2]


def test_cluster_identities_gallery_not_transitive():
    """The default gallery method is NOT transitive: once A and B merge, the
    centroid drifts, so a chained-but-distant C starts its own identity."""
    emb = torch.tensor([[1.0, 0.0, 0.0], [0.7, 0.7, 0.0], [0.0, 1.0, 0.0]])
    out = cluster_identities(emb, threshold=0.6, method="gallery")
    assert out[0] == out[1]
    assert out[2] != out[0]


def test_cluster_identities_hdbscan_basic():
    """HDBSCAN groups two tight clusters and labels a lone outlier 'Unknown'."""
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.01, (8, 4)) + np.array([1.0, 0, 0, 0])
    b = rng.normal(0, 0.01, (8, 4)) + np.array([0, 1.0, 0, 0])
    outlier = np.array([[0.0, 0.0, 1.0, 0.0]])
    emb = np.vstack([a, b, outlier])
    out = cluster_identities(emb, threshold=0.5, method="hdbscan", min_cluster_size=3)
    assert len(set(out[:8])) == 1                      # cluster A is one identity
    assert len(set(out[8:16])) == 1                    # cluster B is one identity
    assert out[0] != out[8]                            # A and B are distinct
    assert out[-1] == "Unknown"                        # the outlier is noise


def test_cluster_identities_hdbscan_one_person_is_one_identity():
    """Every face belonging to one person used to raise TypeError inside
    scikit-learn's epsilon search."""
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((1, 64)) + 0.3 * rng.standard_normal((40, 64))
    out = cluster_identities(emb, method="hdbscan")
    assert set(out) == {"Person_0"}


def test_cluster_identities_hdbscan_unrelated_faces_are_unknown():
    """Faces that match nobody are noise, not forced into shared identities."""
    emb = np.random.default_rng(0).standard_normal((8, 512))
    out = cluster_identities(emb, threshold=0.4, method="hdbscan")
    assert set(out) == {"Unknown"}


def test_cluster_identities_nan_rows_labelled_nan():
    """Rows with non-finite embeddings (no-detection frames) get a NaN label
    and don't participate in clustering."""
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [np.nan, np.nan]])
    out = cluster_identities(emb, threshold=0.5)
    assert out[0] == out[1]
    assert isinstance(out[2], float) and np.isnan(out[2])


def test_cluster_identities_bad_method():
    with pytest.raises(ValueError, match="unknown method"):
        cluster_identities(torch.eye(2), method="nope")


def test_cluster_identities_format():
    emb = torch.eye(2)
    out = cluster_identities(emb, threshold=0.5)
    assert all(p.startswith("Person_") for p in out)
    assert all(p.split("_")[1].isdigit() for p in out)


def test_cluster_identities_large_input_completes():
    """Regression: prior implementation was O(N^3) due to a Python list
    comprehension on every BFS pop. 200 embeddings finishes in well under
    a second on the new path."""
    import time
    torch.manual_seed(0)
    emb = torch.randn(200, 64)
    emb = torch.nn.functional.normalize(emb, dim=1)
    t = time.perf_counter()
    out = cluster_identities(emb, threshold=0.3)
    elapsed = time.perf_counter() - t
    assert len(out) == 200
    assert elapsed < 1.0, f"cluster_identities took {elapsed:.2f}s on 200 embeddings"


# ------------------------------ IdentityGallery ------------------------------


def _people(n_people=6, per_person=20, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_people, 64))
    who = rng.permutation(np.repeat(np.arange(n_people), per_person))
    emb = centres[who] + noise * rng.normal(size=(len(who), 64))
    return (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32), who


def test_identity_gallery_batches_match_one_call():
    """Labelling a video batch by batch gives the labels of one pass over it."""
    from feat.utils.stats import IdentityGallery

    emb, who = _people()
    whole = IdentityGallery(0.5).assign(emb)
    gallery = IdentityGallery(0.5)
    in_batches = np.concatenate([gallery.assign(emb[i : i + 7]) for i in range(0, len(emb), 7)])
    np.testing.assert_array_equal(in_batches, whole)
    assert gallery.n_identities == 6
    # one label per person
    assert len({(w, lab) for w, lab in zip(who, whole)}) == 6


def test_identity_gallery_same_frame_faces_get_different_identities():
    """Two near-identical embeddings are one person across frames, but two
    people when they appear in the same frame."""
    from feat.utils.stats import IdentityGallery

    a = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    b = np.array([[0.99, 0.14, 0.0]], dtype=np.float32)
    b /= np.linalg.norm(b)
    emb = np.concatenate([a, b])
    assert IdentityGallery(0.5).assign(emb, frames=[0, 1]).tolist() == [0, 0]
    assert IdentityGallery(0.5).assign(emb, frames=[0, 0]).tolist() == [0, 1]


def test_identity_gallery_same_frame_matching_is_one_to_one_best_first():
    """Two known people reappear together: each face takes its own identity,
    even though both clear the threshold against the first one."""
    from feat.utils.stats import IdentityGallery

    def unit(v):
        v = np.asarray(v, dtype=np.float32)
        return v / np.linalg.norm(v)

    p0, p1 = unit([1, 0, 0]), unit([0.6, 0.8, 0])
    gallery = IdentityGallery(0.7)
    assert gallery.assign(np.stack([p0, p1]), frames=[0, 1]).tolist() == [0, 1]
    # First face: 0.90 to person 0, 0.89 to person 1. Second face: 0.995 to person 0.
    again = np.stack([unit([0.9, 0.44, 0]), unit([0.99, 0.1, 0])])
    assert IdentityGallery(0.7).assign(np.stack([p0, p1, *again])).tolist() == [0, 1, 0, 0]
    assert gallery.assign(again, frames=[2, 2]).tolist() == [1, 0]


def test_identity_gallery_assign_embeddings_skips_non_finite_rows():
    from feat.utils.stats import IdentityGallery, identity_names

    emb = np.array([[2.0, 0.0], [np.nan, np.nan], [4.0, 0.1], [0.0, 3.0]])
    labels = IdentityGallery(0.5).assign_embeddings(emb, frames=[0, 1, 2, 3])
    assert identity_names(labels)[0] == "Person_0"
    assert np.isnan(labels[1])
    assert labels[[0, 2, 3]].tolist() == [0.0, 0.0, 1.0]


def test_cluster_identities_frames_and_default_threshold():
    from feat.utils.stats import default_identity_threshold

    emb = np.array([[1.0, 0.0], [0.98, 0.2], [1.0, 0.0]])
    assert cluster_identities(emb) == ["Person_0"] * 3
    assert cluster_identities(emb, frames=[0, 0, 1]) == ["Person_0", "Person_1", "Person_0"]
    assert default_identity_threshold("arcface") == 0.4
    assert default_identity_threshold("facenet") == 0.7
    assert default_identity_threshold(None) == 0.4
