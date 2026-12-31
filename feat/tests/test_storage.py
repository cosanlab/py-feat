"""FexStore (RAM / memory-mapped result collection), Fex.write and read_feat."""

import inspect
import pickle
import warnings
import os

import numpy as np
import pandas as pd
import pytest

from feat.data import Fex
from feat.utils.io import read_feat
from feat.utils.storage import FexStore, read_parquet_frame

FLOATS = [f"AU{i:02d}" for i in range(6)]


def _batch(i, n=5, identity=True):
    """A per-batch result frame: float32 values with other dtypes in between."""
    rng = np.random.default_rng(i)
    df = pd.DataFrame(rng.random((n, 3), dtype=np.float32), columns=FLOATS[:3])
    df["FrameHeight"] = np.full(n, 480.0)  # float64, in the middle
    df[FLOATS[3:]] = rng.random((n, 3), dtype=np.float32)
    df["input"] = np.repeat("video.mp4", n)
    df["frame"] = np.arange(n) + 10 * i
    names = [f"Person_{j % 2}" for j in range(n)] if identity else [np.nan] * n
    df["Identity"] = np.array(names, dtype=object)
    return df


def _collect(batches, **kwargs):
    with FexStore(**kwargs) as store:
        for batch in batches:
            store.append(batch)
        return store.finish(), store.spilled


@pytest.fixture
def spill_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFEAT_TMPDIR", str(tmp_path))
    return tmp_path


def test_store_matches_concat_in_ram_and_spilled(spill_dir):
    batches = [_batch(i) for i in range(4)]
    expected = pd.concat(batches, ignore_index=True).infer_objects()

    in_ram, spilled = _collect(batches)
    assert not spilled
    pd.testing.assert_frame_equal(in_ram, expected)

    on_disk, spilled = _collect(batches, spill_bytes=0)
    assert spilled
    pd.testing.assert_frame_equal(on_disk, expected)


def test_spilled_result_is_file_backed_and_writable(spill_dir):
    result, _ = _collect([_batch(i) for i in range(4)], spill_bytes=0)
    values = result[FLOATS[0]].to_numpy()
    base = values
    while base.base is not None and not isinstance(base, np.memmap):
        base = base.base
    assert isinstance(base, np.memmap)
    if os.name == "posix":  # the name is removed as soon as the file is mapped
        assert list(spill_dir.iterdir()) == []
    result.loc[0, FLOATS[0]] = 7.0
    assert result.loc[0, FLOATS[0]] == 7.0


def test_interrupted_run_removes_spill_file_and_closes_save_file(spill_dir, tmp_path):
    out = tmp_path / "partial.parquet"
    with pytest.raises(KeyboardInterrupt):
        with FexStore(save=out, spill_bytes=0) as store:
            store.append(_batch(0))
            store.append(_batch(1))
            raise KeyboardInterrupt
    assert [p.name for p in spill_dir.iterdir()] == ["partial.parquet"]
    partial, _ = read_parquet_frame(out)
    assert len(partial) == 10


def test_store_rejects_changed_columns_and_empty_runs():
    with FexStore() as store:
        store.append(_batch(0))
        with pytest.raises(ValueError, match="same columns"):
            store.append(_batch(1).drop(columns=["frame"]))
    with pytest.raises(ValueError, match="no frames"):
        FexStore().finish()
    with pytest.raises(ValueError, match=".parquet or .csv"):
        FexStore(save="results.xlsx")


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_save_streams_every_batch(tmp_path, suffix):
    """A text column that is all NaN in the first batch (no faces yet) and
    names later must still land in one consistent file."""
    out = tmp_path / f"run{suffix}"
    batches = [_batch(0, identity=False)] + [_batch(i) for i in range(1, 4)]
    result, _ = _collect(batches, save=out)
    saved = read_parquet_frame(out)[0] if suffix == ".parquet" else pd.read_csv(out)
    assert list(saved.columns) == list(result.columns)
    np.testing.assert_allclose(saved[FLOATS].to_numpy(), result[FLOATS].to_numpy(), rtol=1e-6)
    assert saved["Identity"].isna().tolist() == result["Identity"].isna().tolist()
    assert saved["Identity"].dropna().tolist() == result["Identity"].dropna().tolist()


def test_save_overwrites_an_earlier_file(tmp_path):
    out = tmp_path / "run.csv"
    _collect([_batch(i) for i in range(3)], save=out)
    _collect([_batch(0)], save=out)
    assert len(pd.read_csv(out)) == 5


def _fex():
    return Fex(
        pd.concat([_batch(i) for i in range(3)], ignore_index=True).infer_objects(),
        au_columns=FLOATS,
        detector="Detectorv2",
        identity_model="arcface",
    )


def test_write_parquet_round_trips_values_and_metadata(tmp_path):
    fex = _fex()
    fex.write(tmp_path / "fex.parquet")
    back = read_feat(tmp_path / "fex.parquet")
    assert isinstance(back, Fex)
    pd.testing.assert_frame_equal(pd.DataFrame(back), pd.DataFrame(fex))
    assert back.au_columns == FLOATS
    assert back.detector == "Detectorv2" and back.identity_model == "arcface"
    assert back.aus.shape == (15, 6)


def test_write_csv_and_unknown_extension(tmp_path):
    fex = _fex()
    fex.write(tmp_path / "fex.csv")
    back = pd.read_csv(tmp_path / "fex.csv")
    assert list(back.columns) == list(fex.columns)
    np.testing.assert_allclose(back[FLOATS].to_numpy(), fex[FLOATS].to_numpy(), rtol=1e-6)
    fex.write(tmp_path / "fex.tsv")
    assert pd.read_csv(tmp_path / "fex.tsv", sep="\t").shape == fex.shape
    with pytest.raises(ValueError, match="Unknown file type"):
        fex.write(tmp_path / "fex.xyz")


def test_read_feat_spills_a_large_parquet_file(spill_dir, tmp_path, monkeypatch):
    fex = _fex()
    fex.write(tmp_path / "fex.parquet")
    monkeypatch.setenv("PYFEAT_SPILL_GB", "0")
    back = read_feat(tmp_path / "fex.parquet")
    pd.testing.assert_frame_equal(pd.DataFrame(back), pd.DataFrame(fex))


@pytest.mark.skipif(
    int(pd.__version__.split(".")[0]) < 3,
    reason="pandas 2 merges same-typed blocks on concat",
)
@pytest.mark.parametrize("spill_bytes", [None, 1], ids=["ram", "spilled"])
def test_feature_groups_keep_their_own_blocks(spill_bytes):
    """Reading one row of several feature groups must not copy those columns
    for every row and keep the copy: that made per-row reads use memory
    quadratic in the number of rows (py-feat 2.1.6)."""
    landmarks = [f"x_{i}" for i in range(6)]
    aus = [f"AU{i:02d}" for i in range(4)]
    rest = [f"mesh_x_{i}" for i in range(5)]
    rng = np.random.default_rng(0)
    batch = pd.DataFrame(
        rng.random((50, 15), dtype=np.float32), columns=landmarks + aus + rest
    )
    batch.insert(0, "frame", np.arange(50))
    metadata = {"landmark_columns": landmarks, "au_columns": aus}
    with FexStore(metadata=metadata, spill_bytes=spill_bytes) as store:
        for _ in range(4):
            store.append(batch)
        out = store.finish()

    pd.testing.assert_frame_equal(out, pd.concat([batch] * 4, ignore_index=True))
    floats = [b for b in out._mgr.blocks if b.dtype == np.float32]
    assert sorted(b.shape[0] for b in floats) == [4, 5, 6]
    buffer = floats[0].values
    while isinstance(buffer.base, np.ndarray):
        buffer = buffer.base
    assert all(np.shares_memory(b.values, buffer) for b in floats)

    row = out.loc[3, landmarks + aus]
    held = row.to_numpy()
    held = held if held.base is None else held.base
    assert held.nbytes <= 10 * 4


def test_row_reads_do_not_keep_a_copy_of_the_table():
    """`fex.loc[row, columns]` on a one-block Fex (after copy() or read_feat)
    must not return a view of a copy of every row."""
    names = [f"c{i}" for i in range(40)]
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.random((500, 40), dtype=np.float32), columns=names)
    frame.insert(0, "input", "video.mp4")
    fex = Fex(frame, sampling_freq=30.0)
    scattered = names[3:9] + names[20:25] + [names[30], names[12]]

    row = fex.loc[7, scattered]

    expected = pd.DataFrame(fex).loc[7, scattered]
    assert row.name == 7 and list(row.index) == scattered
    assert row.dtype == expected.dtype
    np.testing.assert_array_equal(row.to_numpy(), expected.to_numpy())
    assert row.sampling_freq == 30.0
    assert fex.iloc[7][scattered].name == 7
    restored = pickle.loads(pickle.dumps(fex.iloc[7]))
    assert restored.name == 7 and restored.sampling_freq == 30.0
    assert pickle.loads(pickle.dumps(fex["c1"])).name == "c1"
    if int(pd.__version__.split(".")[0]) >= 3:
        held = row.to_numpy()
        held = held if held.base is None else held.base
        assert held.nbytes <= len(scattered) * 4
    assert list(fex.loc[7, ["input", "c1"]]) == list(pd.DataFrame(fex).loc[7, ["input", "c1"]])
    with pytest.raises(KeyError):
        fex.loc[10_000, scattered]


@pytest.mark.parametrize(
    "columns",
    [
        ["c3", "c3", "c1"],
        ["input", "c2"],
        np.array(["c5", "c0"]),
        pd.Index(["c4", "c4"]),
        [True, False, True, False, False, False, False],
        iter(["c2", "c0"]),
    ],
    ids=["repeated", "mixed", "array", "index", "mask", "iterator"],
)
def test_row_reads_match_pandas(columns):
    frame = pd.DataFrame(
        np.arange(30, dtype=np.float32).reshape(5, 6), columns=[f"c{i}" for i in range(6)]
    )
    frame.insert(0, "input", "video.mp4")
    keys = list(columns) if not isinstance(columns, (list, np.ndarray, pd.Index)) else columns
    expected = frame.loc[2, keys]

    got = Fex(frame).loc[2, iter(keys) if keys is not columns else columns]

    assert list(got.index) == list(expected.index)
    assert list(got) == list(expected)
    assert got.dtype == expected.dtype and got.name == expected.name


def test_row_reads_with_duplicate_column_labels_match_pandas():
    frame = pd.DataFrame(np.arange(20, dtype=np.float32).reshape(5, 4), columns=list("abac"))
    expected = frame.loc[2, ["a", "a"]]
    got = Fex(frame).loc[2, ["a", "a"]]
    assert list(got.index) == list(expected.index) and list(got) == list(expected)


def test_a_row_label_matching_several_rows_returns_them_all():
    frame = pd.DataFrame(
        np.arange(10, dtype=np.float32).reshape(5, 2),
        columns=["a", "b"],
        index=pd.date_range("2020-01-01", periods=5),
    )
    got = Fex(frame).loc["2020-01", ["b", "a"]]
    pd.testing.assert_frame_equal(pd.DataFrame(got), frame.loc["2020-01", ["b", "a"]])


def test_compute_identities_leaves_the_original_untouched():
    rng = np.random.default_rng(0)
    people = rng.normal(size=(3, 16))
    emb = np.repeat(people, 4, axis=0) + 0.01 * rng.normal(size=(12, 16))
    cols = [f"Identity_{i + 1}" for i in range(16)]
    fex = Fex(pd.DataFrame(emb.astype(np.float32), columns=cols), identity_columns=cols)
    fex["Identity"] = "unset"
    labelled = fex.compute_identities(threshold=0.5)
    assert labelled["Identity"].tolist() == [f"Person_{i // 4}" for i in range(12)]
    assert fex["Identity"].tolist() == ["unset"] * 12


def test_compute_identities_on_a_csv_fex_does_not_warn(tmp_path):
    """A Fex read from CSV has one block per column; adding Identity to it
    must not raise pandas' fragmentation warning."""
    rng = np.random.default_rng(0)
    columns = {f"Identity_{i}": rng.standard_normal(6) for i in range(1, 151)}
    pd.DataFrame({**columns, "frame": np.arange(6)}).to_csv(tmp_path / "f.csv", index=False)
    fex = Fex(pd.read_csv(tmp_path / "f.csv"), identity_columns=list(columns))

    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        labelled = fex.compute_identities(threshold=0.4)
    assert labelled["Identity"].notna().all()


def test_detect_rejects_unknown_arguments():
    """A misspelled argument must raise, not be swallowed by **kwargs."""
    from feat import Detectorv1, Detectorv2

    for cls in (Detectorv1, Detectorv2):
        params = inspect.signature(cls.detect).parameters
        assert "save" in params
        assert all(p.kind is not p.VAR_KEYWORD for p in params.values())
