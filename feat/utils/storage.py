"""Collect detection results batch by batch without holding them all in RAM.

A long video produces far more output than fits comfortably in memory
(``Detectorv2`` emits about 9 KB per face). ``FexStore`` keeps small results in
RAM and, past ``PYFEAT_SPILL_GB`` (default 1), moves the float32 columns to a
memory-mapped temporary file. The DataFrame it returns is an ordinary one whose
values the OS pages in and out on demand.
"""

import atexit
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PARQUET_SUFFIXES = (".parquet", ".pq")
CSV_SUFFIXES = (".csv", ".tsv")
HDF_SUFFIXES = (".h5", ".hdf5", ".hdf")
_METADATA_KEY = b"pyfeat"
# Parquet stores every column of every row group separately, so with ~2,000
# columns small row groups are slow to write and read: buffer to at least this.
_PARQUET_ROW_GROUP = 1024


def spill_threshold_bytes():
    return int(float(os.environ.get("PYFEAT_SPILL_GB", 1.0)) * 2**30)


def _is_ram_backed(path):
    """True if ``path`` is on tmpfs/ramfs (Linux), where a file costs RAM."""
    try:
        with open("/proc/mounts") as f:
            mounts = [line.split()[1:3] for line in f]
    except OSError:
        return False
    path = os.path.realpath(path)
    best = max(
        (m for m in mounts if path == m[0] or path.startswith(m[0].rstrip("/") + "/")),
        key=lambda m: len(m[0]),
        default=None,
    )
    return best is not None and best[1] in ("tmpfs", "ramfs")


def spill_dir():
    """Directory for spill files: ``PYFEAT_TMPDIR``, else the system temp
    directory unless that is RAM-backed, in which case ``/var/tmp``."""
    override = os.environ.get("PYFEAT_TMPDIR")
    if override:
        return override
    default = tempfile.gettempdir()
    if _is_ram_backed(default) and os.access("/var/tmp", os.W_OK):
        return "/var/tmp"
    return default


class _Float32Spill:
    """Append-only float32 file, memory-mapped as ``[rows, cols]`` once complete."""

    def __init__(self, n_cols):
        fd, self.path = tempfile.mkstemp(prefix="pyfeat-", suffix=".f32", dir=spill_dir())
        self._file = os.fdopen(fd, "wb")
        self.n_cols = n_cols
        self.n_rows = 0

    def write(self, block):
        self._file.write(memoryview(np.ascontiguousarray(block, dtype=np.float32)))
        self.n_rows += len(block)

    def _remove(self):
        with contextlib.suppress(OSError):
            os.unlink(self.path)

    def discard(self):
        self._file.close()
        self._remove()

    def open(self):
        self._file.close()
        mapped = np.memmap(
            self.path, dtype=np.float32, mode="r+", shape=(self.n_rows, self.n_cols)
        )
        if sys.platform == "win32":
            # Windows cannot delete a mapped file; remove it at exit instead.
            atexit.register(self._remove)
        else:
            # The mapping keeps the data alive; the name goes now, so the
            # space is reclaimed as soon as the result is garbage collected.
            self._remove()
        return mapped


def _json_metadata(metadata):
    out = {}
    for key, value in (metadata or {}).items():
        if isinstance(value, Path):
            value = str(value)
        try:
            json.dumps(value)
        except TypeError:
            continue
        out[key] = value
    return out


def _pyarrow():
    try:
        import pyarrow
        import pyarrow.parquet
    except ImportError as e:
        raise ImportError(
            "Reading and writing Parquet needs pyarrow: pip install pyarrow"
        ) from e
    return pyarrow


class _CsvSink:
    def __init__(self, path, metadata=None):
        self.path = path
        self._sep = "\t" if Path(path).suffix.lower() == ".tsv" else ","
        self._started = False

    def write(self, df):
        # The first batch truncates: appending to a file left by an earlier run
        # would bury a second header row in the data.
        df.to_csv(
            self.path,
            mode="a" if self._started else "w",
            header=not self._started,
            index=False,
            sep=self._sep,
        )
        self._started = True

    def close(self):
        pass


class _ParquetSink:
    def __init__(self, path, metadata=None):
        self.path = path
        self._pa = _pyarrow()
        self._metadata = _json_metadata(metadata)
        self._writer = None
        self._schema = None
        self._pending = []
        self._pending_rows = 0

    def _table(self, df):
        pa = self._pa
        is_f32 = np.array([dtype == np.float32 for dtype in df.dtypes])
        # One contiguous copy of the float32 block, a row per column: building
        # ~2,000 pandas Series to hand over one column each is far slower.
        floats = iter(np.ascontiguousarray(df.iloc[:, np.flatnonzero(is_f32)].to_numpy().T))
        arrays, fields = [], []
        for position, name in enumerate(df.columns.tolist()):
            if is_f32[position]:
                array = pa.array(next(floats))
            else:
                column = df.iloc[:, position]
                if pd.api.types.is_numeric_dtype(column.dtype):
                    array = pa.array(column.to_numpy())
                else:
                    # Text columns may hold NaN for "none" (e.g. Identity on a
                    # no-face row), and a batch can be all NaN: always a string.
                    array = pa.array(
                        column.to_numpy(dtype=object), type=pa.string(), from_pandas=True
                    )
            arrays.append(array)
            fields.append(pa.field(str(name), array.type))
        if self._schema is None:
            self._schema = pa.schema(
                fields, metadata={_METADATA_KEY: json.dumps(self._metadata)}
            )
        return pa.Table.from_arrays(arrays, schema=self._schema)

    def _flush(self):
        if not self._pending:
            return
        table = self._table(pd.concat(self._pending, ignore_index=True))
        if self._writer is None:
            # Byte-stream-split suits float columns: on real Detectorv2 output
            # it is ~30% smaller than dictionary encoding, and faster.
            floats = [
                f.name for f in self._schema if self._pa.types.is_floating(f.type)
            ]
            self._writer = self._pa.parquet.ParquetWriter(
                self.path,
                self._schema,
                compression="zstd",
                use_dictionary=False,
                use_byte_stream_split=floats,
            )
        self._writer.write_table(table)
        self._pending, self._pending_rows = [], 0

    def write(self, df):
        self._pending.append(pd.DataFrame(df))
        self._pending_rows += len(df)
        if self._pending_rows >= _PARQUET_ROW_GROUP:
            self._flush()

    def close(self):
        self._flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def open_sink(path, metadata=None):
    """Streaming writer for ``path``, chosen by its extension."""
    suffix = Path(path).suffix.lower()
    if suffix in PARQUET_SUFFIXES:
        return _ParquetSink(path, metadata)
    if suffix in CSV_SUFFIXES:
        return _CsvSink(path, metadata)
    raise ValueError(
        f"Cannot stream results to {str(path)!r}: use a .parquet or .csv file name."
    )


# pandas 2 merges same-typed blocks into one on concat, copying them (and so
# loading a memory-mapped result into RAM); pandas 3 leaves them as views.
_KEEPS_BLOCKS = int(pd.__version__.split(".")[0]) >= 3


def _feature_runs(columns, groups):
    """(start, stop) runs of consecutive ``columns`` in the same feature group."""
    def group_of(column):
        return next((i for i, group in enumerate(groups) if column in group), -1)

    runs, start = [], 0
    labels = [group_of(column) for column in columns]
    for position in range(1, len(columns) + 1):
        if position == len(columns) or labels[position] != labels[start]:
            runs.append((start, position))
            start = position
    return runs


class FexStore:
    """Collects per-batch result DataFrames into one DataFrame.

    Every batch must have the same columns. float32 columns are held together
    as one matrix, in RAM until they exceed ``spill_bytes`` and in a
    memory-mapped temporary file after that; the few remaining columns
    (file name, frame number, labels) stay in RAM. If ``save`` is given, each
    batch is also written to that file as it arrives.

    Use as a context manager so the ``save`` file is closed, and a spill file
    removed, if the run is interrupted.
    """

    def __init__(self, save=None, metadata=None, spill_bytes=None):
        self._sink = open_sink(save, metadata) if save else None
        self._groups = [
            set(columns)
            for columns in (metadata or {}).values()
            if isinstance(columns, (list, tuple))
        ]
        self._spill_bytes = spill_threshold_bytes() if spill_bytes is None else spill_bytes
        self._columns = None
        self._index = None
        self._float_cols = None
        self._other_cols = None
        self._chunks = []
        self._chunk_bytes = 0
        self._others = []
        self._spill = None
        self.spilled = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def append(self, df):
        if self._columns is None:
            self._index = df.columns
            self._columns = df.columns.tolist()
            is_f32 = np.array([dtype == np.float32 for dtype in df.dtypes])
            # Positions, not names: looking up ~2,000 labels on every batch
            # costs more than everything else here put together.
            self._float_pos = np.flatnonzero(is_f32)
            self._other_pos = np.flatnonzero(~is_f32)
            self._float_cols = [self._columns[i] for i in self._float_pos]
            self._other_cols = [self._columns[i] for i in self._other_pos]
        elif df.columns is not self._index and not df.columns.equals(self._index):
            raise ValueError("Every batch of results must have the same columns.")
        if self._sink is not None:
            self._sink.write(df)
        self._others.append(
            pd.DataFrame(df.iloc[:, self._other_pos]).reset_index(drop=True)
        )
        block = df.iloc[:, self._float_pos].to_numpy(dtype=np.float32)
        if self._spill is not None:
            self._spill.write(block)
            return
        self._chunks.append(block)
        self._chunk_bytes += block.nbytes
        if self._chunk_bytes > self._spill_bytes:
            self._spill = _Float32Spill(len(self._float_cols))
            self.spilled = True
            for chunk in self._chunks:
                self._spill.write(chunk)
            self._chunks = []

    def finish(self):
        """The collected results as one DataFrame, in the original column order."""
        if self._columns is None:
            raise ValueError("No results to collect: the input had no frames.")
        if self._sink is not None:
            self._sink.close()
            self._sink = None
        if self._spill is not None:
            matrix, self._spill = self._spill.open(), None
        else:
            matrix = np.concatenate(self._chunks)
            self._chunks = []
        # One block per feature group, each a view of `matrix`. pandas answers
        # `fex.loc[row, columns]` by taking the columns first: a run of columns
        # inside a block is a view, but a scattered subset of one wide block is
        # a copy of every row, kept alive by the row it returns. A single
        # 2,000-column block made per-row reads of AUs or landmarks use memory
        # quadratic in the number of rows.
        runs = _feature_runs(self._float_cols, self._groups) if _KEEPS_BLOCKS else []
        if len(runs) > 1:
            out = pd.concat(
                [
                    pd.DataFrame(matrix[:, a:b], columns=self._float_cols[a:b], copy=False)
                    for a, b in runs
                ],
                axis=1,
            )
        else:
            out = pd.DataFrame(matrix, columns=self._float_cols, copy=False)
        if self._other_cols:
            others = pd.concat(self._others, ignore_index=True).infer_objects()
            # insert() adds a column without copying the float32 block.
            for position, column in enumerate(self._columns):
                if column in others.columns:
                    out.insert(position, column, others[column])
        self._others = []
        return out

    def close(self):
        if self._sink is not None:
            self._sink.close()
            self._sink = None
        if self._spill is not None:
            self._spill.discard()
            self._spill = None


def write_frame(df, path, metadata=None, chunk_rows=4096, **kwargs):
    """Write ``df`` to ``path`` in the format its extension names, a chunk of
    rows at a time for Parquet and CSV so a memory-mapped frame is never
    loaded whole."""
    suffix = Path(path).suffix.lower()
    if suffix in HDF_SUFFIXES:
        pd.DataFrame(df).to_hdf(path, **{"key": "fex", "mode": "w", **kwargs})
        return
    if suffix in CSV_SUFFIXES and kwargs:
        pd.DataFrame(df).to_csv(path, **{"index": False, **kwargs})
        return
    if suffix not in PARQUET_SUFFIXES + CSV_SUFFIXES:
        raise ValueError(
            f"Unknown file type {suffix!r}: use .parquet, .csv, .tsv or .h5."
        )
    if kwargs:
        raise TypeError(f"Unexpected arguments for a Parquet file: {sorted(kwargs)}")
    sink = open_sink(path, metadata)
    try:
        for start in range(0, max(len(df), 1), chunk_rows):
            sink.write(pd.DataFrame(df.iloc[start : start + chunk_rows]))
    finally:
        sink.close()


def read_parquet_frame(path):
    """Read a Parquet file a row group at a time. Returns ``(DataFrame,
    metadata)``; the DataFrame is memory-mapped when it is large, and
    ``metadata`` is empty for files py-feat did not write."""
    pa = _pyarrow()
    source = pa.parquet.ParquetFile(path)
    raw = (source.schema_arrow.metadata or {}).get(_METADATA_KEY)
    metadata = json.loads(raw) if raw else {}
    with FexStore() as store:
        for group in range(source.num_row_groups):
            store.append(source.read_row_group(group).to_pandas())
        if source.num_row_groups == 0:
            return source.schema_arrow.empty_table().to_pandas(), metadata
        return store.finish(), metadata
