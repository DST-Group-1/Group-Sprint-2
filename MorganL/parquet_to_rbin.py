#!/usr/bin/env python3
"""Write the columns Morgan's classical baseline reads into plain binary files that base R can read.

Only needed where R's arrow package is not installed. classical_score_test.R reads these files with
readBin() and rebuilds exactly the data frame that arrow::read_parquet() would give: the same values
(float32 intensities widened to double, as arrow does), the same list columns.

    python parquet_to_rbin.py <derived dir> <out dir>

Writes <out>/train.* (all of spectra_train) and <out>/test.* (heldout.parquet, split == "test"),
plus <out>/test.labels.csv (row_id, sim_class, pool).
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

COLUMNS = ["row_id", "inchikey14", "precursor_mz", "adduct", "bins", "bin_intensities"]


def write(table, out: Path, name: str):
    n = table.num_rows
    lengths = pc.list_value_length(table["bins"]).to_numpy(zero_copy_only=False).astype(np.int32)
    lengths2 = pc.list_value_length(table["bin_intensities"]).to_numpy(zero_copy_only=False).astype(np.int32)
    assert (lengths == lengths2).all(), "bins and bin_intensities differ in length"
    flat_bins = pc.list_flatten(table["bins"]).to_numpy(zero_copy_only=False).astype(np.int32)
    flat_int = pc.list_flatten(table["bin_intensities"]).to_numpy(zero_copy_only=False).astype(np.float64)
    assert flat_bins.size == lengths.sum() == flat_int.size
    table["row_id"].to_numpy().astype(np.int32).tofile(out / f"{name}.row_id.i32")
    table["precursor_mz"].to_numpy().astype(np.float64).tofile(out / f"{name}.precursor_mz.f64")
    lengths.tofile(out / f"{name}.lengths.i32")
    flat_bins.tofile(out / f"{name}.bins.i32")
    flat_int.tofile(out / f"{name}.bin_intensities.f64")
    for col in ("inchikey14", "adduct"):
        values = table[col].to_pylist()
        assert all(v is not None and "\n" not in v for v in values), f"{col} has a missing value or newline"
        (out / f"{name}.{col}.txt").write_text("\n".join(values) + "\n")
    (out / f"{name}.n").write_text(f"{n} {flat_bins.size}\n")
    print(f"{name}: {n:,} spectra, {flat_bins.size:,} bins")


def main():
    derived, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    train = ds.dataset(sorted((derived / "spectra_train").glob("part-*.parquet"))).to_table(columns=COLUMNS)
    write(train, out, "train")
    heldout = pq.read_table(derived / "heldout.parquet", columns=COLUMNS + ["split", "sim_class", "pool"])
    test = heldout.filter(pc.equal(heldout["split"], "test"))
    write(test.select(COLUMNS), out, "test")
    test.select(["row_id", "sim_class", "pool"]).to_pandas().to_csv(out / "test.labels.csv", index=False)


if __name__ == "__main__":
    main()
