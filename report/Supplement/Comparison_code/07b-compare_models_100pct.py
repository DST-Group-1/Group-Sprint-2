#!/usr/bin/env python3
"""Compare the four Sprint 2 methods on the same validation spectra (100% training split).

Run from the repo root (Group-Sprint-2) once the BluePebble results are in place:

    python LukeD/07a-compare_models_100pct.py

Prints the comparison table and writes it to LukeD/results/model_comparison_100pct.csv.

Task: rank the true molecule of each validation spectrum among the molecules in the 100%
training split (model_datasets/stage_3_100pct/train.parquet, 2,273,309 spectra, 271,040
molecules).

- Fine-tuned DreaMS: closed-set classifier over the training molecules. Its predictions file
  records only the top prediction, so it gets top-1 only. It drops the 183 validation spectra
  whose molecule is not in training, leaving 22,780 of 22,963.
- Fingerprint MLP: Thomas's "known molecules, all training molecules" setting, which ranks the
  same 271,040 molecules with no mass window. Joined to DreaMS row by row on (row_id,
  InChIKey14). Its "training molecules within +-10 ppm" setting is reported as a separate row,
  because it uses the precursor mass.
- Classical baseline: Morgan's cosine matching (MorganL/Classical_Baseline.Rmd). It keeps only
  reference spectra within 20 ppm of the query's precursor mass and with the same adduct, so,
  like the MLP's +-10 ppm setting, it uses the precursor mass. Joined row by row on (row_id,
  InChIKey14).
  Morgan's run used the original build of the shared split, while the 100% runs of the other
  models used the BluePebble rebuild. The two validation sets have the same size but share only
  8,756 spectra (8 of the 20 part files), so the classical baseline is compared on those.
- MS2DeepScore: pretrained embeddings, nearest-neighbour search over all training spectra with
  no mass window. David's notebook scores it only on the 10,029 validation spectra whose
  molecule appears in the 5% training sample. Its file has no row_id, so the shared subset is
  matched by molecule and checked by the number of spectra per molecule (they must agree for
  every molecule).
"""

import argparse
from pathlib import Path

import pandas as pd

DREAMS = "MichaelM/validation_results_bluepebble/dreams_100pct_3epochs/validation_predictions.csv"
MLP = "ThomasF/results_bluepebble/mlp/group_stage_3_100pct/val_spectra.parquet"
MS2DS = "DavidA/results_bluepebble/100pct/100pct_predictions.csv"
CLASSICAL = "MorganL/results/shared_100pct_predictions.csv"
MLP_KNOWN = "known molecules, all training molecules"
MLP_WINDOW = "known molecules, training molecules within ±10 ppm"
MLP_UNSEEN = "unseen molecules, training + validation molecules"


def as_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def row(subset, model, df, mol_col, hits, mass="no"):
    """One table row: per-spectrum hit rates plus top-1 averaged per molecule."""
    out = {
        "subset": subset,
        "model": model,
        "uses_precursor_mass": mass,
        "spectra": len(df),
        "molecules": df[mol_col].nunique(),
    }
    for k in (1, 5, 25):
        out[f"top{k}"] = df[hits[k]].mean() if k in hits else float("nan")
    out["top1_molecule_averaged"] = df.groupby(mol_col)[hits[1]].mean().mean()
    return out


def join_rows(left, right, cols, suffix):
    """Attach one model's hit columns to `left`, matched one to one on (row_id, InChIKey14)."""
    right = right[cols].rename(columns={c: f"{c}_{suffix}" for c in cols if c.startswith("hit")})
    j = left.merge(
        right,
        left_on=["row_id", "true_inchikey14"],
        right_on=["row_id", cols[1]],
        how="inner",
        validate="one_to_one",
    )
    if cols[1] != "true_inchikey14":
        j = j.drop(columns=cols[1])
    assert len(j) == len(left), f"{suffix}: only {len(j)} of {len(left)} rows matched"
    return j


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="repo root (default: current directory)",
    )
    ap.add_argument(
        "--out", type=Path, default=Path("LukeD/results/model_comparison_100pct.csv")
    )
    args = ap.parse_args()
    repo = args.repo

    dreams = pd.read_csv(repo / DREAMS, dtype={"source_part": str})
    dreams["hit1"] = as_bool(dreams["correct"]).astype(float)
    dreams = dreams[["row_id", "true_inchikey14", "hit1"]].rename(columns={"hit1": "hit1_dreams"})

    mlp_all = pd.read_parquet(repo / MLP)
    mlp = mlp_all[mlp_all.setting == MLP_KNOWN]
    mlp_window = mlp_all[mlp_all.setting == MLP_WINDOW]
    mlp_unseen = mlp_all[mlp_all.setting == MLP_UNSEEN]

    classical = pd.read_csv(repo / CLASSICAL)
    classical = classical.rename(columns={"molecule": "inchikey14", "top1": "hit1", "top5": "hit5", "top25": "hit25"})

    ms = pd.read_csv(repo / MS2DS)
    cands = ms.predicted_top25.fillna("").str.split(";")
    for k in (1, 5, 25):
        ms[f"hit{k}"] = [float(t in c[:k]) for t, c in zip(ms.target_inchikey14, cands)]
    assert (ms.hit1 == (ms.top1 == ms.target_inchikey14)).all(), (
        "MS2DS top1 column disagrees with its top-25 list"
    )

    # DreaMS and the MLP (both settings) on every DreaMS-eligible spectrum, matched row by row.
    hits = ["hit1", "hit5", "hit25"]
    j = join_rows(dreams, mlp, ["row_id", "inchikey14", *hits], "mlp")
    j = join_rows(j, mlp_window, ["row_id", "inchikey14", *hits], "window")
    assert len(j) == len(mlp) == len(mlp_window), "MLP settings cover different spectra"

    # The MS2DeepScore subset: same molecules, and the same number of spectra for each one.
    def ms2ds_subset(df):
        """Rows of df whose molecules MS2DeepScore scored on exactly the same spectra."""
        n_ms = ms.target_inchikey14.value_counts()
        n_df = df.true_inchikey14.value_counts()
        mols = [m for m in n_ms.index if n_df.get(m, 0) == n_ms[m]]
        return df[df.true_inchikey14.isin(mols)], ms[ms.target_inchikey14.isin(mols)]

    sub, ms_sub = ms2ds_subset(j)
    assert len(ms_sub) == len(ms), "MS2DeepScore was not scored on a subset of these spectra"

    # The classical baseline: only the spectra that are in both builds of the validation set.
    cl = classical[["row_id", "inchikey14", *hits]].rename(columns={h: f"{h}_classical" for h in hits})
    both = j.merge(cl, left_on=["row_id", "true_inchikey14"], right_on=["row_id", "inchikey14"],
                   how="inner", validate="one_to_one").drop(columns="inchikey14")
    # MS2DeepScore within that overlap: keep a molecule only if all of its MS2DeepScore spectra
    # are in the overlap, so every model is scored on the same spectra.
    sub_mols = set(sub.true_inchikey14)
    n_sub = sub.true_inchikey14.value_counts()
    n_both = both[both.true_inchikey14.isin(sub_mols)].true_inchikey14.value_counts()
    keep = [m for m in n_both.index if n_both[m] == n_sub[m]]
    both_ms = both[both.true_inchikey14.isin(keep)]
    ms_both = ms[ms.target_inchikey14.isin(keep)]
    assert len(both_ms) == len(ms_both), "MS2DeepScore overlap does not match spectrum for spectrum"

    def hit_map(suffix):
        return {1: f"hit1_{suffix}", 5: f"hit5_{suffix}", 25: f"hit25_{suffix}"}

    def model_rows(name, df, classical_too):
        out = [
            row(name, "Fingerprint MLP", df, "true_inchikey14", hit_map("mlp")),
            row(name, "Fine-tuned DreaMS", df, "true_inchikey14", {1: "hit1_dreams"}),
            row(name, "Fingerprint MLP, ±10 ppm", df, "true_inchikey14", hit_map("window"), mass="±10 ppm"),
        ]
        if classical_too:
            out.append(row(name, "Classical baseline", df, "true_inchikey14", hit_map("classical"),
                           mass="20 ppm + adduct"))
        return out

    ms_hits = {1: "hit1", 5: "hit5", 25: "hit25"}
    full = f"all DreaMS-eligible spectra ({len(j):,})"
    shared = f"MS2DeepScore subset ({len(sub):,})"
    overlap = f"in both validation builds ({len(both):,})"
    overlap_ms = f"in both builds, MS2DeepScore subset ({len(both_ms):,})"
    rows = model_rows(full, j, False)
    rows.append(row(shared, "MS2DeepScore", ms, "target_inchikey14", ms_hits))
    rows += model_rows(shared, sub, False)
    rows += model_rows(overlap, both, True)
    rows.append(row(overlap_ms, "MS2DeepScore", ms_both, "target_inchikey14", ms_hits))
    rows += model_rows(overlap_ms, both_ms, True)
    if len(mlp_unseen):
        rows.append(
            row(
                f"unseen molecules ({len(mlp_unseen):,}; MLP only)",
                "Fingerprint MLP",
                mlp_unseen,
                "inchikey14",
                ms_hits,
            )
        )

    table = pd.DataFrame(rows)
    out = args.out if args.out.is_absolute() else repo / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    with pd.option_context(
        "display.width", 160, "display.float_format", "{:.4f}".format
    ):
        print(table.to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
