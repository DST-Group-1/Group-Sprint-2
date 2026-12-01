# Group-Sprint-2: identifying molecules from mass spectra, at scale

Data Science Toolbox, Assessed Coursework 2 ("Data at Scale"), University of Bristol.

How well can neural networks identify a molecule from its tandem mass spectrum (MS/MS), and how do
accuracy and computational cost change as the training data grows towards 1000 times its current
size? We use the training set of Kaggle's
[CASMI26 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(2.5 million labelled spectra, 3 GB), and compare three neural approaches with a classical
baseline, each run on 5%, 9% and 100% of the data and scored on a held-out test set.

## Project group

| Member | Evidence Folder | Contribution |
| --- | --- | --- |
| Luke Devlin | [`LukeD/`](LukeD) | Data download, exploration, cleaning and the validation/test split; loading and scaling benchmarks of the data pipeline (Polars, joblib, PySpark); the BluePebble HPC pipeline for the 100% runs; the held-out test set; the cross-model comparisons |
| Thomas Finch | [`ThomasF/`](ThomasF) | Fingerprint MLP, trained from scratch: model, ablations, scaling with data volume and model size, compute needed for 1000× the data |
| Michael McDonagh | [`MichaelM/`](MichaelM) | The shared 5% and 9% training/validation splits; DreaMS (pretrained transformer), frozen and fine-tuned |
| David Alufi | [`DavidA/`](DavidA) | A 1D CNN from scratch (a dead end, in `DavidA/cnn_outputs/`), then MS2DeepScore (pretrained Siamese network) at 5%, 9% and 100% |
| Morgan Lee | [`MorganL/`](MorganL) | Classical spectral-matching baseline (cosine similarity, no neural network) |

This project has a 20/20/20/20/20 equity split between the five group members.

Each member's evidence folder is their working documentation and may contain dead ends and earlier
versions. The files to be assessed are in `report/`, and their authors are given in the reading
order below.

## Reading order and requirements

### 1. Preparation

**Software.** The strands pin incompatible package versions, so three Python environments are
needed:

| Environment | Used by | Install |
| --- | --- | --- |
| main | 01a, 02a, 02b, 05a–05d, 07a, 07b, 07c | Python 3.14: `pip install -r requirements.txt torch` (`torch` is not in `requirements.txt`) |
| DreaMS | 04a–04c | Python 3.11: `git clone https://github.com/pluskal-lab/DreaMS && pip install -e DreaMS`, then `pip install "torch==2.2.1" scikit-learn pandas pyarrow matplotlib` |
| MS2DeepScore | 06a–06c | Python 3.12: `pip install "numpy==2.2.6" "matchms==0.30.2" "ms2deepscore==2.5.5" pandas pyarrow matplotlib ipywidgets` |

The classical baseline (03a, 07d) needs R with `arrow`, `dplyr`, `jsonlite` and `rmarkdown`. Where
`arrow` will not install, `MorganL/parquet_to_rbin.py` converts the data for base R. A GPU is
needed for DreaMS and MS2DeepScore, and is optional for the MLP.

**Data (manual step).** The data is licensed CC BY-NC 4.0 and is not in the repository.

1. Create a Kaggle account, accept the
   [competition rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules),
   and put a Kaggle API token in `~/.kaggle/`.
2. Run 01a. It downloads the competition files into `enveda-CASMI26-molecule-id-mass-spectra/`
   (`python LukeD/download_dataset.py` does the download alone) and writes the cleaned data that
   every other file reads to `enveda-CASMI26-molecule-id-mass-spectra-derived/`.
3. Run 02a and 02b to write the training/validation splits to `model_datasets/`.

**Pretrained weights (manual step).**

- DreaMS: `ssl_model.ckpt` (1.4 GB) from [Zenodo record 10997887](https://zenodo.org/records/10997887),
  md5 `4deee91dd4486c2b6cbcde1f200b8f50`.
- MS2DeepScore: the pretrained `ms2deepscore_model.pt` (MS2DeepScore 2.5.5), from
  [Zenodo record 17826783](https://zenodo.org/records/17826783).

**Paths (manual step).** The files in `report/` are unedited copies of the members' notebooks, so
the data, split and weight paths in each one's first settings cell may need pointing at the
folders above. In particular, 02a and 02b look for the cleaned data under the name
`enveda-CASMI26-molecule-id-mass-spectra` (point `folder_name` at the `-derived` folder); the
DreaMS notebooks set `DREAMS_CHECKPOINT` to a Windows path; and 03a asks for `molecules.parquet`
from the `-derived` folder in a file dialog.

**The 100% runs (manual step, only to reproduce them).** These were Slurm batch jobs on the
University of Bristol's BluePebble cluster, which wait in the cluster's queue; fine-tuned DreaMS
alone takes 15–24 h on an RTX 2080. Their results are committed, and the comparison scripts read
those. To rerun them, follow [`LukeD/bluepebble/README.md`](LukeD/bluepebble/README.md):
`setup_login_node.sh` builds the environments and downloads the data and DreaMS weights, then
`submit_all.sh` submits the jobs.

### 2. Report content

Read the group report, [`report/00-Sprint_2_report.pdf`](report/00-Sprint_2_report.pdf), first (all
five members). The supplement in `report/Supplement/` holds the code behind it, in
reading order. Executed notebooks keep their outputs, so they can be read without rerunning.

| # | File | Author | Purpose |
| --- | --- | --- | --- |
| 01a | `EDA_code/01a-data-and-validation.ipynb` | Luke | Data downloading; exploration (libraries, instruments, adducts, mass error, noise floors, how training differs from test); comparison with alternative datasets; cleaning and binning; the split by molecule into validation and test sets with three simulated test classes; writes the cleaned data. A few minutes, under 5 GB of memory |
| 02a | `Data_split_code/02a-5%_data_split.ipynb` | Michael | The shared 5% training sample (5% of each part file) and the shared validation set |
| 02b | `Data_split_code/02b-9%_data_split.ipynb` | Michael | Adds a further 4% to make the 9% training set, keeping the validation set fixed |
| 03a | `Classical_code/03a-Classical_Baseline.rmd` | Morgan | Classical cosine spectral matching (20 ppm precursor window, same adduct) at 5%, 9% and 100%: the baseline the networks are compared with. Knitted output: `MorganL/knittedsuppanalysis.pdf` |
| 04a | `DreaMS_code/04a-Frozen_DreaMS_executed_analysed.ipynb` | Michael | DreaMS with a frozen encoder: only a new classification head is trained (5%) |
| 04b | `DreaMS_code/04b-Tuned_DreaMS_executed_analysed.ipynb` | Michael | DreaMS fine-tuned end to end (5%; 1.5 h on an RTX 4080) |
| 04c | `DreaMS_code/04c-DreaMS_tuned_scaled_executed.ipynb` | Michael | Fine-tuned DreaMS at 9%, with runtime and accuracy compared with 5% on the same validation spectra |
| 05a | `MLP_code/05a-fingerprint-mlp-bluepebble-100pct.ipynb` | Thomas | The MLP notebook executed on BluePebble with the 100% split (section 13) |
| 05b | `MLP_code/05b-fingerprint-mlp-bluepebble-100pct-test.ipynb` | Thomas, Luke | As 05a, plus section 15: the trained models scored once on the held-out test set |
| 05c | `MLP_code/05c-fingerprint-mlp.ipynb` | Thomas | **Start here for the MLP.** The model and its maths, ablations, scaling with data volume (power-law fits) and model size, and what 1000× the data would need. Saved runs are loaded rather than retrained (`RETRAIN = True` forces training) |
| 05d | `MLP_code/05d-fingerprint-mlp_9pct.ipynb` | Thomas | The MLP on the shared 9% split |
| 06a | `MS2DeepScore_code/06a-ms2deepscore_5pct_executed.ipynb` | David | MS2DeepScore embedding search with the 5% training spectra as the reference library |
| 06b | `MS2DeepScore_code/06b-ms2deepscore_9pct_executed.ipynb` | David | The same at 9% |
| 06c | `MS2DeepScore_code/06c-ms2deepscore_100pct_executed.ipynb` | David | The same at 100%, run on BluePebble |
| 07a | `Comparison_code/07a-100%_data_split.ipynb` | Luke | Builds the 100% split, keeping the validation set fixed |
| 07b | `Comparison_code/07b-compare_models_100pct.py` | Luke | All four methods trained on 100%, compared on the same validation spectra. Writes `LukeD/results/model_comparison_100pct.csv` |
| 07c | `Comparison_code/07c-compare_models_test.py` | Luke | All four compared on the held-out test set, by test class: the report's final results. Writes `LukeD/results/model_comparison_test.csv` |
| 07d | `Comparison_code/07d-classical_score_test.R` | Luke, Morgan | Morgan's classical search, unchanged, scored on the test set after checking it reproduces his validation results. Usage is in the script's header |

Run 07b and 07c from the repository root, e.g.
`python report/Supplement/Comparison_code/07c-compare_models_test.py`. They read the result files
committed in the member folders, so they need neither a GPU nor the data.

Also referred to by the report, in the member folders:

- `LukeD/02-loading-and-scaling.ipynb` (Luke): how loading and cleaning time and memory grow with
  data volume and cores, for one process, Polars threads, joblib and PySpark, with Amdahl's law
  fitted to the speed-ups.
- `LukeD/bluepebble/make_test_split.py` (Luke): builds the held-out test set and checks that none
  of it is in any training or validation split.
