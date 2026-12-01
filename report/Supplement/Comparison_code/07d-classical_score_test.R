#!/usr/bin/env Rscript
# Score the classical baseline (MorganL/Classical_Baseline.Rmd) on the held-out test set, once.
#
# The search is Morgan's, copied unchanged from Classical_Baseline.Rmd: cosine_sparse, the indexed
# search_spectrum, make_mass_index, reciprocal_rank, and the per-query loop of evaluate_shared
# (20 ppm precursor window, same adduct, best cosine per molecule, ties broken by molecule id).
#
# Reference library: the 100% training split the three networks were trained on, i.e. LukeD/01's
#   spectra_train without the 22,963 validation spectra of the BluePebble build of the shared split
#   (--exclude). That is 2,273,309 spectra of 271,040 molecules, the same as the networks' runs.
# Queries: heldout.parquet, split == "test" (13,769 spectra of 2,998 molecules), as make_test_split.py.
#
# Before it looks at the test set it checks itself: it repeats a random sample of Morgan's saved 100%
# validation searches (MorganL/results/shared_100pct_predictions.csv) against his own reference
# library and stops unless every top-25 list is identical.
#
# Usage, from the repo root (needs the arrow and dplyr packages):
#   Rscript MorganL/classical_score_test.R \
#     --derived enveda-CASMI26-molecule-id-mass-spectra-derived \
#     --exclude MorganL/results/classical_100pct_test/validation_row_ids_100pct.csv \
#     --check-predictions MorganL/results/shared_100pct_predictions.csv --check-n 5000 \
#     --out MorganL/results/classical_100pct_test
# Without arrow, convert the parquet files first with MorganL/parquet_to_rbin.py and pass
# --rbin <its output folder> instead of --derived.
#
# Writes test_predictions.csv, test_molecules.csv, test_metrics_by_group.csv and test_metrics.json,
# in the same layout as the other models' test results.

suppressPackageStartupMessages({
  library(dplyr)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
arg <- function(name, default = NULL) {
  i <- match(paste0("--", name), args)
  if (is.na(i)) default else args[i + 1]
}
derived <- arg("derived")
rbin <- arg("rbin")
exclude_csv <- arg("exclude")
check_csv <- arg("check-predictions")
check_n <- as.integer(arg("check-n", "0"))   # 0 means every saved validation search
check_only <- "--check-only" %in% args       # stop after the self-check
out_dir <- arg("out")
stopifnot(!is.null(exclude_csv), !is.null(check_csv), !is.null(out_dir),
          xor(is.null(derived), is.null(rbin)))
started <- Sys.time()


# ---- From Classical_Baseline.Rmd, unchanged ---------------------------------------------------
cosine_sparse <- function(bins1, values1, bins2, values2) {

  # Find bins that occur in both spectra
  matches <- match(bins1, bins2)
  keep <- !is.na(matches)

  # Calculate the dot product
  numerator <- sum(values1[keep] * values2[matches[keep]])

  # Calculate the lengths
  norm1 <- sqrt(sum(values1^2))
  norm2 <- sqrt(sum(values2^2))

  if (norm1 == 0 || norm2 == 0) {
    return(0)
  }

  return(numerator / (norm1 * norm2))
}

search_spectrum <- function(query, reference, ppm = 20, index = NULL) {

  query_mz <- query$precursor_mz[1]
  query_adduct <- query$adduct[1]

  tolerance <- query_mz * ppm / 1000000
  lower <- query_mz - tolerance
  upper <- query_mz + tolerance

  if (!is.null(index)) {
    keys <- paste(query_adduct, seq(floor(lower), floor(upper)))
    rows <- unlist(index[keys], use.names = FALSE)
    reference <- reference[as.integer(rows), ]
  }

  keep <- which(
    reference$precursor_mz >= lower &
    reference$precursor_mz <= upper &
    reference$adduct == query_adduct
  )

  candidates <- reference[keep, ]

  if (nrow(candidates) == 0) {
    return(data.frame(molecule = character(0),
                      similarity = numeric(0)))
  }

  similarities <- numeric(nrow(candidates))

  for (i in seq_len(nrow(candidates))) {
    similarities[i] <- cosine_sparse(
      query$bins[[1]],
      query$bin_intensities[[1]],
      candidates$bins[[i]],
      candidates$bin_intensities[[i]]
    )
  }

  results <- data.frame(
    molecule = candidates$inchikey14,
    similarity = similarities
  )

  ranked <- aggregate(similarity ~ molecule,
                      data = results, FUN = max)

  ranked <- ranked[order(-ranked$similarity), ]

  return(ranked)
}

reciprocal_rank <- function(ranked, true_molecule) {

  position <- match(true_molecule, ranked$molecule)

  if (is.na(position)) {
    return(0)
  }

  correct_score <- ranked$similarity[position]

  # Count candidates with higher and equal scores
  higher <- sum(ranked$similarity > correct_score)
  tied <- sum(ranked$similarity == correct_score)

  # Possible ranks if ties are broken randomly
  ranks <- seq(higher + 1, higher + tied)

  scores <- ifelse(ranks <= 25, 1 / ranks, 0)

  return(mean(scores))
}

make_mass_index <- function(reference) {

  # Group spectra into 1 Da mass buckets
  mass_bin <- floor(reference$precursor_mz)

  # Combine adduct and mass bucket
  keys <- paste(reference$adduct, mass_bin)

  # Store the row numbers belonging to each bucket
  index <- split(seq_len(nrow(reference)), keys)

  return(index)
}
# ------------------------------------------------------------------------------------------------


# The per-query loop of evaluate_shared (Classical_Baseline.Rmd), unchanged except that it also
# keeps each query's full ranked list, for the per-molecule scores.
run_queries <- function(reference, validation, ppm = 20) {

  build_time <- system.time({
    index <- make_mass_index(reference)
  })

  n <- nrow(validation)
  top1 <- numeric(n)
  top5 <- numeric(n)
  top25 <- numeric(n)
  rr <- numeric(n)
  rr_ties <- numeric(n)
  n_candidates <- integer(n)
  correct_candidate <- logical(n)
  predictions <- character(n)
  position_all <- integer(n)
  ranked_all <- vector("list", n)

  search_time <- system.time({

    for (i in seq_len(n)) {

      query <- validation[i, ]

      if (!is.finite(query$precursor_mz[1]) ||
          is.na(query$adduct[1])) {
        next
      }

      ranked <- search_spectrum(
        query,
        reference,
        ppm = ppm,
        index = index
      )

      # Use molecule identifiers to break similarity ties
      ranked <- ranked[
        order(-ranked$similarity,
              ranked$molecule,
              method = "radix"),
      ]
      ranked_all[[i]] <- ranked

      true_molecule <- validation$inchikey14[i]

      position <- match(
        true_molecule,
        ranked$molecule
      )

      n_candidates[i] <- nrow(ranked)

      predictions[i] <- paste(
        head(ranked$molecule, 25),
        collapse = ";"
      )

      # Check whether the correct molecule was a candidate
      correct_candidate[i] <- !is.na(position)

      if (!is.na(position)) {

        position_all[i] <- position
        top1[i] <- as.numeric(position <= 1)
        top5[i] <- as.numeric(position <= 5)
        top25[i] <- as.numeric(position <= 25)

        if (position <= 25) {
          rr[i] <- 1 / position
        }

        rr_ties[i] <- reciprocal_rank(
          ranked,
          true_molecule
        )
      }
    }
  })

  list(
    results = data.frame(
      row_id = validation$row_id,
      molecule = validation$inchikey14,
      n_candidates = n_candidates,
      correct_candidate = correct_candidate,
      position = position_all,
      predicted_top25 = predictions,
      top1 = top1, top5 = top5, top25 = top25,
      MRR = rr, MRR_ties = rr_ties,
      stringsAsFactors = FALSE
    ),
    ranked = ranked_all,
    index_seconds = as.numeric(build_time["elapsed"]),
    search_seconds = as.numeric(search_time["elapsed"])
  )
}


# ---- Loading -------------------------------------------------------------------------------------
read_rbin <- function(dir, name) {
  nm <- scan(file.path(dir, paste0(name, ".n")), quiet = TRUE)
  n <- nm[1]
  m <- nm[2]
  rd <- function(suffix, what, size, len) {
    con <- file(file.path(dir, paste0(name, suffix)), "rb")
    on.exit(close(con))
    x <- readBin(con, what, n = len, size = size, endian = "little")
    stopifnot(length(x) == len)
    x
  }
  lengths <- rd(".lengths.i32", "integer", 4, n)
  group <- factor(rep.int(seq_len(n), lengths), levels = seq_len(n))
  df <- data.frame(
    row_id = rd(".row_id.i32", "integer", 4, n),
    inchikey14 = readLines(file.path(dir, paste0(name, ".inchikey14.txt"))),
    precursor_mz = rd(".precursor_mz.f64", "double", 8, n),
    adduct = readLines(file.path(dir, paste0(name, ".adduct.txt"))),
    stringsAsFactors = FALSE
  )
  df$bins <- unname(split(rd(".bins.i32", "integer", 4, m), group))
  df$bin_intensities <- unname(split(rd(".bin_intensities.f64", "double", 8, m), group))
  df
}

columns <- c("row_id", "inchikey14", "precursor_mz", "adduct", "bins", "bin_intensities")
if (!is.null(derived)) {
  library(arrow)
  train <- open_dataset(file.path(derived, "spectra_train")) |>
    select(all_of(columns)) |>
    collect() |>
    as.data.frame()
  heldout <- read_parquet(file.path(derived, "heldout.parquet"))
  heldout <- as.data.frame(heldout[heldout$split == "test", ])
  test <- heldout[, columns]
  labels <- heldout[, c("row_id", "sim_class", "pool")]
} else {
  train <- read_rbin(rbin, "train")
  test <- read_rbin(rbin, "test")
  labels <- read.csv(file.path(rbin, "test.labels.csv"), stringsAsFactors = FALSE)
}
train$row_id <- as.integer(train$row_id)
test$row_id <- as.integer(test$row_id)
stopifnot(anyDuplicated(train$row_id) == 0, nrow(test) == 13769)
cat(sprintf("spectra_train: %d spectra; test: %d spectra\n", nrow(train), nrow(test)))


# ---- Self-check: Morgan's saved 100% validation searches, repeated --------------------------------
saved <- read.csv(check_csv, stringsAsFactors = FALSE, colClasses = c(predicted_top25 = "character"))
check_reference <- train[!(train$row_id %in% saved$row_id), ]
stopifnot(nrow(check_reference) == 2273309)
set.seed(1)
pick <- if (check_n > 0 && check_n < nrow(saved)) sort(sample(nrow(saved), check_n)) else seq_len(nrow(saved))
check_queries <- train[match(saved$row_id[pick], train$row_id), ]
stopifnot(!anyNA(check_queries$row_id), all(check_queries$inchikey14 == saved$molecule[pick]))
check <- run_queries(check_reference, check_queries)
same_list <- check$results$predicted_top25 == saved$predicted_top25[pick]
same_metrics <- check$results$top1 == saved$top1[pick] & check$results$top25 == saved$top25[pick] &
  abs(check$results$MRR - saved$MRR[pick]) < 1e-12 & abs(check$results$MRR_ties - saved$MRR_ties[pick]) < 1e-12
self_check <- list(
  saved_file = check_csv, validation_spectra_rechecked = length(pick), of = nrow(saved),
  reference_spectra = nrow(check_reference),
  identical_top25_lists = mean(same_list), identical_metrics = mean(same_metrics),
  top1_now = mean(check$results$top1), top1_saved = mean(saved$top1[pick])
)
cat(sprintf("self-check: %d of Morgan's %d validation searches repeated; top-25 lists identical for %.4f%%, metrics for %.4f%%\n",
            length(pick), nrow(saved), 100 * mean(same_list), 100 * mean(same_metrics)))
if (!all(same_list) || !all(same_metrics)) {
  stop("this does not reproduce Morgan's saved validation results, so the test set was NOT scored")
}
rm(check, check_reference, check_queries)
if (check_only) quit(save = "no")


# ---- The test set, searched once ------------------------------------------------------------------
excluded <- read.csv(exclude_csv)$row_id
stopifnot(length(excluded) == 22963, all(excluded %in% train$row_id))
reference <- train[!(train$row_id %in% excluded), ]
reference_molecules <- unique(reference$inchikey14)
stopifnot(nrow(reference) == 2273309, length(reference_molecules) == 271040)
rm(train)
cat(sprintf("reference library: %d spectra of %d molecules\n", nrow(reference), length(reference_molecules)))

labels$row_id <- as.integer(labels$row_id)
test <- merge(test, labels, by = "row_id", sort = FALSE)
stopifnot(nrow(test) == 13769, !anyNA(test$sim_class))
test <- test[order(test$inchikey14, test$row_id, method = "radix"), ]
rownames(test) <- NULL

run <- run_queries(reference, test)
res <- run$results
res$sim_class <- test$sim_class
res$pool <- test$pool
res$in_training <- test$inchikey14 %in% reference_molecules
res$rank <- ifelse(res$position >= 1 & res$position <= 25, res$position, 0L)
res$top1_molecule <- sub(";.*", "", res$predicted_top25)
cat(sprintf("test: %d spectra searched in %.0f s (index built in %.1f s)\n",
            nrow(res), run$search_seconds, run$index_seconds))

# Per molecule: each candidate's best similarity over the molecule's spectra, ties broken by id.
mol_rows <- lapply(split(seq_len(nrow(res)), res$molecule), function(rows) {
  pooled <- do.call(rbind, run$ranked[rows])
  true_molecule <- res$molecule[rows[1]]
  if (is.null(pooled) || nrow(pooled) == 0) {
    position <- NA
    top <- character(0)
  } else {
    pooled <- aggregate(similarity ~ molecule, data = pooled, FUN = max)
    pooled <- pooled[order(-pooled$similarity, pooled$molecule, method = "radix"), ]
    position <- match(true_molecule, pooled$molecule)
    top <- head(pooled$molecule, 25)
  }
  data.frame(
    true_inchikey14 = true_molecule, sim_class = res$sim_class[rows[1]], pool = res$pool[rows[1]],
    n_spectra = length(rows), in_training = res$in_training[rows[1]],
    rank = if (!is.na(position) && position <= 25) position else 0L,
    predicted_inchikey14 = if (length(top)) top[1] else "",
    predicted_top25 = paste(top, collapse = ";"),
    stringsAsFactors = FALSE
  )
})
molecules <- do.call(rbind, mol_rows)
rownames(molecules) <- NULL

scores <- function(rank) {
  c(top1 = mean(rank >= 1 & rank <= 1), top5 = mean(rank >= 1 & rank <= 5),
    top25 = mean(rank >= 1 & rank <= 25), mrr25 = mean(ifelse(rank >= 1, 1 / pmax(rank, 1), 0)))
}
groups <- list(
  "all" = rep(TRUE, nrow(res)),
  "class 1" = res$sim_class == 1, "class 2" = res$sim_class == 2, "class 3" = res$sim_class == 3,
  "natural-product examples" = res$pool == "natural-product examples",
  "molecules with training spectra" = res$in_training
)
mol_key <- list(
  "all" = rep(TRUE, nrow(molecules)),
  "class 1" = molecules$sim_class == 1, "class 2" = molecules$sim_class == 2, "class 3" = molecules$sim_class == 3,
  "natural-product examples" = molecules$pool == "natural-product examples",
  "molecules with training spectra" = molecules$in_training
)
by_group <- do.call(rbind, lapply(names(groups), function(g) {
  s <- res[groups[[g]], ]
  m <- molecules[mol_key[[g]], ]
  if (nrow(s) == 0) return(NULL)
  sp <- scores(s$rank)
  mo <- scores(m$rank)
  data.frame(
    group = g, spectra = nrow(s), molecules = nrow(m),
    molecules_with_training_spectra = sum(m$in_training),
    spectrum_top1 = sp[["top1"]], spectrum_top5 = sp[["top5"]], spectrum_top25 = sp[["top25"]],
    spectrum_mrr25 = sp[["mrr25"]],
    spectrum_top1_molecule_averaged = mean(tapply(s$rank == 1, s$molecule, mean)),
    molecule_top1 = mo[["top1"]], molecule_top5 = mo[["top5"]], molecule_top25 = mo[["top25"]],
    molecule_mrr25 = mo[["mrr25"]],
    spectrum_mrr25_ties_averaged = mean(s$MRR_ties),
    spectrum_candidate_coverage = mean(s$correct_candidate),
    stringsAsFactors = FALSE
  )
}))

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
pred <- data.frame(
  row_id = res$row_id, true_inchikey14 = res$molecule, sim_class = res$sim_class, pool = res$pool,
  in_training = res$in_training, top1 = res$top1_molecule, correct = res$rank == 1, rank = res$rank,
  n_candidates = res$n_candidates, MRR_ties = res$MRR_ties, predicted_top25 = res$predicted_top25
)
write.csv(pred, file.path(out_dir, "test_predictions.csv"), row.names = FALSE)
write.csv(molecules, file.path(out_dir, "test_molecules.csv"), row.names = FALSE)
write.csv(by_group, file.path(out_dir, "test_metrics_by_group.csv"), row.names = FALSE)
metrics <- list(
  experiment = paste("Classical spectral matching (MorganL/Classical_Baseline.Rmd), 100% training split",
                     "as the reference library, on the held-out test set, scored once"),
  reference = list(count = nrow(reference), molecules = length(reference_molecules),
                   excluded_count = length(excluded), excluded_from = exclude_csv),
  test_spectra = nrow(res), model_retrained = FALSE, ppm = 20,
  notes = list(
    closed_set = "a molecule with no reference spectra cannot be found; such test molecules are misses",
    rank = "rank of the true molecule, ties broken by molecule id as in evaluate_shared; 0 if not in the top 25",
    molecule_scores = "each candidate scored by its best similarity over the molecule's spectra",
    mrr25_ties_averaged = "Morgan's MRR_ties: reciprocal rank averaged over tied positions"
  ),
  self_check = self_check, by_group = by_group,
  index_seconds = run$index_seconds, search_seconds = run$search_seconds,
  seconds = as.numeric(difftime(Sys.time(), started, units = "secs")),
  r_version = R.version.string
)
write_json(metrics, file.path(out_dir, "test_metrics.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)
print(by_group[, c("group", "spectra", "molecules", "spectrum_top1", "spectrum_top5", "spectrum_top25",
                   "spectrum_mrr25", "molecule_top1", "molecule_mrr25")], digits = 4)
cat(sprintf("\nwritten to %s\n", out_dir))
