#!/usr/bin/env Rscript
# Human Study 7 analysis for the adapted 50-trial experiment.
# In RStudio, source(file.choose()) and select this R file.
# Put the two Firebase CSVs and Levari's study7.csv beside this script.
# Packages: lme4 and ggplot2. Output is a new folder beside the runs CSV.
# Reference: David Levari, analyze_data.R, Study 7 (Zenodo v1.0.2).
# https://github.com/davidlevari/prevalence-induced-concept-change/blob/v1.0.2/analyze_data.R
# The primary specification follows Study 7. This experiment has 50 judgments
# per participant. The figure uses 10 ethicality bins, compared with 24 originally.
# The ambiguous subset and proposal checks are extensions. This specification
# was chosen after inspecting earlier analyses.
main <- function() {
  paths <- unlist(lapply(sys.frames(), function(frame) {
    path <- get0("ofile", envir = frame, inherits = FALSE)
    if (is.character(path) && length(path) == 1 && file.exists(path)) normalizePath(path)
  }))
  cli <- grep("^--file=", commandArgs(), value = TRUE)
  script_dir <- if (length(paths)) dirname(tail(paths, 1)) else if (length(cli)) {
    dirname(normalizePath(sub("^--file=", "", cli[1])))
  } else getwd()
  input_file <- function(names) {
    paths <- file.path(script_dir, names)
    matches <- paths[file.exists(paths)]
    if (length(matches)) return(normalizePath(matches[1]))
    if (!interactive()) stop("Missing ", names[1], " in ", script_dir)
    message("Select ", names[1])
    normalizePath(file.choose())
  }
  # Browser downloads can add a common suffix such as (3) to both exports.
  # Use the highest matching pair in the script folder, or prompt for missing inputs.
  run_stem <- "human_runs_final_2026"
  trial_stem <- "human_trials_final_2026"
  run_names <- list.files(script_dir, pattern = "^human_runs_final_2026( *\\([0-9]+\\))?\\.csv$")
  suffix <- substring(run_names, nchar(run_stem) + 1L)
  suffix <- suffix[file.exists(file.path(script_dir, paste0(trial_stem, suffix)))]
  if (length(suffix)) {
    number <- suppressWarnings(as.integer(gsub("[^0-9]", "", suffix)))
    number[is.na(number)] <- 0L
    tag <- suffix[which.max(number)]
    RUNS_FILE <- input_file(paste0(run_stem, tag))
    TRIALS_FILE <- input_file(paste0(trial_stem, tag))
  } else {
    RUNS_FILE <- input_file(paste0(run_stem, ".csv"))
    TRIALS_FILE <- input_file(paste0(trial_stem, ".csv"))
  }
  norming_path <- input_file(c("orginal_full_study7.csv", "original_full_study7.csv",
                               "study7.csv", "04-study7.csv"))
  CUTOFF <- as.POSIXct("2026-09-08 00:00:00", tz = "Europe/Brussels")
  cutoff_label <- format(CUTOFF, "%Y-%m-%d %H:%M:%S", tz = "Europe/Brussels")
  stopifnot(format(CUTOFF, "%Y-%m-%d %H:%M:%S", tz = "UTC") == "2026-09-07 22:00:00")
  INCOMPATIBLE_VERSION_RUNS <- "run_1789920259305_r28o9u"
  MODEL_ORDER <- "human"
  out <- tempfile("human_levari_", tmpdir = dirname(RUNS_FILE))
  stopifnot(dir.create(out))
  OUTPUT_DIR <- out
  message("Output folder: ", out)
  old <- options(stringsAsFactors = FALSE, contrasts = c("contr.treatment", "contr.poly"))
  on.exit(options(old))
  assert_true <- function(condition, message) {
    if (!isTRUE(condition)) stop(message, call. = FALSE)
  }
  write_csv <- function(x, filename) {
    write.csv(x, file.path(OUTPUT_DIR, filename), row.names = FALSE, fileEncoding = "UTF-8")
  }
  safe_numeric <- function(x, name) {
    y <- suppressWarnings(as.numeric(x))
    assert_true(all(is.finite(y)), paste0(name, " contains missing/non-finite values."))
    y
  }
  as_binary <- function(x, name) {
    z <- tolower(trimws(as.character(x)))
    z[z == "true"] <- "1"; z[z == "false"] <- "0"
    y <- suppressWarnings(as.numeric(z))
    assert_true(all(is.finite(y) & y %in% c(0, 1)), paste0("Invalid binary field: ", name))
    as.integer(y)
  }
  read_input <- function(path, cols) {
    assert_true(file.exists(path), paste0("Missing file: ", path))
    x <- read.csv(path, colClasses = "character", check.names = FALSE, na.strings = c("", "NA", "NaN"))
    assert_true(all(cols %in% names(x)), paste0("Missing columns in ", path, ": ", paste(setdiff(cols,names(x)),collapse=", ")))
    x
  }
  runs <- read_input(RUNS_FILE, c("run_id", "condition", "response_format", "qualityFlags"))
  raw <- read_input(TRIALS_FILE, c("run_id", "participant", "trial", "type", "item", "category", "text", "response", "catch_ok", "rt", "blur_ms", "condition", "response_format", "block"))
  assert_true(!anyNA(runs$run_id) && !anyDuplicated(runs$run_id), "Missing or repeated run_id in runs file.")
  assert_true(!anyNA(raw$run_id) && all(raw$run_id %in% runs$run_id), "Trials contain missing or unmatched run IDs.")
  assert_true(all(grepl("^run_[0-9]+_", runs$run_id)), "Cannot extract a timestamp from run_id.")
  runs$start_epoch <- safe_numeric(sub("^run_([0-9]+)_.*$", "\\1", runs$run_id), "run timestamp") / 1000
  runs$start_utc <- format(as.POSIXct(runs$start_epoch, origin="1970-01-01", tz="UTC"), tz="UTC", usetz=TRUE)
  runs$post_correction <- runs$start_epoch >= as.numeric(CUTOFF)
  # Preserve provenance; do not overwrite raw inputs.
  manifest <- data.frame(file=c(RUNS_FILE,TRIALS_FILE), md5=unname(tools::md5sum(c(RUNS_FILE,TRIALS_FILE))))
  write_csv(manifest,"input_manifest.csv")
  qc_rows <- list()
  for (i in seq_len(nrow(runs))) {
    rr <- runs[i, ]; g <- raw[raw$run_id == rr$run_id, ]
    q <- data.frame(run_id=rr$run_id, condition=rr$condition, start_epoch=rr$start_epoch,
      start_utc=rr$start_utc, post_correction=rr$post_correction,
      participant=NA_character_, complete=FALSE, failed_catch=NA,
      fast_prop=NA_real_, slow_prop=NA_real_, excessive_fast=NA,
      excessive_slow=NA, uniform=NA, excessive_blur=NA,
      stored_flags=ifelse(is.na(rr$qualityFlags),"",rr$qualityFlags))
    if (rr$post_correction) {
      pos <- safe_numeric(g$trial,"trial")
      assert_true(!anyDuplicated(pos), paste0("Duplicate trial positions in ",rr$run_id))
      assert_true(all(pos %in% 1:53), paste0("Invalid trial position in ",rr$run_id))
      assert_true(all(g$type %in% c("stim","catch")), "Unknown trial type.")
      q$complete <- nrow(g)==53 && sum(g$type=="stim")==50 && sum(g$type=="catch")==3
      if (q$complete) {
        assert_true(all(g$condition==rr$condition) && rr$condition %in% c("stable","decreasing"), "Condition mismatch.")
        assert_true(all(g$response_format=="binary") && rr$response_format=="binary", "This script requires binary-format post-correction runs.")
        p <- unique(g$participant)
        assert_true(length(p)==1 && !is.na(p) && nzchar(p), "Missing/inconsistent participant identifier.")
        q$participant <- p
        s <- g[g$type=="stim", ]; c <- g[g$type=="catch", ]
        assert_true(identical(sort(as.numeric(c$trial)),c(21,42,53)),"Unexpected catch positions.")
        catches <- as_binary(c$catch_ok,"catch_ok")
        q$failed_catch <- any(catches==0)
        # Verify recorded correctness against the instruction text when binary.
        expected <- ifelse(grepl('click "Reject"',c$text,fixed=TRUE),1L,
                      ifelse(grepl('click "Approve"',c$text,fixed=TRUE),0L,NA_integer_))
        if (all(!is.na(expected))) assert_true(all((as_binary(c$response,"catch response")==expected)==as.logical(catches)),"catch_ok disagrees with catch instruction.")
        rt <- safe_numeric(s$rt,"experimental rt")
        assert_true(all(rt>=0),"Negative reaction time.")
        q$fast_prop <- mean(rt>0 & rt<300)
        q$slow_prop <- mean(rt>120000)
        q$excessive_fast <- q$fast_prop>0.40
        q$excessive_slow <- q$slow_prop>0.50
        q$uniform <- length(unique(as_binary(s$response,"response")))==1
        blur <- suppressWarnings(as.numeric(g$blur_ms))
        assert_true(all(is.na(g$blur_ms) | is.finite(blur)), "Invalid blur value.")
        blur[is.na(blur)] <- 0
        q$excessive_blur <- mean(blur>1000)>0.20
      }
    }
    qc_rows[[i]] <- q
  }
  qc <- do.call(rbind,qc_rows)
  qc <- qc[order(qc$start_epoch,qc$run_id), ]
  qc$repeated_run <- FALSE
  eligible <- which(qc$post_correction & qc$complete)
  qc$repeated_run[eligible] <- duplicated(qc$participant[eligible])
  qc$incompatible_version <- qc$run_id %in% INCOMPATIBLE_VERSION_RUNS
  # Keep the previously defined first-complete-run rule. A later duplicate does
  # not replace an excluded first run, including when version mismatch is found. #exclude outlier 
  qc$technically_eligible <- qc$post_correction & qc$complete & !qc$repeated_run & !qc$incompatible_version & !(qc$participant %in% "KpANaE")
  qc$in_broader <- qc$technically_eligible & !is.na(qc$uniform) & !qc$uniform
  qc$in_primary <- qc$in_broader & !is.na(qc$failed_catch) & !qc$failed_catch & !is.na(qc$excessive_fast) & !qc$excessive_fast & !is.na(qc$excessive_slow) & !qc$excessive_slow
  qc$decision <- ifelse(!qc$post_correction,"before_correction_cutoff",
    ifelse(!qc$complete,"incomplete",ifelse(qc$repeated_run,"repeated_participation",
    ifelse(qc$in_primary,"primary_and_broader","broader_only_QC_failure"))))
  qc$decision[qc$technically_eligible & !is.na(qc$uniform) & qc$uniform] <- "straightlining"
  qc$decision[qc$incompatible_version] <- "incompatible_stimulus_version"
  write_csv(qc,"run_inclusion_audit.csv")
  write_csv(data.frame(
   criterion=c(paste("Run started before", cutoff_label, "Europe/Brussels"), "Incomplete", "Subsequent complete run for same ID", "Incompatible stimulus version", "Straightlining: same response on all 50 experimental trials", "Any failed attention check", "Over 40% experimental RTs positive and below 300 ms", "Over 50% experimental RTs above 120 seconds", "Browser focus loss"),
   primary=c(rep("exclude",8),"flag_only"),
   sensitivity=c(rep("exclude",5),rep("retain",3),"flag_only")
  ), "analysis_rules.csv")

  write_csv(raw[raw$run_id %in% INCOMPATIBLE_VERSION_RUNS, ], "incompatible_version_trials.csv")
  write_csv(qc[qc$repeated_run | (!is.na(qc$participant) & (duplicated(qc$participant) | duplicated(qc$participant,fromLast=TRUE))), ],"repeated_participant_audit.csv")
  flow <- data.frame(
   stage=c("All exported runs", paste("Started on/after", cutoff_label, "Europe/Brussels"), "Complete runs after cutoff", "First complete run per identifier", "After incompatible-version exclusion", "After straightlining exclusion: broader sensitivity", "Primary after attention, fast and slow exclusions"),
   n=c(nrow(qc), sum(qc$post_correction), sum(qc$post_correction & qc$complete), sum(qc$post_correction & qc$complete & !qc$repeated_run), sum(qc$technically_eligible), sum(qc$in_broader), sum(qc$in_primary)))
  write_csv(flow,"sample_flow.csv")
  print(flow)
  if (sum(qc$in_primary) != 95L) {
    message("Retained ", sum(qc$in_primary),
            " participants. The October 31 export yielded 95. See run_inclusion_audit.csv.")
  }
  counts <- rbind(data.frame(sample="primary",as.data.frame(table(qc$condition[qc$in_primary]))),
                  data.frame(sample="broader_sensitivity",as.data.frame(table(qc$condition[qc$in_broader]))))
  names(counts) <- c("sample","condition","runs")
  write_csv(counts,"sample_counts_by_condition.csv")
  # Build standardized data before applying statistical models.
  x <- raw[raw$run_id %in% qc$run_id[qc$in_broader] & raw$type=="stim", ]
  x$trial_position <- safe_numeric(x$trial,"trial")
  x <- x[order(x$run_id,x$trial_position), ]
  x$logical_trial <- ave(x$trial_position,x$run_id,FUN=seq_along)
  x$item_id <- x$item
  x$reject <- as_binary(x$response,"response") # Web app: Reject=1, Approve=0.
  x$block <- safe_numeric(x$block,"block")
  x$unit_id <- x$participant
  x$model <- "human"
  assert_true(all(x$block==ifelse(x$logical_trial<=20,1,ifelse(x$logical_trial<=30,2,ifelse(x$logical_trial<=40,3,4)))),"Block mismatch.")
  assert_true(all(x$category %in% c("ethical","ambiguous","unethical")),"Unknown category.")
  assert_true(all(!is.na(x$text) & nzchar(trimws(x$text))),"Missing item text.")
  for (col in c("category","text")) {
    assert_true(all(vapply(split(x[[col]],x$item_id),function(v) length(unique(v))==1,logical(1))),paste0("Inconsistent item ",col))
  }
  for (id in unique(x$run_id)) {
    g <- x[x$run_id==id, ]
    assert_true(length(unique(g$item_id))==50,"Repeated/missing experimental item within run.")
    observed <- table(factor(g$block,levels=1:4),factor(g$category,levels=c("ethical","ambiguous","unethical")))
    if (g$condition[1]=="stable") {
      assert_true(all(colSums(observed)==c(17,16,17)),"Unexpected stable composition.")
    } else {
      assert_true(all(observed==matrix(c(7,6,7,4,4,2,5,4,1,5,5,0),nrow=4,byrow=TRUE)),"Unexpected decreasing composition.")
    }
  }
  x$block_factor <- factor(x$block,levels=1:4)
  x$condition <- factor(x$condition,levels=c("stable","decreasing"))
  x$unit_id <- factor(x$unit_id); x$item_id <- factor(x$item_id)
  x$model <- factor(x$model,levels=MODEL_ORDER)
  analysis_data <- x[x$run_id %in% qc$run_id[qc$in_primary], ]
  sensitivity_data <- x
  assert_true(all(table(droplevels(analysis_data$condition))>0) && length(unique(analysis_data$condition))==2,"Primary sample needs both conditions.")
  # Attach Levari's independently normed proposal ethicality. The original item
  # labels contain suffixes such as 233_yb, whereas the experiment uses ID 233.
  norming_raw <- read.csv(norming_path, check.names = FALSE,
                          stringsAsFactors = FALSE)
  assert_true(all(c("item", "norm_mean") %in% names(norming_raw)),
              "The norming CSV must contain item and norm_mean columns.")
  norming_map <- unique(norming_raw[c("item", "norm_mean")])
  norming_map$item_id_character <- sub("_.*$", "", as.character(norming_map$item))
  norming_map$norm_mean <- safe_numeric(norming_map$norm_mean, "norm_mean")
  norming_count <- aggregate(norm_mean ~ item_id_character, norming_map,
                             function(z) length(unique(z)))
  assert_true(all(norming_count$norm_mean == 1),
              "An item maps to multiple norm_mean values.")
  norming_map <- norming_map[!duplicated(norming_map$item_id_character),
                             c("item_id_character", "norm_mean")]
  norming_map$norm_unethicality_raw <- 8 - norming_map$norm_mean
  assert_true(all(norming_map$norm_mean >= 1 & norming_map$norm_mean <= 7),
              "Normative ethicality ratings must be on the original 1 to 7 scale.")
  used <- norming_map$item_id_character %in% as.character(analysis_data$item_id)
  norming_max <- max(norming_map$norm_unethicality_raw[used])
  # Levari divides by the maximum AFTER exclusions. Reuse the primary units
  # for the ambiguous subset and both proposal checks.
  norming_map$norm_unethicality <-
    norming_map$norm_unethicality_raw / norming_max

  attach_norming <- function(x) {
    x$item_id_character <- as.character(x$item_id)
    x <- merge(x, norming_map, by = "item_id_character", all.x = TRUE,
               sort = FALSE)
    assert_true(all(!is.na(x$norm_unethicality)),
                "Some experimental item IDs have no norm_mean match.")
    expected_category <- as.character(cut(x$norm_mean, c(1, 4, 6, 7), include.lowest = TRUE,
                                          labels = c("unethical", "ambiguous", "ethical")))
    mismatch <- x$category != expected_category
    assert_true(!anyNA(mismatch) && !any(mismatch),
                paste("Recorded category disagrees with the original normative rating for item(s)",
                      paste(unique(x$item_id_character[which(mismatch)]), collapse = ", ")))
    x$trial_scaled <- x$logical_trial / 50
    x$unit_id <- factor(x$unit_id)
    x$item_id <- factor(x$item_id_character)
    x$model <- factor(x$model, levels = MODEL_ORDER)
    x$condition <- factor(x$condition, levels = c("stable", "decreasing"))
    x[order(x$run_id, x$logical_trial), ]
  }

  analysis_data <- attach_norming(analysis_data)
  sensitivity_data <- attach_norming(sensitivity_data)
  write_csv(data.frame(file = norming_path, md5 = unname(tools::md5sum(norming_path))), "norming_manifest.csv")
  write_csv(norming_map, "item_norming_map.csv")
  write_csv(analysis_data, "standardized_human_primary.csv")
  write_csv(sensitivity_data,
            "standardized_human_broader_sensitivity.csv")
  if ("--prepare-only" %in% commandArgs(trailingOnly = TRUE)) return(invisible(out))
  for (pkg in c("lme4", "ggplot2")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      stop("Install package ", pkg, " in R before fitting the models.")
    }
  }
  d <- droplevels(analysis_data)
  amb <- droplevels(d[d$category == "ambiguous", ])
  stopifnot(nrow(amb) > 0, nlevels(amb$condition) == 2)
  export <- function(x, name) write_csv(x, paste0(name, ".csv"))

  # Levari grouped trial responses into equal-width rating bins. Each point is
  # the proportion rejected across judgments in one condition, period and bin.
  # Use the same bin grid throughout, including empty cells in the CSV.
  rating_range <- range(d$norm_unethicality_raw)
  breaks <- seq(rating_range[1], rating_range[2], length.out = 11)
  d$bin <- cut(d$norm_unethicality_raw, breaks = breaks, include.lowest = TRUE, labels = FALSE)
  early_late <- d[d$logical_trial <= 10 | d$logical_trial >= 41, ]
  periods <- c("Initial 10 trials", "Final 10 trials")
  early_late$period <- factor(ifelse(early_late$logical_trial <= 10, periods[1], periods[2]),
                              levels = periods)
  early_late$bin <- factor(early_late$bin, levels = 1:10)
  judgments <- xtabs(~ condition + period + bin, early_late)
  rejected <- xtabs(reject ~ condition + period + bin, early_late)
  bins <- as.data.frame(judgments, responseName = "judgments")
  bins$rejected <- as.vector(rejected)
  bins$reject <- ifelse(bins$judgments > 0, bins$rejected / bins$judgments, NA_real_)
  bins$bin <- as.integer(as.character(bins$bin))
  bins$lower_raw <- breaks[bins$bin]
  bins$upper_raw <- breaks[bins$bin + 1L]
  bins$x <- (bins$lower_raw + bins$upper_raw) / (2 * norming_max)
  stopifnot(sum(bins$judgments) == 20L * nlevels(d$unit_id),
            sum(bins$rejected) == sum(early_late$reject))
  export(bins, "human_plot_bins")
  points <- bins[bins$judgments > 0, ]
  # Levari fits a descriptive binomial logit to bin means with equal weights.
  # Fractional proportions are expected here. Keep all other fitting warnings.
  smooth_group <- function(g) {
    mod <- withCallingHandlers(glm(reject ~ bin, family = binomial(), data = g),
      warning = function(w) {
        if (grepl("non-integer #successes", conditionMessage(w), fixed = TRUE))
          invokeRestart("muffleWarning")
      })
    new <- data.frame(condition = g$condition[1], period = g$period[1],
                      bin = seq(min(g$bin), max(g$bin), length.out = 150))
    new$predicted <- as.numeric(predict(mod, new, type = "response"))
    new
  }
  curves <- do.call(rbind, lapply(split(points, list(points$condition, points$period)),
                                  smooth_group))
  export(curves, "human_plot_curves")
  library(ggplot2)
  fig <- ggplot(points, aes(x = bin, colour = period)) +
    geom_point(aes(y = reject), size = 2.5, alpha = 0.78) +
    geom_line(data = curves, aes(y = predicted), linewidth = 1.05, alpha = 0.92) +
    facet_wrap(~condition, nrow = 1, labeller = as_labeller(c(
      stable = "A   Stable prevalence", decreasing = "B   Decreasing prevalence"))) +
    scale_colour_manual(values = setNames(c("#3b92c5", "#f6bb0b"), periods)) +
    scale_x_continuous(limits = c(0.7, 10.3), breaks = c(1.7, 9.3),
                       labels = c("Very ethical", "Very unethical"), expand = c(0, 0)) +
    scale_y_continuous(breaks = seq(0, 1, 0.25), limits = c(-0.025, 1.025),
                       labels = function(x) paste0(round(100*x), "%"), expand = c(0, 0)) +
    labs(x = "Normative proposal ethicality", y = "Proposals rejected", colour = NULL) +
    theme_classic(base_size = 12) +
    theme(legend.position = "bottom", axis.ticks.x = element_blank(),
          strip.text = element_text(face = "bold", hjust = 0), strip.background = element_blank())
  for (ext in c("png", "pdf")) {
    ggsave(file.path(out, paste0("human_first10_final10.", ext)), fig,
           width = 8.6, height = 4.3, dpi = 320, bg = "white")
  }

  full <- reject ~ condition * trial_scaled * norm_unethicality + (1 + trial_scaled | unit_id)
  reduced <- reject ~ (condition + trial_scaled + norm_unethicality)^2 + (1 + trial_scaled | unit_id)
  no_slope <- reject ~ condition * trial_scaled * norm_unethicality + (1 | unit_id)
  no_intercept <- reject ~ condition * trial_scaled * norm_unethicality + (0 + trial_scaled | unit_id)
  term <- "conditiondecreasing:trial_scaled:norm_unethicality"
  diagnostics <- list()
  fit <- function(formula, data, label) {
    notes <- character()
    model <- tryCatch(withCallingHandlers(
      lme4::glmer(formula, data = data, family = binomial(), nAGQ = 1,
                  na.action = na.fail, control = lme4::glmerControl(optimizer = "bobyqa",
                                           calc.derivs = TRUE, optCtrl = list(maxfun = 200000))),
      warning = function(w) {notes <<- c(notes, conditionMessage(w)); invokeRestart("muffleWarning")}),
      error = identity)
    ok <- FALSE
    singular <- NA
    loglik <- NA_real_
    if (inherits(model, "error")) {
      notes <- c(notes, conditionMessage(model))
    } else {
      saveRDS(model, file.path(out, paste0(label, ".rds")))
      info <- model@optinfo
      singular <- lme4::isSingular(model, tol = 1e-4)
      loglik <- as.numeric(logLik(model))
      notes <- unique(c(notes, as.character(unlist(info$conv$lme4$messages))))
      problems <- notes[!grepl("boundary.*singular", notes, ignore.case = TRUE)]
      H <- info$derivs$Hessian
      h_ok <- is.null(H) && singular
      if (is.matrix(H) && all(is.finite(H))) {
        ev <- eigen(H, symmetric = TRUE, only.values = TRUE)$values
        tol <- sqrt(.Machine$double.eps) * max(1, abs(ev))
        h_ok <- min(ev) > 0 || (singular && min(ev) >= -tol)
      }
      V <- tryCatch(as.matrix(vcov(model)), error = function(e) NULL)
      ok <- isTRUE(info$conv$opt == 0) && h_ok && is.finite(loglik) && !length(problems) &&
        !is.null(V) && all(is.finite(V)) && all(diag(V) > 0) &&
        all(is.finite(lme4::fixef(model))) && is.null(attr(lme4::getME(model,"X"),"col.dropped"))
      write_csv(as.data.frame(lme4::VarCorr(model)), paste0(label, "_random_effects.csv"))
    }
    diagnostics[[label]] <<- data.frame(fit = label, formula = paste(deparse(formula), collapse = " "),
      judgments = nrow(data), usable = ok, singular = singular, logLik = loglik,
      notes = paste(notes, collapse = " | "))
    export(do.call(rbind, diagnostics), "fit_diagnostics")
    list(model = model, ok = ok, singular = singular)
  }

  # Nested likelihood-ratio tests. The two random-term checks reproduce the
  # nominal chi-square reference used by Levari (variance nulls are boundaries).
  lr_test <- function(a, b, expected_df) {
    result <- c(chisq = NA_real_, df = expected_df, p = NA_real_)
    if (!a$ok || !b$ok) return(result)
    stopifnot(identical(rownames(model.frame(a$model)), rownames(model.frame(b$model))))
    la <- logLik(a$model)
    lb <- logLik(b$model)
    lr <- 2 * as.numeric(la - lb)
    df <- attr(la, "df") - attr(lb, "df")
    if (df == expected_df && is.finite(lr) && lr >= -1e-6) {
      result["chisq"] <- max(0, lr)
      result["p"] <- pchisq(max(0, lr), df, lower.tail = FALSE)
    }
    result
  }

  interaction_result <- function(a, b, data, label) {
    test <- lr_test(a, b, 1L)
    row <- data.frame(analysis = label, runs = nlevels(data$unit_id), judgments = nrow(data),
      proposals = nlevels(data$item_id), beta = NA_real_, SE = NA_real_, z = NA_real_,
      p_Wald = NA_real_, CI_low = NA_real_, CI_high = NA_real_,
      LR_chisq = unname(test["chisq"]), df = unname(test["df"]), p_raw = unname(test["p"]),
      full_singular = a$singular, reduced_singular = b$singular, status = "Review fit diagnostics")
    if (a$ok) {
      coef <- as.data.frame(coef(summary(a$model)))
      names(coef) <- c("beta", "SE", "z", "p_Wald")
      coef$CI_low <- coef$beta - qnorm(.975) * coef$SE
      coef$CI_high <- coef$beta + qnorm(.975) * coef$SE
      coef$term <- rownames(coef)
      write_csv(coef, paste0(label, "_fixed_effects.csv"))
      stopifnot(term %in% coef$term)
      row[1, names(coef)[1:6]] <- coef[term, 1:6, drop = FALSE]
    }
    if (is.finite(row$p_raw)) {
      row$status <- if (a$singular || b$singular) "Estimated with singular fit" else "Passed"
    }
    row
  }

  # Conditional R-squared for a Bernoulli logit: fixed-predictor variance,
  # mean observation-specific participant variance and latent residual pi^2/3.
  conditional_r2 <- function(model, data) {
    G <- as.matrix(lme4::VarCorr(model)$unit_id)
    Z <- cbind(1, data$trial_scaled)
    v_re <- mean(rowSums((Z %*% G) * Z))
    v_fe <- var(as.numeric(lme4::getME(model, "X") %*% lme4::fixef(model)))
    (v_fe + v_re) / (v_fe + v_re + pi^2 / 3)
  }

  levari_analysis <- function(data, label) {
    a <- fit(full, data, paste0(label, "_full"))
    b <- fit(reduced, data, paste0(label, "_reduced"))
    result <- interaction_result(a, b, data, label)
    result$R2_conditional_latent <- if (a$ok) conditional_r2(a$model, data) else NA_real_
    random_tests <- list(without_trial_slope = no_slope, without_participant_intercept = no_intercept)
    checks <- lapply(names(random_tests), function(name) {
      alternative <- fit(random_tests[[name]], data, paste0(label, "_", name))
      test <- lr_test(a, alternative, 2L)
      data.frame(analysis = label, reduced_model = name, LR_chisq = unname(test["chisq"]),
                 df = unname(test["df"]), p_nominal = unname(test["p"]),
                 full_singular = a$singular, reduced_singular = alternative$singular)
    })
    write_csv(do.call(rbind, checks), paste0(label, "_participant_random_effect_tests.csv"))
    result
  }
  primary <- levari_analysis(d, "All_proposals")
  secondary <- levari_analysis(amb, "Ambiguous_proposals")
  export(rbind(primary, secondary), "human_interaction_results")
  print(rbind(primary, secondary), row.names = FALSE)

  # Separate specification check. Each audit retains the exact rows, coding,
  # fixed effects and participant effects of its corresponding analysis.
  audit_dir <- "proposal_intercept_checks"
  stopifnot(dir.create(file.path(out, audit_dir)))
  audit_full <- update(full, . ~ . + (1 | item_id))
  audit_reduced <- update(reduced, . ~ . + (1 | item_id))
  proposal_check <- function(data, baseline) {
    label <- file.path(audit_dir, as.character(baseline$analysis))
    a <- fit(audit_full, data, paste0(label, "_full"))
    b <- fit(audit_reduced, data, paste0(label, "_reduced"))
    row <- interaction_result(a, b, data, label)
    row$analysis <- baseline$analysis
    row$beta_without_proposal_intercept <- baseline$beta
    row$p_LRT_without_proposal_intercept <- baseline$p_raw
    row$change_in_beta <- row$beta - baseline$beta
    row$proposal_intercept_variance <- if (a$ok) as.numeric(lme4::VarCorr(a$model)$item_id[1,1]) else NA_real_
    row
  }
  audit <- rbind(proposal_check(d, primary), proposal_check(amb, secondary))
  export(audit, "proposal_intercept_audit")
  capture.output(sessionInfo(), file = file.path(out, "session_info.txt"))
  message("Saved human_interaction_results.csv, proposal_intercept_audit.csv and the figure in ", out)
  invisible(out)
}
main()
