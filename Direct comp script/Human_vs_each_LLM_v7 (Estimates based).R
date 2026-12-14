# In RStudio: source(file.choose()) and select this R file.
# Choose the extracted llm_levari_v7 output folder, then the human_levari folder.
# Command line: Rscript Human_vs_each_LLM_v7.R "LLM directory" "human directory"
# Packages: lme4 and ggplot2. Every comparison uses the all-proposal primary fits.
# Target: mean predicted rejection on the same 79 ambiguous proposals at each of
# trials 1-10 and 41-50, with random effects set to zero. Changes and differences
# are measured in percentage points. Positive LLM - human means a larger change
# under decreasing relative to stable prevalence for the LLM.
# Only four new comparisons. No LLM refits. Point estimates are written before
# the human uncertainty calculation. Successful human deletions are reusable
# if you ran LLM_v7_vs_humans.R before or interrupt this script and resume.

main <- function() {
  library(lme4)
  library(ggplot2)
  old <- options(contrasts = c("contr.treatment", "contr.poly"))
  on.exit(options(old))
  models <- c("gemini-2.5-flash","gemini-2.5-pro","gpt-4.1-mini","gpt-5")
  agents <- c("human", models)
  labels <- c("Human","Gemini 2.5 Flash","Gemini 2.5 Pro","GPT-4.1-mini","GPT-5")
  colours <- setNames(c("#222222","#0066A1","#A64200","#007D62","#795299"), labels)
  conditions <- c("stable","decreasing")

  pick <- function(i, title, marker) {
    args <- commandArgs(trailingOnly = TRUE)
    if (!interactive() && length(args) >= i) {
      path <- args[i]
    } else if (interactive() && .Platform$OS.type == "windows") {
      path <- utils::choose.dir(caption = title)
    } else if (interactive()) {
      message(title, ". Select ", marker, " inside it.")
      path <- dirname(file.choose())
    } else stop("Supply the LLM folder and human folder as command-line arguments.")
    if (length(path) != 1L || is.na(path) || !dir.exists(path)) stop("Folder selection cancelled.")
    if (!file.exists(file.path(path, marker))) {
      children <- list.dirs(path, full.names = TRUE, recursive = FALSE)
      candidates <- children[file.exists(file.path(children, marker))]
      if (length(candidates) != 1L) stop(title, ". Expected ", marker, " in the selected folder.")
      path <- candidates[1]
    }
    normalizePath(path)
  }
  llm <- pick(1, "1 of 2: Select the original Version 7 LLM results folder", "primary_between_llm_jackknife.csv")
  hum <- pick(2, "2 of 2: Select the human_levari results folder", "All_proposals_full.rds")
  llm_files <- c("condition_changes.csv","primary_between_llm_jackknife.csv","ambiguous_reference_items.csv",
                 "normative_lookup.csv")
  hum_files <- c("All_proposals_full.rds","standardized_human_primary.csv",
                 "human_interaction_results.csv")
  inputs <- c(file.path(llm, llm_files), file.path(hum, hum_files))
  if (any(!file.exists(inputs))) stop("Missing output file(s): ", paste(inputs[!file.exists(inputs)], collapse = ", "))
  read_table <- function(folder,name,...) read.csv(file.path(folder,name), stringsAsFactors = FALSE,
                                                   check.names = FALSE, ...)
  changes <- read_table(llm, "condition_changes.csv")
  changes <- subset(changes, analysis == "primary" & contrast == "decreasing_minus_stable")
  if (anyDuplicated(changes$model) || !setequal(changes$model, models) ||
      !all(is.finite(changes$percentage_points)))
    stop("Version 7 must have a primary contrast for each of the four LLMs.")
  changes <- changes[match(models, changes$model), ]
  jack <- read_table(llm,"primary_between_llm_jackknife.csv")
  if (!all(c("model","run_number_omitted","usable","change_pp") %in% names(jack)) ||
      anyDuplicated(jack[c("model","run_number_omitted")]) || anyNA(jack$run_number_omitted))
    stop("The Version 7 jackknife file has missing identifiers, duplicate deletions or missing columns.")

  # Preserve participant identifiers (including leading zeros) exactly as recorded.
  human <- read_table(hum,"standardized_human_primary.csv", colClasses = "character")
  for (v in c("reject","logical_trial","trial_scaled","norm_mean","norm_unethicality"))
    human[[v]] <- as.numeric(human[[v]])
  cutoff <- as.numeric(as.POSIXct("2026-09-08 00:00:00", tz = "Europe/Brussels"))
  run_ids <- unique(human$run_id)
  stopifnot(length(run_ids) == 95L, all(grepl("^run_[0-9]+_", run_ids)))
  started <- as.numeric(sub("^run_([0-9]+)_.*$", "\\1", run_ids)) / 1000
  if (any(started < cutoff) || "run_1789920259305_r28o9u" %in% run_ids)
    stop("Use the retained human primary export with the September 8 midnight Brussels cutoff.")
  stopifnot(nrow(human) == 4750L, length(unique(human$unit_id)) == 95L,
            all(table(human$unit_id) == 50L),
            nrow(unique(human[c("unit_id","run_id")])) == 95L)
  human_fit <- readRDS(file.path(hum,"All_proposals_full.rds"))
  human_summary <- read_table(hum,"human_interaction_results.csv")
  hr <- subset(human_summary, analysis == "All_proposals")
  if (nrow(hr) != 1L || !(hr$status %in% c("Passed","Estimated with singular fit")))
    stop("Review the saved human primary fit before comparing it.")
  frame <- model.frame(human_fit)
  stopifnot(inherits(human_fit,"glmerMod"), family(human_fit)$family == "binomial",
            family(human_fit)$link == "logit",
            identical(names(getME(human_fit,"cnms")), "unit_id"),
            identical(unname(getME(human_fit,"cnms")[[1]]), c("(Intercept)","trial_scaled")),
            identical(levels(frame$condition), conditions),
            nrow(human) == nrow(frame), all(human$logical_trial %in% 1:50),
            all(abs(human$trial_scaled - human$logical_trial/50) < 1e-10))
  # Match by participant and original trial, so CSV row order is immaterial.
  hkey <- paste(human$unit_id, human$logical_trial, sep = "/")
  fkey <- paste(as.character(frame$unit_id), round(frame$trial_scaled*50), sep = "/")
  order_h <- match(fkey, hkey)
  stopifnot(!anyDuplicated(hkey), !anyDuplicated(fkey), !anyNA(order_h),
            all(human$reject[order_h] == frame$reject),
            all(human$condition[order_h] == as.character(frame$condition)),
            all(abs(human$norm_unethicality[order_h] - frame$norm_unethicality) < 1e-9))

  ref <- read_table(llm,"ambiguous_reference_items.csv")
  norms <- read_table(llm,"normative_lookup.csv")
  ref$item_id <- as.character(ref$item_id)
  norms$item_id <- as.character(norms$item_id)
  href <- unique(human[human$category == "ambiguous", c("item_id","norm_mean","norm_unethicality")])
  stopifnot(nrow(ref) == 79L, !anyDuplicated(ref$item_id), !anyDuplicated(href$item_id),
            !anyDuplicated(norms$item_id), setequal(ref$item_id, href$item_id))
  href <- href[match(ref$item_id, href$item_id), ]
  raw_rating <- norms$norm_mean[match(ref$item_id, norms$item_id)]
  llm_divisor <- max(8 - norms$norm_mean)
  human_divisor <- median((8 - human$norm_mean)/human$norm_unethicality)
  stopifnot(!anyNA(href), !anyNA(raw_rating), all(abs(href$norm_mean - raw_rating) < 1e-8),
            all(abs((8 - raw_rating)/llm_divisor - ref$norm_unethicality) < 1e-8),
            all(abs((8 - human$norm_mean)/human_divisor - human$norm_unethicality) < 1e-8))

  out <- tempfile("human_vs_llms_", tmpdir = hum)
  stopifnot(dir.create(out))
  message("Output folder: ", out)
  save_fig <- function(fig, name, width, height) {
    for (ext in c("png","pdf"))
      ggsave(file.path(out, paste0(name, ".", ext)), fig, width = width,
             height = height, dpi = 320, bg = "white")
  }

  # Same estimand as version 7. Its saved LLM estimates already use (trial-1)/49.
  # The saved human fit uses trial/50. Predict the same actual trials in both.
  fixed <- delete.response(terms(nobars(formula(human_fit))))
  keys <- expand.grid(condition = conditions, period = c("early","late"), stringsAsFactors = FALSE)
  design <- lapply(seq_len(nrow(keys)), function(i) {
    trials <- if (keys$period[i] == "early") 1:10 else 41:50
    grid <- expand.grid(norm_unethicality = href$norm_unethicality, trial_scaled = trials/50)
    grid$condition <- factor(keys$condition[i], levels = conditions)
    model.matrix(fixed, grid, contrasts.arg = attr(getME(human_fit,"X"),"contrasts"))
  })
  # expand.grid order: stable early, decreasing early, stable late, decreasing late.
  weights <- c(1,-1,-1,1)
  change <- function(fit) {
    beta <- fixef(fit)
    p <- vapply(design, function(X) {
      stopifnot(setequal(colnames(X),names(beta)))
      mean(plogis(drop(X[,names(beta),drop = FALSE] %*% beta)))
    }, numeric(1))
    100*sum(weights*p)
  }
  human_change <- change(human_fit)
  preview <- data.frame(model = models, human_change_pp = human_change,
                        llm_change_pp = changes$percentage_points,
                        llm_minus_human_pp = changes$percentage_points - human_change)
  write.csv(preview, file.path(out, "point_estimates.csv"), row.names = FALSE)
  message("Point estimates available now in ", file.path(out, "point_estimates.csv"))
  print(preview, row.names = FALSE)
  members <- unique(data.frame(id = as.character(frame$unit_id), condition = as.character(frame$condition)))
  members <- members[order(members$condition,members$id), , drop = FALSE]
  stopifnot(!anyDuplicated(members$id), all(table(members$condition) > 1L))

  # Cache only successful deletions. The cache is tied to the original human fit,
  # reference set, software and estimator so an interrupted run can resume.
  cache <- file.path(hum, "human_llm_jackknife_cache")
  if (!dir.exists(cache) && !dir.create(cache)) stop("Could not create the human cache folder.")
  signature <- list(version = 1L, fit_hash = unname(tools::md5sum(file.path(hum,"All_proposals_full.rds"))),
                    reference_scores = as.numeric(href$norm_unethicality),
                    reference_ids = as.character(ref$item_id),
                    lme4 = as.character(packageVersion("lme4")), R = as.character(getRversion()))
  omit_one <- function(i) {
    id <- members$id[i]
    cache_file <- file.path(cache, sprintf("participant_%03d.rds",i))
    prior <- if (file.exists(cache_file)) tryCatch(readRDS(cache_file), error = function(e) NULL)
    if (!is.null(prior) && identical(prior$signature, signature) && identical(prior$id, id))
      return(prior$result)
    train <- droplevels(frame[as.character(frame$unit_id) != id, , drop = FALSE])
    notes <- character()
    for (optimizer in c("bobyqa","nloptwrap")) {
      opt <- if (optimizer == "bobyqa") list(maxfun = 200000) else list(maxeval = 200000)
      warnings <- character()
      fit <- tryCatch(withCallingHandlers(suppressMessages(glmer(formula(human_fit), data = train,
        family = binomial("logit"), nAGQ = 1L, na.action = na.fail,
        start = list(theta = getME(human_fit,"theta"), fixef = fixef(human_fit)),
        control = glmerControl(optimizer = optimizer, optCtrl = opt, calc.derivs = TRUE))),
        warning = function(w) { warnings <<- c(warnings, conditionMessage(w)); invokeRestart("muffleWarning") }),
        error = identity)
      if (inherits(fit,"error")) {
        notes <- c(notes, conditionMessage(fit))
        next
      }
      info <- fit@optinfo
      messages <- unique(c(warnings, as.character(unlist(info$conv$lme4$messages))))
      problems <- messages[!grepl("boundary.*singular", messages, ignore.case = TRUE)]
      usable <- isTRUE(info$conv$opt == 0) && !length(problems) &&
        all(is.finite(fixef(fit))) && is.null(attr(getME(fit,"X"),"col.dropped"))
      val <- if (usable) change(fit) else NA_real_
      if (is.finite(val)) {
        res <- data.frame(change_pp = val, singular = isSingular(fit), optimizer = optimizer, note = "")
        tmp <- tempfile("fit_", tmpdir = cache)
        saveRDS(list(id = id, signature = signature, result = res), tmp)
        if (!file.rename(tmp, cache_file)) {
          # Some platforms cannot replace an obsolete cache entry by renaming.
          if (file.exists(cache_file)) file.remove(cache_file)
          if (!file.rename(tmp, cache_file)) stop("Could not save human deletion ", i, ".")
        }
        return(res)
      }
      notes <- c(notes, paste(optimizer, paste(problems,collapse = " | ")))
    }
    data.frame(change_pp = NA_real_, singular = NA, optimizer = "", note = paste(notes,collapse = " | "))
  }
  deletes <- lapply(seq_len(nrow(members)), function(i) {
    message("Human participant ", i, " of ", nrow(members))
    omit_one(i)
  })
  hd <- cbind(members, do.call(rbind,deletes))
  write.csv(hd,file.path(out,"human_jackknife_diagnostics.csv"),row.names = FALSE)
  jk_var <- function(v) {
    n <- length(v)
    if (n < 2L || any(!is.finite(v))) return(NA_real_)
    (n-1)/n * sum((v-mean(v))^2)
  }
  # The human sample and LLM schedules are independent conditional on the fixed
  # reference proposals. Human deletion variances are stratified by condition.
  # LLM variance uses the original 30 paired (stable/decreasing) sequence deletions.
  by_condition <- split(hd$change_pp, factor(hd$condition,levels = conditions))
  vh <- vapply(by_condition, jk_var, numeric(1))
  nh <- lengths(by_condition)
  result <- do.call(rbind,lapply(seq_along(models), function(i) {
    m <- models[i]
    j <- jack[jack$model == m, ]
    run_numbers <- as.integer(j$run_number_omitted)
    complete <- nrow(j) == 30L && setequal(run_numbers, 1:30) &&
      all(as.logical(j$usable) %in% TRUE) && all(is.finite(j$change_pp))
    vm <- if (complete) jk_var(j$change_pp) else NA_real_
    v <- c(vh, vm)
    n <- c(nh, nrow(j))
    delta <- changes$percentage_points[i] - human_change
    se <- sqrt(sum(v))
    # Independent variance components, Welch-Satterthwaite degrees of freedom.
    df <- lo <- hi <- p <- NA_real_
    status <- "Estimated"
    if (is.finite(se) && se > 0 && is.finite(delta)) {
      df <- sum(v)^2 / sum(v^2/(n-1))
      margin <- qt(.975, df)*se
      lo <- delta-margin
      hi <- delta+margin
      p <- 2*pt(-abs(delta/se),df)
    } else {
      status <- if (any(!is.finite(vh))) "Review human deletion fits" else if (!complete) {
        "Review Version 7 LLM deletions"
      } else "Zero or unavailable standard error or contrast"
    }
    data.frame(model = m, human_change_pp = human_change, llm_change_pp = changes$percentage_points[i],
      llm_minus_human_pp = delta, SE_pp = se, pointwise_95_low_pp = lo, pointwise_95_high_pp = hi,
      df = df, p_raw = p, full_human_singular = isSingular(human_fit),
      full_llm_singular = changes$full_singular[i], valid_human_deletions = sum(is.finite(hd$change_pp)),
      valid_llm_deletions = sum(as.logical(j$usable) %in% TRUE & is.finite(j$change_pp)), status = status)
  }))
  result$p_holm_four <- p.adjust(result$p_raw, method = "holm", n = 4L)
  write.csv(result,file.path(out,"llm_vs_human.csv"),row.names = FALSE)
  result$label <- factor(labels[match(result$model,agents)], levels = rev(labels[-1]))
  contrast_fig <- ggplot(result, aes(y = label, x = llm_minus_human_pp, colour = label)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "grey55") +
    geom_segment(aes(x = pointwise_95_low_pp, xend = pointwise_95_high_pp,
                     yend = label), linewidth = 1, na.rm = TRUE) +
    geom_point(aes(shape = status == "Estimated"), size = 3, na.rm = TRUE) +
    scale_shape_manual(values = c("TRUE" = 16, "FALSE" = 1), guide = "none") +
    scale_colour_manual(values = colours, guide = "none") +
    labs(y = NULL, x = "Difference in prevalence-related change (LLM minus human, percentage points)",
         caption = if (any(result$status != "Estimated"))
           "Open points have no valid interval or test. See status in llm_vs_human.csv." else
           "Bars are pointwise 95% confidence intervals. See p_holm_four in llm_vs_human.csv.") +
    theme_bw(base_size = 11) + theme(panel.grid.minor = element_blank())
  save_fig(contrast_fig, "four_llms_vs_humans", 9.0, 4.2)
  print(result[c("model","human_change_pp","llm_change_pp","llm_minus_human_pp","p_holm_four","status")],
        row.names = FALSE)
  message("Saved CSV and PNG/PDF figures in ", out)
  invisible(out)
}
main()
