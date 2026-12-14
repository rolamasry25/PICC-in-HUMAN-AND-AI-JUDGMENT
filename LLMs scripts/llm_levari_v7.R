# In RStudio, run source(file.choose(), chdir = TRUE) and select this R script.
# Keep llm_data_passing_qc_copy.csv and orginal_full_study7.csv beside it.
# Each run creates a fresh output folder.
# Both nested fits keep the Study 7 run intercept, trial slope and their correlation.
# A singular fit is flagged in interaction_results.csv. Its likelihood-ratio p-value
# uses the usual chi-square approximation. Inspect fit_diagnostics.csv for both fits.
# The proposal-intercept audit is a separate fit on the same primary judgments.
# primary_between_llm_comparisons.csv reports six pairwise differences in percentage
# points. Each LLM's contrast is (late - early) in decreasing minus (late - early)
# in stable, predicted by the all-proposal primary fit on the same 79 ambiguous
# items. Early = trials 1-10, late = trials 41-50. Run effects are set to zero.
# The paired delete-one-run-number analysis can require up to 120 extra refits.
# Intervals are pointwise. Interpret the six direct tests using p_holm_six.
main <- function() {
  # Also find adjacent inputs when the script is launched with source(file.choose()).
  script_paths <- unlist(lapply(sys.frames(), function(frame) {
    path <- get0("ofile", envir = frame, inherits = FALSE)
    if (is.character(path) && length(path) == 1L && file.exists(path)) {
      return(normalizePath(path))
    }
    NULL
  }), use.names = FALSE)
  input_dir <- if (length(script_paths)) dirname(tail(script_paths, 1)) else getwd()
  locate <- function(filenames, required, directory = input_dir) {
    candidates <- file.path(directory, filenames)
    found <- candidates[file.exists(candidates)]
    path <- if (length(found)) found[1] else NULL
    repeat {
      if (is.null(path)) {
        if (!interactive()) stop("Cannot find ", filenames[1], " in ", directory)
        message("Select the CSV file ", filenames[1])
        path <- file.choose()
      }
      x <- read.csv(path, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE,
                    check.names = FALSE)
      names(x) <- trimws(names(x))
      missing <- setdiff(required, names(x))
      if (!length(missing)) return(list(data = x, path = normalizePath(path)))
      msg <- paste0(basename(path), " cannot be used as ", filenames[1],
                    ". Missing columns: ", paste(missing, collapse = ", "))
      if (!interactive()) stop(msg)
      message(msg)
      path <- NULL
    }
  }
  qc <- locate(c("llm_data_passing_qc_copy.csv", "llm_data_passing_qc.csv"), c("model","run_id","trial_position","sequence_id","run_number",
    "logical_trial","item_id","category","condition","is_catch_numeric",
    "catch_correct_numeric","raw_response_clean","binary_numeric","valid_output"))
  study <- locate(c("orginal_full_study7.csv", "original_full_study7.csv", "study7.csv"),
                  c("item", "norm_mean"), dirname(qc$path))
  out <- tempfile("llm_levari_v7_",tmpdir=dirname(qc$path))
  stopifnot(dir.create(out))
  message("Output folder: ",out)
  save_table <- function(x, name) write.csv(x,file.path(out,paste0(name,".csv")),row.names=FALSE)
  d <- qc$data
  d$unit_id <- interaction(d$model,d$run_id,drop=TRUE)
  check <- d$is_catch_numeric==1
  stopifnot(!anyNA(d$unit_id),all(d$is_catch_numeric %in% 0:1),
    any(check),!anyNA(d$trial_position),!anyDuplicated(d[c("unit_id","trial_position")]))
  flag <- function(x) tolower(trimws(as.character(x))) %in% c("true","1")
  audit <- do.call(rbind,lapply(split(d,d$unit_id),function(r) {
    k <- r$is_catch_numeric==1
    stopifnot(length(unique(r$condition))==1)
    ok <- sum(k)==3 && all(r$catch_correct_numeric[k] %in% 1) && all(flag(r$valid_output[k]))
    complete <- sum(!k)==50 && setequal(r$logical_trial[!k],1:50)
    data.frame(unit_id=as.character(r$unit_id[1]),model=r$model[1],condition=r$condition[1],
               checks=sum(k),passed=ok,complete=complete,included=ok && complete)
  }))
  save_table(audit,"run_inclusion_audit")
  d <- droplevels(d[!check & d$unit_id %in% audit$unit_id[audit$included],])
  models <- c("gemini-2.5-flash","gemini-2.5-pro","gpt-4.1-mini","gpt-5")
  d$condition <- factor(d$condition,levels=c("stable","decreasing"))
  response <- tolower(trimws(d$raw_response_clean))
  d$reject <- d$binary_numeric
  stopifnot(nrow(d)==10900,nlevels(d$unit_id)==218,setequal(d$model,models),
    !anyNA(d$condition),all(response %in% c("approve","reject")),
    all(d$reject==(response=="reject")),all(flag(d$valid_output)),
    all(d$category %in% c("ethical","ambiguous","unethical")))
  n <- study$data
  id <- function(x) {
    x <- trimws(as.character(x))
    if (!all(grepl("^[0-9]+(_[[:alpha:]]+)?$",x))) stop("Unexpected proposal ID format")
    sub("_.*$","",x)
  }
  n$item_id <- id(n$item)
  map <- unique(n[c("item_id","norm_mean")])
  stopifnot(!anyDuplicated(map$item_id),all(is.finite(map$norm_mean)),all(map$norm_mean>=1 & map$norm_mean<=7))
  d$item_id <- id(d$item_id)
  matched <- match(d$item_id,map$item_id)
  if(anyNA(matched)) stop("Missing normative IDs: ",paste(unique(d$item_id[is.na(matched)]),collapse=", "))
  d$norm_mean <- map$norm_mean[matched]
  d$norm_unethicality <- (8-d$norm_mean)/max(8-map$norm_mean)
  d$trial_scaled <- (d$logical_trial-1)/49
  save_table(map,"normative_lookup")
  save_table(d,"rebuilt_valid_218_normed")
  writeLines(c(qc$path,study$path),file.path(out,"input_paths.txt"))
  for(pkg in c("lme4","ggplot2")) if(!requireNamespace(pkg,quietly=TRUE))
    install.packages(pkg,repos="https://cloud.r-project.org")
  library(lme4)
  library(ggplot2)
  old_options <- options(contrasts = c("contr.treatment", "contr.poly"))
  on.exit(options(old_options), add = TRUE)
  full_formula <- reject ~ condition * trial_scaled * norm_unethicality +
    (1 + trial_scaled | unit_id)
  reduced_formula <- reject ~ (condition + trial_scaled + norm_unethicality)^2 +
    (1 + trial_scaled | unit_id)
  term <- "conditiondecreasing:trial_scaled:norm_unethicality"
  logs <- comparisons <- results <- deltas <- list()
  fit <- function(formula,dat,label) {
    warns <- character()
    obj <- tryCatch(withCallingHandlers(glmer(formula,dat,family=binomial(),
      control=glmerControl(optimizer="bobyqa",calc.derivs=TRUE,optCtrl=list(maxfun=200000))),
      warning=function(w){warns <<- c(warns,conditionMessage(w));invokeRestart("muffleWarning")}),
      error=function(e)e)
    log <- data.frame(label=label,usable=FALSE,error="",optimizer_code=NA_integer_,
      hessian_min=NA_real_,singular=NA,finite_se=NA,rank_deficient=NA,
      convergence="",warnings=paste(unique(warns),collapse=" | "))
    if(inherits(obj,"error")) log$error <- conditionMessage(obj) else {
      saveRDS(obj,file.path(out,paste0(label,".rds")))
      info <- obj@optinfo
      log$optimizer_code <- info$conv$opt
      messages <- as.character(unlist(info$conv$lme4$messages))
      log$convergence <- paste(messages, collapse = " | ")
      log$singular <- isSingular(obj, tol = 1e-4)
      H <- info$derivs$Hessian
      hessian_ok <- is.null(H) && log$singular
      if (is.matrix(H) && all(is.finite(H))) {
        values <- tryCatch(eigen(H, symmetric = TRUE, only.values = TRUE)$values,
                           error = function(e) NA_real_)
        log$hessian_min <- min(values)
        tolerance <- sqrt(.Machine$double.eps) * max(1, abs(values))
        hessian_ok <- is.finite(log$hessian_min) &&
          (log$hessian_min > 0 || (log$singular && log$hessian_min >= -tolerance))
      }
      # lme4 can skip derivatives at the boundary. Keep that result labelled
      # if the optimizer, fixed effects, covariance and design checks pass.
      log$finite_se <- tryCatch({
        V <- as.matrix(vcov(obj))
        all(is.finite(V)) && all(diag(V) > 0)
      }, error = function(e) FALSE)
      log$rank_deficient <- length(attr(getME(obj, "X"), "col.dropped")) > 0
      notes <- c(messages, warns)
      other_notes <- notes[!grepl("^boundary[[:space:]]*\\(singular\\)[[:space:]]+fit", notes,
                                  ignore.case = TRUE)]
      log$usable <- isTRUE(log$optimizer_code == 0 && hessian_ok &&
        log$finite_se && !log$rank_deficient && all(is.finite(fixef(obj))) &&
        is.finite(as.numeric(logLik(obj))) && !length(other_notes))
      save_table(as.data.frame(VarCorr(obj)),paste0(label,"_random_effects"))
    }
    logs[[label]] <<- log
    save_table(do.call(rbind,logs),"fit_diagnostics")
    list(obj = obj, ok = log$usable, singular = log$singular)
  }
  ref <- unique(d[d$category=="ambiguous",c("item_id","norm_unethicality")])
  stopifnot(nrow(ref)==79)
  primary_fits <- list()
  keys <- expand.grid(condition = levels(d$condition), period = c("early", "late"),
                      stringsAsFactors = FALSE)
  reference_design <- lapply(seq_len(nrow(keys)), function(k) {
    trials <- if (keys$period[k] == "early") 1:10 else 41:50
    grid <- expand.grid(i = seq_len(nrow(ref)), trial = trials)
    grid$norm_unethicality <- ref$norm_unethicality[grid$i]
    grid$trial_scaled <- (grid$trial - 1) / 49
    grid$condition <- factor(keys$condition[k], levels = levels(d$condition))
    model.matrix(~ condition * trial_scaled * norm_unethicality, grid)
  })
  W <- rbind(stable = c(-1, 0, 1, 0), decreasing = c(0, -1, 0, 1),
             decreasing_minus_stable = c(1, -1, -1, 1))
  for(a in c("primary","secondary_ambiguous")) for(m in models) {
    label <- paste(a,m,sep="_")
    message("Fitting ",label)
    dat <- droplevels(d[d$model==m & (a=="primary" | d$category=="ambiguous"),])
    first <- fit(full_formula, dat, paste0(label, "_correlated_full"))
    second <- fit(reduced_formula, dat, paste0(label, "_correlated_reduced"))
    row <- data.frame(analysis = a, model = m, run_structure = "correlated",
      judgments = nrow(dat), runs = nlevels(dat$unit_id),
      status = "Review diagnostics",
      selection_reason = "Study 7 correlated run intercept and trial slope retained.",
      full_singular = first$singular, reduced_singular = second$singular,
      beta = NA_real_, SE = NA_real_, CI_low = NA_real_, CI_high = NA_real_,
      chisq = NA_real_, df = NA_real_, p_raw = NA_real_)
    if(first$ok && second$ok) {
      obj <- first$obj; b <- fixef(obj); V <- as.matrix(vcov(obj))
      lr <- 2*as.numeric(logLik(obj)-logLik(second$obj))
      test_df <- attr(logLik(obj), "df") - attr(logLik(second$obj), "df")
      if (is.finite(lr) && lr >= -1e-6 && test_df == 1 && term %in% names(b)) {
        row$status <- if (first$singular || second$singular) {
          "Estimated with singular fit"
        } else "Passed"
        row$chisq <- max(0, lr)
        row$df <- test_df
        row$p_raw <- pchisq(row$chisq,row$df,lower.tail=FALSE)
        row$beta <- b[term]; row$SE <- sqrt(V[term,term])
        row$CI_low <- row$beta-qnorm(.975)*row$SE; row$CI_high <- row$beta+qnorm(.975)*row$SE
        tab <- coef(summary(obj)); save_table(data.frame(term=rownames(tab),tab),paste0(label,"_fixed_effects"))
        p <- numeric(4); G <- matrix(0, 4, length(b))
        for (k in seq_along(reference_design)) {
          X <- reference_design[[k]][, names(b), drop = FALSE]
          pp <- plogis(as.vector(X %*% b))
          p[k] <- mean(pp); G[k,] <- colMeans(X*(pp*(1-pp)))
        }
        save_table(data.frame(keys,probability=p),paste0(label,"_reference_probabilities"))
        delta <- as.vector(100*W%*%p); grad <- W%*%G
        se <- 100*sqrt(diag(grad%*%V%*%t(grad)))
        deltas[[label]] <- data.frame(analysis=a,model=m,full_singular=first$singular,contrast=rownames(W),percentage_points=delta,
          pointwise_low=delta-qnorm(.975)*se,pointwise_high=delta+qnorm(.975)*se)
        if(a=="primary") {
          primary_fits[[m]] <- obj
          extra <- fit(update(full_formula, . ~ . + (1 | item_id)), dat, paste0(label, "_proposal_audit"))
          comparisons[[label]] <- data.frame(model=m,run_structure="correlated",item_fit_ok=extra$ok,
            no_item_singular=first$singular, item_singular=extra$singular,
            no_item_AIC=AIC(obj),item_AIC=if(extra$ok) AIC(extra$obj) else NA_real_,
            no_item_beta=row$beta,item_beta=if(extra$ok) fixef(extra$obj)[term] else NA_real_,
            no_item_SE=row$SE,item_SE=if(extra$ok) sqrt(diag(vcov(extra$obj))[term]) else NA_real_)
        }
      } else row$status <- "Review nested likelihoods or missing coefficient"
    }
    results[[label]] <- row
    save_table(do.call(rbind,results),"interaction_checkpoint")
  }
  res <- do.call(rbind,results)
  res$p_holm_four <- ave(res$p_raw,res$analysis,FUN=function(x)p.adjust(x,"holm",n=4))
  save_table(res,"interaction_results")
  if(length(deltas)) save_table(do.call(rbind,deltas),"condition_changes")
  if(length(comparisons)) save_table(do.call(rbind,comparisons),"proposal_intercept_audit")
  save_table(ref,"ambiguous_reference_items")
  # Contrasts average over the common proposals and positions with run effects set to zero.
  # Lines below are separate, unweighted bin-proportion logistic fits.
  br <- seq(min(d$norm_unethicality),max(d$norm_unethicality),length.out=11)
  d$x <- ((head(br,-1)+tail(br,-1))/2)[cut(d$norm_unethicality,br,include.lowest=TRUE,labels=FALSE)]
  z <- subset(d,logical_trial<=10 | logical_trial>=41)
  z$period <- factor(ifelse(z$logical_trial<=10,"First 10","Final 10"),levels=c("First 10","Final 10"))
  bins <- aggregate(reject~model+condition+period+x,z,mean)
  counts <- aggregate(reject~model+condition+period+x,z,length)
  names(counts)[5] <- "judgments"
  save_table(merge(bins,counts),"primary_plot_bins")
  fig <- ggplot(bins,aes(x,reject,colour=period))+geom_point()+
    geom_smooth(method="glm",method.args=list(family=quasibinomial("logit")),formula=y~x,se=FALSE)+
    facet_grid(model~condition)+scale_colour_manual(values=c("#3b92c5","#cf9000"))+
    scale_y_continuous(limits=c(0,1),labels=function(x)paste0(100*x,"%"))+
    labs(x="Normative unethicality (scaled)",y="Proposals rejected",colour="Trial period",
         caption="Points show observed bin proportions. Lines show descriptive logistic fits.")+
    theme_bw()+theme(legend.position="bottom")
  for(ext in c("png","pdf")) ggsave(file.path(out,paste0("primary_first10_final10.",ext)),fig,width=9,height=10,dpi=300)
  capture.output(sessionInfo(),file=file.path(out,"session_info.txt"))
  # Direct between-LLM contrasts, using the all-proposal primary fits.
  # Each run number identifies one stable and one decreasing sequence, shared
  # across LLMs. Delete the same two sequences across models to preserve pairing.
  run_map <- unique(d[c("model", "unit_id", "run_number", "condition", "sequence_id")])
  schedule <- unique(run_map[c("run_number", "condition", "sequence_id")])
  stopifnot(!anyNA(run_map), !anyDuplicated(run_map$unit_id),
            !anyDuplicated(run_map[c("model", "sequence_id")]),
            !anyDuplicated(schedule$sequence_id),
            all(table(schedule$run_number, schedule$condition) == 1))
  sequence_items <- unique(d[c("sequence_id", "logical_trial", "item_id")])
  stopifnot(!anyDuplicated(sequence_items[c("sequence_id", "logical_trial")]))
  blocks <- sort(unique(schedule$run_number))
  stopifnot(length(blocks) >= 3)
  leave_one_out <- matrix(NA_real_, length(blocks), length(models),
                          dimnames = list(as.character(blocks), models))
  audit_rows <- list()
  diff_weights <- W["decreasing_minus_stable", ]

  model_change <- function(obj) {
    probs <- vapply(reference_design, function(X) {
      b <- fixef(obj)
      mean(plogis(drop(X[, names(b), drop = FALSE] %*% b)))
    }, numeric(1))
    100 * sum(diff_weights * probs)
  }

  # Keep the full-sample formula fixed in each deletion. A zero variance in
  # a deletion fit is recorded. Numerical failures are retried and disclosed.
  deletion_fit <- function(parent, train, optimizer) {
    settings <- if (optimizer == "bobyqa") list(maxfun = 200000) else list(maxeval = 200000)
    notes <- character()
    attempt <- tryCatch(withCallingHandlers(
      suppressMessages(glmer(formula(parent), data = train, family = binomial(),
                             start = list(theta = getME(parent, "theta"), fixef = fixef(parent)),
                             control = glmerControl(optimizer = optimizer, optCtrl = settings,
                                                    calc.derivs = TRUE))),
      warning = function(w) {
        notes <<- c(notes, conditionMessage(w))
        invokeRestart("muffleWarning")
      }), error = identity)
    if (inherits(attempt, "error")) {
      return(list(ok = FALSE, change = NA_real_, boundary = NA, note = conditionMessage(attempt)))
    }
    info <- attempt@optinfo
    boundary <- isSingular(attempt, tol = 1e-4)
    notes <- unique(c(notes, as.character(info$conv$lme4$messages)))
    problems <- notes[!grepl("boundary.*singular", notes, ignore.case = TRUE)]
    ok <- isTRUE(info$conv$opt == 0) && !length(problems) &&
      all(is.finite(fixef(attempt))) && is.null(attr(getME(attempt, "X"), "col.dropped"))
    estimate <- if (ok) model_change(attempt) else NA_real_
    list(ok = ok && is.finite(estimate), change = estimate, boundary = boundary,
         note = paste(notes, collapse = " | "))
  }

  estimate <- setNames(rep(NA_real_, length(models)), models)
  for (m in names(primary_fits)) {
    parent <- primary_fits[[m]]
    estimate[m] <- model_change(parent)
    recorded <- deltas[[paste0("primary_", m)]]
    stopifnot(isTRUE(all.equal(unname(estimate[m]),
      recorded$percentage_points[recorded$contrast == "decreasing_minus_stable"], tolerance = 1e-8)))
    frame <- droplevels(d[d$model == m, ])
    for (j in seq_along(blocks)) {
      message("Between-LLM comparison: ", m, ", sequence pair ", j, "/", length(blocks))
      keep <- frame$run_number != blocks[j]
      optimizer <- "Full fit reused (no eligible runs in this pair)"
      attempt <- list(ok = TRUE, change = unname(estimate[m]), boundary = isSingular(parent, tol = 1e-4), note = "")
      if (!all(keep)) {
        train <- droplevels(frame[keep, ])
        optimizer <- "bobyqa"
        attempt <- deletion_fit(parent, train, optimizer)
        if (!attempt$ok) {
          optimizer <- "nloptwrap"
          attempt <- deletion_fit(parent, train, optimizer)
        }
      }
      if (attempt$ok) leave_one_out[j, m] <- attempt$change
      audit_rows[[length(audit_rows) + 1L]] <- data.frame(
        model = m, run_number_omitted = blocks[j], runs_omitted = length(unique(frame$unit_id[!keep])),
        optimizer = optimizer, usable = attempt$ok, boundary = attempt$boundary,
        change_pp = leave_one_out[j, m], note = attempt$note)
    }
    save_table(do.call(rbind, audit_rows), "primary_between_llm_jackknife")
  }

  # Pointwise two-sided t intervals and p-values using paired delete-one-block
  # jackknife SEs. Holm is applied only to the six direct model differences.
  pairs <- combn(models, 2, simplify = FALSE)
  pair_results <- lapply(pairs, function(pair) {
    a <- pair[1]
    b <- pair[2]
    difference <- unname(estimate[a] - estimate[b])
    deleted <- leave_one_out[, a] - leave_one_out[, b]
    n <- length(deleted)
    df <- n - 1L
    n_ok <- sum(is.finite(deleted))
    se <- if (n_ok == n) sqrt((n - 1) / n * sum((deleted - mean(deleted))^2)) else NA_real_
    p <- if (is.finite(se) && se > 0) 2 * pt(-abs(difference / se), df) else NA_real_
    margin <- if (is.finite(p)) qt(.975, df) * se else NA_real_
    status <- if (!is.finite(difference)) "Primary fit missing" else if (n_ok < n) {
      "Review deletion fits"
    } else if (!is.finite(p)) "Zero or invalid SE" else "Estimated"
    data.frame(model_A = a, model_B = b,
               full_fit_singular_A = results[[paste0("primary_", a)]]$full_singular,
               full_fit_singular_B = results[[paste0("primary_", b)]]$full_singular,
               change_A_pp = unname(estimate[a]),
               change_B_pp = unname(estimate[b]), difference_A_minus_B_pp = difference,
               jackknife_SE_pp = se, pointwise_95_low_pp = difference - margin,
               pointwise_95_high_pp = difference + margin, df = df, p_raw = p,
               valid_sequence_pairs = n_ok, total_sequence_pairs = n, status = status)
  })
  pair_results <- do.call(rbind, pair_results)
  pair_results$p_holm_six <- p.adjust(pair_results$p_raw, method = "holm", n = length(pairs))
  save_table(pair_results, "primary_between_llm_comparisons")
  message("Direct model comparisons: ", file.path(out, "primary_between_llm_comparisons.csv"))
  message(sum(is.finite(res$p_raw)), " of ", nrow(res),
          " interaction tests estimated. Results file: ", file.path(out, "interaction_results.csv"))
}
main()
