# Prevalence-induced concept change in human and AI judgment

This repository contains the experiment and analysis code for a VUB master's thesis adapting Study 7 of Levari et al. (2018). Human participants and four large language models judged whether to approve or reject research proposals while the prevalence of clearly unethical proposals either remained stable or decreased.

## Repository guide

| Folder | Contents |
| --- | --- |
| [Experiment](Experiment/) | Web interface for the human experiment. The entry point is `index.html`. |
| [Preprocessing](preprocessing/) | Scripts used to prepare the study data. |
| [Human sample analysis scripts](Human%20sample%20analysis%20scripts/) | Primary human analysis, sensitivity analysis, diagnostics and Shapiro–Wilk tests by condition. |
| [LLMs scripts](LLMs%20scripts/) | Model evaluation, response quality checks, statistical analyses and diagnostic plots. |
| [Direct comparison scripts](Direct%20comp%20script/) | Observed early-to-late changes in rejection rates for ambiguous proposals, comparison plots and model-based human–LLM comparisons. |

## Finding the thesis analyses

- **Human judgments.** `Human_Study7_analysis.R` fits the primary model using 95 participants. `Human_Study7_analysis - sensitivity.R` repeats the analysis after excluding one participant from the stable condition.
- **LLM judgments.** `llm_levari_v7.R` contains the primary analyses for GPT-4.1 mini, GPT-5, Gemini 2.5 Flash and Gemini 2.5 Pro. Of 240 runs, 218 passed all three attention checks and contributed 10,900 experimental judgments.
- **Direct comparisons.** `observed_direct_comparison.py` compares observed rejection rates for ambiguous proposals in trials 1–10 and 41–50. `Human_vs_each_LLM_v7 (Estimates based).R` compares changes in model-predicted rejection probabilities between each LLM and the human sample.

## Running the code

The experiment requires a separate proposal file (`study7_items.json`). The analysis scripts require their corresponding input data and may need local file paths adjusted. The stimulus file is not distributed with this repository.

The original ethical judgment task is described in [Levari et al. (2018), *Prevalence-induced concept change in human judgment*](https://doi.org/10.1126/science.aap8731).
