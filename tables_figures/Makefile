# Regenerates the tables and the aggregate figures from the source CSVs.
#
#   make -C tables_figures tables    # every table of the paper and of the supplementary material: writes the .tex snippets into tables_figures/tables/
#   make -C tables_figures figures   # rq2_apriori_vs_floor, rq5_distance_effect: writes into figs/ (run `tables` first)
#   make -C tables_figures all       # both
#   make -C tables_figures clean     # removes tables_figures/tables/
#
# Every target is PHONY (it always regenerates; no file-level dependency tracking): the path of the
# folder may contain spaces, which GNU Make 3.81 (the one shipped with macOS) cannot handle in target
# or prerequisite names.
#
# Needs the conda environment created from environment-osx64-reference.lock.yml; for the tables and
# figures alone, environment-levelA-minimal.yml is enough. Without PY the python of the active
# environment ($CONDA_PREFIX) is used, or `python` from the PATH if there is none. Since the latter
# can be anything, every target starts from the `envcheck` prerequisite, which compares the INSTALLED
# versions with the declared ones (analysis/check_env.py) and stops with a clear message if they
# differ, instead of silently running with the wrong libraries. Activate the environment or pass
# PY=/path/to/python.
#
# The 45 per-dataset figures (accuracy_barplot.pdf, *_boxplot.pdf, est_acc_*_barplot.pdf) are produced
# separately by analysis/make_figs_multiseed.py (see README.md).
#
# RQ4 and RQ5 read the v3 campaign (finetune_results_N3_v3.csv). make_fig_rq5.py reads the class
# distribution of the operational pool directly from
# finetune_operational/results/analysis/class_distributions.csv.

PY ?= $(if $(CONDA_PREFIX),$(CONDA_PREFIX)/bin/python,python)
ROOT := $(abspath ..)

TABLES_DIR := tables

.PHONY: all tables figures clean envcheck

all: tables figures

envcheck:
	$(PY) analysis/check_env.py A

tables: envcheck
	mkdir -p "$(TABLES_DIR)"
	# every test of the paper, with effect size (PS) and BH/Holm-adjusted p: read by the tables below
	$(PY) analysis/stats_all.py "$(ROOT)" "$(TABLES_DIR)"
	# Table 3: a-priori rule for choosing between Method I and Method II
	$(PY) analysis/make_tab_rq2_apriori.py "$(ROOT)" "$(TABLES_DIR)" "$(TABLES_DIR)/stats_all.csv"
	$(PY) analysis/make_tab_rq4.py "$(ROOT)/finetune_operational/results/finetune_results_N3_v3.csv" "$(TABLES_DIR)" "$(TABLES_DIR)/stats_all.csv"
	# supplementary Table S2: Strategy 3 with and without the BBSE correction of the profile
	$(PY) analysis/make_tab_s2_bbse.py "$(ROOT)" "$(TABLES_DIR)"
	$(PY) analysis/make_tab_rq5_selection.py \
	    "$(ROOT)/finetune_operational/results/finetune_results_N3_v3.csv" \
	    "$(ROOT)/finetune_operational/results/analysis/class_distributions.csv" \
	    "$(TABLES_DIR)"
	$(PY) analysis/make_tab_rq5_cost.py "$(ROOT)/finetune_operational/results/finetune_results_N3_v3.csv" "$(TABLES_DIR)"
	$(PY) analysis/make_data_rq1_rq3_seed.py "$(TABLES_DIR)"
	$(PY) analysis/make_tab_rq1_rq3.py "$(TABLES_DIR)/rq1_acc_seed.csv" "$(TABLES_DIR)/rq3_mse_seed.csv" "$(TABLES_DIR)"

figures: envcheck
	$(PY) analysis/make_fig_rq2_apriori.py "$(TABLES_DIR)/rq2_apriori.csv" "$(ROOT)/figs/analisi/rq2_apriori_vs_floor.pdf"
	cd "$(ROOT)" && $(PY) tables_figures/analysis/make_fig_rq5.py \
	    finetune_operational/results/finetune_results_N3_v3.csv \
	    finetune_operational/results/analysis/class_distributions.csv

clean:
	rm -rf "$(TABLES_DIR)"
