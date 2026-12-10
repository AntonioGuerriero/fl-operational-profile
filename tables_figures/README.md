# tables_figures/

Scripts that rebuild the tables and figures of the paper from the included results. Run from the root of the
(writable) package:

```bash
make -C tables_figures all                                   # tables -> tables_figures/tables/, aggregate figures -> figs/
python3 tables_figures/analysis/make_figs_multiseed.py       # the 45 per-dataset figures (written to figs_generated/)
python3 tables_figures/analysis/check_figs_multiseed.py      # compares them with figs/ (needs PyMuPDF)
```

`make` checks the installed library versions first (`analysis/check_env.py`) and stops if they differ from the
declared environment. It regenerates the files; it does not compare them with anything.

| Script | Produces | From |
|---|---|---|
| `stats_all.py` | every statistical test of the paper, with effect size (PS) and adjusted p: `stats_all.csv`, `tab_stats_all.tex`; read by the RQ2 and RQ4 tables | the per-seed results under `experiments/`, `rq2_multiseed_stats/results/`, `finetune_results_N3_v3.csv` |
| `make_tab_rq2_apriori.py` | `tab_rq2_apriori.tex` (Table 3), `rq2_apriori.csv`, `rq2_apriori_seed.csv` | `test_set.csv` and operational samples of each seed, `stats_all.csv` |
| `make_tab_rq4.py` | the four RQ4 tables (Tables 5-8) | `finetune_operational/results/finetune_results_N3_v3.csv`, `stats_all.csv` |
| `make_tab_s2_bbse.py` | post-hoc comparison of Strategy 3 with and without the BBSE correction of the profile: `s3_bbse.csv`, `tab_s2_bbse.tex` | `test_set.csv` and operational samples of each seed |
| `make_tab_rq5_selection.py` | `tab_rq5_selection.tex` (Table 10) | `finetune_results_N3_v3.csv`, `finetune_operational/results/analysis/class_distributions.csv` |
| `make_tab_rq5_cost.py` | `tab_rq5_cost.tex` (Table 9) | `finetune_results_N3_v3.csv` |
| `make_data_rq1_rq3_seed.py`, `make_tab_rq1_rq3.py` | per-seed RQ1 and RQ3 tables (`tab_delta.tex`, Table 2; `tab_mse.tex`, Table 4) | the operational-sample results under `experiments/` |
| `make_fig_rq2_apriori.py` | `figs/analisi/rq2_apriori_vs_floor.pdf` (Figure 4) | `tables/rq2_apriori.csv` (run `make tables` first) |
| `make_fig_rq5.py` | `figs/rq5_distance_effect.pdf` (Figure 6) | `finetune_results_N3_v3.csv`, `class_distributions.csv` |
| `make_figs_multiseed.py` | the 45 per-dataset figures (Figures 2, 3 and 5) | the operational-sample results, `experiments/analisi/fed_eval_metrics.csv` |
| `check_figs_multiseed.py` | comparison of those 45 figures with `figs/` | `experiments/analisi/verifica_figure_multiseed.json` |
| `check_rq3_strategy1_coverage.py` | class composition of Strategy 1 samples (FMNIST, RQ3); it replays the sampling and asserts it reproduces the stored accuracies exactly | the operational samples under `experiments/test_fmnist/` |

Two input files deserve a note:

- `experiments/analisi/fed_eval_metrics.csv`: the federated-evaluation accuracy of the last round, obtained
  by evaluating the round-5 weights on the clients' local partitions.
- `experiments/analisi/partB_bias_variance_table.csv`: an earlier version of Table 3, used by `make_tab_rq2_apriori.py`
  only as a consistency check.
