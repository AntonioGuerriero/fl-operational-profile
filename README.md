# Replication package

Replication package of the paper *Operational Profiles in Federated IoT Systems: Privacy-Preserving Accuracy Assessment and Local Adaptation*. It contains the code, the per-seed results and the trained models needed to reproduce every table and figure of the paper.

The package can be used at three levels:

| Starting from | What you obtain | Time |
|---|---|---|
| the included results | the tables and figures of the paper | seconds |
| the included model weights | the results themselves | minutes per seed |
| nothing | newly trained federated models | about 17 h |

With the reference environment, the first two levels reproduce the published numbers exactly. On a different machine the numbers may differ slightly. Training from scratch produces new models whose numbers differ from the published ones, because the TensorFlow training is not deterministic.

The scripts write into `tables_figures/tables` and `figs`, so work on a writable copy:

```bash
cp -R replication_package work && chmod -R u+w work && cd work
```

## Contents

| Folder | Contents |
|---|---|
| `tables_figures/` | scripts and Makefile that produce the tables and figures |
| `figs/` | the figures of the paper |
| `experiments/` | per dataset: application code, test set, operational samples and their results, round-5 model weights; launchers; analysis data in `analisi/` |
| `finetune_operational/` | RQ4 and RQ5: fine-tuning code and campaign results |
| `rq2_multiseed_stats/` | per-seed statistics of RQ2 |
| `nltk_data/` | English stopword list used by the text pipelines |
| `MANIFEST.sha256` | SHA-256 of every file |

## Tables and figures

```bash
conda env create -f environment-levelA-minimal.yml
conda activate flower_levelA
make -C tables_figures all                                  # tables and aggregate figures
python3 tables_figures/analysis/make_figs_multiseed.py      # the 45 per-dataset figures
python3 tables_figures/analysis/check_figs_multiseed.py     # compares them with figs/ (needs PyMuPDF)
```

| In the paper | File | Script |
|---|---|---|
| Table 2 | `tables_figures/tables/tab_delta.tex` | `make_tab_rq1_rq3.py` |
| Table 3 | `tables_figures/tables/tab_rq2_apriori.tex` | `make_tab_rq2_apriori.py` |
| Table 4 | `tables_figures/tables/tab_mse.tex` | `make_tab_rq1_rq3.py` |
| Tables 5-8 | `tab_rq4_gain.tex`, `tab_rq4_selection.tex`, `tab_rq4_strategies.tex`, `tab_rq4_s3.tex` | `make_tab_rq4.py` |
| Table 9 | `tables_figures/tables/tab_rq5_cost.tex` | `make_tab_rq5_cost.py` |
| Table 10 | `tables_figures/tables/tab_rq5_selection.tex` | `make_tab_rq5_selection.py` |
| All statistical tests (Section 4) | `tables_figures/tables/stats_all.csv`, `tab_stats_all.tex` | `stats_all.py` |
| Strategy 3 with and without BBSE (Section 2) | `tables_figures/tables/s3_bbse.csv`, `tab_s2_bbse.tex` | `make_tab_s2_bbse.py` |
| Figure 2 | `figs/<dataset>/accuracy_barplot.pdf` | `make_figs_multiseed.py` |
| Figure 3 | `figs/<dataset>/*_boxplot.pdf` | `make_figs_multiseed.py` |
| Figure 4 | `figs/analisi/rq2_apriori_vs_floor.pdf` | `make_fig_rq2_apriori.py` |
| Figure 5 | `figs/<dataset>/est_acc_*_barplot.pdf` | `make_figs_multiseed.py` |
| Figure 6 | `figs/rq5_distance_effect.pdf` | `make_fig_rq5.py` |

The generated tables contain the same numbers as the paper; captions and layout are those of the paper. Table 1 (datasets and models) and Figure 1 (scenario) are not generated. `tables_figures/README.md` describes each script and its inputs.

## Results from the model weights

```bash
conda env create -f environment-osx64-reference.lock.yml
conda activate flower

python3 experiments/prepare_recompute.py FinancialSentiment 1 --pkg . --work ../work
python3 ../work/experiments/run_pipeline.py FinancialSentiment 1 --root ../work --compare .
python3 ../work/experiments/run_rq4_seed.py FinancialSentiment 1 --root ../work \
        --compare-csv finetune_operational/results/finetune_results_N3_v3.csv
```

Datasets: `CIFAR10 FMNIST Covertype FinancialSentiment Sentiment140`. Seeds: `1 2 3 4 42`; Covertype seed 3 did not converge and is excluded from every analysis. For Covertype, first generate `covertype.csv` with `experiments/tabular_covertype/make_covertype_csv.py`. The datasets are downloaded on the first run and need no credentials; with a filled Hugging Face cache, `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` works offline.

## Training from scratch

In a seed folder (`experiments/<dataset>/.../seed_N`), run `RUN_SEED=N flwr run .` for the five communication rounds, then the steps of the previous section.

## Datasets

The revisions that produced the results:

| Dataset | Hugging Face | Revision | Licence |
|---|---|---|---|
| CIFAR10 | `uoft-cs/cifar10` | `0b27149` | not stated (card says `unknown`) |
| FMNIST | `zalando-datasets/fashion_mnist` | `531be5e` | MIT |
| Covertype | `mstz/covertype` | `72ae206` | CC BY 4.0 (UCI, original source) |
| Financial Sentiment | `zeroshot/twitter-financial-news-sentiment` | `ccbe24d` | MIT |
| Sentiment140 | `stanfordnlp/sentiment140` | `278a135` | not stated (card declares none) |

The two tokenizers are included; `prepare_tokenizer.py` rebuilds them byte for byte from the corpora.

Not included: `covertype.csv` (188 MB; generated as above) and the model weights of rounds 1-4.

## Integrity check

```bash
shasum -a 256 -c MANIFEST.sha256      # macOS
sha256sum -c MANIFEST.sha256          # Linux
```

Tested on macOS.
