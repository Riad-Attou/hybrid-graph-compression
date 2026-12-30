# Reproducing the thesis results

This guide gives the command behind every table and figure of the thesis and
behind every recorded experiment. Run the commands from the repository root,
in the environment that `README.md` sets up under Install. `python` is that
environment's interpreter, for example `.venv/bin/python`.

## Rebuilding the tables and figures

Extract the run records into `results/` first, as `README.md` describes under
Rebuilding the tables. The commands below read the records and run on a CPU.
A report that writes a file writes it below `results/rebuilt/`, so the
published records stay as they are. Create that directory once:

```sh
mkdir -p results/rebuilt/
```

Each table is listed by its caption and its label in `thesis/thesis.tex`, with
the records it is computed from and the command that prints it.

### Agreement between target and measured resource use

Label `tab:binding`. Records: `baselines_loukas_3090`, `baselines_loukas_capped_3090`, `comparison_arxiv_deletion`, `comparison_arxiv_dspar`, `comparison_arxiv_external`, `comparison_arxiv_ward`, `crossing_reddit_long_3090`, `crossing_reddit_memory_3090`, `ladder_reddit_memory_3090`, `memory_calibration_cluster`, `reddit_runtime_anchor`.

```sh
python scripts/report_tables.py --table tab:binding
```

### Measured minimum reachable budgets of pure deletion

Label `tab:floors`. Records: `floor_arxiv_fwd`, `floor_arxiv_rev`, `mem_floor_arxiv`, `mem_uncompressed_arxiv`, `mem_uncompressed_reddit`.

```sh
python scripts/report_tables.py --table tab:floors
```

### Selector readings and committed shares

Label `tab:selector`. Records: `amazon-computers_anchor`, `amazon-computers_edgeless`, `amazon-photo_anchor`, `amazon-photo_edgeless`, `amazon-ratings_anchor`, `amazon-ratings_edgeless`, `baselines_jc_3090`, `baselines_loukas_3090`, `citeseer_anchor`, `citeseer_edgeless`, `coauthor-cs_anchor`, `coauthor-cs_edgeless`, `coauthor-physics_anchor`, `coauthor-physics_edgeless`, `comparison_arxiv_deletion`, `comparison_arxiv_external`, `cora_anchor`, `cora_edgeless`, `crossing_jc_3090`, `crossing_loukas_3090`, `crossing_reddit_long_3090`, `crossing_reddit_memory_3090`, `deletion_res_3090`, `dry_amazon-computers_del_res`, `dry_amazon-computers_external`, `dry_amazon-photo_del_res`, `dry_amazon-photo_external`, `dry_amazon-ratings_del_res`, `dry_amazon-ratings_external`, `dry_citeseer_del_res`, `dry_citeseer_external`, `dry_coauthor-cs_del_res`, `dry_coauthor-cs_external`, `dry_coauthor-physics_del_res`, `dry_coauthor-physics_external`, `dry_cora_del_res`, `dry_cora_external`, `dry_flickr_del_res`, `dry_flickr_external`, `dry_pubmed_del_res`, `dry_pubmed_external`, `dry_questions_del_res`, `dry_questions_external`, `dry_reddit2_del_res`, `dry_reddit2_external`, `dry_roman-empire_del_res`, `dry_roman-empire_external`, `dry_tolokers_del_res`, `dry_tolokers_external`, `edgeless_arxiv`, `edgeless_reddit`, `flickr_anchor`, `flickr_edgeless`, `ladder_reddit_memory_res_3090`, `pubmed_anchor`, `pubmed_edgeless`, `questions_anchor`, `questions_edgeless`, `reddit2_anchor`, `reddit2_edgeless`, `roman-empire_anchor`, `roman-empire_edgeless`, `tolokers_anchor`, `tolokers_edgeless`, `uncompressed_arxiv_10seed`, `uncompressed_reddit_3090`.

```sh
python scripts/selector.py --margins
```

### Statistics of the two calibration datasets

Label `tab:datasets`. Records: `floor_arxiv_fwd`, `floor_arxiv_rev`, `mem_floor_arxiv`, `mem_uncompressed_arxiv`, `mem_uncompressed_reddit`. It also needs `data/`, the datasets.

```sh
python scripts/report_tables.py --table tab:datasets
```

### Statistics of the additional graphs

Label `tab:new-datasets`. Records: `amazon-computers_del_res`, `amazon-photo_del_res`, `amazon-ratings_del_res`, `budget_map_flickr`, `citeseer_del_res`, `coauthor-cs_del_res`, `coauthor-physics_del_res`, `cora_del_res`, `flickr_del_res`, `pubmed_del_res`, `questions_del_res`, `reddit2_del_res`, `roman-empire_del_res`, `tolokers_del_res`.

```sh
python scripts/new_datasets_table.py --block properties --latex
```

### Shortfall of each method on the four measured-budget graphs

Label `tab:policy`. Records: `baselines_heavy_edge_3090`, `baselines_jc_3090`, `baselines_jc_mix05_3090`, `baselines_loukas_3090`, `budget_map_flickr`, `cap4_reddit_memory_3090`, `comparison_arxiv_deletion`, `comparison_arxiv_dspar`, `comparison_arxiv_external`, `comparison_arxiv_ward`, `crossing_cap4_3090`, `crossing_jc_3090`, `crossing_loukas_3090`, `crossing_reddit_long_3090`, `crossing_reddit_memory_3090`, `deletion_random_3090`, `deletion_res_3090`, `flickr_anchor`, `flickr_del_random`, `flickr_del_res`, `flickr_edgeless`, `flickr_external`, `flickr_randmatch`, `flickr_ward4`, `ladder_cap4_res_mix05_3090`, `ladder_reddit_memory_3090`, `ladder_reddit_memory_res_3090`, `random_matching_cap4_3090`, `reddit2_anchor`, `reddit2_del_random`, `reddit2_del_res`, `reddit2_edgeless`, `reddit2_external`, `reddit2_randmatch`, `reddit2_ward4`.

```sh
python scripts/policy_shortfall.py --latex
```

### Test accuracy on Reddit at matched peak memory

Label `tab:compare-reddit`. Records: `baselines_heavy_edge_3090`, `baselines_jc_3090`, `baselines_jc_mix05_3090`, `baselines_loukas_3090`, `cap4_reddit_memory_3090`, `crossing_cap4_3090`, `crossing_jc_3090`, `crossing_loukas_3090`, `crossing_reddit_long_3090`, `crossing_reddit_memory_3090`, `deletion_random_3090`, `deletion_res_3090`, `ladder_cap4_res_mix05_3090`, `ladder_reddit_memory_3090`, `ladder_reddit_memory_res_3090`, `random_matching_cap4_3090`.

```sh
python scripts/comparison_table.py --block reddit-memory --latex
```

### Test accuracy on ogbn-arxiv at matched measured step time

Label `tab:compare-arxiv`. Records: `comparison_arxiv_deletion`, `comparison_arxiv_dspar`, `comparison_arxiv_external`, `comparison_arxiv_ward`.

```sh
python scripts/comparison_table.py --block arxiv-runtime --latex
```

### Test accuracy on Reddit2 at matched peak memory

Label `tab:compare-reddit2`. Records: `reddit2_anchor`, `reddit2_del_random`, `reddit2_del_res`, `reddit2_edgeless`, `reddit2_external`, `reddit2_randmatch`, `reddit2_ward4`.

```sh
python scripts/new_datasets_table.py --block reddit2 --latex
```

### Test accuracy on Flickr at matched measured step time

Label `tab:compare-flickr`. Records: `budget_map_flickr`, `flickr_anchor`, `flickr_del_random`, `flickr_del_res`, `flickr_edgeless`, `flickr_external`, `flickr_randmatch`, `flickr_ward4`.

```sh
python scripts/new_datasets_table.py --block flickr --latex
```

### Compression time against training time for Ours

Label `tab:end-to-end`. Records: `baselines_heavy_edge_3090`, `baselines_jc_3090`, `baselines_jc_mix05_3090`, `baselines_loukas_3090`, `cap4_reddit_memory_3090`, `comparison_arxiv_deletion`, `comparison_arxiv_dspar`, `comparison_arxiv_external`, `comparison_arxiv_ward`, `crossing_cap4_3090`, `crossing_jc_3090`, `crossing_loukas_3090`, `crossing_reddit_long_3090`, `crossing_reddit_memory_3090`, `deletion_random_3090`, `deletion_res_3090`, `flickr_anchor`, `flickr_del_random`, `flickr_del_res`, `flickr_external`, `flickr_randmatch`, `flickr_ward4`, `ladder_cap4_res_mix05_3090`, `ladder_reddit_memory_3090`, `ladder_reddit_memory_res_3090`, `random_matching_cap4_3090`, `reddit2_anchor`, `reddit2_del_random`, `reddit2_del_res`, `reddit2_external`, `reddit2_randmatch`, `reddit2_ward4`, `uncompressed_reddit_3090`.

```sh
python scripts/end_to_end_cost.py --latex
```

### Pure contraction by three coarseners at matched peak memory on Reddit

Label `tab:external-coarsener`. Records: `baselines_loukas_3090`, `cap4_reddit_memory_3090`, `ladder_reddit_memory_3090`.

```sh
python scripts/report_tables.py --table tab:external-coarsener
```

### Design decisions measured on ogbn-arxiv under the propagation proxy

Label `tab:design`. Records: `phase1_arxiv`, `phase1_arxiv_mass`, `phase1_arxiv_measured`.

```sh
python scripts/report_tables.py --table tab:design
```

### Regret of each share strategy with the operators held fixed

Label `tab:regret`. Records: `baselines_heavy_edge_3090`, `baselines_jc_3090`, `baselines_jc_mix05_3090`, `baselines_loukas_3090`, `budget_map_flickr`, `cap4_reddit_memory_3090`, `comparison_arxiv_deletion`, `comparison_arxiv_dspar`, `comparison_arxiv_external`, `comparison_arxiv_ward`, `crossing_cap4_3090`, `crossing_jc_3090`, `crossing_loukas_3090`, `crossing_reddit_long_3090`, `crossing_reddit_memory_3090`, `deletion_random_3090`, `deletion_res_3090`, `flickr_anchor`, `flickr_del_random`, `flickr_del_res`, `flickr_edgeless`, `flickr_external`, `flickr_randmatch`, `flickr_ward4`, `ladder_cap4_res_mix05_3090`, `ladder_reddit_memory_3090`, `ladder_reddit_memory_res_3090`, `random_matching_cap4_3090`, `reddit2_anchor`, `reddit2_del_random`, `reddit2_del_res`, `reddit2_edgeless`, `reddit2_external`, `reddit2_randmatch`, `reddit2_ward4`.

```sh
python scripts/policy_shortfall.py --latex
```

### Accuracy gain from ceiling steering of Ward at two cluster-size caps

Label `tab:steering`. Records: `arxiv_steering_cap14111_4060`, `arxiv_steering_cap4_4060`, `ladder_cap14111_arxiv`, `ladder_cap4_arxiv`, `reddit_steering_cap19413_4060`, `reddit_steering_cap4_4060`, `reversal_cap19413_reddit`, `reversal_cap4_reddit`.

```sh
python scripts/report_tables.py --table tab:steering
```

### Pure-contraction accuracy of Ward by cluster-size cap

Label `tab:cap`. Records: `cap4_reddit_memory_3090`, `cap64_reddit_memory_3090`, `cap_train_arxiv_14111`, `cap_train_arxiv_4`, `ladder_reddit_memory_3090`.

```sh
python scripts/report_tables.py --table tab:cap
```

### Propagation error and CKA against the contraction share μ

Label `tab:proxy`. Records: `phase1_arxiv_measured`, `phase1_reddit_mass`.

```sh
python scripts/report_tables.py --table tab:proxy
```

### Mixtures and pure arms in the contested interval on Reddit

Label `tab:crossing`. Records: `baselines_jc_3090`, `baselines_jc_mix05_3090`, `baselines_loukas_3090`, `crossing_cap4_3090`, `crossing_jc_3090`, `crossing_loukas_3090`, `crossing_reddit_long_3090`, `crossing_reddit_memory_3090`, `deletion_res_3090`, `ladder_reddit_memory_res_3090`.

```sh
python scripts/report_tables.py --table tab:crossing
```

### Family verdict on ogbn-arxiv for two networks at two depths

Label `tab:transfer`. Records: `transfer_measured_arxiv_gcn2`, `transfer_measured_arxiv_gcn4`, `transfer_measured_arxiv_sage2`, `transfer_measured_arxiv_sage4`.

```sh
python scripts/transfer_geometry.py
```

### Family verdict on Reddit for GraphSAGE beside the GCN

Label `tab:transfer-reddit`. Records: `cap4_reddit_memory_3090`, `crossing_cap4_3090`, `crossing_reddit_long_3090`, `deletion_res_3090`, `ladder_cap4_res_mix05_3090`, `reddit_sage2_anchor_3090`, `reddit_sage2_edgeless_3090`, `reddit_sage2_ladder_3090`.

```sh
python scripts/transfer_geometry.py
```

### Geometry measures against trained accuracy at matched budget

Label `tab:geometry`. Records: `arxiv_runtime_measured`, `gnn_reddit_runtime`, `phase1_arxiv_measured`, `phase1_reddit_mass`.

```sh
python scripts/transfer_geometry.py
python scripts/report_tables.py --table tab:geometry
```

### Forecasts of the two-branch account on Reddit and ogbn-arxiv

Label `tab:forecasts`. Records: `arxiv_runtime_measured`, `baselines_jc_3090`, `baselines_loukas_3090`, `baselines_reddit_memory`, `cap4_reddit_memory_3090`, `cap64_reddit_memory_3090`, `cap_train_arxiv_14111`, `cap_train_arxiv_4`, `comparison_arxiv_deletion`, `comparison_arxiv_dspar`, `comparison_arxiv_external`, `comparison_arxiv_ward`, `crossing_cap4_3090`, `crossing_jc_3090`, `crossing_loukas_3090`, `crossing_reddit_long_3090`, `crossing_reddit_memory_3090`, `deletion_res_3090`, `edgeless_arxiv`, `edgeless_reddit`, `gnn_arxiv_headline`, `gnn_arxiv_purity`, `gnn_reddit_purity`, `gnn_reddit_runtime`, `ladder_reddit_memory_3090`, `ladder_reddit_memory_res_3090`.

```sh
python scripts/report_tables.py --table tab:forecasts
```

### Committed rules and outcomes for the added graphs

Label `tab:predictions`. Records: `amazon-computers_anchor`, `amazon-computers_del_random`, `amazon-computers_del_res`, `amazon-computers_edgeless`, `amazon-computers_external`, `amazon-computers_randmatch`, `amazon-computers_ward4`, `amazon-photo_anchor`, `amazon-photo_del_random`, `amazon-photo_del_res`, `amazon-photo_edgeless`, `amazon-photo_external`, `amazon-photo_randmatch`, `amazon-photo_ward4`, `amazon-ratings_anchor`, `amazon-ratings_del_random`, `amazon-ratings_del_res`, `amazon-ratings_edgeless`, `amazon-ratings_external`, `amazon-ratings_randmatch`, `amazon-ratings_ward4`, `budget_map_flickr`, `citeseer_anchor`, `citeseer_del_random`, `citeseer_del_res`, `citeseer_edgeless`, `citeseer_external`, `citeseer_randmatch`, `citeseer_ward4`, `coauthor-cs_anchor`, `coauthor-cs_del_random`, `coauthor-cs_del_res`, `coauthor-cs_edgeless`, `coauthor-cs_external`, `coauthor-cs_randmatch`, `coauthor-cs_ward4`, `coauthor-physics_anchor`, `coauthor-physics_del_random`, `coauthor-physics_del_res`, `coauthor-physics_edgeless`, `coauthor-physics_external`, `coauthor-physics_randmatch`, `coauthor-physics_ward4`, `cora_anchor`, `cora_del_random`, `cora_del_res`, `cora_edgeless`, `cora_external`, `cora_randmatch`, `cora_ward4`, `dry_amazon-computers_external`, `dry_amazon-computers_randmatch`, `dry_amazon-computers_ward4`, `dry_amazon-photo_external`, `dry_amazon-photo_randmatch`, `dry_amazon-photo_ward4`, `dry_amazon-ratings_external`, `dry_amazon-ratings_randmatch`, `dry_amazon-ratings_ward4`, `dry_citeseer_external`, `dry_citeseer_randmatch`, `dry_citeseer_ward4`, `dry_coauthor-cs_external`, `dry_coauthor-cs_randmatch`, `dry_coauthor-cs_ward4`, `dry_coauthor-physics_external`, `dry_coauthor-physics_randmatch`, `dry_coauthor-physics_ward4`, `dry_cora_external`, `dry_cora_randmatch`, `dry_cora_ward4`, `dry_pubmed_external`, `dry_pubmed_randmatch`, `dry_pubmed_ward4`, `dry_questions_external`, `dry_questions_randmatch`, `dry_questions_ward4`, `dry_roman-empire_external`, `dry_roman-empire_randmatch`, `dry_roman-empire_ward4`, `dry_tolokers_external`, `dry_tolokers_randmatch`, `dry_tolokers_ward4`, `edgeless_reddit`, `flickr_anchor`, `flickr_del_random`, `flickr_del_res`, `flickr_edgeless`, `flickr_external`, `flickr_randmatch`, `flickr_session_ladder_end`, `flickr_session_ladder_start`, `flickr_ward4`, `memory_calibration_reddit2`, `pubmed_anchor`, `pubmed_del_random`, `pubmed_del_res`, `pubmed_edgeless`, `pubmed_external`, `pubmed_randmatch`, `pubmed_ward4`, `questions_anchor`, `questions_del_random`, `questions_del_res`, `questions_edgeless`, `questions_external`, `questions_randmatch`, `questions_ward4`, `reddit2_anchor`, `reddit2_del_random`, `reddit2_del_res`, `reddit2_edgeless`, `reddit2_external`, `reddit2_randmatch`, `reddit2_ward4`, `roman-empire_anchor`, `roman-empire_del_random`, `roman-empire_del_res`, `roman-empire_edgeless`, `roman-empire_external`, `roman-empire_randmatch`, `roman-empire_ward4`, `tolokers_anchor`, `tolokers_del_random`, `tolokers_del_res`, `tolokers_edgeless`, `tolokers_external`, `tolokers_randmatch`, `tolokers_ward4`, `uncompressed_reddit_10seed`.

```sh
python scripts/report_tables.py --table tab:predictions
```

### Results on the eleven small graphs under the FLOPs proxy

Label `tab:small-graphs`. Records: `amazon-computers_anchor`, `amazon-computers_del_random`, `amazon-computers_del_res`, `amazon-computers_edgeless`, `amazon-computers_external`, `amazon-computers_randmatch`, `amazon-computers_ward4`, `amazon-photo_anchor`, `amazon-photo_del_random`, `amazon-photo_del_res`, `amazon-photo_edgeless`, `amazon-photo_external`, `amazon-photo_randmatch`, `amazon-photo_ward4`, `amazon-ratings_anchor`, `amazon-ratings_del_random`, `amazon-ratings_del_res`, `amazon-ratings_edgeless`, `amazon-ratings_external`, `amazon-ratings_randmatch`, `amazon-ratings_ward4`, `citeseer_anchor`, `citeseer_del_random`, `citeseer_del_res`, `citeseer_edgeless`, `citeseer_external`, `citeseer_randmatch`, `citeseer_ward4`, `coauthor-cs_anchor`, `coauthor-cs_del_random`, `coauthor-cs_del_res`, `coauthor-cs_edgeless`, `coauthor-cs_external`, `coauthor-cs_randmatch`, `coauthor-cs_ward4`, `coauthor-physics_anchor`, `coauthor-physics_del_random`, `coauthor-physics_del_res`, `coauthor-physics_edgeless`, `coauthor-physics_external`, `coauthor-physics_randmatch`, `coauthor-physics_ward4`, `cora_anchor`, `cora_del_random`, `cora_del_res`, `cora_edgeless`, `cora_external`, `cora_randmatch`, `cora_ward4`, `pubmed_anchor`, `pubmed_del_random`, `pubmed_del_res`, `pubmed_edgeless`, `pubmed_external`, `pubmed_randmatch`, `pubmed_ward4`, `questions_anchor`, `questions_del_random`, `questions_del_res`, `questions_edgeless`, `questions_external`, `questions_randmatch`, `questions_ward4`, `roman-empire_anchor`, `roman-empire_del_random`, `roman-empire_del_res`, `roman-empire_edgeless`, `roman-empire_external`, `roman-empire_randmatch`, `roman-empire_ward4`, `tolokers_anchor`, `tolokers_del_random`, `tolokers_del_res`, `tolokers_edgeless`, `tolokers_external`, `tolokers_randmatch`, `tolokers_ward4`.

```sh
python scripts/new_datasets_table.py --block small --latex
```

### Test ROC-AUC on tolokers at equal training-step FLOPs

Label `tab:compare-tolokers`. Records: `tolokers_anchor`, `tolokers_del_random`, `tolokers_del_res`, `tolokers_edgeless`, `tolokers_external`, `tolokers_randmatch`, `tolokers_ward4`.

```sh
python scripts/new_datasets_table.py --block tolokers --latex
```

### Forward-layer prices on the RTX 4060

Label `tab:layer-price`. Records: `calibration`, `mem_uncompressed_arxiv`.

```sh
python scripts/report_tables.py --table tab:layer-price
```

### Training-step prices on the RTX 4060

Label `tab:step-price`. Records: `runtime_calibration`.

```sh
python scripts/report_tables.py --table tab:step-price
```

### Peak-memory coefficients for the depth-2 GCN

Label `tab:memory-model`. Records: `gnn_arxiv_purity`, `gnn_reddit_purity`, `gnn_reddit_runtime`, `mem_floor_arxiv`, `mem_uncompressed_arxiv`, `mem_uncompressed_reddit`, `memory_calibration_cluster`.

```sh
python scripts/report_tables.py --table tab:memory-model
```

### Nominal budgets that reach each measured-runtime target

Label `tab:budget-map`. Records: `arxiv_runtime_cap14111`, `arxiv_runtime_cap4`, `price_ladder_arxiv_deletion`, `price_ladder_arxiv_dspar`, `price_ladder_arxiv_external`, `price_ladder_arxiv_ward14111`, `price_ladder_arxiv_ward4`.

```sh
python scripts/budget_map.py --dataset ogbn-arxiv --out results/rebuilt/budget_map_arxiv.json
```

### Figures

Building the figures needs the `figures` extra, a TeX distribution with Latin Modern, and poppler. The command below draws them as `thesis/thesis.pdf` shows them. Without `HGC_FIGURE_TYPEFACE` they need XeLaTeX and Times New Roman. Without `HGC_FIGURE_DIR`, `scripts/figures.py` writes them to `thesis/figures/`.

```sh
HGC_FIGURE_TYPEFACE=latin-modern HGC_FIGURE_DIR=results/rebuilt/figures python scripts/figures.py
```

### Further reports

These reports print the plain-text form of a table above, or other results the thesis gives in its text.

`scripts/comparison_table.py`: The method-comparison table: every operator we have trained, at equal peak memory.

```sh
python scripts/comparison_table.py --block reddit-memory
python scripts/comparison_table.py --block arxiv-runtime
python scripts/comparison_table.py --block reddit-memory --ladder floor
python scripts/comparison_table.py --block reddit-memory --json results/rebuilt/comparison.json
```

`scripts/new_datasets_table.py`: The thesis tables for the graphs beyond Reddit and ogbn-arxiv.

```sh
python scripts/new_datasets_table.py --block reddit2
python scripts/new_datasets_table.py --block flickr
python scripts/new_datasets_table.py --block tolokers
python scripts/new_datasets_table.py --block small
python scripts/new_datasets_table.py --block properties
```

`scripts/policy_shortfall.py`: The proposed method against every fixed choice of family and mix.

```sh
python scripts/policy_shortfall.py
```

`scripts/end_to_end_cost.py`: Compression time against the training time it saves, end to end.

```sh
python scripts/end_to_end_cost.py
```

`scripts/score_predictions.py`: Score the predictions committed for Reddit2, tolokers, the ten small graphs and Flickr before their runs.

```sh
python scripts/score_predictions.py
```

`scripts/seed_variance.py`: How much does a margin move when the compressed graph is drawn again?

```sh
python scripts/seed_variance.py
```

`scripts/seed_variance_reddit.py`: How much does the Reddit near-floor result move when the graph is drawn again?

```sh
python scripts/seed_variance_reddit.py
```

`scripts/redraw_gate.py`: Guards and the pre-training gate for the Reddit compression redraws.

```sh
python scripts/redraw_gate.py check results/reddit_redraw_rebuild_3090.dryrun.jsonl results/reddit_redraw_jc_rebuild_3090.dryrun.jsonl
```

`scripts/two_branch_fit.py`: Joint change-point fit of the two-branch accuracy model.

```sh
python scripts/two_branch_fit.py
```

`scripts/operator_slack.py`: Ceiling slack per contraction operator: how far below its label ceiling each lands.

```sh
python scripts/operator_slack.py
```

`scripts/edge_spending.py`: How each coarsener spends its budget, and whether the fidelity branch ranks them.

```sh
python scripts/edge_spending.py
python scripts/edge_spending.py --latex
```

`scripts/run_count.py`: How many training runs the journals record, by architecture and depth.

```sh
python scripts/run_count.py
```

`scripts/calibrate_runtime.py`: Fit the training-step time model from readings the sweeps already took.

```sh
python scripts/calibrate_runtime.py --audit --out results/rebuilt/runtime_calibration.json
```

`scripts/calibrate_memory.py`: Fit the peak-memory model from readings the downstream sweeps already took.

```sh
python scripts/calibrate_memory.py --out results/rebuilt/memory_calibration.json
```

`scripts/report_tables.py`: Print the thesis tables that no other report prints, from the run records.

```sh
python scripts/report_tables.py --table homophily
python scripts/report_tables.py --table design-permutation
```

## Platforms

The runs were made on an RTX 4060 Laptop GPU and an RTX 3090. Each row is one
combination of GPU, driver and software that a published session recorded. A
step time or a peak memory describes the platform that measured it.

| GPU | Driver | PyTorch | CUDA | Power limit | Python |
|---|---|---|---|---|---|
| NVIDIA GeForce RTX 3090 | 535.183.01 | 2.13.0+cu129 | 12.9 | 350.00 W | 3.11.16 |
| NVIDIA GeForce RTX 4060 Laptop GPU | 610.43.03 | 2.13.0+cu129 | 12.9 | not reported | 3.14.6 |
| NVIDIA GeForce RTX 4060 Laptop GPU | 610.57.04 | 2.13.0+cu129 | 12.9 | not reported | 3.14.6 |
| NVIDIA GeForce RTX 4060 Laptop GPU | 610.57.04 | 2.13.0+cu129 | 12.9 | not reported | 3.14.7 |
| NVIDIA GeForce RTX 4060 Laptop GPU | 615.71.09 | 2.13.0+cu129 | 12.9 | not reported | 3.14.7 |
| NVIDIA GeForce RTX 4060 Laptop GPU | 615.78.08 | 2.13.0+cu129 | 12.9 | not reported | 3.14.8 |

## Re-running the experiments

Each record below lists the commands of its sessions in the order they ran.
Each is the recorded command, with its options spelled out for the published
code. Where a default has changed since a session ran, the command gives the
value the session used. A note marks a command recorded with an earlier
version of the code: it reads "Earlier version of the code" and says what a
re-run with the published code changes. The sessions of a record append to
its journal, so run them one after another.

Every command writes its outputs (`--out`, `--journal` and `--save-probs`)
below `results/rerun/`, so a re-run leaves the published records as they
are. The files a command reads, the published records, calibrations and
budget maps, keep their published paths, so extract the records first.
Create the output directory once:

```sh
mkdir -p results/rerun/
```

A training run needs a CUDA GPU and the dataset it names. A budget on peak
memory or on measured runtime is a model of the GPU that recorded it. On
another GPU, recalibrate first, as `README.md` describes under
Measured platforms.

The records hold no wall-clock time of a session. They hold each run's
`compress_seconds` and its `step_ms` over `epochs_run` epochs, from which a
re-run's cost can be estimated.

### `ablation_cap_reddit`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 0.60 0.56 0.52 --matchings ward --deletions redundancy --mixes 0.5 1.0 --size-cap 232965 --loukas-levels 8 --out results/rerun/ablation_cap_reddit.json --journal results/rerun/ablation_cap_reddit.jsonl --ward-weights loose
```

### `amazon-computers_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_anchor --out results/rerun/amazon-computers_anchor.json --journal results/rerun/amazon-computers_anchor.jsonl
```

### `amazon-computers_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9907 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_random --out results/rerun/amazon-computers_del_random.json --journal results/rerun/amazon-computers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9814 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_random --out results/rerun/amazon-computers_del_random.json --journal results/rerun/amazon-computers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9721 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_random --out results/rerun/amazon-computers_del_random.json --journal results/rerun/amazon-computers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9628 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_random --out results/rerun/amazon-computers_del_random.json --journal results/rerun/amazon-computers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9582 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_random --out results/rerun/amazon-computers_del_random.json --journal results/rerun/amazon-computers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9549 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_random --out results/rerun/amazon-computers_del_random.json --journal results/rerun/amazon-computers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.954 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_random --out results/rerun/amazon-computers_del_random.json --journal results/rerun/amazon-computers_del_random.jsonl
```

### `amazon-computers_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9907 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_res --out results/rerun/amazon-computers_del_res.json --journal results/rerun/amazon-computers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9814 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_res --out results/rerun/amazon-computers_del_res.json --journal results/rerun/amazon-computers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9721 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_res --out results/rerun/amazon-computers_del_res.json --journal results/rerun/amazon-computers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9628 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_res --out results/rerun/amazon-computers_del_res.json --journal results/rerun/amazon-computers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9582 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_res --out results/rerun/amazon-computers_del_res.json --journal results/rerun/amazon-computers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9549 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_res --out results/rerun/amazon-computers_del_res.json --journal results/rerun/amazon-computers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.954 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_del_res --out results/rerun/amazon-computers_del_res.json --journal results/rerun/amazon-computers_del_res.jsonl
```

### `amazon-computers_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_edgeless --out results/rerun/amazon-computers_edgeless.json --journal results/rerun/amazon-computers_edgeless.jsonl
```

### `amazon-computers_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9907 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_external --out results/rerun/amazon-computers_external.json --journal results/rerun/amazon-computers_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9814 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_external --out results/rerun/amazon-computers_external.json --journal results/rerun/amazon-computers_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9721 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_external --out results/rerun/amazon-computers_external.json --journal results/rerun/amazon-computers_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9628 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_external --out results/rerun/amazon-computers_external.json --journal results/rerun/amazon-computers_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9582 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_external --out results/rerun/amazon-computers_external.json --journal results/rerun/amazon-computers_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9549 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_external --out results/rerun/amazon-computers_external.json --journal results/rerun/amazon-computers_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.954 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_external --out results/rerun/amazon-computers_external.json --journal results/rerun/amazon-computers_external.jsonl
```

### `amazon-computers_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9907 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_randmatch --out results/rerun/amazon-computers_randmatch.json --journal results/rerun/amazon-computers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9814 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_randmatch --out results/rerun/amazon-computers_randmatch.json --journal results/rerun/amazon-computers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9721 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_randmatch --out results/rerun/amazon-computers_randmatch.json --journal results/rerun/amazon-computers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9628 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_randmatch --out results/rerun/amazon-computers_randmatch.json --journal results/rerun/amazon-computers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9582 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_randmatch --out results/rerun/amazon-computers_randmatch.json --journal results/rerun/amazon-computers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9549 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_randmatch --out results/rerun/amazon-computers_randmatch.json --journal results/rerun/amazon-computers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.954 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_randmatch --out results/rerun/amazon-computers_randmatch.json --journal results/rerun/amazon-computers_randmatch.jsonl
```

### `amazon-computers_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9907 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_ward4 --out results/rerun/amazon-computers_ward4.json --journal results/rerun/amazon-computers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9814 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_ward4 --out results/rerun/amazon-computers_ward4.json --journal results/rerun/amazon-computers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9721 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_ward4 --out results/rerun/amazon-computers_ward4.json --journal results/rerun/amazon-computers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9628 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_ward4 --out results/rerun/amazon-computers_ward4.json --journal results/rerun/amazon-computers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9582 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_ward4 --out results/rerun/amazon-computers_ward4.json --journal results/rerun/amazon-computers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9549 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_ward4 --out results/rerun/amazon-computers_ward4.json --journal results/rerun/amazon-computers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.954 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-computers_ward4 --out results/rerun/amazon-computers_ward4.json --journal results/rerun/amazon-computers_ward4.jsonl
```

### `amazon-photo_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_anchor --out results/rerun/amazon-photo_anchor.json --journal results/rerun/amazon-photo_anchor.jsonl
```

### `amazon-photo_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_random --out results/rerun/amazon-photo_del_random.json --journal results/rerun/amazon-photo_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9834 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_random --out results/rerun/amazon-photo_del_random.json --journal results/rerun/amazon-photo_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9751 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_random --out results/rerun/amazon-photo_del_random.json --journal results/rerun/amazon-photo_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9668 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_random --out results/rerun/amazon-photo_del_random.json --journal results/rerun/amazon-photo_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9627 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_random --out results/rerun/amazon-photo_del_random.json --journal results/rerun/amazon-photo_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9598 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_random --out results/rerun/amazon-photo_del_random.json --journal results/rerun/amazon-photo_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9589 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_random --out results/rerun/amazon-photo_del_random.json --journal results/rerun/amazon-photo_del_random.jsonl
```

### `amazon-photo_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_res --out results/rerun/amazon-photo_del_res.json --journal results/rerun/amazon-photo_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9834 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_res --out results/rerun/amazon-photo_del_res.json --journal results/rerun/amazon-photo_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9751 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_res --out results/rerun/amazon-photo_del_res.json --journal results/rerun/amazon-photo_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9668 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_res --out results/rerun/amazon-photo_del_res.json --journal results/rerun/amazon-photo_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9627 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_res --out results/rerun/amazon-photo_del_res.json --journal results/rerun/amazon-photo_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9598 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_res --out results/rerun/amazon-photo_del_res.json --journal results/rerun/amazon-photo_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9589 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_del_res --out results/rerun/amazon-photo_del_res.json --journal results/rerun/amazon-photo_del_res.jsonl
```

### `amazon-photo_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_edgeless --out results/rerun/amazon-photo_edgeless.json --journal results/rerun/amazon-photo_edgeless.jsonl
```

### `amazon-photo_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_external --out results/rerun/amazon-photo_external.json --journal results/rerun/amazon-photo_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9834 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_external --out results/rerun/amazon-photo_external.json --journal results/rerun/amazon-photo_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9751 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_external --out results/rerun/amazon-photo_external.json --journal results/rerun/amazon-photo_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9668 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_external --out results/rerun/amazon-photo_external.json --journal results/rerun/amazon-photo_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9627 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_external --out results/rerun/amazon-photo_external.json --journal results/rerun/amazon-photo_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9598 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_external --out results/rerun/amazon-photo_external.json --journal results/rerun/amazon-photo_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9589 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_external --out results/rerun/amazon-photo_external.json --journal results/rerun/amazon-photo_external.jsonl
```

### `amazon-photo_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_randmatch --out results/rerun/amazon-photo_randmatch.json --journal results/rerun/amazon-photo_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9834 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_randmatch --out results/rerun/amazon-photo_randmatch.json --journal results/rerun/amazon-photo_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9751 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_randmatch --out results/rerun/amazon-photo_randmatch.json --journal results/rerun/amazon-photo_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9668 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_randmatch --out results/rerun/amazon-photo_randmatch.json --journal results/rerun/amazon-photo_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9627 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_randmatch --out results/rerun/amazon-photo_randmatch.json --journal results/rerun/amazon-photo_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9598 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_randmatch --out results/rerun/amazon-photo_randmatch.json --journal results/rerun/amazon-photo_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9589 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_randmatch --out results/rerun/amazon-photo_randmatch.json --journal results/rerun/amazon-photo_randmatch.jsonl
```

### `amazon-photo_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_ward4 --out results/rerun/amazon-photo_ward4.json --journal results/rerun/amazon-photo_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9834 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_ward4 --out results/rerun/amazon-photo_ward4.json --journal results/rerun/amazon-photo_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9751 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_ward4 --out results/rerun/amazon-photo_ward4.json --journal results/rerun/amazon-photo_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9668 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_ward4 --out results/rerun/amazon-photo_ward4.json --journal results/rerun/amazon-photo_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9627 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_ward4 --out results/rerun/amazon-photo_ward4.json --journal results/rerun/amazon-photo_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9598 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_ward4 --out results/rerun/amazon-photo_ward4.json --journal results/rerun/amazon-photo_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9589 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-photo_ward4 --out results/rerun/amazon-photo_ward4.json --journal results/rerun/amazon-photo_ward4.jsonl
```

### `amazon-ratings_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_anchor --out results/rerun/amazon-ratings_anchor.json --journal results/rerun/amazon-ratings_anchor.jsonl
```

### `amazon-ratings_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9951 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_random --out results/rerun/amazon-ratings_del_random.json --journal results/rerun/amazon-ratings_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9902 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_random --out results/rerun/amazon-ratings_del_random.json --journal results/rerun/amazon-ratings_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9853 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_random --out results/rerun/amazon-ratings_del_random.json --journal results/rerun/amazon-ratings_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9804 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_random --out results/rerun/amazon-ratings_del_random.json --journal results/rerun/amazon-ratings_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.978 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_random --out results/rerun/amazon-ratings_del_random.json --journal results/rerun/amazon-ratings_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9762 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_random --out results/rerun/amazon-ratings_del_random.json --journal results/rerun/amazon-ratings_del_random.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9758 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_random --out results/rerun/amazon-ratings_del_random.json --journal results/rerun/amazon-ratings_del_random.jsonl
```

### `amazon-ratings_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9951 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_res --out results/rerun/amazon-ratings_del_res.json --journal results/rerun/amazon-ratings_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9902 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_res --out results/rerun/amazon-ratings_del_res.json --journal results/rerun/amazon-ratings_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9853 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_res --out results/rerun/amazon-ratings_del_res.json --journal results/rerun/amazon-ratings_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9804 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_res --out results/rerun/amazon-ratings_del_res.json --journal results/rerun/amazon-ratings_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.978 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_res --out results/rerun/amazon-ratings_del_res.json --journal results/rerun/amazon-ratings_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9762 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_res --out results/rerun/amazon-ratings_del_res.json --journal results/rerun/amazon-ratings_del_res.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9758 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_del_res --out results/rerun/amazon-ratings_del_res.json --journal results/rerun/amazon-ratings_del_res.jsonl
```

### `amazon-ratings_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_edgeless --out results/rerun/amazon-ratings_edgeless.json --journal results/rerun/amazon-ratings_edgeless.jsonl
```

### `amazon-ratings_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9951 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_external --out results/rerun/amazon-ratings_external.json --journal results/rerun/amazon-ratings_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9902 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_external --out results/rerun/amazon-ratings_external.json --journal results/rerun/amazon-ratings_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9853 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_external --out results/rerun/amazon-ratings_external.json --journal results/rerun/amazon-ratings_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9804 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_external --out results/rerun/amazon-ratings_external.json --journal results/rerun/amazon-ratings_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.978 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_external --out results/rerun/amazon-ratings_external.json --journal results/rerun/amazon-ratings_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9762 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_external --out results/rerun/amazon-ratings_external.json --journal results/rerun/amazon-ratings_external.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9758 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_external --out results/rerun/amazon-ratings_external.json --journal results/rerun/amazon-ratings_external.jsonl
```

### `amazon-ratings_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9951 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_randmatch --out results/rerun/amazon-ratings_randmatch.json --journal results/rerun/amazon-ratings_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9902 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_randmatch --out results/rerun/amazon-ratings_randmatch.json --journal results/rerun/amazon-ratings_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9853 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_randmatch --out results/rerun/amazon-ratings_randmatch.json --journal results/rerun/amazon-ratings_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9804 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_randmatch --out results/rerun/amazon-ratings_randmatch.json --journal results/rerun/amazon-ratings_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.978 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_randmatch --out results/rerun/amazon-ratings_randmatch.json --journal results/rerun/amazon-ratings_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9762 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_randmatch --out results/rerun/amazon-ratings_randmatch.json --journal results/rerun/amazon-ratings_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9758 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_randmatch --out results/rerun/amazon-ratings_randmatch.json --journal results/rerun/amazon-ratings_randmatch.jsonl
```

### `amazon-ratings_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9951 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_ward4 --out results/rerun/amazon-ratings_ward4.json --journal results/rerun/amazon-ratings_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9902 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_ward4 --out results/rerun/amazon-ratings_ward4.json --journal results/rerun/amazon-ratings_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9853 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_ward4 --out results/rerun/amazon-ratings_ward4.json --journal results/rerun/amazon-ratings_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9804 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_ward4 --out results/rerun/amazon-ratings_ward4.json --journal results/rerun/amazon-ratings_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.978 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_ward4 --out results/rerun/amazon-ratings_ward4.json --journal results/rerun/amazon-ratings_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9762 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_ward4 --out results/rerun/amazon-ratings_ward4.json --journal results/rerun/amazon-ratings_ward4.jsonl
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9758 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/amazon-ratings_ward4 --out results/rerun/amazon-ratings_ward4.json --journal results/rerun/amazon-ratings_ward4.jsonl
```

### `arxiv_runtime_cap14111`

Tables: `tab:budget-map`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 14111 --runtime-price measured --runtime-calibration results/runtime_calibration.json --ward-weights tight --budgets 0.85 0.90 0.95 1.00 --mixes 0.5 1.0 --impurity-weight 0 --out results/rerun/arxiv_runtime_cap14111.json --journal results/rerun/arxiv_runtime_cap14111.jsonl
```

### `arxiv_runtime_cap4`

Tables: `tab:budget-map`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --runtime-price measured --runtime-calibration results/runtime_calibration.json --ward-weights tight --budgets 0.85 0.90 0.95 1.00 --mixes 0.0 0.5 1.0 --impurity-weight 0 --out results/rerun/arxiv_runtime_cap4.json --journal results/rerun/arxiv_runtime_cap4.jsonl
```

### `arxiv_runtime_measured`

Tables: `tab:forecasts`, `tab:geometry`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budgets 1.0 0.95 0.90 0.85 0.80 0.76 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 1 2 --runtime-price measured --out results/rerun/arxiv_runtime_measured.json --journal results/rerun/arxiv_runtime_measured.jsonl --fresh --dry-run --size-cap 14111 --ward-weights loose
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budgets 1.0 0.95 0.90 0.85 0.80 0.76 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 1 2 --runtime-price measured --out results/rerun/arxiv_runtime_measured.json --journal results/rerun/arxiv_runtime_measured.jsonl --fresh --size-cap 14111 --ward-weights loose
```

### `arxiv_steering_cap14111_4060`

Tables: `tab:steering`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 14111 --budgets 0.60 0.80 --mixes 0.5 1.0 --impurity-weight 10 --out results/rerun/arxiv_steering_cap14111_4060.json --journal results/rerun/arxiv_steering_cap14111_4060.jsonl
```

### `arxiv_steering_cap4_4060`

Tables: `tab:steering`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --budgets 0.60 0.80 --mixes 0.5 1.0 --impurity-weight 10 --out results/rerun/arxiv_steering_cap4_4060.json --journal results/rerun/arxiv_steering_cap4_4060.jsonl
```

### `baselines_heavy_edge_3090`

Tables: `tab:compare-reddit`, `tab:end-to-end`, `tab:policy`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings heavy_edge --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.80 0.60 0.56 0.52 0.51 --out results/rerun/baselines_heavy_edge_3090.json --journal results/rerun/baselines_heavy_edge_3090.jsonl
```

### `baselines_jc_3090`

Tables: `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.52 0.51 0.505 --out results/rerun/baselines_jc_3090.json --journal results/rerun/baselines_jc_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.90 0.80 0.70 0.60 0.56 --out results/rerun/baselines_jc_3090.json --journal results/rerun/baselines_jc_3090.jsonl
```

### `baselines_jc_mix05_3090`

Tables: `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:policy`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 0.5 --budgets 0.90 0.80 0.70 0.60 0.56 --out results/rerun/baselines_jc_mix05_3090.json --journal results/rerun/baselines_jc_mix05_3090.jsonl
```

### `baselines_loukas_3090`

Tables: `tab:binding`, `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:external-coarsener`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --matchings loukas --deletions resistance --reweights inverse_prob --loukas-levels 8 --epochs 1500 --patience 100 --budgets 0.90 0.80 0.70 0.60 0.56 0.52 0.51 --mixes 0.5 1.0 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/baselines_loukas_3090.json --journal results/rerun/baselines_loukas_3090.jsonl
```

### `baselines_loukas_capped_3090`

Tables: `tab:binding`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --matchings loukas --deletions resistance --reweights inverse_prob --loukas-levels 8 --epochs 1500 --patience 100 --budgets 0.90 0.80 0.70 0.60 0.56 0.52 0.51 --mixes 0.5 1.0 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 19413 --out results/rerun/baselines_loukas_capped_3090.json --journal results/rerun/baselines_loukas_capped_3090.jsonl
```

### `baselines_reddit_memory`

Tables: `tab:forecasts`.

180 of its rows are exact copies of every row of gnn_reddit_memory and gnn_reddit_memory_tight; no session of this record wrote them, and their commands are listed under those two records.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 0.90 0.80 0.70 0.60 0.56 0.52 --matchings ward loukas --deletions redundancy resistance --mixes 0.0 0.5 1.0 --loukas-levels 8 --dry-run --out results/rerun/baselines_reddit_memory.json --journal results/rerun/baselines_reddit_memory.jsonl --ward-weights loose
```

Earlier version of the code. The runs of its record used --size-cap 19413 and 232965, which no single --size-cap of the published code reproduces; recorded with the earlier effective-resistance sampler, which drew the deleted edges; a re-run with the published code, which draws the kept edges, gives different deletion arms.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 0.52 --matchings ward --deletions redundancy resistance --mixes 0.0 --loukas-levels 8 --out results/rerun/baselines_reddit_memory.json --journal results/rerun/baselines_reddit_memory.jsonl --size-cap 19413 --ward-weights loose
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 0.90 0.80 0.70 0.60 0.56 --matchings ward --deletions resistance --mixes 0.0 --loukas-levels 8 --out results/rerun/baselines_reddit_memory.json --journal results/rerun/baselines_reddit_memory.jsonl --size-cap 19413 --ward-weights loose
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 0.56 0.52 --matchings ward --deletions resistance --mixes 0.5 --loukas-levels 8 --out results/rerun/baselines_reddit_memory.json --journal results/rerun/baselines_reddit_memory.jsonl --size-cap 19413 --ward-weights loose
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 0.51 --matchings ward --deletions redundancy resistance --mixes 0.0 0.5 1.0 --loukas-levels 8 --out results/rerun/baselines_reddit_memory.json --journal results/rerun/baselines_reddit_memory.jsonl --size-cap 19413 --ward-weights loose
```

Earlier version of the code. Recorded with the earlier effective-resistance sampler, which drew the deleted edges; a re-run with the published code, which draws the kept edges, gives different deletion arms.

### `budget_map_arxiv`

```sh
python scripts/budget_map.py --dataset ogbn-arxiv --out results/rerun/budget_map_arxiv.json
```

### `budget_map_flickr`

Tables: `tab:compare-flickr`, `tab:new-datasets`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/budget_map.py --dataset flickr --out results/rerun/budget_map_flickr.json
```

### `calibration`

Tables: `tab:layer-price`.

```sh
python scripts/calibrate.py --device cuda --nodes 150000 250000 350000 450000 --out results/rerun/calibration.json
```

### `cap4_reddit_memory_3090`

Tables: `tab:cap`, `tab:compare-reddit`, `tab:end-to-end`, `tab:external-coarsener`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:transfer-reddit`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --mixes 1.0 --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --budgets 0.90 0.80 0.70 0.60 0.56 0.52 0.51 --out results/rerun/cap4_reddit_memory_3090.json --journal results/rerun/cap4_reddit_memory_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --matchings ward --budgets 0.90 0.80 0.70 0.60 0.56 0.52 0.51 --mixes 1.0 --out results/rerun/cap4_reddit_memory_3090.json --journal results/rerun/cap4_reddit_memory_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --matchings ward --budgets 0.90 0.80 0.70 0.60 0.56 0.52 0.51 --mixes 1.0 --out results/rerun/cap4_reddit_memory_3090.json --journal results/rerun/cap4_reddit_memory_3090.jsonl
```

### `cap64_reddit_memory_3090`

Tables: `tab:cap`, `tab:forecasts`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --mixes 1.0 --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 64 --budgets 0.60 0.52 0.51 --out results/rerun/cap64_reddit_memory_3090.json --journal results/rerun/cap64_reddit_memory_3090.jsonl
```

### `cap_train_arxiv_14111`

Tables: `tab:cap`, `tab:forecasts`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budget-on runtime --runtime-price measured --budgets 0.80 0.76 --mixes 1.0 --matchings ward --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 14111 --dry-run --out results/rerun/cap_train_arxiv_14111.json --journal results/rerun/cap_train_arxiv_14111.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budget-on runtime --runtime-price measured --budgets 0.80 0.76 --mixes 1.0 --matchings ward --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 14111 --out results/rerun/cap_train_arxiv_14111.json --journal results/rerun/cap_train_arxiv_14111.jsonl
```

### `cap_train_arxiv_4`

Tables: `tab:cap`, `tab:forecasts`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budget-on runtime --runtime-price measured --budgets 0.80 0.76 --mixes 1.0 --matchings ward --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --dry-run --out results/rerun/cap_train_arxiv_4.json --journal results/rerun/cap_train_arxiv_4.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budget-on runtime --runtime-price measured --budgets 0.80 0.76 --mixes 1.0 --matchings ward --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --out results/rerun/cap_train_arxiv_4.json --journal results/rerun/cap_train_arxiv_4.jsonl
```

### `citeseer_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_anchor --out results/rerun/citeseer_anchor.json --journal results/rerun/citeseer_anchor.jsonl
```

### `citeseer_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999849 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_random --out results/rerun/citeseer_del_random.json --journal results/rerun/citeseer_del_random.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999699 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_random --out results/rerun/citeseer_del_random.json --journal results/rerun/citeseer_del_random.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_random --out results/rerun/citeseer_del_random.json --journal results/rerun/citeseer_del_random.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999397 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_random --out results/rerun/citeseer_del_random.json --journal results/rerun/citeseer_del_random.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999322 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_random --out results/rerun/citeseer_del_random.json --journal results/rerun/citeseer_del_random.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999269 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_random --out results/rerun/citeseer_del_random.json --journal results/rerun/citeseer_del_random.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999254 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_random --out results/rerun/citeseer_del_random.json --journal results/rerun/citeseer_del_random.jsonl
```

### `citeseer_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999849 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_res --out results/rerun/citeseer_del_res.json --journal results/rerun/citeseer_del_res.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999699 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_res --out results/rerun/citeseer_del_res.json --journal results/rerun/citeseer_del_res.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_res --out results/rerun/citeseer_del_res.json --journal results/rerun/citeseer_del_res.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999397 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_res --out results/rerun/citeseer_del_res.json --journal results/rerun/citeseer_del_res.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999322 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_res --out results/rerun/citeseer_del_res.json --journal results/rerun/citeseer_del_res.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999269 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_res --out results/rerun/citeseer_del_res.json --journal results/rerun/citeseer_del_res.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999254 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_del_res --out results/rerun/citeseer_del_res.json --journal results/rerun/citeseer_del_res.jsonl
```

### `citeseer_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_edgeless --out results/rerun/citeseer_edgeless.json --journal results/rerun/citeseer_edgeless.jsonl
```

### `citeseer_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999849 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_external --out results/rerun/citeseer_external.json --journal results/rerun/citeseer_external.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999699 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_external --out results/rerun/citeseer_external.json --journal results/rerun/citeseer_external.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_external --out results/rerun/citeseer_external.json --journal results/rerun/citeseer_external.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999397 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_external --out results/rerun/citeseer_external.json --journal results/rerun/citeseer_external.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999322 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_external --out results/rerun/citeseer_external.json --journal results/rerun/citeseer_external.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999269 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_external --out results/rerun/citeseer_external.json --journal results/rerun/citeseer_external.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999254 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_external --out results/rerun/citeseer_external.json --journal results/rerun/citeseer_external.jsonl
```

### `citeseer_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999849 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_randmatch --out results/rerun/citeseer_randmatch.json --journal results/rerun/citeseer_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999699 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_randmatch --out results/rerun/citeseer_randmatch.json --journal results/rerun/citeseer_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_randmatch --out results/rerun/citeseer_randmatch.json --journal results/rerun/citeseer_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999397 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_randmatch --out results/rerun/citeseer_randmatch.json --journal results/rerun/citeseer_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999322 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_randmatch --out results/rerun/citeseer_randmatch.json --journal results/rerun/citeseer_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999269 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_randmatch --out results/rerun/citeseer_randmatch.json --journal results/rerun/citeseer_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999254 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_randmatch --out results/rerun/citeseer_randmatch.json --journal results/rerun/citeseer_randmatch.jsonl
```

### `citeseer_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999849 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_ward4 --out results/rerun/citeseer_ward4.json --journal results/rerun/citeseer_ward4.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999699 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_ward4 --out results/rerun/citeseer_ward4.json --journal results/rerun/citeseer_ward4.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_ward4 --out results/rerun/citeseer_ward4.json --journal results/rerun/citeseer_ward4.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999397 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_ward4 --out results/rerun/citeseer_ward4.json --journal results/rerun/citeseer_ward4.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999322 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_ward4 --out results/rerun/citeseer_ward4.json --journal results/rerun/citeseer_ward4.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999269 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_ward4 --out results/rerun/citeseer_ward4.json --journal results/rerun/citeseer_ward4.jsonl
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999254 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/citeseer_ward4 --out results/rerun/citeseer_ward4.json --journal results/rerun/citeseer_ward4.jsonl
```

### `coauthor-cs_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_anchor --out results/rerun/coauthor-cs_anchor.json --journal results/rerun/coauthor-cs_anchor.jsonl
```

### `coauthor-cs_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999723 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_random --out results/rerun/coauthor-cs_del_random.json --journal results/rerun/coauthor-cs_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_random --out results/rerun/coauthor-cs_del_random.json --journal results/rerun/coauthor-cs_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.99917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_random --out results/rerun/coauthor-cs_del_random.json --journal results/rerun/coauthor-cs_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_random --out results/rerun/coauthor-cs_del_random.json --journal results/rerun/coauthor-cs_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998755 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_random --out results/rerun/coauthor-cs_del_random.json --journal results/rerun/coauthor-cs_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998658 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_random --out results/rerun/coauthor-cs_del_random.json --journal results/rerun/coauthor-cs_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998631 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_random --out results/rerun/coauthor-cs_del_random.json --journal results/rerun/coauthor-cs_del_random.jsonl
```

### `coauthor-cs_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999723 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_res --out results/rerun/coauthor-cs_del_res.json --journal results/rerun/coauthor-cs_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_res --out results/rerun/coauthor-cs_del_res.json --journal results/rerun/coauthor-cs_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.99917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_res --out results/rerun/coauthor-cs_del_res.json --journal results/rerun/coauthor-cs_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_res --out results/rerun/coauthor-cs_del_res.json --journal results/rerun/coauthor-cs_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998755 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_res --out results/rerun/coauthor-cs_del_res.json --journal results/rerun/coauthor-cs_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998658 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_res --out results/rerun/coauthor-cs_del_res.json --journal results/rerun/coauthor-cs_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998631 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_del_res --out results/rerun/coauthor-cs_del_res.json --journal results/rerun/coauthor-cs_del_res.jsonl
```

### `coauthor-cs_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_edgeless --out results/rerun/coauthor-cs_edgeless.json --journal results/rerun/coauthor-cs_edgeless.jsonl
```

### `coauthor-cs_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999723 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_external --out results/rerun/coauthor-cs_external.json --journal results/rerun/coauthor-cs_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_external --out results/rerun/coauthor-cs_external.json --journal results/rerun/coauthor-cs_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_external --out results/rerun/coauthor-cs_external.json --journal results/rerun/coauthor-cs_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_external --out results/rerun/coauthor-cs_external.json --journal results/rerun/coauthor-cs_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998755 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_external --out results/rerun/coauthor-cs_external.json --journal results/rerun/coauthor-cs_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998658 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_external --out results/rerun/coauthor-cs_external.json --journal results/rerun/coauthor-cs_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998631 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_external --out results/rerun/coauthor-cs_external.json --journal results/rerun/coauthor-cs_external.jsonl
```

### `coauthor-cs_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999723 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_randmatch --out results/rerun/coauthor-cs_randmatch.json --journal results/rerun/coauthor-cs_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_randmatch --out results/rerun/coauthor-cs_randmatch.json --journal results/rerun/coauthor-cs_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.99917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_randmatch --out results/rerun/coauthor-cs_randmatch.json --journal results/rerun/coauthor-cs_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_randmatch --out results/rerun/coauthor-cs_randmatch.json --journal results/rerun/coauthor-cs_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998755 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_randmatch --out results/rerun/coauthor-cs_randmatch.json --journal results/rerun/coauthor-cs_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998658 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_randmatch --out results/rerun/coauthor-cs_randmatch.json --journal results/rerun/coauthor-cs_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998631 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_randmatch --out results/rerun/coauthor-cs_randmatch.json --journal results/rerun/coauthor-cs_randmatch.jsonl
```

### `coauthor-cs_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999723 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_ward4 --out results/rerun/coauthor-cs_ward4.json --journal results/rerun/coauthor-cs_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_ward4 --out results/rerun/coauthor-cs_ward4.json --journal results/rerun/coauthor-cs_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99917 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_ward4 --out results/rerun/coauthor-cs_ward4.json --journal results/rerun/coauthor-cs_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_ward4 --out results/rerun/coauthor-cs_ward4.json --journal results/rerun/coauthor-cs_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998755 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_ward4 --out results/rerun/coauthor-cs_ward4.json --journal results/rerun/coauthor-cs_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998658 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_ward4 --out results/rerun/coauthor-cs_ward4.json --journal results/rerun/coauthor-cs_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998631 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-cs_ward4 --out results/rerun/coauthor-cs_ward4.json --journal results/rerun/coauthor-cs_ward4.jsonl
```

### `coauthor-physics_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_anchor --out results/rerun/coauthor-physics_anchor.json --journal results/rerun/coauthor-physics_anchor.jsonl
```

### `coauthor-physics_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999653 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_random --out results/rerun/coauthor-physics_del_random.json --journal results/rerun/coauthor-physics_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999305 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_random --out results/rerun/coauthor-physics_del_random.json --journal results/rerun/coauthor-physics_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998958 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_random --out results/rerun/coauthor-physics_del_random.json --journal results/rerun/coauthor-physics_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.99861 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_random --out results/rerun/coauthor-physics_del_random.json --journal results/rerun/coauthor-physics_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998437 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_random --out results/rerun/coauthor-physics_del_random.json --journal results/rerun/coauthor-physics_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998315 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_random --out results/rerun/coauthor-physics_del_random.json --journal results/rerun/coauthor-physics_del_random.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.99828 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_random --out results/rerun/coauthor-physics_del_random.json --journal results/rerun/coauthor-physics_del_random.jsonl
```

### `coauthor-physics_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999653 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_res --out results/rerun/coauthor-physics_del_res.json --journal results/rerun/coauthor-physics_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999305 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_res --out results/rerun/coauthor-physics_del_res.json --journal results/rerun/coauthor-physics_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998958 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_res --out results/rerun/coauthor-physics_del_res.json --journal results/rerun/coauthor-physics_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.99861 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_res --out results/rerun/coauthor-physics_del_res.json --journal results/rerun/coauthor-physics_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998437 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_res --out results/rerun/coauthor-physics_del_res.json --journal results/rerun/coauthor-physics_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998315 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_res --out results/rerun/coauthor-physics_del_res.json --journal results/rerun/coauthor-physics_del_res.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.99828 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_del_res --out results/rerun/coauthor-physics_del_res.json --journal results/rerun/coauthor-physics_del_res.jsonl
```

### `coauthor-physics_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_edgeless --out results/rerun/coauthor-physics_edgeless.json --journal results/rerun/coauthor-physics_edgeless.jsonl
```

### `coauthor-physics_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999653 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_external --out results/rerun/coauthor-physics_external.json --journal results/rerun/coauthor-physics_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999305 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_external --out results/rerun/coauthor-physics_external.json --journal results/rerun/coauthor-physics_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998958 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_external --out results/rerun/coauthor-physics_external.json --journal results/rerun/coauthor-physics_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99861 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_external --out results/rerun/coauthor-physics_external.json --journal results/rerun/coauthor-physics_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998437 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_external --out results/rerun/coauthor-physics_external.json --journal results/rerun/coauthor-physics_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998315 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_external --out results/rerun/coauthor-physics_external.json --journal results/rerun/coauthor-physics_external.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99828 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_external --out results/rerun/coauthor-physics_external.json --journal results/rerun/coauthor-physics_external.jsonl
```

### `coauthor-physics_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999653 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_randmatch --out results/rerun/coauthor-physics_randmatch.json --journal results/rerun/coauthor-physics_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999305 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_randmatch --out results/rerun/coauthor-physics_randmatch.json --journal results/rerun/coauthor-physics_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998958 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_randmatch --out results/rerun/coauthor-physics_randmatch.json --journal results/rerun/coauthor-physics_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.99861 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_randmatch --out results/rerun/coauthor-physics_randmatch.json --journal results/rerun/coauthor-physics_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998437 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_randmatch --out results/rerun/coauthor-physics_randmatch.json --journal results/rerun/coauthor-physics_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998315 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_randmatch --out results/rerun/coauthor-physics_randmatch.json --journal results/rerun/coauthor-physics_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.99828 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_randmatch --out results/rerun/coauthor-physics_randmatch.json --journal results/rerun/coauthor-physics_randmatch.jsonl
```

### `coauthor-physics_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999653 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_ward4 --out results/rerun/coauthor-physics_ward4.json --journal results/rerun/coauthor-physics_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999305 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_ward4 --out results/rerun/coauthor-physics_ward4.json --journal results/rerun/coauthor-physics_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998958 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_ward4 --out results/rerun/coauthor-physics_ward4.json --journal results/rerun/coauthor-physics_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99861 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_ward4 --out results/rerun/coauthor-physics_ward4.json --journal results/rerun/coauthor-physics_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998437 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_ward4 --out results/rerun/coauthor-physics_ward4.json --journal results/rerun/coauthor-physics_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998315 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_ward4 --out results/rerun/coauthor-physics_ward4.json --journal results/rerun/coauthor-physics_ward4.jsonl
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99828 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/coauthor-physics_ward4 --out results/rerun/coauthor-physics_ward4.json --journal results/rerun/coauthor-physics_ward4.jsonl
```

### `comparison_arxiv_deletion`

Tables: `tab:binding`, `tab:compare-arxiv`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.95 0.90 0.85 0.80 0.76 --matchings ward --mixes 0.0 --deletions redundancy random --reweights none --out results/rerun/comparison_arxiv_deletion.json --journal results/rerun/comparison_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.95 0.90 0.85 0.80 0.76 --matchings ward --mixes 0.0 --deletions resistance --reweights inverse_prob --out results/rerun/comparison_arxiv_deletion.json --journal results/rerun/comparison_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.95 0.90 0.85 0.80 0.76 --matchings ward --mixes 0.0 --deletions redundancy --reweights none --budgets 1.00 --out results/rerun/comparison_arxiv_deletion.json --journal results/rerun/comparison_arxiv_deletion.jsonl
```

### `comparison_arxiv_dspar`

Tables: `tab:binding`, `tab:compare-arxiv`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --matchings ward --mixes 0.0 --deletions dspar --reweights inverse_prob --budget-map results/budget_map_arxiv.json --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.95 0.90 0.85 0.80 0.76 --out results/rerun/comparison_arxiv_dspar.json --journal results/rerun/comparison_arxiv_dspar.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --matchings ward --mixes 0.0 --deletions dspar --reweights inverse_prob --budget-map results/budget_map_arxiv.json --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 1.00 --out results/rerun/comparison_arxiv_dspar.json --journal results/rerun/comparison_arxiv_dspar.jsonl
```

### `comparison_arxiv_external`

Tables: `tab:binding`, `tab:compare-arxiv`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.95 0.90 0.85 0.80 0.76 --loukas-levels 8 --matchings loukas algebraic_jc random_matching --mixes 1.0 0.5 --deletions resistance --reweights inverse_prob --out results/rerun/comparison_arxiv_external.json --journal results/rerun/comparison_arxiv_external.jsonl
```

### `comparison_arxiv_ward`

Tables: `tab:binding`, `tab:compare-arxiv`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.95 0.90 0.85 0.80 0.76 --size-cap 4 --matchings ward --mixes 1.0 0.5 --deletions resistance --reweights inverse_prob --out results/rerun/comparison_arxiv_ward.json --journal results/rerun/comparison_arxiv_ward.jsonl
```

### `cora_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_anchor --out results/rerun/cora_anchor.json --journal results/rerun/cora_anchor.jsonl
```

### `cora_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_random --out results/rerun/cora_del_random.json --journal results/rerun/cora_del_random.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_random --out results/rerun/cora_del_random.json --journal results/rerun/cora_del_random.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998341 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_random --out results/rerun/cora_del_random.json --journal results/rerun/cora_del_random.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.997788 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_random --out results/rerun/cora_del_random.json --journal results/rerun/cora_del_random.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.997512 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_random --out results/rerun/cora_del_random.json --journal results/rerun/cora_del_random.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.997318 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_random --out results/rerun/cora_del_random.json --journal results/rerun/cora_del_random.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.997263 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_random --out results/rerun/cora_del_random.json --journal results/rerun/cora_del_random.jsonl
```

### `cora_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_res --out results/rerun/cora_del_res.json --journal results/rerun/cora_del_res.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_res --out results/rerun/cora_del_res.json --journal results/rerun/cora_del_res.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998341 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_res --out results/rerun/cora_del_res.json --journal results/rerun/cora_del_res.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.997788 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_res --out results/rerun/cora_del_res.json --journal results/rerun/cora_del_res.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.997512 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_res --out results/rerun/cora_del_res.json --journal results/rerun/cora_del_res.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.997318 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_res --out results/rerun/cora_del_res.json --journal results/rerun/cora_del_res.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.997263 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_del_res --out results/rerun/cora_del_res.json --journal results/rerun/cora_del_res.jsonl
```

### `cora_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_edgeless --out results/rerun/cora_edgeless.json --journal results/rerun/cora_edgeless.jsonl
```

### `cora_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_external --out results/rerun/cora_external.json --journal results/rerun/cora_external.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_external --out results/rerun/cora_external.json --journal results/rerun/cora_external.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998341 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_external --out results/rerun/cora_external.json --journal results/rerun/cora_external.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.997788 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_external --out results/rerun/cora_external.json --journal results/rerun/cora_external.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.997512 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_external --out results/rerun/cora_external.json --journal results/rerun/cora_external.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.997318 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_external --out results/rerun/cora_external.json --journal results/rerun/cora_external.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.997263 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_external --out results/rerun/cora_external.json --journal results/rerun/cora_external.jsonl
```

### `cora_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_randmatch --out results/rerun/cora_randmatch.json --journal results/rerun/cora_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_randmatch --out results/rerun/cora_randmatch.json --journal results/rerun/cora_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998341 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_randmatch --out results/rerun/cora_randmatch.json --journal results/rerun/cora_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.997788 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_randmatch --out results/rerun/cora_randmatch.json --journal results/rerun/cora_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.997512 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_randmatch --out results/rerun/cora_randmatch.json --journal results/rerun/cora_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.997318 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_randmatch --out results/rerun/cora_randmatch.json --journal results/rerun/cora_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.997263 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_randmatch --out results/rerun/cora_randmatch.json --journal results/rerun/cora_randmatch.jsonl
```

### `cora_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_ward4 --out results/rerun/cora_ward4.json --journal results/rerun/cora_ward4.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998894 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_ward4 --out results/rerun/cora_ward4.json --journal results/rerun/cora_ward4.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998341 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_ward4 --out results/rerun/cora_ward4.json --journal results/rerun/cora_ward4.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.997788 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_ward4 --out results/rerun/cora_ward4.json --journal results/rerun/cora_ward4.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.997512 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_ward4 --out results/rerun/cora_ward4.json --journal results/rerun/cora_ward4.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.997318 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_ward4 --out results/rerun/cora_ward4.json --journal results/rerun/cora_ward4.jsonl
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.997263 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/cora_ward4 --out results/rerun/cora_ward4.json --journal results/rerun/cora_ward4.jsonl
```

### `crossing_cap4_3090`

Tables: `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:transfer-reddit`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --size-cap 4 --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.5050 0.5060 0.5080 0.5100 0.5125 0.5150 0.5175 0.5200 --mixes 0.5 1.0 --out results/rerun/crossing_cap4_3090.json --journal results/rerun/crossing_cap4_3090.jsonl
```

### `crossing_jc_3090`

Tables: `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.5175 0.515 0.5125 0.508 0.506 --out results/rerun/crossing_jc_3090.json --journal results/rerun/crossing_jc_3090.jsonl
```

### `crossing_loukas_3090`

Tables: `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --budgets 0.5050 0.5060 0.5080 0.5125 0.5150 0.5175 --mixes 0.5 1.0 --matchings loukas --deletions resistance --reweights inverse_prob --loukas-levels 8 --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/crossing_loukas_3090.json --journal results/rerun/crossing_loukas_3090.jsonl
```

### `crossing_reddit_long_3090`

Tables: `tab:binding`, `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`, `tab:transfer-reddit`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --allow-foreign-calibration --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/crossing_reddit_long_3090.json --journal results/rerun/crossing_reddit_long_3090.jsonl --budgets 0.52 --mixes 0.0 0.5 --size-cap 19413
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --allow-foreign-calibration --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/crossing_reddit_long_3090.json --journal results/rerun/crossing_reddit_long_3090.jsonl --budgets 0.51 --mixes 0.0 0.5 1.0 --size-cap 19413
```

### `crossing_reddit_memory_3090`

Tables: `tab:binding`, `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.5050 0.5060 0.5080 0.5125 0.5150 0.5175 --mixes 0.0 0.5 1.0 --out results/rerun/crossing_reddit_memory_3090.json --journal results/rerun/crossing_reddit_memory_3090.jsonl --size-cap 19413
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.5050 0.5060 0.5080 0.5125 0.5150 0.5175 --mixes 0.0 0.5 1.0 --out results/rerun/crossing_reddit_memory_3090.json --journal results/rerun/crossing_reddit_memory_3090.jsonl --size-cap 19413
```

### `deletion_random_3090`

Tables: `tab:compare-reddit`, `tab:end-to-end`, `tab:policy`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.90 0.80 0.70 0.60 0.56 0.52 0.51 --out results/rerun/deletion_random_3090.json --journal results/rerun/deletion_random_3090.jsonl
```

### `deletion_res_3090`

Tables: `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`, `tab:transfer-reddit`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings random --budgets 0.90 0.80 0.70 0.60 0.56 --mixes 0.0 --out results/rerun/deletion_res_3090.json --journal results/rerun/deletion_res_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings random --budgets 0.90 0.80 0.70 0.60 0.56 --mixes 0.0 --out results/rerun/deletion_res_3090.json --journal results/rerun/deletion_res_3090.jsonl
```

### `dry_amazon-computers_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9907 0.9814 0.9721 0.9628 0.9582 0.9549 0.954 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-computers_del_res.json --journal results/rerun/dry_amazon-computers_del_res.jsonl
```

### `dry_amazon-computers_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9907 0.9814 0.9721 0.9628 0.9582 0.9549 0.954 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-computers_external.json --journal results/rerun/dry_amazon-computers_external.jsonl
```

### `dry_amazon-computers_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9907 0.9814 0.9721 0.9628 0.9582 0.9549 0.954 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-computers_randmatch.json --journal results/rerun/dry_amazon-computers_randmatch.jsonl
```

### `dry_amazon-computers_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-computers --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9907 0.9814 0.9721 0.9628 0.9582 0.9549 0.954 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-computers_ward4.json --journal results/rerun/dry_amazon-computers_ward4.jsonl
```

### `dry_amazon-photo_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9917 0.9834 0.9751 0.9668 0.9627 0.9598 0.9589 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-photo_del_res.json --journal results/rerun/dry_amazon-photo_del_res.jsonl
```

### `dry_amazon-photo_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9917 0.9834 0.9751 0.9668 0.9627 0.9598 0.9589 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-photo_external.json --journal results/rerun/dry_amazon-photo_external.jsonl
```

### `dry_amazon-photo_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9917 0.9834 0.9751 0.9668 0.9627 0.9598 0.9589 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-photo_randmatch.json --journal results/rerun/dry_amazon-photo_randmatch.jsonl
```

### `dry_amazon-photo_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-photo --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9917 0.9834 0.9751 0.9668 0.9627 0.9598 0.9589 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-photo_ward4.json --journal results/rerun/dry_amazon-photo_ward4.jsonl
```

### `dry_amazon-ratings_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9951 0.9902 0.9853 0.9804 0.978 0.9762 0.9758 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-ratings_del_res.json --journal results/rerun/dry_amazon-ratings_del_res.jsonl
```

### `dry_amazon-ratings_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9951 0.9902 0.9853 0.9804 0.978 0.9762 0.9758 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-ratings_external.json --journal results/rerun/dry_amazon-ratings_external.jsonl
```

### `dry_amazon-ratings_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9951 0.9902 0.9853 0.9804 0.978 0.9762 0.9758 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-ratings_randmatch.json --journal results/rerun/dry_amazon-ratings_randmatch.jsonl
```

### `dry_amazon-ratings_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset amazon-ratings --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9951 0.9902 0.9853 0.9804 0.978 0.9762 0.9758 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_amazon-ratings_ward4.json --journal results/rerun/dry_amazon-ratings_ward4.jsonl
```

### `dry_citeseer_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999849 0.999699 0.999548 0.999397 0.999322 0.999269 0.999254 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_citeseer_del_res.json --journal results/rerun/dry_citeseer_del_res.jsonl
```

### `dry_citeseer_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999849 0.999699 0.999548 0.999397 0.999322 0.999269 0.999254 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_citeseer_external.json --journal results/rerun/dry_citeseer_external.jsonl
```

### `dry_citeseer_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999849 0.999699 0.999548 0.999397 0.999322 0.999269 0.999254 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_citeseer_randmatch.json --journal results/rerun/dry_citeseer_randmatch.jsonl
```

### `dry_citeseer_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset citeseer --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999849 0.999699 0.999548 0.999397 0.999322 0.999269 0.999254 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_citeseer_ward4.json --journal results/rerun/dry_citeseer_ward4.jsonl
```

### `dry_coauthor-cs_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999723 0.999447 0.99917 0.998894 0.998755 0.998658 0.998631 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-cs_del_res.json --journal results/rerun/dry_coauthor-cs_del_res.jsonl
```

### `dry_coauthor-cs_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999723 0.999447 0.99917 0.998894 0.998755 0.998658 0.998631 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-cs_external.json --journal results/rerun/dry_coauthor-cs_external.jsonl
```

### `dry_coauthor-cs_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999723 0.999447 0.99917 0.998894 0.998755 0.998658 0.998631 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-cs_randmatch.json --journal results/rerun/dry_coauthor-cs_randmatch.jsonl
```

### `dry_coauthor-cs_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999723 0.999447 0.99917 0.998894 0.998755 0.998658 0.998631 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-cs_ward4.json --journal results/rerun/dry_coauthor-cs_ward4.jsonl
```

This session wrote no rows; its options follow the other sessions of its record.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-cs --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999723 0.999447 0.99917 0.998894 0.998755 0.998658 0.998631 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-cs_ward4.json --journal results/rerun/dry_coauthor-cs_ward4.jsonl
```

### `dry_coauthor-physics_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999653 0.999305 0.998958 0.99861 0.998437 0.998315 0.99828 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-physics_del_res.json --journal results/rerun/dry_coauthor-physics_del_res.jsonl
```

### `dry_coauthor-physics_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999653 0.999305 0.998958 0.99861 0.998437 0.998315 0.99828 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-physics_external.json --journal results/rerun/dry_coauthor-physics_external.jsonl
```

### `dry_coauthor-physics_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999653 0.999305 0.998958 0.99861 0.998437 0.998315 0.99828 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-physics_randmatch.json --journal results/rerun/dry_coauthor-physics_randmatch.jsonl
```

### `dry_coauthor-physics_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999653 0.999305 0.998958 0.99861 0.998437 0.998315 0.99828 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-physics_ward4.json --journal results/rerun/dry_coauthor-physics_ward4.jsonl
```

This session wrote no rows; its options follow the other sessions of its record.

```sh
python scripts/gnn.py --device cuda --dataset coauthor-physics --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999653 0.999305 0.998958 0.99861 0.998437 0.998315 0.99828 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_coauthor-physics_ward4.json --journal results/rerun/dry_coauthor-physics_ward4.jsonl
```

### `dry_cora_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.999447 0.998894 0.998341 0.997788 0.997512 0.997318 0.997263 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_cora_del_res.json --journal results/rerun/dry_cora_del_res.jsonl
```

### `dry_cora_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999447 0.998894 0.998341 0.997788 0.997512 0.997318 0.997263 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_cora_external.json --journal results/rerun/dry_cora_external.jsonl
```

### `dry_cora_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.999447 0.998894 0.998341 0.997788 0.997512 0.997318 0.997263 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_cora_randmatch.json --journal results/rerun/dry_cora_randmatch.jsonl
```

### `dry_cora_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset cora --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.999447 0.998894 0.998341 0.997788 0.997512 0.997318 0.997263 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_cora_ward4.json --journal results/rerun/dry_cora_ward4.jsonl
```

### `dry_flickr_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9716 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_del_res.json --journal results/rerun/dry_flickr_del_res.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9431 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_del_res.json --journal results/rerun/dry_flickr_del_res.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9147 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_del_res.json --journal results/rerun/dry_flickr_del_res.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8862 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_del_res.json --journal results/rerun/dry_flickr_del_res.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8720 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_del_res.json --journal results/rerun/dry_flickr_del_res.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8620 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_del_res.json --journal results/rerun/dry_flickr_del_res.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8592 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_del_res.json --journal results/rerun/dry_flickr_del_res.jsonl
```

### `dry_flickr_external`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9716 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_external.json --journal results/rerun/dry_flickr_external.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9431 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_external.json --journal results/rerun/dry_flickr_external.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9147 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_external.json --journal results/rerun/dry_flickr_external.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8862 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_external.json --journal results/rerun/dry_flickr_external.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8720 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_external.json --journal results/rerun/dry_flickr_external.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8620 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_external.json --journal results/rerun/dry_flickr_external.jsonl
python scripts/gnn.py --device cpu --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8592 --seeds 0 --epochs 1500 --patience 100 --dry-run --out results/rerun/dry_flickr_external.json --journal results/rerun/dry_flickr_external.jsonl
```

### `dry_pubmed_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998216 0.996433 0.994649 0.992866 0.991974 0.99135 0.991171 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_pubmed_del_res.json --journal results/rerun/dry_pubmed_del_res.jsonl
```

### `dry_pubmed_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998216 0.996433 0.994649 0.992866 0.991974 0.99135 0.991171 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_pubmed_external.json --journal results/rerun/dry_pubmed_external.jsonl
```

### `dry_pubmed_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998216 0.996433 0.994649 0.992866 0.991974 0.99135 0.991171 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_pubmed_randmatch.json --journal results/rerun/dry_pubmed_randmatch.jsonl
```

### `dry_pubmed_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998216 0.996433 0.994649 0.992866 0.991974 0.99135 0.991171 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_pubmed_ward4.json --journal results/rerun/dry_pubmed_ward4.jsonl
```

### `dry_questions_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9959 0.9919 0.9878 0.9837 0.9817 0.9803 0.9799 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_questions_del_res.json --journal results/rerun/dry_questions_del_res.jsonl
```

### `dry_questions_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9959 0.9919 0.9878 0.9837 0.9817 0.9803 0.9799 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_questions_external.json --journal results/rerun/dry_questions_external.jsonl
```

### `dry_questions_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9959 0.9919 0.9878 0.9837 0.9817 0.9803 0.9799 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_questions_randmatch.json --journal results/rerun/dry_questions_randmatch.jsonl
```

### `dry_questions_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9959 0.9919 0.9878 0.9837 0.9817 0.9803 0.9799 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_questions_ward4.json --journal results/rerun/dry_questions_ward4.jsonl
```

### `dry_reddit2_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_reddit2.json --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9667 0.9335 0.9002 0.8669 0.8503 0.8387 0.8353 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_reddit2_del_res.json --journal results/rerun/dry_reddit2_del_res.jsonl
```

### `dry_reddit2_external`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_reddit2.json --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9667 0.9335 0.9002 0.8669 0.8503 0.8387 0.8353 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_reddit2_external.json --journal results/rerun/dry_reddit2_external.jsonl
```

### `dry_reddit2_randmatch`

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_reddit2.json --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9667 0.9335 0.9002 0.8669 0.8503 0.8387 0.8353 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_reddit2_randmatch.json --journal results/rerun/dry_reddit2_randmatch.jsonl
```

### `dry_reddit2_ward4`

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_reddit2.json --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9667 0.9335 0.9002 0.8669 0.8503 0.8387 0.8353 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_reddit2_ward4.json --journal results/rerun/dry_reddit2_ward4.jsonl
```

### `dry_roman-empire_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998122 0.996243 0.994365 0.992487 0.991548 0.99089 0.990703 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_roman-empire_del_res.json --journal results/rerun/dry_roman-empire_del_res.jsonl
```

### `dry_roman-empire_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998122 0.996243 0.994365 0.992487 0.991548 0.99089 0.990703 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_roman-empire_external.json --journal results/rerun/dry_roman-empire_external.jsonl
```

### `dry_roman-empire_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998122 0.996243 0.994365 0.992487 0.991548 0.99089 0.990703 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_roman-empire_randmatch.json --journal results/rerun/dry_roman-empire_randmatch.jsonl
```

### `dry_roman-empire_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998122 0.996243 0.994365 0.992487 0.991548 0.99089 0.990703 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_roman-empire_ward4.json --journal results/rerun/dry_roman-empire_ward4.jsonl
```

### `dry_tolokers_del_res`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8272 0.6544 0.4816 0.3088 0.2224 0.1619 0.1447 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_tolokers_del_res.json --journal results/rerun/dry_tolokers_del_res.jsonl
```

### `dry_tolokers_external`

Tables: `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8272 0.6544 0.4816 0.3088 0.2224 0.1619 0.1447 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_tolokers_external.json --journal results/rerun/dry_tolokers_external.jsonl
```

### `dry_tolokers_randmatch`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8272 0.6544 0.4816 0.3088 0.2224 0.1619 0.1447 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_tolokers_randmatch.json --journal results/rerun/dry_tolokers_randmatch.jsonl
```

### `dry_tolokers_ward4`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8272 0.6544 0.4816 0.3088 0.2224 0.1619 0.1447 --epochs 1500 --patience 100 --seeds 0 --dry-run --out results/rerun/dry_tolokers_ward4.json --journal results/rerun/dry_tolokers_ward4.jsonl
```

### `edgeless_arxiv`

Tables: `tab:forecasts`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/edgeless_arxiv.json --journal results/rerun/edgeless_arxiv.jsonl
```

### `edgeless_reddit`

Tables: `tab:forecasts`, `tab:predictions`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/edgeless_reddit.json --journal results/rerun/edgeless_reddit.jsonl
```

### `flickr_anchor`

Tables: `tab:compare-flickr`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --quotient mass --ward-weights tight --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --matchings random --deletions random --reweights none --mixes 0.0 --budgets 1.00 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_anchor --out results/rerun/flickr_anchor.json --journal results/rerun/flickr_anchor.jsonl
```

### `flickr_del_random`

Tables: `tab:compare-flickr`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9716 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_random --out results/rerun/flickr_del_random.json --journal results/rerun/flickr_del_random.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9431 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_random --out results/rerun/flickr_del_random.json --journal results/rerun/flickr_del_random.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9147 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_random --out results/rerun/flickr_del_random.json --journal results/rerun/flickr_del_random.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8862 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_random --out results/rerun/flickr_del_random.json --journal results/rerun/flickr_del_random.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8720 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_random --out results/rerun/flickr_del_random.json --journal results/rerun/flickr_del_random.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8620 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_random --out results/rerun/flickr_del_random.json --journal results/rerun/flickr_del_random.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8592 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_random --out results/rerun/flickr_del_random.json --journal results/rerun/flickr_del_random.jsonl
```

### `flickr_del_res`

Tables: `tab:compare-flickr`, `tab:end-to-end`, `tab:new-datasets`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9716 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_res --out results/rerun/flickr_del_res.json --journal results/rerun/flickr_del_res.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9431 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_res --out results/rerun/flickr_del_res.json --journal results/rerun/flickr_del_res.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9147 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_res --out results/rerun/flickr_del_res.json --journal results/rerun/flickr_del_res.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8862 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_res --out results/rerun/flickr_del_res.json --journal results/rerun/flickr_del_res.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8720 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_res --out results/rerun/flickr_del_res.json --journal results/rerun/flickr_del_res.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8620 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_res --out results/rerun/flickr_del_res.json --journal results/rerun/flickr_del_res.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8592 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_del_res --out results/rerun/flickr_del_res.json --journal results/rerun/flickr_del_res.jsonl
```

### `flickr_edgeless`

Tables: `tab:compare-flickr`, `tab:policy`, `tab:predictions`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --quotient mass --ward-weights tight --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_edgeless --out results/rerun/flickr_edgeless.json --journal results/rerun/flickr_edgeless.jsonl
```

### `flickr_external`

Tables: `tab:compare-flickr`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9716 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_external --out results/rerun/flickr_external.json --journal results/rerun/flickr_external.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9431 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_external --out results/rerun/flickr_external.json --journal results/rerun/flickr_external.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9147 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_external --out results/rerun/flickr_external.json --journal results/rerun/flickr_external.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8862 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_external --out results/rerun/flickr_external.json --journal results/rerun/flickr_external.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8720 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_external --out results/rerun/flickr_external.json --journal results/rerun/flickr_external.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8620 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_external --out results/rerun/flickr_external.json --journal results/rerun/flickr_external.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8592 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_external --out results/rerun/flickr_external.json --journal results/rerun/flickr_external.jsonl
```

### `flickr_randmatch`

Tables: `tab:compare-flickr`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9716 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_randmatch --out results/rerun/flickr_randmatch.json --journal results/rerun/flickr_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9431 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_randmatch --out results/rerun/flickr_randmatch.json --journal results/rerun/flickr_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9147 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_randmatch --out results/rerun/flickr_randmatch.json --journal results/rerun/flickr_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8862 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_randmatch --out results/rerun/flickr_randmatch.json --journal results/rerun/flickr_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8720 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_randmatch --out results/rerun/flickr_randmatch.json --journal results/rerun/flickr_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8620 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_randmatch --out results/rerun/flickr_randmatch.json --journal results/rerun/flickr_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8592 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_randmatch --out results/rerun/flickr_randmatch.json --journal results/rerun/flickr_randmatch.jsonl
```

### `flickr_session_ladder_end`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 1.00 --seeds 0 1 --epochs 300 --patience 100000 --out results/rerun/flickr_session_ladder_end.json --journal results/rerun/flickr_session_ladder_end.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --quotient mass --ward-weights tight --no-edges --seeds 0 1 --epochs 300 --patience 100000 --out results/rerun/flickr_session_ladder_end.json --journal results/rerun/flickr_session_ladder_end.jsonl
```

### `flickr_session_ladder_start`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 1.00 --seeds 0 1 --epochs 300 --patience 100000 --out results/rerun/flickr_session_ladder_start.json --journal results/rerun/flickr_session_ladder_start.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --quotient mass --ward-weights tight --no-edges --seeds 0 1 --epochs 300 --patience 100000 --out results/rerun/flickr_session_ladder_start.json --journal results/rerun/flickr_session_ladder_start.jsonl
```

### `flickr_ward4`

Tables: `tab:compare-flickr`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9716 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_ward4 --out results/rerun/flickr_ward4.json --journal results/rerun/flickr_ward4.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9431 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_ward4 --out results/rerun/flickr_ward4.json --journal results/rerun/flickr_ward4.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9147 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_ward4 --out results/rerun/flickr_ward4.json --journal results/rerun/flickr_ward4.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8862 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_ward4 --out results/rerun/flickr_ward4.json --journal results/rerun/flickr_ward4.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8720 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_ward4 --out results/rerun/flickr_ward4.json --journal results/rerun/flickr_ward4.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8620 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_ward4 --out results/rerun/flickr_ward4.json --journal results/rerun/flickr_ward4.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --budget-map results/budget_map_flickr.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8592 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/flickr_ward4 --out results/rerun/flickr_ward4.json --journal results/rerun/flickr_ward4.jsonl
```

### `floor_arxiv_fwd`

Tables: `tab:datasets`, `tab:floors`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 4 --budgets 1.0 0.5 --mixes 0.0 --matchings ward --seeds 0 --out results/rerun/floor_arxiv_fwd.json --journal results/rerun/floor_arxiv_fwd.jsonl --fresh --dry-run --ward-weights loose
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 4 --budgets 1.0 0.5 --mixes 0.0 --matchings ward --seeds 0 --out results/rerun/floor_arxiv_fwd.json --journal results/rerun/floor_arxiv_fwd.jsonl --fresh --ward-weights loose
```

### `floor_arxiv_ladder`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budgets 1.0 0.8 0.6 --mixes 0.0 --matchings ward --seeds 0 --out results/rerun/floor_arxiv_ladder.json --journal results/rerun/floor_arxiv_ladder.jsonl --fresh --ward-weights loose
```

### `floor_arxiv_rev`

Tables: `tab:datasets`, `tab:floors`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 4 --budgets 0.5 1.0 --mixes 0.0 --matchings ward --seeds 0 --out results/rerun/floor_arxiv_rev.json --journal results/rerun/floor_arxiv_rev.jsonl --fresh --ward-weights loose
```

### `gnn_arxiv_headline`

Tables: `tab:forecasts`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budgets 0.8 0.7 0.6 --mixes 0.0 0.5 1.0 --matchings ward random --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/gnn_arxiv_headline.json --journal results/rerun/gnn_arxiv_headline.jsonl --size-cap 14111 --ward-weights loose
```

Earlier version of the code. Recorded when the sparse backward pass built the transpose of the operator; a re-run with the published code gives the same accuracies and peak memory and different step times.

### `gnn_arxiv_purity`

Tables: `tab:forecasts`, `tab:memory-model`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budgets 0.8 0.6 --mixes 0.5 1.0 --matchings ward --impurity-weight 10 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/gnn_arxiv_purity.json --journal results/rerun/gnn_arxiv_purity.jsonl --size-cap 14111 --ward-weights loose
```

### `gnn_reddit_memory`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 0.9 0.8 0.7 0.6 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/gnn_reddit_memory.json --journal results/rerun/gnn_reddit_memory.jsonl --size-cap 19413 --ward-weights loose
```

### `gnn_reddit_memory_tight`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 0.56 0.52 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/gnn_reddit_memory_tight.json --journal results/rerun/gnn_reddit_memory_tight.jsonl --size-cap 19413 --ward-weights loose
```

### `gnn_reddit_purity`

Tables: `tab:forecasts`, `tab:memory-model`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budgets 0.5 0.3 --mixes 0.5 1.0 --matchings ward --impurity-weight 10 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/gnn_reddit_purity.json --journal results/rerun/gnn_reddit_purity.jsonl --size-cap 19413 --ward-weights loose
```

### `gnn_reddit_runtime`

Tables: `tab:forecasts`, `tab:geometry`, `tab:memory-model`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budgets 0.7 0.5 0.3 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/gnn_reddit_runtime.json --journal results/rerun/gnn_reddit_runtime.jsonl --size-cap 19413 --ward-weights loose
```

### `ladder_arxiv_gcn_d2`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budgets 1.0 0.8 0.7 0.6 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 1 2 --out results/rerun/ladder_arxiv_gcn_d2.json --journal results/rerun/ladder_arxiv_gcn_d2.jsonl --fresh --size-cap 14111 --ward-weights loose
```

### `ladder_arxiv_gcn_d4_b07`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 4 --budgets 1.0 0.7 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 --out results/rerun/ladder_arxiv_gcn_d4_b07.json --journal results/rerun/ladder_arxiv_gcn_d4_b07.jsonl --fresh --size-cap 14111 --ward-weights loose
```

### `ladder_arxiv_sage`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs sage --depths 2 4 --budgets 1.0 0.8 0.7 0.6 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 --out results/rerun/ladder_arxiv_sage.json --journal results/rerun/ladder_arxiv_sage.jsonl --fresh --size-cap 14111 --ward-weights loose
```

Earlier version of the code. Recorded when GraphSAGE built the transpose of its operator at every step; a re-run with the published code gives the same accuracies and different step times and peak memory.

### `ladder_cap14111_arxiv`

Tables: `tab:steering`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 14111 --budgets 0.60 0.70 0.80 --mixes 0.5 1.0 --impurity-weight 0 --out results/rerun/ladder_cap14111_arxiv.json --journal results/rerun/ladder_cap14111_arxiv.jsonl
```

### `ladder_cap4_arxiv`

Tables: `tab:steering`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --budgets 0.60 0.70 0.80 --mixes 0.0 0.5 1.0 --impurity-weight 0 --out results/rerun/ladder_cap4_arxiv.json --journal results/rerun/ladder_cap4_arxiv.jsonl
```

### `ladder_cap4_res_mix05_3090`

Tables: `tab:compare-reddit`, `tab:end-to-end`, `tab:policy`, `tab:regret`, `tab:transfer-reddit`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --matchings ward --budgets 0.90 0.80 0.70 0.60 0.56 0.52 0.51 --mixes 0.5 --out results/rerun/ladder_cap4_res_mix05_3090.json --journal results/rerun/ladder_cap4_res_mix05_3090.jsonl
```

### `ladder_reddit_memory_3090`

Tables: `tab:binding`, `tab:cap`, `tab:compare-reddit`, `tab:end-to-end`, `tab:external-coarsener`, `tab:forecasts`, `tab:policy`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --matchings ward --deletions redundancy --reweights none --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/ladder_reddit_memory_3090.json --journal results/rerun/ladder_reddit_memory_3090.jsonl --budgets 0.90 0.80 0.70 0.60 --mixes 0.0 0.5 1.0 --size-cap 19413
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --matchings ward --deletions redundancy --reweights none --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/ladder_reddit_memory_3090.json --journal results/rerun/ladder_reddit_memory_3090.jsonl --budgets 0.90 0.80 0.70 0.60 --mixes 0.0 0.5 1.0 --size-cap 19413
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --matchings ward --deletions redundancy --reweights none --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/ladder_reddit_memory_3090.json --journal results/rerun/ladder_reddit_memory_3090.jsonl --budgets 0.56 0.52 0.51 --mixes 0.0 0.5 1.0 --size-cap 19413
```

### `ladder_reddit_memory_res_3090`

Tables: `tab:compare-reddit`, `tab:crossing`, `tab:end-to-end`, `tab:forecasts`, `tab:policy`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --allow-foreign-calibration --epochs 500 --patience 50 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/ladder_reddit_memory_res_3090.json --journal results/rerun/ladder_reddit_memory_res_3090.jsonl --dry-run --budgets 0.90 0.80 0.70 0.60 --mixes 0.0 --size-cap 19413
```

This session wrote no rows; its options follow the other sessions of its record.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --allow-foreign-calibration --epochs 500 --patience 50 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/ladder_reddit_memory_res_3090.json --journal results/rerun/ladder_reddit_memory_res_3090.jsonl --budgets 0.90 0.80 0.70 0.60 --mixes 0.0 --size-cap 19413
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --allow-foreign-calibration --epochs 500 --patience 50 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/ladder_reddit_memory_res_3090.json --journal results/rerun/ladder_reddit_memory_res_3090.jsonl --budgets 0.56 0.52 --mixes 0.0 0.5 --size-cap 19413
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --matchings ward --deletions resistance --reweights inverse_prob --ward-weights tight --allow-foreign-calibration --epochs 500 --patience 50 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/ladder_reddit_memory_res_3090.json --journal results/rerun/ladder_reddit_memory_res_3090.jsonl --budgets 0.51 --mixes 0.0 0.5 1.0 --size-cap 19413
```

### `mem_boot_arxiv`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price layer --budgets 1.0 0.8 0.7 0.6 --mixes 0.0 1.0 --matchings ward --deletions redundancy --ward-weights tight --allow-foreign-calibration --seeds 0 1 --epochs 500 --patience 50 --dry-run --out results/rerun/mem_boot_arxiv.json --journal results/rerun/mem_boot_arxiv.jsonl --size-cap 14111
```

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price layer --matchings ward --deletions redundancy --ward-weights tight --allow-foreign-calibration --seeds 0 1 --epochs 500 --patience 50 --out results/rerun/mem_boot_arxiv.json --journal results/rerun/mem_boot_arxiv.jsonl --budgets 1.0 --mixes 0.0 --size-cap 14111
```

This session wrote no rows; its options follow the other sessions of its record.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price layer --matchings ward --deletions redundancy --ward-weights tight --allow-foreign-calibration --seeds 0 1 --epochs 500 --patience 50 --out results/rerun/mem_boot_arxiv.json --journal results/rerun/mem_boot_arxiv.jsonl --budgets 1.0 --mixes 0.0 --size-cap 14111
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price layer --matchings ward --deletions redundancy --ward-weights tight --allow-foreign-calibration --seeds 0 1 --epochs 500 --patience 50 --out results/rerun/mem_boot_arxiv.json --journal results/rerun/mem_boot_arxiv.jsonl --budgets 0.8 0.7 0.6 --mixes 0.0 1.0 --size-cap 14111
```

### `mem_boot_reddit`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on runtime --runtime-price layer --budgets 1.0 0.7 0.4 0.1 --mixes 0.0 1.0 --matchings ward --deletions redundancy --ward-weights tight --allow-foreign-calibration --seeds 0 1 --epochs 500 --patience 50 --dry-run --out results/rerun/mem_boot_reddit.json --journal results/rerun/mem_boot_reddit.jsonl --size-cap 19413
python scripts/gnn.py --device cuda --dataset reddit --budget-on runtime --runtime-price layer --matchings ward --deletions redundancy --ward-weights tight --allow-foreign-calibration --seeds 0 1 --epochs 500 --patience 50 --out results/rerun/mem_boot_reddit.json --journal results/rerun/mem_boot_reddit.jsonl --budgets 1.0 --mixes 0.0 --size-cap 19413
python scripts/gnn.py --device cuda --dataset reddit --budget-on runtime --runtime-price layer --matchings ward --deletions redundancy --ward-weights tight --allow-foreign-calibration --seeds 0 1 --epochs 500 --patience 50 --out results/rerun/mem_boot_reddit.json --journal results/rerun/mem_boot_reddit.jsonl --budgets 0.7 0.4 0.1 --mixes 0.0 1.0 --size-cap 19413
```

### `mem_boot_reddit2`

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on runtime --budgets 1.0 0.8 0.5 0.3 --mixes 0.0 0.5 1.0 --matchings random_matching --size-cap 4 --deletions random --reweights none --quotient mass --ward-weights tight --epochs 30 --patience 30 --seeds 0 --out results/rerun/mem_boot_reddit2.json --journal results/rerun/mem_boot_reddit2.jsonl
```

### `mem_floor_arxiv`

Tables: `tab:datasets`, `tab:floors`, `tab:memory-model`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budgets 0.5 --mixes 0.0 --matchings ward --seeds 0 --out results/rerun/mem_floor_arxiv.json --journal results/rerun/mem_floor_arxiv.jsonl --ward-weights loose
```

### `mem_uncompressed_arxiv`

Tables: `tab:datasets`, `tab:floors`, `tab:layer-price`, `tab:memory-model`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budgets 1.0 --mixes 0.0 --matchings ward --depths 2 4 --seeds 0 --out results/rerun/mem_uncompressed_arxiv.json --journal results/rerun/mem_uncompressed_arxiv.jsonl --ward-weights loose
```

### `mem_uncompressed_reddit`

Tables: `tab:datasets`, `tab:floors`, `tab:memory-model`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budgets 1.0 0.02 --mixes 0.0 --matchings ward --seeds 0 --out results/rerun/mem_uncompressed_reddit.json --journal results/rerun/mem_uncompressed_reddit.jsonl --ward-weights loose
```

### `memory_calibration`

```sh
python scripts/calibrate_memory.py --out results/rerun/memory_calibration.json
```

### `memory_calibration_cluster`

Tables: `tab:binding`, `tab:memory-model`.

```sh
python scripts/calibrate_memory.py mem_boot_arxiv.json mem_boot_reddit.json --out results/rerun/memory_calibration_cluster.json
```

Fitted on the result files of two peak-memory sessions of the RTX 3090; their journals, from which gnn.py writes those files, are published in their place.

### `memory_calibration_reddit2`

Tables: `tab:predictions`.

```sh
python scripts/calibrate_memory.py mem_boot_reddit2.json reddit2_edgeless.json --out results/rerun/memory_calibration_reddit2.json
```

### `memory_calibration_reddit_sage2_3090`

```sh
python scripts/calibrate_memory.py results/reddit_sage2_boot_3090.json results/reddit_sage2_edgeless_3090.json --out results/rerun/memory_calibration_reddit_sage2_3090.json
```

The calibration lists its sources under the names they had when it was fitted.

### `order_arxiv_rev`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budgets 0.6 0.8 --mixes 1.0 0.5 0.0 --matchings ward --seeds 0 --out results/rerun/order_arxiv_rev.json --journal results/rerun/order_arxiv_rev.jsonl --fresh --size-cap 14111 --ward-weights loose
```

### `phase1_arxiv`

Tables: `tab:design`.

```sh
python scripts/phase1.py --device cuda --dataset ogbn-arxiv --quotient unit --budgets 0.9 0.8 0.7 0.6 0.5 --mixes 0.0 0.25 0.5 0.75 1.0 --seeds 0 1 2 --out results/rerun/phase1_arxiv.json
```

Earlier version of the code. Recorded with the first version of the proxy study, which named one arm for both the merge order and the deletion strategy and kept the unit-loop quotient only; the published script names them separately, so its arms do not map one to one onto this record's.

### `phase1_arxiv_mass`

Tables: `tab:design`.

```sh
python scripts/phase1.py --device cuda --dataset ogbn-arxiv --quotient mass --matchings feature cost ward random --budgets 0.9 0.8 0.7 0.6 0.5 --mixes 0.0 0.25 0.5 0.75 1.0 --seeds 0 1 2 --no-timing --ward-weights loose --size-cap 14111 --out results/rerun/phase1_arxiv_mass.json
```

### `phase1_arxiv_measured`

Tables: `tab:design`, `tab:geometry`, `tab:proxy`.

```sh
python scripts/phase1.py --device cuda --dataset ogbn-arxiv --quotient mass --runtime-price measured --matchings ward cost feature random --budgets 0.95 0.9 0.85 0.8 0.76 --mixes 0.0 0.25 0.5 0.75 1.0 --seeds 0 1 2 --no-timing --ward-weights loose --size-cap 14111 --out results/rerun/phase1_arxiv_measured.json
```

### `phase1_reddit_mass`

Tables: `tab:geometry`, `tab:proxy`.

```sh
python scripts/phase1.py --device cuda --dataset reddit --quotient mass --matchings ward random --budgets 0.7 0.5 0.3 --mixes 0.0 0.25 0.5 0.75 1.0 --seeds 0 --no-timing --ward-weights loose --size-cap 19413 --out results/rerun/phase1_reddit_mass.json
```

### `price_arxiv_d2`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budgets 1.0 0.8 0.6 0.5 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 --out results/rerun/price_arxiv_d2.json --journal results/rerun/price_arxiv_d2.jsonl --fresh --size-cap 14111 --ward-weights loose
```

### `price_arxiv_d4`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 4 --budgets 1.0 0.8 0.6 0.5 --mixes 0.0 0.5 1.0 --matchings ward --seeds 0 --out results/rerun/price_arxiv_d4.json --journal results/rerun/price_arxiv_d4.jsonl --fresh --size-cap 14111 --ward-weights loose
```

### `price_boot_flickr`

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price layer --loukas-levels 8 --matchings random --mixes 0.0 --deletions random --reweights none --budgets 1.00 --out results/rerun/price_boot_flickr.json --journal results/rerun/price_boot_flickr.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price layer --loukas-levels 8 --no-edges --out results/rerun/price_boot_flickr.json --journal results/rerun/price_boot_flickr.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price layer --loukas-levels 8 --matchings random --mixes 0.0 --deletions random --reweights none --budgets 0.97 0.93 0.89 0.85 0.83 --out results/rerun/price_boot_flickr.json --journal results/rerun/price_boot_flickr.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price layer --loukas-levels 8 --matchings algebraic_jc --mixes 1.0 0.5 --deletions resistance --reweights inverse_prob --budgets 0.95 0.90 0.85 0.80 0.75 0.70 --out results/rerun/price_boot_flickr.json --journal results/rerun/price_boot_flickr.jsonl
```

### `price_ladder_arxiv_deletion`

Tables: `tab:budget-map`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --epochs 300 --patience 100000 --seeds 0 1 --budgets 0.95 0.90 0.85 0.80 0.76 --matchings ward --mixes 0.0 --deletions redundancy random --reweights none --out results/rerun/price_ladder_arxiv_deletion.json --journal results/rerun/price_ladder_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --epochs 300 --patience 100000 --seeds 0 1 --budgets 0.95 0.90 0.85 0.80 0.76 --matchings ward --mixes 0.0 --deletions resistance --reweights inverse_prob --out results/rerun/price_ladder_arxiv_deletion.json --journal results/rerun/price_ladder_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --epochs 300 --patience 100000 --seeds 0 1 --budgets 0.95 0.90 0.85 0.80 0.76 --matchings ward --mixes 0.0 --deletions redundancy --reweights none --budgets 1.00 --out results/rerun/price_ladder_arxiv_deletion.json --journal results/rerun/price_ladder_arxiv_deletion.jsonl
```

### `price_ladder_arxiv_dspar`

Tables: `tab:budget-map`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --matchings ward --mixes 0.0 --deletions dspar --reweights inverse_prob --epochs 300 --patience 100000 --seeds 0 1 --budgets 1.00 --out results/rerun/price_ladder_arxiv_dspar.json --journal results/rerun/price_ladder_arxiv_dspar.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --matchings ward --mixes 0.0 --deletions dspar --reweights inverse_prob --epochs 300 --patience 100000 --seeds 0 1 --budgets 0.95 0.90 0.85 0.80 0.76 --out results/rerun/price_ladder_arxiv_dspar.json --journal results/rerun/price_ladder_arxiv_dspar.jsonl
```

### `price_ladder_arxiv_external`

Tables: `tab:budget-map`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --epochs 300 --patience 100000 --seeds 0 1 --budgets 0.95 0.90 0.85 0.80 0.76 --loukas-levels 8 --matchings loukas algebraic_jc random_matching --mixes 1.0 0.5 --deletions resistance --reweights inverse_prob --out results/rerun/price_ladder_arxiv_external.json --journal results/rerun/price_ladder_arxiv_external.jsonl
```

### `price_ladder_arxiv_ward14111`

Tables: `tab:budget-map`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --epochs 300 --patience 100000 --seeds 0 1 --budgets 0.95 0.90 0.85 0.80 0.76 --size-cap 14111 --matchings ward --mixes 1.0 0.5 --deletions resistance --reweights inverse_prob --out results/rerun/price_ladder_arxiv_ward14111.json --journal results/rerun/price_ladder_arxiv_ward14111.jsonl
```

### `price_ladder_arxiv_ward4`

Tables: `tab:budget-map`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --epochs 300 --patience 100000 --seeds 0 1 --budgets 0.95 0.90 0.85 0.80 0.76 --size-cap 4 --matchings ward --mixes 1.0 0.5 --deletions resistance --reweights inverse_prob --out results/rerun/price_ladder_arxiv_ward4.json --journal results/rerun/price_ladder_arxiv_ward4.jsonl
```

### `price_ladder_flickr_deletion`

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --matchings random --mixes 0.0 --deletions random --reweights none --budgets 1.00 --out results/rerun/price_ladder_flickr_deletion.json --journal results/rerun/price_ladder_flickr_deletion.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --no-edges --out results/rerun/price_ladder_flickr_deletion.json --journal results/rerun/price_ladder_flickr_deletion.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --matchings random --mixes 0.0 --deletions random --reweights none --budgets 0.9796 0.9591 0.9387 0.9182 --out results/rerun/price_ladder_flickr_deletion.json --journal results/rerun/price_ladder_flickr_deletion.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --matchings random --mixes 0.0 --deletions resistance --reweights inverse_prob --budgets 0.9796 0.9591 0.9387 0.9182 --out results/rerun/price_ladder_flickr_deletion.json --journal results/rerun/price_ladder_flickr_deletion.jsonl
```

### `price_ladder_flickr_external`

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --matchings algebraic_jc loukas --loukas-levels 8 --mixes 1.0 0.5 --deletions resistance --reweights inverse_prob --budgets 0.9707 0.9413 0.9120 0.8826 0.8533 0.8386 --out results/rerun/price_ladder_flickr_external.json --journal results/rerun/price_ladder_flickr_external.jsonl
```

### `price_ladder_flickr_randmatch`

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --matchings random_matching --size-cap 4 --mixes 1.0 --deletions resistance --reweights inverse_prob --budgets 0.9707 0.9413 0.9120 0.8826 0.8533 0.8386 --out results/rerun/price_ladder_flickr_randmatch.json --journal results/rerun/price_ladder_flickr_randmatch.jsonl
```

### `price_ladder_flickr_repeat`

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --matchings random --mixes 0.0 --deletions random --reweights none --budgets 1.00 --out results/rerun/price_ladder_flickr_repeat.json --journal results/rerun/price_ladder_flickr_repeat.jsonl
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --no-edges --out results/rerun/price_ladder_flickr_repeat.json --journal results/rerun/price_ladder_flickr_repeat.jsonl
```

### `price_ladder_flickr_ward4`

```sh
python scripts/gnn.py --device cuda --dataset flickr --budget-on runtime --quotient mass --ward-weights tight --seeds 0 1 --epochs 300 --patience 100000 --runtime-price measured --runtime-calibration results/runtime_calibration_flickr.json --matchings ward --size-cap 4 --mixes 1.0 0.5 --deletions resistance --reweights inverse_prob --budgets 0.9707 0.9413 0.9120 0.8826 0.8533 0.8386 --out results/rerun/price_ladder_flickr_ward4.json --journal results/rerun/price_ladder_flickr_ward4.jsonl
```

### `pubmed_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_anchor --out results/rerun/pubmed_anchor.json --journal results/rerun/pubmed_anchor.jsonl
```

### `pubmed_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998216 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_random --out results/rerun/pubmed_del_random.json --journal results/rerun/pubmed_del_random.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.996433 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_random --out results/rerun/pubmed_del_random.json --journal results/rerun/pubmed_del_random.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.994649 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_random --out results/rerun/pubmed_del_random.json --journal results/rerun/pubmed_del_random.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.992866 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_random --out results/rerun/pubmed_del_random.json --journal results/rerun/pubmed_del_random.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.991974 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_random --out results/rerun/pubmed_del_random.json --journal results/rerun/pubmed_del_random.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.99135 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_random --out results/rerun/pubmed_del_random.json --journal results/rerun/pubmed_del_random.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.991171 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_random --out results/rerun/pubmed_del_random.json --journal results/rerun/pubmed_del_random.jsonl
```

### `pubmed_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998216 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_res --out results/rerun/pubmed_del_res.json --journal results/rerun/pubmed_del_res.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.996433 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_res --out results/rerun/pubmed_del_res.json --journal results/rerun/pubmed_del_res.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.994649 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_res --out results/rerun/pubmed_del_res.json --journal results/rerun/pubmed_del_res.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.992866 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_res --out results/rerun/pubmed_del_res.json --journal results/rerun/pubmed_del_res.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.991974 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_res --out results/rerun/pubmed_del_res.json --journal results/rerun/pubmed_del_res.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.99135 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_res --out results/rerun/pubmed_del_res.json --journal results/rerun/pubmed_del_res.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.991171 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_del_res --out results/rerun/pubmed_del_res.json --journal results/rerun/pubmed_del_res.jsonl
```

### `pubmed_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_edgeless --out results/rerun/pubmed_edgeless.json --journal results/rerun/pubmed_edgeless.jsonl
```

### `pubmed_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998216 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_external --out results/rerun/pubmed_external.json --journal results/rerun/pubmed_external.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.996433 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_external --out results/rerun/pubmed_external.json --journal results/rerun/pubmed_external.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.994649 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_external --out results/rerun/pubmed_external.json --journal results/rerun/pubmed_external.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.992866 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_external --out results/rerun/pubmed_external.json --journal results/rerun/pubmed_external.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.991974 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_external --out results/rerun/pubmed_external.json --journal results/rerun/pubmed_external.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99135 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_external --out results/rerun/pubmed_external.json --journal results/rerun/pubmed_external.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.991171 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_external --out results/rerun/pubmed_external.json --journal results/rerun/pubmed_external.jsonl
```

### `pubmed_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998216 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_randmatch --out results/rerun/pubmed_randmatch.json --journal results/rerun/pubmed_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.996433 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_randmatch --out results/rerun/pubmed_randmatch.json --journal results/rerun/pubmed_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.994649 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_randmatch --out results/rerun/pubmed_randmatch.json --journal results/rerun/pubmed_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.992866 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_randmatch --out results/rerun/pubmed_randmatch.json --journal results/rerun/pubmed_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.991974 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_randmatch --out results/rerun/pubmed_randmatch.json --journal results/rerun/pubmed_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.99135 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_randmatch --out results/rerun/pubmed_randmatch.json --journal results/rerun/pubmed_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.991171 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_randmatch --out results/rerun/pubmed_randmatch.json --journal results/rerun/pubmed_randmatch.jsonl
```

### `pubmed_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998216 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_ward4 --out results/rerun/pubmed_ward4.json --journal results/rerun/pubmed_ward4.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.996433 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_ward4 --out results/rerun/pubmed_ward4.json --journal results/rerun/pubmed_ward4.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.994649 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_ward4 --out results/rerun/pubmed_ward4.json --journal results/rerun/pubmed_ward4.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.992866 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_ward4 --out results/rerun/pubmed_ward4.json --journal results/rerun/pubmed_ward4.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.991974 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_ward4 --out results/rerun/pubmed_ward4.json --journal results/rerun/pubmed_ward4.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99135 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_ward4 --out results/rerun/pubmed_ward4.json --journal results/rerun/pubmed_ward4.jsonl
python scripts/gnn.py --device cuda --dataset pubmed --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.991171 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/pubmed_ward4 --out results/rerun/pubmed_ward4.json --journal results/rerun/pubmed_ward4.jsonl
```

### `questions_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_anchor --out results/rerun/questions_anchor.json --journal results/rerun/questions_anchor.jsonl
```

### `questions_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9959 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_random --out results/rerun/questions_del_random.json --journal results/rerun/questions_del_random.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9919 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_random --out results/rerun/questions_del_random.json --journal results/rerun/questions_del_random.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9878 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_random --out results/rerun/questions_del_random.json --journal results/rerun/questions_del_random.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9837 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_random --out results/rerun/questions_del_random.json --journal results/rerun/questions_del_random.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9817 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_random --out results/rerun/questions_del_random.json --journal results/rerun/questions_del_random.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9803 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_random --out results/rerun/questions_del_random.json --journal results/rerun/questions_del_random.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9799 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_random --out results/rerun/questions_del_random.json --journal results/rerun/questions_del_random.jsonl
```

### `questions_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9959 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_res --out results/rerun/questions_del_res.json --journal results/rerun/questions_del_res.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9919 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_res --out results/rerun/questions_del_res.json --journal results/rerun/questions_del_res.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9878 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_res --out results/rerun/questions_del_res.json --journal results/rerun/questions_del_res.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9837 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_res --out results/rerun/questions_del_res.json --journal results/rerun/questions_del_res.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9817 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_res --out results/rerun/questions_del_res.json --journal results/rerun/questions_del_res.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9803 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_res --out results/rerun/questions_del_res.json --journal results/rerun/questions_del_res.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9799 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_del_res --out results/rerun/questions_del_res.json --journal results/rerun/questions_del_res.jsonl
```

### `questions_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_edgeless --out results/rerun/questions_edgeless.json --journal results/rerun/questions_edgeless.jsonl
```

### `questions_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9959 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_external --out results/rerun/questions_external.json --journal results/rerun/questions_external.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9919 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_external --out results/rerun/questions_external.json --journal results/rerun/questions_external.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9878 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_external --out results/rerun/questions_external.json --journal results/rerun/questions_external.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9837 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_external --out results/rerun/questions_external.json --journal results/rerun/questions_external.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9817 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_external --out results/rerun/questions_external.json --journal results/rerun/questions_external.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9803 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_external --out results/rerun/questions_external.json --journal results/rerun/questions_external.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9799 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_external --out results/rerun/questions_external.json --journal results/rerun/questions_external.jsonl
```

### `questions_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9959 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_randmatch --out results/rerun/questions_randmatch.json --journal results/rerun/questions_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9919 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_randmatch --out results/rerun/questions_randmatch.json --journal results/rerun/questions_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9878 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_randmatch --out results/rerun/questions_randmatch.json --journal results/rerun/questions_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9837 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_randmatch --out results/rerun/questions_randmatch.json --journal results/rerun/questions_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9817 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_randmatch --out results/rerun/questions_randmatch.json --journal results/rerun/questions_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9803 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_randmatch --out results/rerun/questions_randmatch.json --journal results/rerun/questions_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9799 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_randmatch --out results/rerun/questions_randmatch.json --journal results/rerun/questions_randmatch.jsonl
```

### `questions_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9959 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_ward4 --out results/rerun/questions_ward4.json --journal results/rerun/questions_ward4.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9919 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_ward4 --out results/rerun/questions_ward4.json --journal results/rerun/questions_ward4.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9878 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_ward4 --out results/rerun/questions_ward4.json --journal results/rerun/questions_ward4.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9837 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_ward4 --out results/rerun/questions_ward4.json --journal results/rerun/questions_ward4.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9817 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_ward4 --out results/rerun/questions_ward4.json --journal results/rerun/questions_ward4.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9803 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_ward4 --out results/rerun/questions_ward4.json --journal results/rerun/questions_ward4.jsonl
python scripts/gnn.py --device cuda --dataset questions --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9799 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/questions_ward4 --out results/rerun/questions_ward4.json --journal results/rerun/questions_ward4.jsonl
```

### `random_matching_cap4_3090`

Tables: `tab:compare-reddit`, `tab:end-to-end`, `tab:policy`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --matchings random_matching --budgets 0.90 0.70 0.56 0.51 --mixes 1.0 --out results/rerun/random_matching_cap4_3090.json --journal results/rerun/random_matching_cap4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --matchings random_matching --budgets 0.90 0.70 0.56 0.51 --mixes 1.0 --out results/rerun/random_matching_cap4_3090.json --journal results/rerun/random_matching_cap4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --matchings random_matching --mixes 1.0 --budgets 0.80 0.60 0.52 --out results/rerun/random_matching_cap4_3090.json --journal results/rerun/random_matching_cap4_3090.jsonl
```

### `reddit2_anchor`

Tables: `tab:compare-reddit2`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --quotient mass --ward-weights tight --memory-calibration results/memory_calibration_reddit2.json --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/reddit2_anchor.json --journal results/rerun/reddit2_anchor.jsonl
```

### `reddit2_del_random`

Tables: `tab:compare-reddit2`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9667 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_random.json --journal results/rerun/reddit2_del_random.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9335 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_random.json --journal results/rerun/reddit2_del_random.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.9002 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_random.json --journal results/rerun/reddit2_del_random.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8669 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_random.json --journal results/rerun/reddit2_del_random.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8503 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_random.json --journal results/rerun/reddit2_del_random.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8387 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_random.json --journal results/rerun/reddit2_del_random.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8353 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_random.json --journal results/rerun/reddit2_del_random.jsonl
```

### `reddit2_del_res`

Tables: `tab:compare-reddit2`, `tab:end-to-end`, `tab:new-datasets`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9667 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_res.json --journal results/rerun/reddit2_del_res.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9335 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_res.json --journal results/rerun/reddit2_del_res.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.9002 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_res.json --journal results/rerun/reddit2_del_res.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8669 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_res.json --journal results/rerun/reddit2_del_res.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8503 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_res.json --journal results/rerun/reddit2_del_res.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8387 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_res.json --journal results/rerun/reddit2_del_res.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8353 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_del_res.json --journal results/rerun/reddit2_del_res.jsonl
```

### `reddit2_edgeless`

Tables: `tab:compare-reddit2`, `tab:policy`, `tab:predictions`, `tab:regret`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_edgeless.json --journal results/rerun/reddit2_edgeless.jsonl
```

### `reddit2_external`

Tables: `tab:compare-reddit2`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9667 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_external.json --journal results/rerun/reddit2_external.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9335 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_external.json --journal results/rerun/reddit2_external.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9002 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_external.json --journal results/rerun/reddit2_external.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8669 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_external.json --journal results/rerun/reddit2_external.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8503 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_external.json --journal results/rerun/reddit2_external.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8387 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_external.json --journal results/rerun/reddit2_external.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8353 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_external.json --journal results/rerun/reddit2_external.jsonl
```

### `reddit2_randmatch`

Tables: `tab:compare-reddit2`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9667 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_randmatch.json --journal results/rerun/reddit2_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9335 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_randmatch.json --journal results/rerun/reddit2_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.9002 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_randmatch.json --journal results/rerun/reddit2_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8669 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_randmatch.json --journal results/rerun/reddit2_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8503 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_randmatch.json --journal results/rerun/reddit2_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8387 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_randmatch.json --journal results/rerun/reddit2_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8353 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_randmatch.json --journal results/rerun/reddit2_randmatch.jsonl
```

### `reddit2_ward4`

Tables: `tab:compare-reddit2`, `tab:end-to-end`, `tab:policy`, `tab:predictions`, `tab:regret`.

```sh
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9667 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_ward4.json --journal results/rerun/reddit2_ward4.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9335 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_ward4.json --journal results/rerun/reddit2_ward4.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.9002 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_ward4.json --journal results/rerun/reddit2_ward4.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8669 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_ward4.json --journal results/rerun/reddit2_ward4.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8503 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_ward4.json --journal results/rerun/reddit2_ward4.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8387 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_ward4.json --journal results/rerun/reddit2_ward4.jsonl
python scripts/gnn.py --device cuda --dataset reddit2 --budget-on memory --memory-calibration results/memory_calibration_reddit2.json --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8353 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit2_ward4.json --journal results/rerun/reddit2_ward4.jsonl
```

### `reddit_redraw_jc_rebuild_3090`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5100 --mixes 1.0 0.5 --seeds 0 --compression-seed 0 --dry-run --out results/rerun/reddit_redraw_jc_rebuild_3090_J_cs0.json --journal results/rerun/reddit_redraw_jc_rebuild_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5100 --mixes 1.0 0.5 --seeds 0 --compression-seed 1 --dry-run --out results/rerun/reddit_redraw_jc_rebuild_3090_J_cs1.json --journal results/rerun/reddit_redraw_jc_rebuild_3090.jsonl
```

### `reddit_redraw_rebuild_3090`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5100 --mixes 0.5 --seeds 0 --compression-seed 0 --dry-run --out results/rerun/reddit_redraw_rebuild_3090_L_cs0.json --journal results/rerun/reddit_redraw_rebuild_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5100 --mixes 0.0 --seeds 0 --compression-seed 0 --dry-run --out results/rerun/reddit_redraw_rebuild_3090_W0_cs0.json --journal results/rerun/reddit_redraw_rebuild_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5125 --mixes 0.5 --seeds 0 --compression-seed 0 --dry-run --out results/rerun/reddit_redraw_rebuild_3090_W5_cs0.json --journal results/rerun/reddit_redraw_rebuild_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5100 --mixes 0.5 --seeds 0 --compression-seed 1 --dry-run --out results/rerun/reddit_redraw_rebuild_3090_L_cs1.json --journal results/rerun/reddit_redraw_rebuild_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5100 --mixes 0.0 --seeds 0 --compression-seed 1 --dry-run --out results/rerun/reddit_redraw_rebuild_3090_W0_cs1.json --journal results/rerun/reddit_redraw_rebuild_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5125 --mixes 0.5 --seeds 0 --compression-seed 1 --dry-run --out results/rerun/reddit_redraw_rebuild_3090_W5_cs1.json --journal results/rerun/reddit_redraw_rebuild_3090.jsonl
```

### `reddit_runtime_anchor`

Tables: `tab:binding`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --archs gcn --depths 2 --budgets 1.0 0.7 0.5 --mixes 0.0 1.0 --matchings ward --seeds 0 --out results/rerun/reddit_runtime_anchor.json --journal results/rerun/reddit_runtime_anchor.jsonl --fresh --size-cap 19413 --ward-weights loose
```

### `reddit_sage2_anchor_3090`

Tables: `tab:transfer-reddit`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --quotient mass --ward-weights tight --allow-foreign-calibration --archs sage --depths 2 --budget-on memory --memory-calibration results/memory_calibration_reddit_sage2_3090.json --budgets 1.0 --mixes 0.0 --matchings random --size-cap 4 --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/reddit_sage2_anchor_3090.json --journal results/rerun/reddit_sage2_anchor_3090.jsonl
```

### `reddit_sage2_boot_3090`

```sh
python scripts/gnn.py --device cuda --dataset reddit --quotient mass --ward-weights tight --allow-foreign-calibration --archs sage --depths 2 --budget-on runtime --budgets 1.0 0.8 0.5 0.3 --mixes 0.0 0.5 1.0 --matchings random_matching --size-cap 4 --deletions random --reweights none --epochs 30 --patience 30 --seeds 0 --out results/rerun/reddit_sage2_boot_3090.json --journal results/rerun/reddit_sage2_boot_3090.jsonl
```

### `reddit_sage2_edgeless_3090`

Tables: `tab:transfer-reddit`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --quotient mass --ward-weights tight --allow-foreign-calibration --archs sage --depths 2 --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --out results/rerun/reddit_sage2_edgeless_3090.json --journal results/rerun/reddit_sage2_edgeless_3090.jsonl
```

### `reddit_sage2_ladder_3090`

Tables: `tab:transfer-reddit`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --quotient mass --ward-weights tight --allow-foreign-calibration --archs sage --depths 2 --budget-on memory --memory-calibration results/memory_calibration_reddit_sage2_3090.json --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.9081 0.8162 0.7243 0.6324 0.5957 0.5589 0.5497 --mixes 0.0 0.5 1.0 --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/reddit_sage2_ladder_3090.json --journal results/rerun/reddit_sage2_ladder_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --quotient mass --ward-weights tight --allow-foreign-calibration --archs sage --depths 2 --budget-on memory --memory-calibration results/memory_calibration_reddit_sage2_3090.json --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.9081 0.8162 0.7243 0.6324 0.5957 0.5589 0.5497 --mixes 0.0 0.5 1.0 --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/reddit_sage2_ladder_3090.json --journal results/rerun/reddit_sage2_ladder_3090.jsonl
```

### `reddit_steering_cap19413_4060`

Tables: `tab:steering`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 19413 --budgets 0.30 0.50 --mixes 0.5 1.0 --impurity-weight 10 --out results/rerun/reddit_steering_cap19413_4060.json --journal results/rerun/reddit_steering_cap19413_4060.jsonl
```

### `reddit_steering_cap4_4060`

Tables: `tab:steering`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --budgets 0.30 0.50 --mixes 0.5 1.0 --impurity-weight 10 --out results/rerun/reddit_steering_cap4_4060.json --journal results/rerun/reddit_steering_cap4_4060.jsonl
```

### `redraw_reddit_jc_3090`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5200 --mixes 1.0 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 1 --out results/rerun/redraw_reddit_jc_3090_J_cs1.json --journal results/rerun/redraw_reddit_jc_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5200 --mixes 1.0 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 2 --out results/rerun/redraw_reddit_jc_3090_J_cs2.json --journal results/rerun/redraw_reddit_jc_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5200 --mixes 1.0 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 3 --out results/rerun/redraw_reddit_jc_3090_J_cs3.json --journal results/rerun/redraw_reddit_jc_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings algebraic_jc --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5200 --mixes 1.0 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 4 --out results/rerun/redraw_reddit_jc_3090_J_cs4.json --journal results/rerun/redraw_reddit_jc_3090.jsonl
```

### `redraw_reddit_loukas_3090`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5200 --mixes 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 1 --out results/rerun/redraw_reddit_loukas_3090_L_cs1.json --journal results/rerun/redraw_reddit_loukas_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5200 --mixes 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 2 --out results/rerun/redraw_reddit_loukas_3090_L_cs2.json --journal results/rerun/redraw_reddit_loukas_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5200 --mixes 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 3 --out results/rerun/redraw_reddit_loukas_3090_L_cs3.json --journal results/rerun/redraw_reddit_loukas_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5200 --mixes 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 4 --out results/rerun/redraw_reddit_loukas_3090_L_cs4.json --journal results/rerun/redraw_reddit_loukas_3090.jsonl
```

### `redraw_reddit_ward4_3090`

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5125 0.5150 0.5200 --mixes 0.0 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 1 --out results/rerun/redraw_reddit_ward4_3090_W0_cs1.json --journal results/rerun/redraw_reddit_ward4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5125 0.5150 --mixes 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 1 --out results/rerun/redraw_reddit_ward4_3090_W5_cs1.json --journal results/rerun/redraw_reddit_ward4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5125 0.5150 0.5200 --mixes 0.0 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 2 --out results/rerun/redraw_reddit_ward4_3090_W0_cs2.json --journal results/rerun/redraw_reddit_ward4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5125 0.5150 --mixes 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 2 --out results/rerun/redraw_reddit_ward4_3090_W5_cs2.json --journal results/rerun/redraw_reddit_ward4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5125 0.5150 0.5200 --mixes 0.0 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 3 --out results/rerun/redraw_reddit_ward4_3090_W0_cs3.json --journal results/rerun/redraw_reddit_ward4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5125 0.5150 --mixes 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 3 --out results/rerun/redraw_reddit_ward4_3090_W5_cs3.json --journal results/rerun/redraw_reddit_ward4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5050 0.5100 0.5125 0.5150 0.5200 --mixes 0.0 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 4 --out results/rerun/redraw_reddit_ward4_3090_W0_cs4.json --journal results/rerun/redraw_reddit_ward4_3090.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --quotient mass --ward-weights tight --epochs 1500 --patience 100 --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --budgets 0.5125 0.5150 --mixes 0.5 --seeds 0 1 2 3 4 5 6 7 8 9 --compression-seed 4 --out results/rerun/redraw_reddit_ward4_3090_W5_cs4.json --journal results/rerun/redraw_reddit_ward4_3090.jsonl
```

### `reversal_cap19413_reddit`

Tables: `tab:steering`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 19413 --budgets 0.30 0.50 --mixes 0.5 1.0 --impurity-weight 0 --out results/rerun/reversal_cap19413_reddit.json --journal results/rerun/reversal_cap19413_reddit.jsonl
```

### `reversal_cap4_reddit`

Tables: `tab:steering`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --ward-weights loose --quotient mass --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --size-cap 4 --budgets 0.30 0.50 --mixes 0.5 1.0 --impurity-weight 0 --out results/rerun/reversal_cap4_reddit.json --journal results/rerun/reversal_cap4_reddit.jsonl
```

### `roman-empire_anchor`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_anchor --out results/rerun/roman-empire_anchor.json --journal results/rerun/roman-empire_anchor.jsonl
```

### `roman-empire_del_random`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.998122 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_random --out results/rerun/roman-empire_del_random.json --journal results/rerun/roman-empire_del_random.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.996243 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_random --out results/rerun/roman-empire_del_random.json --journal results/rerun/roman-empire_del_random.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.994365 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_random --out results/rerun/roman-empire_del_random.json --journal results/rerun/roman-empire_del_random.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.992487 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_random --out results/rerun/roman-empire_del_random.json --journal results/rerun/roman-empire_del_random.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.991548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_random --out results/rerun/roman-empire_del_random.json --journal results/rerun/roman-empire_del_random.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.99089 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_random --out results/rerun/roman-empire_del_random.json --journal results/rerun/roman-empire_del_random.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.990703 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_random --out results/rerun/roman-empire_del_random.json --journal results/rerun/roman-empire_del_random.jsonl
```

### `roman-empire_del_res`

Tables: `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.998122 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_res --out results/rerun/roman-empire_del_res.json --journal results/rerun/roman-empire_del_res.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.996243 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_res --out results/rerun/roman-empire_del_res.json --journal results/rerun/roman-empire_del_res.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.994365 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_res --out results/rerun/roman-empire_del_res.json --journal results/rerun/roman-empire_del_res.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.992487 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_res --out results/rerun/roman-empire_del_res.json --journal results/rerun/roman-empire_del_res.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.991548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_res --out results/rerun/roman-empire_del_res.json --journal results/rerun/roman-empire_del_res.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.99089 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_res --out results/rerun/roman-empire_del_res.json --journal results/rerun/roman-empire_del_res.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.990703 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_del_res --out results/rerun/roman-empire_del_res.json --journal results/rerun/roman-empire_del_res.jsonl
```

### `roman-empire_edgeless`

Tables: `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_edgeless --out results/rerun/roman-empire_edgeless.json --journal results/rerun/roman-empire_edgeless.jsonl
```

### `roman-empire_external`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998122 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_external --out results/rerun/roman-empire_external.json --journal results/rerun/roman-empire_external.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.996243 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_external --out results/rerun/roman-empire_external.json --journal results/rerun/roman-empire_external.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.994365 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_external --out results/rerun/roman-empire_external.json --journal results/rerun/roman-empire_external.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.992487 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_external --out results/rerun/roman-empire_external.json --journal results/rerun/roman-empire_external.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.991548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_external --out results/rerun/roman-empire_external.json --journal results/rerun/roman-empire_external.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99089 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_external --out results/rerun/roman-empire_external.json --journal results/rerun/roman-empire_external.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.990703 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_external --out results/rerun/roman-empire_external.json --journal results/rerun/roman-empire_external.jsonl
```

### `roman-empire_randmatch`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.998122 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_randmatch --out results/rerun/roman-empire_randmatch.json --journal results/rerun/roman-empire_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.996243 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_randmatch --out results/rerun/roman-empire_randmatch.json --journal results/rerun/roman-empire_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.994365 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_randmatch --out results/rerun/roman-empire_randmatch.json --journal results/rerun/roman-empire_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.992487 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_randmatch --out results/rerun/roman-empire_randmatch.json --journal results/rerun/roman-empire_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.991548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_randmatch --out results/rerun/roman-empire_randmatch.json --journal results/rerun/roman-empire_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.99089 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_randmatch --out results/rerun/roman-empire_randmatch.json --journal results/rerun/roman-empire_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.990703 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_randmatch --out results/rerun/roman-empire_randmatch.json --journal results/rerun/roman-empire_randmatch.jsonl
```

### `roman-empire_ward4`

Tables: `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.998122 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_ward4 --out results/rerun/roman-empire_ward4.json --journal results/rerun/roman-empire_ward4.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.996243 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_ward4 --out results/rerun/roman-empire_ward4.json --journal results/rerun/roman-empire_ward4.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.994365 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_ward4 --out results/rerun/roman-empire_ward4.json --journal results/rerun/roman-empire_ward4.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.992487 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_ward4 --out results/rerun/roman-empire_ward4.json --journal results/rerun/roman-empire_ward4.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.991548 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_ward4 --out results/rerun/roman-empire_ward4.json --journal results/rerun/roman-empire_ward4.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.99089 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_ward4 --out results/rerun/roman-empire_ward4.json --journal results/rerun/roman-empire_ward4.jsonl
python scripts/gnn.py --device cuda --dataset roman-empire --budget-on analytic --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.990703 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/roman-empire_ward4 --out results/rerun/roman-empire_ward4.json --journal results/rerun/roman-empire_ward4.jsonl
```

### `runtime_calibration`

Tables: `tab:step-price`.

```sh
python scripts/calibrate_runtime.py --audit --out results/rerun/runtime_calibration.json
```

### `runtime_calibration_flickr`

```sh
python scripts/calibrate_runtime.py results/price_boot_flickr.json --out results/rerun/runtime_calibration_flickr.json
```

### `seeds_arxiv_deletion`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions resistance --reweights inverse_prob --compression-seed 1 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions dspar --reweights inverse_prob --compression-seed 1 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions random --reweights none --compression-seed 1 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions resistance --reweights inverse_prob --compression-seed 2 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions dspar --reweights inverse_prob --compression-seed 2 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions random --reweights none --compression-seed 2 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions resistance --reweights inverse_prob --compression-seed 3 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions dspar --reweights inverse_prob --compression-seed 3 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions random --reweights none --compression-seed 3 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions resistance --reweights inverse_prob --compression-seed 4 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions dspar --reweights inverse_prob --compression-seed 4 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --matchings ward --mixes 0.0 --deletions random --reweights none --compression-seed 4 --out results/rerun/seeds_arxiv_deletion.json --journal results/rerun/seeds_arxiv_deletion.jsonl
```

### `seeds_arxiv_external`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --loukas-levels 8 --matchings algebraic_jc random_matching --mixes 1.0 --deletions resistance --reweights inverse_prob --compression-seed 1 --out results/rerun/seeds_arxiv_external.json --journal results/rerun/seeds_arxiv_external.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --loukas-levels 8 --matchings algebraic_jc random_matching --mixes 1.0 --deletions resistance --reweights inverse_prob --compression-seed 2 --out results/rerun/seeds_arxiv_external.json --journal results/rerun/seeds_arxiv_external.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --loukas-levels 8 --matchings algebraic_jc random_matching --mixes 1.0 --deletions resistance --reweights inverse_prob --compression-seed 3 --out results/rerun/seeds_arxiv_external.json --journal results/rerun/seeds_arxiv_external.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --loukas-levels 8 --matchings algebraic_jc random_matching --mixes 1.0 --deletions resistance --reweights inverse_prob --compression-seed 4 --out results/rerun/seeds_arxiv_external.json --journal results/rerun/seeds_arxiv_external.jsonl
```

### `seeds_arxiv_ward`

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --size-cap 4 --matchings ward --mixes 1.0 --deletions resistance --reweights inverse_prob --compression-seed 1 --out results/rerun/seeds_arxiv_ward.json --journal results/rerun/seeds_arxiv_ward.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --size-cap 4 --matchings ward --mixes 1.0 --deletions resistance --reweights inverse_prob --compression-seed 2 --out results/rerun/seeds_arxiv_ward.json --journal results/rerun/seeds_arxiv_ward.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --size-cap 4 --matchings ward --mixes 1.0 --deletions resistance --reweights inverse_prob --compression-seed 3 --out results/rerun/seeds_arxiv_ward.json --journal results/rerun/seeds_arxiv_ward.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --budget-map results/budget_map_arxiv.json --quotient mass --ward-weights tight --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 0.80 0.76 --size-cap 4 --matchings ward --mixes 1.0 --deletions resistance --reweights inverse_prob --compression-seed 4 --out results/rerun/seeds_arxiv_ward.json --journal results/rerun/seeds_arxiv_ward.jsonl
```

### `tolokers_anchor`

Tables: `tab:compare-tolokers`, `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_anchor --out results/rerun/tolokers_anchor.json --journal results/rerun/tolokers_anchor.jsonl
```

### `tolokers_del_random`

Tables: `tab:compare-tolokers`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.8272 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_random --out results/rerun/tolokers_del_random.json --journal results/rerun/tolokers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.6544 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_random --out results/rerun/tolokers_del_random.json --journal results/rerun/tolokers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.4816 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_random --out results/rerun/tolokers_del_random.json --journal results/rerun/tolokers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.3088 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_random --out results/rerun/tolokers_del_random.json --journal results/rerun/tolokers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.2224 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_random --out results/rerun/tolokers_del_random.json --journal results/rerun/tolokers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.1619 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_random --out results/rerun/tolokers_del_random.json --journal results/rerun/tolokers_del_random.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions random --reweights none --mixes 0.0 --budgets 0.1447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_random --out results/rerun/tolokers_del_random.json --journal results/rerun/tolokers_del_random.jsonl
```

### `tolokers_del_res`

Tables: `tab:compare-tolokers`, `tab:new-datasets`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.8272 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_res --out results/rerun/tolokers_del_res.json --journal results/rerun/tolokers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.6544 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_res --out results/rerun/tolokers_del_res.json --journal results/rerun/tolokers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.4816 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_res --out results/rerun/tolokers_del_res.json --journal results/rerun/tolokers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.3088 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_res --out results/rerun/tolokers_del_res.json --journal results/rerun/tolokers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.2224 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_res --out results/rerun/tolokers_del_res.json --journal results/rerun/tolokers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.1619 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_res --out results/rerun/tolokers_del_res.json --journal results/rerun/tolokers_del_res.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random --deletions resistance --reweights inverse_prob --mixes 0.0 --budgets 0.1447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_del_res --out results/rerun/tolokers_del_res.json --journal results/rerun/tolokers_del_res.jsonl
```

### `tolokers_edgeless`

Tables: `tab:compare-tolokers`, `tab:predictions`, `tab:selector`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --no-edges --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_edgeless --out results/rerun/tolokers_edgeless.json --journal results/rerun/tolokers_edgeless.jsonl
```

### `tolokers_external`

Tables: `tab:compare-tolokers`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8272 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_external --out results/rerun/tolokers_external.json --journal results/rerun/tolokers_external.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.6544 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_external --out results/rerun/tolokers_external.json --journal results/rerun/tolokers_external.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.4816 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_external --out results/rerun/tolokers_external.json --journal results/rerun/tolokers_external.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.3088 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_external --out results/rerun/tolokers_external.json --journal results/rerun/tolokers_external.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.2224 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_external --out results/rerun/tolokers_external.json --journal results/rerun/tolokers_external.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.1619 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_external --out results/rerun/tolokers_external.json --journal results/rerun/tolokers_external.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings algebraic_jc loukas --loukas-levels 8 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.1447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_external --out results/rerun/tolokers_external.json --journal results/rerun/tolokers_external.jsonl
```

### `tolokers_randmatch`

Tables: `tab:compare-tolokers`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.8272 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_randmatch --out results/rerun/tolokers_randmatch.json --journal results/rerun/tolokers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.6544 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_randmatch --out results/rerun/tolokers_randmatch.json --journal results/rerun/tolokers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.4816 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_randmatch --out results/rerun/tolokers_randmatch.json --journal results/rerun/tolokers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.3088 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_randmatch --out results/rerun/tolokers_randmatch.json --journal results/rerun/tolokers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.2224 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_randmatch --out results/rerun/tolokers_randmatch.json --journal results/rerun/tolokers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.1619 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_randmatch --out results/rerun/tolokers_randmatch.json --journal results/rerun/tolokers_randmatch.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings random_matching --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 --budgets 0.1447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_randmatch --out results/rerun/tolokers_randmatch.json --journal results/rerun/tolokers_randmatch.jsonl
```

### `tolokers_ward4`

Tables: `tab:compare-tolokers`, `tab:predictions`, `tab:small-graphs`.

```sh
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.8272 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_ward4 --out results/rerun/tolokers_ward4.json --journal results/rerun/tolokers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.6544 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_ward4 --out results/rerun/tolokers_ward4.json --journal results/rerun/tolokers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.4816 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_ward4 --out results/rerun/tolokers_ward4.json --journal results/rerun/tolokers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.3088 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_ward4 --out results/rerun/tolokers_ward4.json --journal results/rerun/tolokers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.2224 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_ward4 --out results/rerun/tolokers_ward4.json --journal results/rerun/tolokers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.1619 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_ward4 --out results/rerun/tolokers_ward4.json --journal results/rerun/tolokers_ward4.jsonl
python scripts/gnn.py --device cuda --dataset tolokers --budget-on analytic --select-on roc_auc --quotient mass --ward-weights tight --matchings ward --size-cap 4 --deletions resistance --reweights inverse_prob --mixes 1.0 0.5 --budgets 0.1447 --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 1500 --patience 100 --save-probs results/rerun/probs/tolokers_ward4 --out results/rerun/tolokers_ward4.json --journal results/rerun/tolokers_ward4.jsonl
```

### `transfer_measured_arxiv_gcn2`

Tables: `tab:transfer`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --size-cap 4 --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --archs gcn --depths 2 --budgets 0.90 0.85 0.80 --mixes 0.0 0.5 1.0 --out results/rerun/transfer_measured_arxiv_gcn2.json --journal results/rerun/transfer_measured_arxiv_gcn2.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --size-cap 4 --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --archs gcn --depths 2 --budgets 1.0 --mixes 0.0 --out results/rerun/transfer_measured_arxiv_gcn2.json --journal results/rerun/transfer_measured_arxiv_gcn2.jsonl
```

### `transfer_measured_arxiv_gcn4`

Tables: `tab:transfer`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --size-cap 4 --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --archs gcn --depths 4 --budgets 0.90 0.85 0.80 --mixes 0.0 0.5 1.0 --out results/rerun/transfer_measured_arxiv_gcn4.json --journal results/rerun/transfer_measured_arxiv_gcn4.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --size-cap 4 --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --archs gcn --depths 4 --budgets 1.0 --mixes 0.0 --out results/rerun/transfer_measured_arxiv_gcn4.json --journal results/rerun/transfer_measured_arxiv_gcn4.jsonl
```

### `transfer_measured_arxiv_sage2`

Tables: `tab:transfer`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --size-cap 4 --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --archs sage --depths 2 --budgets 0.90 0.85 0.80 --mixes 0.0 0.5 1.0 --out results/rerun/transfer_measured_arxiv_sage2.json --journal results/rerun/transfer_measured_arxiv_sage2.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --size-cap 4 --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --archs sage --depths 2 --budgets 1.0 --mixes 0.0 --out results/rerun/transfer_measured_arxiv_sage2.json --journal results/rerun/transfer_measured_arxiv_sage2.jsonl
```

Earlier version of the code. Recorded when GraphSAGE built the transpose of its operator at every step; a re-run with the published code gives the same accuracies and different step times and peak memory.

### `transfer_measured_arxiv_sage4`

Tables: `tab:transfer`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --size-cap 4 --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --archs sage --depths 4 --budgets 0.90 0.85 0.80 --mixes 0.0 0.5 1.0 --out results/rerun/transfer_measured_arxiv_sage4.json --journal results/rerun/transfer_measured_arxiv_sage4.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --budget-on runtime --runtime-price measured --quotient mass --ward-weights tight --size-cap 4 --matchings ward --deletions redundancy --reweights none --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --archs sage --depths 4 --budgets 1.0 --mixes 0.0 --out results/rerun/transfer_measured_arxiv_sage4.json --journal results/rerun/transfer_measured_arxiv_sage4.jsonl
```

Earlier version of the code. Recorded when GraphSAGE built the transpose of its operator at every step; a re-run with the published code gives the same accuracies and different step times and peak memory.

### `uncompressed_arxiv_10seed`

Tables: `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budget-on runtime --runtime-price measured --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --dry-run --out results/rerun/uncompressed_arxiv_10seed.json --journal results/rerun/uncompressed_arxiv_10seed.jsonl
python scripts/gnn.py --device cuda --dataset ogbn-arxiv --archs gcn --depths 2 --budget-on runtime --runtime-price measured --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/uncompressed_arxiv_10seed.json --journal results/rerun/uncompressed_arxiv_10seed.jsonl
```

### `uncompressed_reddit_10seed`

Tables: `tab:predictions`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --dry-run --out results/rerun/uncompressed_reddit_10seed.json --journal results/rerun/uncompressed_reddit_10seed.jsonl
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --budgets 1.0 --mixes 0.0 --matchings random --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/rerun/uncompressed_reddit_10seed.json --journal results/rerun/uncompressed_reddit_10seed.jsonl
```

### `uncompressed_reddit_3090`

Tables: `tab:end-to-end`, `tab:selector`.

```sh
python scripts/gnn.py --device cuda --dataset reddit --budget-on memory --memory-calibration results/memory_calibration_cluster.json --allow-foreign-calibration --ward-weights tight --deletions resistance --reweights inverse_prob --epochs 1500 --patience 100 --seeds 0 1 2 3 4 5 6 7 8 9 --matchings random --budgets 1.0 --mixes 0.0 --out results/rerun/uncompressed_reddit_3090.json --journal results/rerun/uncompressed_reddit_3090.jsonl
```

### `validate_real`

```sh
python scripts/validate_real.py --device cuda --dims 64 128 256 --out results/rerun/validate_real.json
```
