# Online Retail Frequent Itemset Mining

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-PySpark-E25A1C.svg)](https://spark.apache.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Online%20Retail%20(352)-green.svg)](https://archive.ics.uci.edu/dataset/352/online+retail)

Distributed frequent itemset mining and scalability study on the **UCI Online Retail** dataset using **Apache Spark (PySpark)**. The project compares three classical algorithms—**Distributed Apriori**, **FP-Growth**, and **SON**—across multiple CPU core configurations and support thresholds, and extends the analysis with a **Quantity-Aware (QA)** evaluation that accounts for purchased item quantities.

> **Full Technical Report:** [docs/Ai_and_cloud_report.pdf](docs/Ai_and_cloud_report.pdf)

---

## Overview

The repository is organized around two main experimental tracks:

1. **Scalability & Performance Benchmark** ([`src/frequent_itemsets.py`](src/frequent_itemsets.py)):
   Evaluates **Distributed Apriori**, **FP-Growth** (`pyspark.ml.fpm.FPGrowth`), and **SON** across three hardware configurations (**4**, **10**, and **20 cores**) and three minimum support thresholds (**0.03**, **0.025**, **0.02**).
2. **Quantity-Aware Frequent Itemset Mining** ([`src/qa.py`](src/qa.py)):
   Extends Apriori and SON beyond binary item presence by tracking item quantities per basket (`Avg_Log_Qty`, `Max_Qty`) on **18,338** cleaned transactions from the UCI Online Retail dataset (ID `352`).

---

## Repository Structure

```text
online-retail-mining/
├── docs/
│   └── Ai_and_cloud_report.pdf        # Full project report
├── plots/
│   ├── 4core/                         # 4-core breakdown plots & CSVs
│   ├── 10core/                        # 10-core breakdown plots & CSVs
│   ├── 20core/                        # 20-core breakdown plots & CSVs
│   ├── scalability/                   # Cross-core scalability plots & summary CSV
│   ├── qa/                            # Quantity-Aware dashboards & quantity plots
│   └── dashboards/                    # Combined multi-panel dashboard PNGs
├── results/
│   └── qa/                            # QA summaries, level stats, config & top itemsets
├── src/
│   ├── frequent_itemsets.py           # Distributed Apriori, FP-Growth & SON benchmark
│   ├── qa.py                          # Quantity-Aware Apriori & SON experiments
│   ├── plot_results.py                # Per-configuration breakdown plot generator
│   ├── plot_results_2.py              # Cross-core scalability plot generator
│   └── combine_dashboards.ipynb       # Notebook to stitch dashboard grids
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Algorithms

| Algorithm | Paradigm | Key Characteristics |
| :--- | :--- | :--- |
| **Distributed Apriori** | Level-wise RDD (`flatMap` / `reduceByKey`) | Generates $k$-itemset candidates via $(k-1)$-subset pruning, broadcasts candidates to workers, and aggregates global counts per level. |
| **FP-Growth** | DataFrame MLlib (`pyspark.ml.fpm.FPGrowth`) | Builds a compact FP-tree without explicit candidate generation; separates tree construction (`build_time`) and mining (`mine_time`). |
| **SON** | Two-Phase MapReduce on RDDs | **Phase 1:** mines local frequent itemsets per partition using a scaled support threshold. **Phase 2:** broadcasts all local candidates and computes exact global support. |

---

## Experimental Results

### Scalability Across Cores & Support Thresholds

Execution times (in seconds) from [`plots/scalability/scalability_summary.csv`](plots/scalability/scalability_summary.csv):

| Cores | Support | Apriori (s) | FP-Growth (s) | SON (s) |
| :--- | :---: | :---: | :---: | :---: |
| **20 Cores** | `0.03` | 29.62 | **18.70** | 30.98 |
| **20 Cores** | `0.025` | 67.69 | **21.88** | 79.25 |
| **20 Cores** | `0.02` | 162.77 | **38.04** | 189.43 |
| **10 Cores** | `0.03` | 30.72 | **19.44** | 31.51 |
| **10 Cores** | `0.025` | 90.97 | **21.85** | 101.21 |
| **10 Cores** | `0.02` | 228.57 | **37.71** | 264.81 |
| **4 Cores** | `0.03` | 50.42 | **14.61** | 52.61 |
| **4 Cores** | `0.025` | 150.64 | **20.43** | 165.94 |
| **4 Cores** | `0.02` | 486.55 | **27.87** | 513.65 |

**Key Observations:**
- **FP-Growth** achieves the lowest execution time across all configurations (flat green line in the **Scalability Dashboard** below) by avoiding iterative candidate generation and multi-pass RDD shuffles.
- **Apriori and SON** show strong parallel speedup when scaling from 4 to 20 cores (as seen across all three support panels in the **Scalability Dashboard**): at `min_support = 0.02`, runtime drops from **486.55 s → 162.77 s** (~3.0x) for Apriori and **513.65 s → 189.43 s** (~2.7x) for SON.
- **Why SON is slightly slower than Distributed Apriori:** As shown in the **SON Phase Breakdown** chart (right), the bottleneck is **not** the Phase 2 `broadcast` (barely visible at the top of each bar, **0.68–1.31 s** on 20 cores), but **Phase 1** (>99% of SON's runtime). In Phase 1, each partition independently runs local Apriori with a scaled threshold and without $(k-1)$-subset pruning, generating many local candidates in Python, whereas Distributed Apriori prunes globally at every level and the dataset fits in memory.

<p align="center">
  <img src="plots/dashboards/dashboard_scalability.png" alt="Scalability Dashboard" width="64%" />
  <img src="plots/20core/5_son_breakdown.png" alt="SON Phase 1 vs Phase 2 Breakdown (20 Cores)" width="34%" />
</p>

### Quantity-Aware Analysis

Executed on **18,338** baskets (`10` cores, `40` partitions) in [`results/qa/`](results/qa/):

| Support | Apriori Time (s) | Apriori Itemsets | SON Time (s) | SON Itemsets | SON Global Candidates |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.03` | 5.62 | 167 | 6.28 | 166 | 863 |
| `0.025` | 11.06 | 276 | 14.44 | 276 | 1,580 |
| `0.02` | 26.50 | 474 | 30.78 | 469 | 3,544 |

As shown in the **Quantity-Aware SON Dashboard** below, the same Phase 1 vs. Phase 2 behavior holds under quantity-aware mining (*Execution Time by Phase*), while *Candidate Pruning at 2.0%* highlights the gap between the `3,544` local candidates collected after Phase 1 and the `469` globally frequent itemsets retained. Top co-purchased itemsets include pairs such as `JUMBO BAG PINK POLKADOT + JUMBO BAG RED RETROSPOT` (support `825`, max qty `800`) and `GREEN REGENCY TEACUP AND SAUCER + ROSES REGENCY TEACUP AND SAUCER` (support `768`, max qty `192`). Full rankings are available in [`results/qa/apriori_top_itemsets.csv`](results/qa/apriori_top_itemsets.csv) and [`results/qa/son_top_itemsets.csv`](results/qa/son_top_itemsets.csv).

![Quantity-Aware SON Dashboard](plots/qa/son_dashboard.png)

---

## Report

For the complete methodology, cluster configuration, and detailed discussion of the experimental findings, see [`docs/Ai_and_cloud_report.pdf`](docs/Ai_and_cloud_report.pdf).
