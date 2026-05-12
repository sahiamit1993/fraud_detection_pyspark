![Banner](docs/images/banner.png)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-3.5.1-E25D1E?style=for-the-badge&logo=apache-spark&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2.2-E70488?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Lab-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Banking%20%2F%20Finance-2EA043?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Dataset-284%2C807%20rows-58A6FF?style=for-the-badge)

</div>

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Dataset](#-dataset)
3. [Tech Stack](#-tech-stack)
4. [Project Pipeline](#-project-pipeline)
5. [Folder Structure](#-folder-structure)
6. [Setup Instructions](#-setup-instructions)
7. [How to Run](#-how-to-run)
8. [EDA Screenshots](#-eda-screenshots)
9. [Business Insights](#-business-insights)
10. [Performance Optimization](#-performance-optimization)
11. [Spark SQL Queries](#-spark-sql-queries)
12. [Interview Q&A](#-interview-qa)

---

## 📌 Project Overview

End-to-end **PySpark data engineering & EDA project** on real-world credit card fraud data from Kaggle. This project covers the complete big data pipeline — from raw CSV ingestion to Spark SQL business analysis — built as a GitHub portfolio showcase.

**What's covered:**

| Module | Description |
|--------|-------------|
| ✅ Data Ingestion | CSV → Parquet with explicit schema enforcement |
| ✅ Data Cleaning | Nulls, duplicates, IQR Winsorization |
| ✅ Full EDA | 5 analyses with Matplotlib / Seaborn visualizations |
| ✅ Feature Engineering | Time bins, LogAmount, rolling window, VectorAssembler |
| ✅ Spark SQL | 6 business queries on fraud patterns |
| ✅ Performance Optimization | Caching, AQE, partitioning, predicate pushdown |
| ✅ Business Insights | Actionable fraud detection recommendations |
| ✅ Interview Q&A | 17 PySpark questions with detailed answers |

---

## 📦 Dataset

> ⚠️ **Download Required:** [kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
> Place `creditcard.csv` inside `data/raw/` before running.

| Property | Value |
|----------|-------|
| **Name** | Credit Card Fraud Detection |
| **Source** | Kaggle — ULB Machine Learning Group |
| **Rows** | 284,807 transactions |
| **Columns** | 31 (Time, V1–V28, Amount, Class) |
| **Size** | ~143 MB |
| **Period** | September 2013, European cardholders |
| **Fraud rate** | 0.172% (492 fraudulent transactions) |

| Column | Description |
|--------|-------------|
| `Time` | Seconds elapsed since first transaction |
| `V1–V28` | PCA-anonymised features (original features are confidential) |
| `Amount` | Transaction amount in USD |
| `Class` | **Target** — 0 = Legitimate, 1 = Fraud |

---

## 🛠️ Tech Stack

![Tech Stack](docs/images/07_techstack.png)

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11 | Core language |
| PySpark | 3.5.1 | Distributed data processing |
| Pandas | 2.2.2 | Pandas interop & plotting prep |
| Matplotlib | 3.8.4 | Static visualizations |
| Seaborn | 0.13.2 | Statistical plots |
| Plotly | 5.22.0 | Interactive charts |
| JupyterLab | 4.2.1 | Notebook environment |
| PyYAML | 6.0.1 | Config management |
| Loguru | 0.7.2 | Structured logging |

---

## 🏗️ Project Pipeline

![Pipeline](docs/images/06_pipeline.png)

---

## 📁 Folder Structure

![Folder Structure](docs/images/08_folder_structure.png)

```
pyspark-banking-eda/
│
├── config/
│   └── spark_config.yaml             # SparkSession config (memory, AQE, paths)
│
├── data/
│   ├── raw/                          # ← Place creditcard.csv here
│   ├── processed/                    # Cleaned Parquet output (auto-generated)
│   └── sample/                       # 10% stratified sample (auto-generated)
│
├── notebooks/
│   └── banking_fraud_eda.ipynb       # Main notebook — all 8 sections
│
├── src/
│   ├── utils/
│   │   ├── spark_session.py          # SparkSession factory
│   │   └── helpers.py               # Profiler, null checker, timer decorator
│   ├── ingestion/
│   │   └── data_loader.py           # CSV/Parquet load & save, sampler
│   ├── cleaning/
│   │   └── data_cleaner.py          # Nulls, dedup, IQR outlier capping
│   ├── eda/
│   │   └── exploratory_analysis.py  # 6 EDA functions + visualizations
│   ├── feature_engineering/
│   │   └── feature_builder.py       # Time, amount, rolling features
│   └── sql_analysis/
│       └── spark_sql_queries.py     # 6 Spark SQL business queries
│
├── outputs/
│   └── plots/                       # Auto-saved PNG charts
│
├── docs/
│   ├── images/                      # README screenshots
│   └── INTERVIEW_QA.md              # 17 PySpark interview Q&A
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Setup Instructions

### Prerequisites
- Java 8 or 11 (required by Spark)
- Python 3.9+

### Step 1 — Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/pyspark-banking-eda.git
cd pyspark-banking-eda
```

### Step 2 — Install Java
```bash
# macOS
brew install openjdk@11

# Ubuntu / Debian
sudo apt-get install openjdk-11-jdk

# Verify
java -version
```

### Step 3 — Create virtual environment & install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### Step 4 — Download dataset
1. Go to: [kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Download and extract
3. Place `creditcard.csv` inside `data/raw/`

---

## ▶️ How to Run

### Option A — Jupyter Notebook (Recommended)
```bash
jupyter lab
# Open: notebooks/banking_fraud_eda.ipynb
# Run: Kernel → Restart & Run All
```

### Option B — Run individual modules
```python
from src.utils.spark_session import create_spark_session
from src.ingestion.data_loader import load_csv, save_as_parquet
from src.cleaning.data_cleaner import run_cleaning_pipeline
from src.feature_engineering.feature_builder import run_feature_engineering
from src.sql_analysis.spark_sql_queries import register_temp_view, run_all_sql_analysis

spark  = create_spark_session()
df     = load_csv(spark, "data/raw/creditcard.csv")
df     = run_cleaning_pipeline(df)
df     = run_feature_engineering(df)
register_temp_view(df)
run_all_sql_analysis(spark)
```

### Option C — Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: PySpark Banking Fraud EDA"
git remote add origin https://github.com/YOUR_USERNAME/pyspark-banking-eda.git
git push -u origin main
```

---

## 📊 EDA Screenshots

### Class Imbalance Analysis
![Class Distribution](docs/images/01_class_distribution.png)

> The dataset is **highly imbalanced** — 99.83% legitimate vs 0.17% fraud. This requires special handling in any downstream ML model (class weighting, SMOTE, PR-AUC evaluation).

---

### Transaction Amount Distribution
![Amount Distribution](docs/images/02_amount_distribution.png)

> Fraudulent transactions cluster at **smaller amounts** (median ~$22) compared to legitimate (median ~$87). Fraudsters use micro-transactions to avoid detection thresholds.

---

### Hourly Transaction Volume
![Time Patterns](docs/images/03_time_patterns.png)

> Legitimate transactions follow a **day/night cycle** (business hours peak). Fraud is more uniform with a **night-time spike** between 10pm–6am — a key detection signal.

---

### Feature Correlations with Fraud
![Feature Correlations](docs/images/04_feature_correlations.png)

> **V17, V14, V12, V10** show the strongest negative correlation with fraud. These PCA-derived components are the most valuable inputs for a fraud scoring model.

---

### Fraud Heatmap: Hour × Amount Band
![Fraud Heatmap](docs/images/05_fraud_heatmap.png)

> Small-amount fraud ($10–$50) is most frequent and spreads across all hours. Large-amount fraud ($500+) is rare but concentrated in late-night hours.

---

### SparkSession Configuration
![Spark Config](docs/images/09_spark_config.png)

---

## 💡 Business Insights

| # | Insight | Recommended Action |
|---|---------|-------------------|
| 1 | 0.17% fraud rate but ~0.27% of total transaction value | Prioritise high-value fraud case investigation |
| 2 | Fraud median amount ($22) vs legitimate ($87) | Flag micro-transactions from new/unknown merchants |
| 3 | Night-time fraud spike between 10pm–6am | Enable step-up authentication during night hours |
| 4 | V14, V17, V12 are top fraud signal features | Use as primary inputs to scoring model |
| 5 | Most fraud clusters in $0–$50 amount band | Apply stricter rules for small-amount new-merchant txns |

---

## ⚡ Performance Optimization

| Technique | Where Applied | Benefit |
|-----------|--------------|---------|
| Explicit schema | `load_csv()` | Skips one full data scan on load |
| Parquet output | After cleaning | 3–10× faster reads vs CSV |
| `cache()` | Before multi-pass EDA | Avoids repeated disk reads |
| `coalesce()` | After class filter | Reduces small partition overhead |
| AQE enabled | `spark_config.yaml` | Dynamic partition coalescing |
| Broadcast join threshold | `spark_config.yaml` | Auto-broadcasts small lookup tables |
| `approxQuantile()` | IQR outlier detection | ~5× faster than exact quantile |
| `explain()` | Debugging cells | Inspect Catalyst physical plan |

```python
# Caching example from notebook
df_features.cache()
df_features.count()   # triggers materialisation

# Check partitions
print(df.rdd.getNumPartitions())   # before
df = df.repartition(8, F.col("IsNight"))
print(df.rdd.getNumPartitions())   # after

# View execution plan
df.filter(F.col("Amount") > 100).groupBy("Class").agg(F.mean("Amount")).explain()
```

---

## 🗃️ Spark SQL Queries

Six business queries implemented in `src/sql_analysis/spark_sql_queries.py`:

```sql
-- Query 1: Fraud rate by hour
SELECT CAST(Time / 3600 AS INT) AS Hour,
       COUNT(*) AS total_transactions,
       SUM(Class) AS fraud_count,
       ROUND(SUM(Class) * 100.0 / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY Hour ORDER BY fraud_rate_pct DESC LIMIT 20;

-- Query 2: Fraud by amount band
SELECT CASE WHEN Amount <= 10  THEN 'A: $0-$10'
            WHEN Amount <= 50  THEN 'B: $10-$50'
            WHEN Amount <= 100 THEN 'C: $50-$100'
            WHEN Amount <= 500 THEN 'D: $100-$500'
            ELSE 'E: >$500' END AS AmountBand,
       COUNT(*) AS total, SUM(Class) AS fraud_count,
       ROUND(SUM(Class)*100.0/COUNT(*), 4) AS fraud_rate_pct
FROM transactions GROUP BY AmountBand ORDER BY AmountBand;

-- Query 3: Financial impact of fraud
SELECT 'Fraud Transactions', COUNT(*), ROUND(SUM(Amount), 2)
FROM transactions WHERE Class = 1;

-- Query 4: Fraud amount percentiles
SELECT ROUND(percentile_approx(Amount, 0.50), 2) AS median,
       ROUND(percentile_approx(Amount, 0.95), 2) AS p95,
       ROUND(MAX(Amount), 2) AS max
FROM transactions WHERE Class = 1;
```

---

## 🎯 Interview Q&A

Full 17-question set in [`docs/INTERVIEW_QA.md`](docs/INTERVIEW_QA.md)

| Category | Questions Covered |
|----------|------------------|
| PySpark Core | Lazy evaluation, DAG, `repartition` vs `coalesce`, `cache` vs `persist` |
| Catalyst Optimizer | Optimizer phases, AQE, predicate pushdown, broadcast joins |
| SQL & DataFrame API | Spark SQL vs DataFrame API, temp views, Window functions |
| Performance | Debugging slow jobs, shuffle, partitioning strategy |
| Banking Domain | Class imbalance, PCA features, LogAmount transformation |

**Sample Q:** *"A senior engineer says your Spark job is slow. How do you debug it?"*

> 1. Open Spark UI (localhost:4040) — check for long-running stages
> 2. Identify skewed partitions — one task taking 10× longer than others
> 3. Review execution plan via `df.explain()` — Broadcast vs SortMerge joins
> 4. Cache DataFrames that are used more than once
> 5. Use Parquet instead of CSV for all intermediate writes
> 6. Tune `spark.sql.shuffle.partitions` (default 200 may be too high)

---

## 📜 License

MIT License — free to use, modify, and share.

---

<div align="center">

Built with PySpark 3.5 &nbsp;·&nbsp; Dataset: ULB Machine Learning Group &nbsp;·&nbsp; [Kaggle Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

*If this project helped you, please ⭐ star the repository!*

</div>
