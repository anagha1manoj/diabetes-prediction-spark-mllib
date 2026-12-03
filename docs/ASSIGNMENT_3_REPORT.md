# Assignment 3 Report: Healthcare Disease Prediction Using Apache Spark MLlib

**Title:** Healthcare Disease Prediction Using Apache Spark MLlib  
**Scenario:** A healthcare organisation builds a scalable machine learning system using Apache Spark MLlib to predict whether a patient is likely to have diabetes from diagnostic medical measurements.

---

## 1. Dataset & Preprocessing (Tasks 1–3)

### Dataset Overview
The dataset [`data/diabetes.csv`](../data/diabetes.csv) follows the standard **Pima Indians Diabetes Database** schema (originally from the National Institute of Diabetes and Digestive and Kidney Diseases / UCI Machine Learning Repository, 80 sample patient records included in the repository; compatible drop-in with the full 768-row Kaggle CSV):

- **8 Numeric Input Features**:
  - `Pregnancies`: Number of pregnancies
  - `Glucose`: Plasma glucose concentration (2-hour OGTT)
  - `BloodPressure`: Diastolic blood pressure (mm Hg)
  - `SkinThickness`: Triceps skin fold thickness (mm)
  - `Insulin`: 2-hour serum insulin (μU/ml)
  - `BMI`: Body mass index ($\text{kg}/\text{m}^2$)
  - `DiabetesPedigreeFunction`: Genetic diabetes pedigree likelihood score
  - `Age`: Patient age (years)
- **Target Class (`Outcome` -> `label`)**: `0` = Non-Diabetic, `1` = Diabetic.

### Identifying & Handling Missing / Invalid Values
In clinical datasets like Pima Indians Diabetes, values of `0.0` in **`Glucose`**, **`BloodPressure`**, **`SkinThickness`**, **`Insulin`**, and **`BMI`** are biologically impossible and represent missing measurements.

In `DiabetesPipeline`:
1. `summarizeMissingAndInvalid` audits every column for `null`/`NaN` counts and invalid `0.0` counts.
2. `prepareForPipeline` converts `<= 0.0` values in those five clinical columns to `null`.
3. Spark MLlib's `Imputer` (`strategy = "median"`) replaces missing values using medians learned **only on the training split** inside the `Pipeline`, preventing test-set data leakage.

---

## 2. Spark MLlib Pipeline Architecture (Task 4)

Every candidate classifier is wrapped in a unified `org.apache.spark.ml.Pipeline`:

```mermaid
flowchart LR
    Raw["Raw DataFrame (Zeros -> null)"] --> Imp["Stage 1: Imputer (median)"]
    Imp --> Vec["Stage 2: VectorAssembler (8 features -> rawFeatures)"]
    Vec --> Sc["Stage 3: StandardScaler (mean=0, std=1 -> features)"]
    Sc --> Clf["Stage 4: Classifier (LR / DecisionTree / RandomForest)"]
    Clf --> Eval["Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC"]
```

Why `StandardScaler`?
- `Insulin` ranges into the hundreds while `DiabetesPedigreeFunction` is typically between `0.1` and `2.5`. Standardizing features ensures gradient-based optimization in **Logistic Regression** converges reliably and treats regularized coefficients fairly.

---

## 3. Classification Models, Evaluation & Selection (Tasks 5–9)

The preprocessed dataset is split using `randomSplit(Array(0.8, 0.2), seed = 42L)`:
- **Training subset (80%)**: fits the `Imputer`, `StandardScaler`, and classifier.
- **Testing subset (20%)**: evaluates generalization via `MulticlassClassificationEvaluator` (`accuracy`, `weightedPrecision`, `weightedRecall`, `f1`) and `BinaryClassificationEvaluator` (`areaUnderROC`).

### Models Compared
| Algorithm | Spark MLlib Class | Key Characteristics |
| :--- | :--- | :--- |
| **Logistic Regression** | `LogisticRegression` (`maxIter=100, regParam=0.01`) | Linear probabilistic baseline; outputs calibrated risk probabilities; benefits strongly from `StandardScaler`. |
| **Decision Tree** | `DecisionTreeClassifier` (`maxDepth=5, seed=42`) | Non-linear interpretable rule splits (e.g., Glucose & BMI thresholds); handles feature interactions naturally. |
| **Random Forest** | `RandomForestClassifier` (`numTrees=50, maxDepth=5, seed=42`) | Ensemble of bagged trees with feature subsampling; reduces variance/overfitting on noisy clinical features and typically yields the strongest F1-score and ROC-AUC. |

### Evaluation Comparison Table
Run `sbt run` locally to populate the observed metrics on your environment:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* |
| Decision Tree | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* |
| Random Forest | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* | *Run `sbt run`* |

`DiabetesPipeline.selectBestModel` automatically chooses the highest-performing `PipelineModel` ranked by `(f1Score, accuracy, rocAuc)`.

---

## 4. Predicting New Patient Records & Interpretation (Task 10)

`DiabetesPredictionApp` evaluates 5 unseen patient records (`NEW-P01` through `NEW-P05`) through the selected `PipelineModel`:
- **Low-risk profiles (`NEW-P01`, `NEW-P04`)**: Normal glucose (`92`, `104`), healthy BMI (`23.4`, `25.1`), younger age (`24`, `22`) -> expected `Non-Diabetic (Low Risk)`.
- **Borderline profile (`NEW-P03`)**: Elevated glucose (`134`), overweight BMI (`31.2`), age `37` -> graded probabilistically based on learned risk boundary.
- **High-risk profiles (`NEW-P02`, `NEW-P05`)**: High glucose (`178`, `191`), obese BMI (`36.8`, `39.5`), higher age (`49`, `54`) -> expected `Diabetic (High Risk)`. Notice `NEW-P05` also tests missing clinical zeros (`SkinThickness=0`, `Insulin=0`), which the fitted `PipelineModel` automatically imputes before scoring.

**Interpretation:** In healthcare screening, **Recall** and **F1-score** are especially important alongside **Accuracy**, because false negatives (missing an actual diabetic patient) carry higher clinical risk than false positives. Using `probability` vectors from Spark MLlib also lets clinicians tune decision thresholds for higher sensitivity when needed.

---

## 5. How Spark MLlib Supports Distributed Machine Learning & Scalability (Task 11)

Unlike single-machine libraries (such as scikit-learn) limited by a single node's RAM and CPU cores, **Apache Spark MLlib** (`spark.ml`) distributes both feature engineering and model training across a cluster:

```mermaid
flowchart TB
    Driver["Driver Node (Orchestrates Pipeline & Aggregates Model Parameters)"]
    E1["Executor 1 (Partition 0: Local Gradients / Split Histograms)"]
    E2["Executor 2 (Partition 1: Local Gradients / Split Histograms)"]
    E3["Executor 3 (Partition 2: Local Gradients / Split Histograms)"]

    Driver -->|"Broadcasts Weights / Tree Nodes"| E1
    Driver -->|"Broadcasts Weights / Tree Nodes"| E2
    Driver -->|"Broadcasts Weights / Tree Nodes"| E3
    E1 -->|"treeAggregate Partial Updates"| Driver
    E2 -->|"treeAggregate Partial Updates"| Driver
    E3 -->|"treeAggregate Partial Updates"| Driver
```

Key architectural mechanisms enabling scale:
1. **DataFrame-Backed Pipelines (`spark.ml`)**: Preprocessing transformers (`Imputer`, `VectorAssembler`, `StandardScaler`) run on top of **Spark SQL's Catalyst Optimizer** and **Project Tungsten** binary memory engine, avoiding JVM object bloat on millions of patient records.
2. **Data-Parallel Gradient Optimization (Logistic Regression)**: Training data stays partitioned across worker executors. On each L-BFGS / OWL-QN iteration, the Driver broadcasts the current weight vector, executors compute partial loss and gradients locally on their partitions, and Spark combines them via **`treeAggregate`** (multi-level tree reduction that avoids a single-node Driver bottleneck).
3. **Distributed Tree Building (Decision Tree & Random Forest)**: Spark implements **PLANET-style histogram binning**—discretizing continuous features into bins, computing sufficient statistics per partition in parallel, and training multiple trees across partitions simultaneously with level-by-level breadth-first node splitting.
4. **Broadcast Variables & Memory Caching**: Read-only model parameters and tree metadata are sent once per stage via **BitTorrent-style broadcast** (`sc.broadcast`), and `.cache()` keeps feature vectors pinned in executor memory across iterative passes.
5. **Reproducible End-to-End Persistence**: Because preprocessing (`Imputer`, `StandardScaler`) and the classifier live in a single `PipelineModel`, the entire workflow can be saved (`model.save(...)`) and deployed at scale on batch or streaming patient feeds without train/serve skew.
