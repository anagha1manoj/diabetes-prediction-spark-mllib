# Assignment 3: Healthcare Disease Prediction Using Apache Spark MLlib

A Scala & Apache Spark MLlib classification pipeline project built to predict diabetes risk from clinical patient measurements using the **Pima Indians Diabetes** schema (`data/diabetes.csv`).

## Project Structure

```text
diabetes-prediction-spark-mllib/
├── build.sbt
├── project/
│   └── build.properties
├── data/
│   └── diabetes.csv
├── docs/
│   └── ASSIGNMENT_3_REPORT.md
└── src/
    ├── main/
    │   ├── resources/
    │   │   └── log4j2.properties
    │   └── scala/com/university/healthcare/
    │       ├── DiabetesPipeline.scala
    │       └── DiabetesPredictionApp.scala
    └── test/
        └── scala/com/university/healthcare/
            └── DiabetesPipelineSpec.scala
```

## Dataset

- **Included CSV**: [`data/diabetes.csv`](data/diabetes.csv) (80 records following the 9-column Pima Indians Diabetes schema: `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`, `Outcome`).
- **Original Public Benchmark**: Pima Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases / UCI Machine Learning Repository, widely mirrored on Kaggle). You can replace `data/diabetes.csv` with the full 768-row Kaggle CSV without any code changes.

## Assignment Tasks Covered

| Task | Description | Where Implemented / Documented |
| :--- | :--- | :--- |
| **1–2** | Obtain/load diabetes CSV dataset into Spark DataFrame | [`data/diabetes.csv`](data/diabetes.csv), [`DiabetesPipeline.scala`](src/main/scala/com/university/healthcare/DiabetesPipeline.scala) |
| **3** | Detect & handle invalid clinical zeros/nulls, identify features & `label`, convert to MLlib `Vector` | `summarizeMissingAndInvalid`, `prepareForPipeline` in [`DiabetesPipeline.scala`](src/main/scala/com/university/healthcare/DiabetesPipeline.scala) |
| **4** | Construct MLlib Pipeline (`Imputer -> VectorAssembler -> StandardScaler -> Classifier`) | `buildPreprocessingStages` in [`DiabetesPipeline.scala`](src/main/scala/com/university/healthcare/DiabetesPipeline.scala) |
| **5–8** | Train & evaluate Logistic Regression, Decision Tree, and Random Forest (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`) on 80/20 split | [`DiabetesPredictionApp.scala`](src/main/scala/com/university/healthcare/DiabetesPredictionApp.scala) |
| **9–10** | Select best model and predict diabetes status for 5 new patient records | `selectBestModel`, `predictNewPatients` in [`DiabetesPipeline.scala`](src/main/scala/com/university/healthcare/DiabetesPipeline.scala) |
| **11** | Explain distributed ML and scalability in Spark MLlib | [`docs/ASSIGNMENT_3_REPORT.md`](docs/ASSIGNMENT_3_REPORT.md) |

## How to Run & Test

```bash
# Run unit tests
sbt test

# Train, evaluate all 3 models, and score new patient records
sbt run
```
