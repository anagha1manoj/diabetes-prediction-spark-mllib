package com.university.healthcare

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._

/**
 * Assignment 3: Healthcare Disease Prediction Using Apache Spark MLlib.
 *
 * Covers Tasks 1 through 10:
 *  - Task 1 & 2: Load Pima Indians Diabetes CSV into a Spark DataFrame
 *  - Task 3: Inspect & handle missing/invalid clinical values, identify features & label
 *  - Task 4 & 5: Construct Spark MLlib Pipelines (Imputer -> VectorAssembler -> StandardScaler -> Classifier)
 *                for Logistic Regression, Decision Tree, and Random Forest
 *  - Task 6, 7 & 8: Split train/test, train all 3 models, evaluate Accuracy, Precision, Recall, F1, ROC-AUC
 *  - Task 9: Select best-performing model
 *  - Task 10: Predict diabetes status for new patient records
 */
object DiabetesPredictionApp {

  def main(args: Array[String]): Unit = {
    val spark = SparkSession
      .builder()
      .appName("Healthcare Diabetes Prediction - Spark MLlib")
      .config("spark.master", sys.props.getOrElse("spark.master", "local[*]"))
      .config("spark.sql.shuffle.partitions", "4")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    val csvPath = args.find(!_.startsWith("--")).getOrElse("data/diabetes.csv")

    try {
      runAssignment(spark, csvPath)
    } finally {
      spark.stop()
    }
  }

  private def runAssignment(spark: SparkSession, csvPath: String): Unit = {
    printBanner("ASSIGNMENT 3: HEALTHCARE DIABETES PREDICTION USING APACHE SPARK MLLIB")

    // -------------------------------------------------------------------------
    // Task 1 & 2: Load Diabetes Dataset into Spark DataFrame
    // -------------------------------------------------------------------------
    printSection("TASK 1 & 2: Loading Diabetes Dataset")
    val rawDf = DiabetesPipeline.loadDataset(spark, csvPath).cache()
    println(s"Loaded dataset from $csvPath | Total records = ${rawDf.count()}")
    rawDf.printSchema()
    rawDf.show(10, truncate = false)

    // -------------------------------------------------------------------------
    // Task 3: Data Preprocessing (Missing / Invalid Detection & Formatting)
    // -------------------------------------------------------------------------
    printSection("TASK 3: Data Preprocessing & Missing/Invalid Value Summary")
    println(f"  ${"Column"}%-26s | ${"Nulls"}%6s | ${"Invalid Zeroes (0.0)"}%20s")
    println("  " + "-" * 58)
    DiabetesPipeline.summarizeMissingAndInvalid(rawDf).foreach { case (colName, nulls, zeros) =>
      println(f"  $colName%-26s | $nulls%6d | $zeros%20d")
    }

    val preparedDf = DiabetesPipeline.prepareForPipeline(rawDf).cache()
    println("\nTarget class distribution (0.0 = Non-Diabetic, 1.0 = Diabetic):")
    preparedDf.groupBy("label").count().orderBy("label").show()

    // Demonstrate MLlib feature vector representation after preprocessing stages
    println("Sample transformed MLlib format (features Vector + label):")
    val previewModel = new org.apache.spark.ml.Pipeline()
      .setStages(DiabetesPipeline.buildPreprocessingStages())
      .fit(preparedDf)
    previewModel.transform(preparedDf).select("label", "features").show(5, truncate = false)

    // -------------------------------------------------------------------------
    // Task 6: Split Dataset into Training and Testing Subsets (80 / 20)
    // -------------------------------------------------------------------------
    printSection("TASK 6: Splitting Dataset into Train (80%) & Test (20%) Subsets")
    val Array(trainDf, testDf) = preparedDf.randomSplit(Array(0.8, 0.2), seed = 42L)
    trainDf.cache()
    testDf.cache()
    println(s"Training rows: ${trainDf.count()} | Testing rows: ${testDf.count()}")

    // -------------------------------------------------------------------------
    // Task 4, 5, 7 & 8: Train & Evaluate 3 MLlib Pipeline Models
    // -------------------------------------------------------------------------
    printSection("TASK 4, 5, 7 & 8: Training & Evaluating MLlib Classification Pipelines")
    val evaluations: Seq[ModelEvaluation] = DiabetesPipeline.buildCandidatePipelines().map {
      case (name, pipeline) =>
        DiabetesPipeline.trainAndEvaluate(name, pipeline, trainDf, testDf)
    }

    println("+----------------------+----------+-----------+--------+----------+---------+")
    println("| Model                | Accuracy | Precision | Recall | F1-Score | ROC-AUC |")
    println("+----------------------+----------+-----------+--------+----------+---------+")
    evaluations.foreach { ev =>
      println(
        f"| ${ev.modelName}%-20s | ${ev.accuracy}%8.4f | ${ev.precision}%9.4f | ${ev.recall}%6.4f | ${ev.f1Score}%8.4f | ${ev.rocAuc}%7.4f |"
      )
    }
    println("+----------------------+----------+-----------+--------+----------+---------+")

    // -------------------------------------------------------------------------
    // Task 9: Identify Best-Performing Model
    // -------------------------------------------------------------------------
    printSection("TASK 9: Best-Performing Model Selection")
    val best = DiabetesPipeline.selectBestModel(evaluations)
    println(
      f"Selected Best Model: ${best.modelName} (F1-Score=${best.f1Score}%.4f, Accuracy=${best.accuracy}%.4f, ROC-AUC=${best.rocAuc}%.4f)"
    )

    // -------------------------------------------------------------------------
    // Task 10: Predict Diabetes Status for New Patient Records
    // -------------------------------------------------------------------------
    printSection("TASK 10: Predicting Diabetes Status on New Patient Records")
    val newPatients = Seq(
      NewPatientRecord("NEW-P01", 1.0, 92.0, 68.0, 22.0, 85.0, 23.4, 0.210, 24.0),
      NewPatientRecord("NEW-P02", 6.0, 178.0, 86.0, 35.0, 220.0, 36.8, 0.720, 49.0),
      NewPatientRecord("NEW-P03", 3.0, 134.0, 74.0, 28.0, 140.0, 31.2, 0.450, 37.0),
      NewPatientRecord("NEW-P04", 0.0, 104.0, 70.0, 24.0, 95.0, 25.1, 0.180, 22.0),
      NewPatientRecord("NEW-P05", 8.0, 191.0, 92.0, 0.0, 0.0, 39.5, 0.890, 54.0) // Includes 0s handled by pipeline Imputer
    )

    val predictions = DiabetesPipeline.predictNewPatients(spark, best.fittedPipeline, newPatients)
    predictions.show(truncate = false)

    trainDf.unpersist()
    testDf.unpersist()
    preparedDf.unpersist()
    rawDf.unpersist()
  }

  private def printBanner(title: String): Unit = {
    val line = "=" * 78
    println(s"\n$line\n$title\n$line")
  }

  private def printSection(title: String): Unit = {
    println(s"\n--- $title ${"-" * math.max(4, 74 - title.length)}")
  }
}
