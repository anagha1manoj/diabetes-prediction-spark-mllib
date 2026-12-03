package com.university.healthcare

import org.apache.spark.ml.classification.{
  DecisionTreeClassifier,
  LogisticRegression,
  RandomForestClassifier
}
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}
import org.apache.spark.ml.feature.{Imputer, StandardScaler, VectorAssembler}
import org.apache.spark.ml.{Pipeline, PipelineModel, PipelineStage}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.sql.{DataFrame, SparkSession}

case class ModelEvaluation(
    modelName: String,
    accuracy: Double,
    precision: Double,
    recall: Double,
    f1Score: Double,
    rocAuc: Double,
    fittedPipeline: PipelineModel
)

case class NewPatientRecord(
    patientId: String,
    Pregnancies: Double,
    Glucose: Double,
    BloodPressure: Double,
    SkinThickness: Double,
    Insulin: Double,
    BMI: Double,
    DiabetesPedigreeFunction: Double,
    Age: Double
)

/**
 * Reusable Spark MLlib preprocessing, pipeline assembly, training, and evaluation logic.
 */
object DiabetesPipeline {

  val FeatureColumns: Array[String] = Array(
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
  )

  /** Clinical columns where 0 represents a biologically impossible / missing measurement. */
  val ZeroAsMissingColumns: Array[String] = Array(
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
  )

  val DiabetesSchema: StructType = StructType(
    Seq(
      StructField("Pregnancies", DoubleType, nullable = true),
      StructField("Glucose", DoubleType, nullable = true),
      StructField("BloodPressure", DoubleType, nullable = true),
      StructField("SkinThickness", DoubleType, nullable = true),
      StructField("Insulin", DoubleType, nullable = true),
      StructField("BMI", DoubleType, nullable = true),
      StructField("DiabetesPedigreeFunction", DoubleType, nullable = true),
      StructField("Age", DoubleType, nullable = true),
      StructField("Outcome", DoubleType, nullable = true)
    )
  )

  /** Loads the Pima Indians Diabetes CSV into a typed Spark DataFrame. */
  def loadDataset(spark: SparkSession, csvPath: String): DataFrame =
    spark.read
      .option("header", "true")
      .option("mode", "PERMISSIVE")
      .schema(DiabetesSchema)
      .csv(csvPath)

  /** Summarizes nulls and biologically invalid zero counts across columns. */
  def summarizeMissingAndInvalid(df: DataFrame): Seq[(String, Long, Long)] =
    df.columns.toSeq.map { colName =>
      val nullCount = df.filter(col(colName).isNull || isnan(col(colName))).count()
      val zeroInvalidCount =
        if (ZeroAsMissingColumns.contains(colName)) df.filter(col(colName) === 0.0).count()
        else 0L
      (colName, nullCount, zeroInvalidCount)
    }

  /**
   * Task 3: Converts invalid clinical zeros to null so Spark MLlib's Imputer can fill them
   * inside the training pipeline, and casts Outcome to MLlib's standard "label" column.
   */
  def prepareForPipeline(rawDf: DataFrame): DataFrame = {
    val withNulls = ZeroAsMissingColumns.foldLeft(rawDf) { (accDf, colName) =>
      accDf.withColumn(colName, when(col(colName) <= 0.0, lit(null).cast(DoubleType)).otherwise(col(colName)))
    }
    if (withNulls.columns.contains("Outcome")) {
      withNulls
        .filter(col("Outcome").isNotNull)
        .withColumnRenamed("Outcome", "label")
    } else {
      withNulls
    }
  }

  /**
   * Task 4: Builds shared preprocessing stages:
   *  1) Imputer (median strategy across clinical columns)
   *  2) VectorAssembler (8 features -> rawFeatures)
   *  3) StandardScaler (zero mean, unit variance -> features)
   */
  def buildPreprocessingStages(): Array[PipelineStage] = {
    val imputedFeatureCols = FeatureColumns.map(c => s"${c}_imputed")

    val imputer = new Imputer()
      .setInputCols(FeatureColumns)
      .setOutputCols(imputedFeatureCols)
      .setStrategy("median")

    val assembler = new VectorAssembler()
      .setInputCols(imputedFeatureCols)
      .setOutputCol("rawFeatures")
      .setHandleInvalid("skip")

    val scaler = new StandardScaler()
      .setInputCol("rawFeatures")
      .setOutputCol("features")
      .setWithMean(true)
      .setWithStd(true)

    Array(imputer, assembler, scaler)
  }

  /** Task 5: Returns the three required classification algorithms wrapped in full Pipelines. */
  def buildCandidatePipelines(): Seq[(String, Pipeline)] = {
    val baseStages = buildPreprocessingStages()

    val lr = new LogisticRegression()
      .setLabelCol("label")
      .setFeaturesCol("features")
      .setMaxIter(100)
      .setRegParam(0.01)

    val dt = new DecisionTreeClassifier()
      .setLabelCol("label")
      .setFeaturesCol("features")
      .setMaxDepth(5)
      .setSeed(42L)

    val rf = new RandomForestClassifier()
      .setLabelCol("label")
      .setFeaturesCol("features")
      .setNumTrees(50)
      .setMaxDepth(5)
      .setSeed(42L)

    Seq(
      "Logistic Regression" -> new Pipeline().setStages(baseStages :+ lr),
      "Decision Tree" -> new Pipeline().setStages(baseStages :+ dt),
      "Random Forest" -> new Pipeline().setStages(baseStages :+ rf)
    )
  }

  /** Task 7 & 8: Fits a Pipeline on trainDf and computes Accuracy, Precision, Recall, F1, and ROC-AUC on testDf. */
  def trainAndEvaluate(
      modelName: String,
      pipeline: Pipeline,
      trainDf: DataFrame,
      testDf: DataFrame
  ): ModelEvaluation = {
    val fitted = pipeline.fit(trainDf)
    val predictions = fitted.transform(testDf).cache()

    val multiEval = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")

    val accuracy = multiEval.setMetricName("accuracy").evaluate(predictions)
    val precision = multiEval.setMetricName("weightedPrecision").evaluate(predictions)
    val recall = multiEval.setMetricName("weightedRecall").evaluate(predictions)
    val f1Score = multiEval.setMetricName("f1").evaluate(predictions)

    val binaryEval = new BinaryClassificationEvaluator()
      .setLabelCol("label")
      .setRawPredictionCol("rawPrediction")
      .setMetricName("areaUnderROC")
    val rocAuc = binaryEval.evaluate(predictions)

    predictions.unpersist()

    ModelEvaluation(
      modelName = modelName,
      accuracy = accuracy,
      precision = precision,
      recall = recall,
      f1Score = f1Score,
      rocAuc = rocAuc,
      fittedPipeline = fitted
    )
  }

  /** Task 9: Selects the best model by F1-score, breaking ties with Accuracy and ROC-AUC. */
  def selectBestModel(results: Seq[ModelEvaluation]): ModelEvaluation =
    results.maxBy(r => (r.f1Score, r.accuracy, r.rocAuc))

  /** Task 10: Predicts diabetes status for unseen patient records using the winning PipelineModel. */
  def predictNewPatients(
      spark: SparkSession,
      bestModel: PipelineModel,
      patients: Seq[NewPatientRecord]
  ): DataFrame = {
    import spark.implicits._
    val rawPatientsDf = patients.toDF()
    val preparedDf = prepareForPipeline(rawPatientsDf)
    val scoredDf = bestModel.transform(preparedDf)

    scoredDf
      .withColumn(
        "predicted_status",
        when(col("prediction") === 1.0, lit("Diabetic (High Risk)")).otherwise(lit("Non-Diabetic (Low Risk)"))
      )
      .select("patientId", "Glucose", "BMI", "Age", "prediction", "predicted_status", "probability")
  }
}
