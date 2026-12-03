package com.university.healthcare

import org.apache.spark.sql.SparkSession
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

class DiabetesPipelineSpec extends AnyFunSuite with BeforeAndAfterAll {

  private var spark: SparkSession = _
  private val csvPath = "data/diabetes.csv"

  override def beforeAll(): Unit = {
    spark = SparkSession
      .builder()
      .appName("DiabetesPipelineSpec")
      .master("local[2]")
      .config("spark.sql.shuffle.partitions", "2")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
  }

  override def afterAll(): Unit = {
    if (spark != null) {
      spark.stop()
    }
  }

  test("loadDataset reads 80 Pima-schema records and detects biological zero values") {
    val rawDf = DiabetesPipeline.loadDataset(spark, csvPath)
    assert(rawDf.count() == 80)

    val summary = DiabetesPipeline.summarizeMissingAndInvalid(rawDf).map {
      case (name, _, zeros) => name -> zeros
    }.toMap

    assert(summary("Insulin") > 0)
    assert(summary("SkinThickness") > 0)
    assert(summary("Glucose") > 0)
  }

  test("all three MLlib classification pipelines train, evaluate, and predict new patients") {
    val preparedDf = DiabetesPipeline.prepareForPipeline(DiabetesPipeline.loadDataset(spark, csvPath))
    val Array(trainDf, testDf) = preparedDf.randomSplit(Array(0.8, 0.2), seed = 42L)

    val evaluations = DiabetesPipeline.buildCandidatePipelines().map {
      case (name, pipeline) => DiabetesPipeline.trainAndEvaluate(name, pipeline, trainDf, testDf)
    }

    assert(evaluations.size == 3)
    assert(evaluations.forall(e => e.accuracy >= 0.0 && e.accuracy <= 1.0))
    assert(evaluations.forall(e => e.f1Score >= 0.0 && e.f1Score <= 1.0))

    val best = DiabetesPipeline.selectBestModel(evaluations)
    val samplePatients = Seq(
      NewPatientRecord("TEST-1", 1.0, 90.0, 68.0, 20.0, 80.0, 22.5, 0.2, 24.0),
      NewPatientRecord("TEST-2", 7.0, 185.0, 90.0, 35.0, 240.0, 38.0, 0.8, 52.0)
    )
    val preds = DiabetesPipeline.predictNewPatients(spark, best.fittedPipeline, samplePatients)
    assert(preds.count() == 2)
  }
}
