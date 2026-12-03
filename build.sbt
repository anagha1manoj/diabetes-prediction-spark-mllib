name := "DiabetesPredictionSparkMLlib"

version := "1.0.0"

scalaVersion := "2.12.18"

val sparkVersion = "3.5.3"

libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % sparkVersion,
  "org.apache.spark" %% "spark-sql" % sparkVersion,
  "org.apache.spark" %% "spark-mllib" % sparkVersion,
  "org.scalatest" %% "scalatest" % "3.2.19" % Test
)

run / fork := true
Test / fork := true

// Dynamically add --add-opens on Java 17+ so Spark 3.5 works seamlessly on JDK 17/21
val javaMajorVersion: Int = {
  val v = System.getProperty("java.version")
  if (v.startsWith("1.")) v.split("\\.")(1).toInt
  else v.split("[.\\-+]")(0).toInt
}

val sparkJava17Opens: Seq[String] =
  if (javaMajorVersion >= 17) {
    Seq(
      "--add-opens=java.base/java.lang=ALL-UNNAMED",
      "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",
      "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
      "--add-opens=java.base/java.io=ALL-UNNAMED",
      "--add-opens=java.base/java.net=ALL-UNNAMED",
      "--add-opens=java.base/java.nio=ALL-UNNAMED",
      "--add-opens=java.base/java.util=ALL-UNNAMED",
      "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED",
      "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED",
      "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
      "--add-opens=java.base/sun.nio.cs=ALL-UNNAMED",
      "--add-opens=java.base/sun.security.action=ALL-UNNAMED",
      "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED",
      "--add-opens=java.security.jgss/sun.security.krb5=ALL-UNNAMED"
    )
  } else Seq.empty

run / javaOptions ++= sparkJava17Opens
Test / javaOptions ++= sparkJava17Opens
