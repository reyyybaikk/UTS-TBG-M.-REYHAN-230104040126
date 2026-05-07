from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, avg, hour, window
import os

# ==============================
# ABSOLUTE PATH
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "visitor_tracking")

VISITOR_TOTAL_PATH = os.path.join(BASE_DIR, "output", "visitor_total")
VISITOR_TIME_PATH = os.path.join(BASE_DIR, "output", "visitor_time")
ML_VISITOR_PATH = os.path.join(BASE_DIR, "output", "ml_visitor")

# ==============================
# SPARK SESSION
# ==============================
spark = SparkSession.builder \
    .appName("UTS Smart Retail Spark Processing") \
    .getOrCreate()

# ==============================
# READ RAW DATA
# ==============================
df = spark.read.parquet(RAW_PATH)

print("===================================")
print("RAW DATA")
print("===================================")
df.show(10, truncate=False)
df.printSchema()

# ==============================
# 1. TOTAL PENGUNJUNG TIAP ZONA
# ==============================
visitor_total = df.groupBy("zone") \
    .agg(spark_sum("visitor_count").alias("total_visitor")) \
    .orderBy(col("total_visitor").desc())

visitor_total.write.mode("overwrite").parquet(VISITOR_TOTAL_PATH)

print("===================================")
print("TOTAL PENGUNJUNG TIAP ZONA")
print("===================================")
visitor_total.show(truncate=False)

# ==============================
# 2. TREN PENGUNJUNG TIAP 15 MENIT
# ==============================
visitor_time = df.groupBy(
        window(col("timestamp"), "15 minutes"),
        col("zone")
    ) \
    .agg(spark_sum("visitor_count").alias("visitor_count")) \
    .select(
        col("window.start").alias("time_window"),
        col("zone"),
        col("visitor_count")
    ) \
    .orderBy("time_window", "zone")

visitor_time.write.mode("overwrite").parquet(VISITOR_TIME_PATH)

print("===================================")
print("TREN PENGUNJUNG TIAP 15 MENIT")
print("===================================")
visitor_time.show(20, truncate=False)

# ==============================
# 3. DATASET AI BERDASARKAN HOUR
# ==============================
ml_visitor = df.withColumn("hour", hour(col("timestamp"))) \
    .groupBy("hour") \
    .agg(avg("visitor_count").alias("visitor_count")) \
    .orderBy("hour")

ml_visitor.write.mode("overwrite").parquet(ML_VISITOR_PATH)

print("===================================")
print("DATASET AI BERDASARKAN JAM")
print("===================================")
ml_visitor.show(truncate=False)

spark.stop()