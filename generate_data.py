from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, TimestampType, StringType, IntegerType
from datetime import datetime, timedelta
import random
import os

# ==============================
# ABSOLUTE PATH
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "visitor_tracking")

# ==============================
# SPARK SESSION
# ==============================
spark = SparkSession.builder \
    .appName("UTS Smart Retail Visitor Data Generator") \
    .getOrCreate()

# ==============================
# GENERATE DATA
# ==============================
zones = ["FoodCourt", "FashionArea", "Cinema"]

start_time = datetime(2026, 5, 7, 8, 0, 0)
data = []

# 180 menit, setiap menit dibuat data untuk 3 zona
for i in range(180):
    current_time = start_time + timedelta(minutes=i)

    for zone in zones:
        visitor_count = random.randint(10, 500)

        data.append((
            current_time,
            zone,
            visitor_count
        ))

# ==============================
# SCHEMA
# ==============================
schema = StructType([
    StructField("timestamp", TimestampType(), True),
    StructField("zone", StringType(), True),
    StructField("visitor_count", IntegerType(), True)
])

df = spark.createDataFrame(data, schema)

# ==============================
# SAVE TO PARQUET
# ==============================
df.write.mode("overwrite").parquet(RAW_PATH)

print("===================================")
print("DATA VISITOR BERHASIL DIBUAT")
print("Lokasi:", RAW_PATH)
print("Jumlah data:", df.count())
print("===================================")

df.show(10, truncate=False)

spark.stop()