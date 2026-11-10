package org.research.carddamage.research

import org.json.JSONObject
import java.util.Arrays
import kotlin.math.sqrt

data class StageSummary(
    val mean: Double,
    val std: Double,
    val min: Double,
    val median: Double,
    val p95: Double,
    val max: Double
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("mean", mean)
        put("std", std)
        put("min", min)
        put("median", median)
        put("p95", p95)
        put("max", max)
    }

    companion object {
        fun compute(values: DoubleArray): StageSummary {
            if (values.isEmpty()) {
                return StageSummary(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            }
            val sorted = values.clone()
            Arrays.sort(sorted)
            val n = sorted.size
            val sum = sorted.sum()
            val mean = sum / n

            var varianceSum = 0.0
            for (v in sorted) {
                val diff = v - mean
                varianceSum += diff * diff
            }
            val std = if (n > 1) sqrt(varianceSum / (n - 1)) else 0.0
            val min = sorted[0]
            val max = sorted[n - 1]

            val median = if (n % 2 == 1) {
                sorted[n / 2]
            } else {
                (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
            }

            // 95th percentile
            val p95Index = ((n - 1) * 0.95).toInt()
            val p95 = sorted[p95Index]

            return StageSummary(mean, std, min, median, p95, max)
        }
    }
}

data class ThreadBenchmarkStats(
    val threads: Int,
    val modelLoadMs: Double,
    val coldStartMs: Double,
    val decodeStats: StageSummary,
    val preprocessStats: StageSummary,
    val inferenceStats: StageSummary,
    val postprocessStats: StageSummary,
    val totalStats: StageSummary,
    val batteryTempBeforeC: Float
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("threads", threads)
        put("model_load_ms", modelLoadMs)
        put("cold_start_ms", coldStartMs)
        put("battery_temp_before_c", batteryTempBeforeC.toDouble())
        put("decode", decodeStats.toJson())
        put("preprocess", preprocessStats.toJson())
        put("inference", inferenceStats.toJson())
        put("postprocess", postprocessStats.toJson())
        put("total", totalStats.toJson())
    }
}
