package org.research.carddamage.research

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.delay
import org.json.JSONArray
import org.json.JSONObject
import org.research.carddamage.detector.DamageDetector
import java.io.File
import java.util.Arrays

data class BenchmarkImageItem(
    val uri: Uri,
    val imageId: String
)

data class BenchmarkConfig(
    val imageSetName: String = "dataset",
    val threadSweep: List<Int> = listOf(1, 2, 4, DeviceInfo.getCpuCoreCount()).distinct().sorted(),
    val warmupCount: Int = 10,
    val repeatsCount: Int = 100,
    val pauseBetweenConfigsMs: Long = 30000L,
    val loggingFloor: Float = 0.01f,
    val nmsIou: Float = 0.45f
)

data class SustainedConfig(
    val threads: Int = 4,
    val maxCount: Int = 300,
    val maxDurationSeconds: Int = 300, // 5 min
    val loggingFloor: Float = 0.01f,
    val nmsIou: Float = 0.45f
)

class BenchmarkRunner(
    private val context: Context,
    private val detector: DamageDetector
) {
    /**
     * Executes the thread-sweep latency benchmark.
     */
    suspend fun runLatencySweep(
        images: List<BenchmarkImageItem>,
        config: BenchmarkConfig,
        session: RunSession,
        onProgress: (status: String, thread: Int, iter: Int, totalIters: Int) -> Unit,
        isCancelled: () -> Boolean
    ): List<ThreadBenchmarkStats> {
        require(images.isNotEmpty()) { "Cannot run benchmark without images" }

        val cr = context.contentResolver
        val threadStatsList = mutableListOf<ThreadBenchmarkStats>()

        // Memory checkpoint: before model load
        val memBeforeLoad = Sensors.sampleMemory(context)
        val batteryStart = Sensors.sampleBattery(context)
        val thermalStart = Sensors.sampleThermalStatus(context)

        session.writeDeviceJson(detector)

        for ((configIdx, threads) in config.threadSweep.withIndex()) {
            if (isCancelled()) break

            // If not first config, pause between configs to let device cool down
            if (configIdx > 0 && config.pauseBetweenConfigsMs > 0) {
                val pauseStart = System.currentTimeMillis()
                while (System.currentTimeMillis() - pauseStart < config.pauseBetweenConfigsMs) {
                    if (isCancelled()) break
                    val remainingS = ((config.pauseBetweenConfigsMs - (System.currentTimeMillis() - pauseStart)) / 1000).toInt()
                    onProgress("Cooling down before $threads threads (${remainingS}s)...", threads, 0, config.repeatsCount)
                    delay(1000)
                }
            }
            if (isCancelled()) break

            val batteryBeforeConfig = Sensors.sampleBattery(context)

            // 1. Model load
            val loadMs = detector.load(threads)

            // 2. Cold start (first inference separately)
            val firstImg = images[0]
            onProgress("Running cold start ($threads threads)...", threads, 0, config.repeatsCount)
            val coldResult = detector.runPipeline(
                cr, firstImg.uri, firstImg.imageId,
                keepBitmap = false,
                loggingFloor = config.loggingFloor,
                nmsIou = config.nmsIou
            )
            val coldStartMs = coldResult.timings.totalMs
            session.appendTiming(firstImg.imageId, 0, "cold", threads, DamageDetector.DELEGATE, coldResult.timings)
            session.appendDetections(firstImg.imageId, coldResult.origW, coldResult.origH, coldResult.detections, config.nmsIou, config.loggingFloor)

            // 3. Warmup iterations (not counted in benchmark stats)
            for (w in 1..config.warmupCount) {
                if (isCancelled()) break
                val img = images[w % images.size]
                onProgress("Warming up ($w/${config.warmupCount})...", threads, w, config.repeatsCount)
                val wResult = detector.runPipeline(
                    cr, img.uri, img.imageId,
                    keepBitmap = false,
                    loggingFloor = config.loggingFloor,
                    nmsIou = config.nmsIou
                )
                session.appendTiming(img.imageId, w, "warmup", threads, DamageDetector.DELEGATE, wResult.timings)
            }

            // 4. Repeats iterations (measured)
            val decodeArr = DoubleArray(config.repeatsCount)
            val prepArr = DoubleArray(config.repeatsCount)
            val inferArr = DoubleArray(config.repeatsCount)
            val postArr = DoubleArray(config.repeatsCount)
            val totalArr = DoubleArray(config.repeatsCount)

            for (r in 1..config.repeatsCount) {
                if (isCancelled()) break
                val img = images[(r - 1) % images.size]
                val res = detector.runPipeline(
                    cr, img.uri, img.imageId,
                    keepBitmap = false,
                    loggingFloor = config.loggingFloor,
                    nmsIou = config.nmsIou
                )
                val idx = r - 1
                decodeArr[idx] = res.timings.decodeMs
                prepArr[idx] = res.timings.preprocessMs
                inferArr[idx] = res.timings.inferenceMs
                postArr[idx] = res.timings.postprocessMs
                totalArr[idx] = res.timings.totalMs

                session.appendTiming(img.imageId, r, "measure", threads, DamageDetector.DELEGATE, res.timings)
                session.appendDetections(img.imageId, res.origW, res.origH, res.detections, config.nmsIou, config.loggingFloor)

                onProgress("Benchmarking ($threads threads)...", threads, r, config.repeatsCount)
            }

            val threadStats = ThreadBenchmarkStats(
                threads = threads,
                modelLoadMs = loadMs,
                coldStartMs = coldStartMs,
                decodeStats = StageSummary.compute(decodeArr),
                preprocessStats = StageSummary.compute(prepArr),
                inferenceStats = StageSummary.compute(inferArr),
                postprocessStats = StageSummary.compute(postArr),
                totalStats = StageSummary.compute(totalArr),
                batteryTempBeforeC = batteryBeforeConfig.tempC
            )
            threadStatsList.add(threadStats)
        }

        val memEnd = Sensors.sampleMemory(context)
        val batteryEnd = Sensors.sampleBattery(context)
        val thermalEnd = Sensors.sampleThermalStatus(context)

        // Write run_summary.json
        val summary = JSONObject().apply {
            put("run_id", session.runId)
            put("timestamp", CsvUtils.isoTimestamp())
            put("image_set_name", config.imageSetName)
            put("num_images", images.size)
            put("warmup_count", config.warmupCount)
            put("repeats_count", config.repeatsCount)
            put("logging_floor", config.loggingFloor.toDouble())
            put("nms_iou", config.nmsIou.toDouble())

            val statsArr = JSONArray()
            for (st in threadStatsList) statsArr.put(st.toJson())
            put("thread_sweep_results", statsArr)

            put("memory_checkpoints", JSONObject().apply {
                put("before_load_pss_mb", memBeforeLoad.pssMb)
                put("before_load_native_bytes", memBeforeLoad.nativeHeapAllocatedBytes)
                put("end_pss_mb", memEnd.pssMb)
                put("end_native_bytes", memEnd.nativeHeapAllocatedBytes)
            })

            put("battery_start", JSONObject().apply {
                put("temp_c", batteryStart.tempC.toDouble())
                put("level_pct", batteryStart.levelPct.toDouble())
                put("charging", batteryStart.charging)
            })
            put("battery_end", JSONObject().apply {
                put("temp_c", batteryEnd.tempC.toDouble())
                put("level_pct", batteryEnd.levelPct.toDouble())
                put("charging", batteryEnd.charging)
            })

            put("thermal_start", Sensors.thermalStatusToString(thermalStart))
            put("thermal_end", Sensors.thermalStatusToString(thermalEnd))
        }

        session.writeRunSummary(summary)

        // Also write Part 6 latency.json
        val devInfo = DeviceInfo.collect(context, detector)
        val latencyJson = JSONObject().apply {
            put("device", JSONObject().apply {
                put("model", devInfo.optString("model", ""))
                put("soc", devInfo.opt("soc_model") ?: JSONObject.NULL)
                put("ram_gb", Math.round(devInfo.optLong("total_ram_mb", 0L) / 1024.0 * 10.0) / 10.0)
                put("os", "Android ${devInfo.optString("android_release", "")} (SDK ${devInfo.optInt("android_sdk", 0)})")
                put("app_build", if (org.research.carddamage.BuildConfig.DEBUG) "debug" else "release")
            })
            put("model_file", detector.config.modelFile)
            put("input_size", detector.config.inputSize)
            put("quantize", JSONObject.NULL)
            put("runs", config.repeatsCount)
            put("warmup_runs", config.warmupCount)

            val resArr = JSONArray()
            for (st in threadStatsList) {
                resArr.put(JSONObject().apply {
                    put("delegate", "CPU")
                    put("threads", st.threads)
                    put("preprocess_ms", JSONObject().apply {
                        put("median", st.preprocessStats.median)
                        put("p95", st.preprocessStats.p95)
                    })
                    put("inference_ms", JSONObject().apply {
                        put("median", st.inferenceStats.median)
                        put("p95", st.inferenceStats.p95)
                    })
                    put("postprocess_ms", JSONObject().apply {
                        put("median", st.postprocessStats.median)
                        put("p95", st.postprocessStats.p95)
                    })
                    put("end_to_end_ms", JSONObject().apply {
                        put("median", st.totalStats.median)
                        put("p95", st.totalStats.p95)
                        put("mean", st.totalStats.mean)
                        put("min", st.totalStats.min)
                        put("max", st.totalStats.max)
                    })
                    put("fps_from_median", if (st.totalStats.median > 0) 1000.0 / st.totalStats.median else 0.0)
                })
            }
            put("results", resArr)
            put("notes", "Measured with XNNPACK CPU delegate. end_to_end_ms includes image decode.")
        }
        session.writeLatencyJson(latencyJson)

        return threadStatsList
    }

    /**
     * Executes the sustained load and thermal test (Section 8.3).
     */
    suspend fun runSustainedLoad(
        images: List<BenchmarkImageItem>,
        config: SustainedConfig,
        session: RunSession,
        onProgress: (iter: Int, maxIter: Int, medianMs: Double, tempC: Float) -> Unit,
        isCancelled: () -> Boolean
    ) {
        require(images.isNotEmpty()) { "Cannot run sustained test without images" }

        detector.ensureLoaded(config.threads)
        session.writeDeviceJson(detector)

        val cr = context.contentResolver
        val startTime = System.currentTimeMillis()
        val maxDurationMs = config.maxDurationSeconds * 1000L

        val recentTen = DoubleArray(10)
        var recentCount = 0
        var iter = 0

        while (iter < config.maxCount && (System.currentTimeMillis() - startTime) < maxDurationMs) {
            if (isCancelled()) break
            iter++
            val img = images[(iter - 1) % images.size]

            val res = detector.runPipeline(
                cr, img.uri, img.imageId,
                keepBitmap = false,
                loggingFloor = config.loggingFloor,
                nmsIou = config.nmsIou
            )

            recentTen[(iter - 1) % 10] = res.timings.totalMs
            recentCount++

            // Every 10 iterations, sample sensors and append to sustained.csv
            if (iter % 10 == 0 || iter == config.maxCount) {
                val windowSize = if (recentCount >= 10) 10 else recentCount
                val windowCopy = recentTen.copyOf(windowSize)
                Arrays.sort(windowCopy)
                val medianLatency = if (windowSize % 2 == 1) {
                    windowCopy[windowSize / 2]
                } else {
                    (windowCopy[windowSize / 2 - 1] + windowCopy[windowSize / 2]) / 2.0
                }

                val elapsedS = (System.currentTimeMillis() - startTime) / 1000.0
                val bat = Sensors.sampleBattery(context)
                val mem = Sensors.sampleMemory(context)
                val thermal = Sensors.sampleThermalStatus(context)

                session.appendSustained(
                    elapsedS = elapsedS,
                    iter = iter,
                    medianLatencyMsLast10 = medianLatency,
                    batteryTempC = bat.tempC,
                    batteryLevelPct = bat.levelPct,
                    charging = bat.charging,
                    thermalStatus = Sensors.thermalStatusToString(thermal),
                    pssMb = mem.pssMb
                )

                onProgress(iter, config.maxCount, medianLatency, bat.tempC)
            }
        }
    }
}
