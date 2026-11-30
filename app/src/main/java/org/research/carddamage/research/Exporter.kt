package org.research.carddamage.research

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import org.json.JSONObject
import org.research.carddamage.detector.DamageDetector
import org.research.carddamage.detector.Detection
import org.research.carddamage.detector.StageTimings
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.nio.charset.StandardCharsets
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID

object CsvUtils {
    fun escape(value: String): String {
        return if (value.contains(",") || value.contains("\"") || value.contains("\n") || value.contains("\r")) {
            "\"" + value.replace("\"", "\"\"") + "\""
        } else {
            value
        }
    }

    fun formatFloat(v: Float, decimals: Int = 4): String {
        return String.format(Locale.US, "%.${decimals}f", v)
    }

    fun formatDouble(v: Double, decimals: Int = 4): String {
        return String.format(Locale.US, "%.${decimals}f", v)
    }

    fun isoTimestamp(date: Date = Date()): String {
        val sdf = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
        sdf.timeZone = TimeZone.getTimeZone("UTC")
        return sdf.format(date)
    }
}

class RunSession(
    val context: Context,
    val runId: String,
    val imageSetName: String = "single_image"
) {
    val runDir: File = File(context.getExternalFilesDir(null), "runs/$runId").apply {
        mkdirs()
    }

    private val timingsFile = File(runDir, "timings.csv")
    private val detectionsFile = File(runDir, "detections.csv")
    private val sustainedFile = File(runDir, "sustained.csv")

    @Synchronized
    fun writeDeviceJson(detector: DamageDetector?): File {
        val obj = DeviceInfo.collect(context, detector)
        val file = File(runDir, "device.json")
        file.writeText(obj.toString(2), Charsets.UTF_8)
        return file
    }

    @Synchronized
    fun writeRunSummary(summary: JSONObject): File {
        val file = File(runDir, "run_summary.json")
        file.writeText(summary.toString(2), Charsets.UTF_8)
        return file
    }

    @Synchronized
    fun writeParityJson(parity: JSONObject): File {
        val file = File(runDir, "parity.json")
        file.writeText(parity.toString(2), Charsets.UTF_8)
        return file
    }

    @Synchronized
    fun writeLatencyJson(latency: JSONObject): File {
        val file = File(runDir, "latency.json")
        file.writeText(latency.toString(2), Charsets.UTF_8)
        return file
    }

    @Synchronized
    fun appendTiming(
        imageId: String,
        iter: Int,
        phase: String, // cold, warmup, measure
        threads: Int,
        delegate: String,
        timings: StageTimings
    ) {
        val needsHeader = !timingsFile.exists() || timingsFile.length() == 0L
        BufferedWriter(OutputStreamWriter(FileOutputStream(timingsFile, true), StandardCharsets.UTF_8)).use { w ->
            if (needsHeader) {
                w.write("run_id,image_id,iter,phase,threads,delegate,decode_ms,preprocess_ms,inference_ms,postprocess_ms,total_ms\n")
            }
            w.write(
                String.format(
                    Locale.US,
                    "%s,%s,%d,%s,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                    CsvUtils.escape(runId),
                    CsvUtils.escape(imageId),
                    iter,
                    CsvUtils.escape(phase),
                    threads,
                    CsvUtils.escape(delegate),
                    timings.decodeMs,
                    timings.preprocessMs,
                    timings.inferenceMs,
                    timings.postprocessMs,
                    timings.totalMs
                )
            )
        }
    }

    @Synchronized
    fun appendDetections(
        imageId: String,
        imgW: Int,
        imgH: Int,
        detections: List<Detection>,
        nmsIou: Float,
        loggingFloor: Float
    ) {
        val needsHeader = !detectionsFile.exists() || detectionsFile.length() == 0L
        BufferedWriter(OutputStreamWriter(FileOutputStream(detectionsFile, true), StandardCharsets.UTF_8)).use { w ->
            if (needsHeader) {
                w.write("run_id,image_id,img_w,img_h,det_idx,class_id,class_name,confidence,x1,y1,x2,y2,nms_iou,logging_floor\n")
            }
            for ((idx, det) in detections.withIndex()) {
                w.write(
                    String.format(
                        Locale.US,
                        "%s,%s,%d,%d,%d,%d,%s,%.4f,%.2f,%.2f,%.2f,%.2f,%.4f,%.4f\n",
                        CsvUtils.escape(runId),
                        CsvUtils.escape(imageId),
                        imgW,
                        imgH,
                        idx,
                        det.classId,
                        CsvUtils.escape(det.className),
                        det.confidence,
                        det.x1,
                        det.y1,
                        det.x2,
                        det.y2,
                        nmsIou,
                        loggingFloor
                    )
                )
            }
        }
    }

    @Synchronized
    fun appendSustained(
        elapsedS: Double,
        iter: Int,
        medianLatencyMsLast10: Double,
        batteryTempC: Float,
        batteryLevelPct: Float,
        charging: Boolean,
        thermalStatus: String,
        pssMb: Double
    ) {
        val needsHeader = !sustainedFile.exists() || sustainedFile.length() == 0L
        BufferedWriter(OutputStreamWriter(FileOutputStream(sustainedFile, true), StandardCharsets.UTF_8)).use { w ->
            if (needsHeader) {
                w.write("run_id,elapsed_s,iter,median_latency_ms_last10,battery_temp_c,battery_level_pct,charging,thermal_status,pss_mb\n")
            }
            w.write(
                String.format(
                    Locale.US,
                    "%s,%.2f,%d,%.4f,%.2f,%.2f,%b,%s,%.2f\n",
                    CsvUtils.escape(runId),
                    elapsedS,
                    iter,
                    medianLatencyMsLast10,
                    batteryTempC,
                    batteryLevelPct,
                    charging,
                    CsvUtils.escape(thermalStatus),
                    pssMb
                )
            )
        }
    }

    /**
     * Copies all files in runDir to a user-selected tree Uri via SAF DocumentFile.
     */
    fun exportToDocumentTree(treeUri: Uri): Int {
        val targetDir = DocumentFile.fromTreeUri(context, treeUri)
            ?: throw IllegalStateException("Cannot access target directory")
        val destFolder = targetDir.createDirectory("run_$runId")
            ?: throw IllegalStateException("Cannot create run subfolder in target")

        var copied = 0
        val files = runDir.listFiles() ?: emptyArray()
        for (f in files) {
            if (f.isFile) {
                val destFile = destFolder.createFile("text/plain", f.name)
                    ?: continue
                context.contentResolver.openOutputStream(destFile.uri)?.use { out ->
                    f.inputStream().use { input ->
                        input.copyTo(out)
                    }
                }
                copied++
            }
        }
        return copied
    }

    companion object {
        fun createRunId(): String {
            val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val suffix = UUID.randomUUID().toString().substring(0, 6)
            return "${ts}_$suffix"
        }
    }
}
