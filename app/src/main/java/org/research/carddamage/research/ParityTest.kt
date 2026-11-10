package org.research.carddamage.research

import android.content.Context
import org.json.JSONObject
import org.research.carddamage.detector.DamageDetector
import java.io.File
import java.io.FileInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

data class ParityResult(
    val hasReferenceFiles: Boolean,
    val passed: Boolean,
    val message: String,
    val maxAbsDiff: Float,
    val meanAbsDiff: Float,
    val countDiffAboveThreshold: Int,
    val thresholdUsed: Float,
    val passTolerance: Float,
    val totalElements: Int,
    val layoutUsed: String,
    val boxNormalizationDetected: Boolean?
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("has_reference_files", hasReferenceFiles)
        put("passed", passed)
        put("message", message)
        put("max_abs_diff", maxAbsDiff.toDouble())
        put("mean_abs_diff", meanAbsDiff.toDouble())
        put("count_diff_above_threshold", countDiffAboveThreshold)
        put("threshold_used", thresholdUsed.toDouble())
        put("pass_tolerance", passTolerance.toDouble())
        put("total_elements", totalElements)
        put("layout_used", layoutUsed)
        put("box_normalization_detected", boxNormalizationDetected ?: JSONObject.NULL)
    }
}

object ParityTest {

    fun run(context: Context, detector: DamageDetector, threads: Int = 4): ParityResult {
        detector.ensureLoaded(threads)

        // Check for parity files:
        // Priority 1: external files dir `parity/input.bin` and `parity/output_ref.bin` (for adb push)
        // Priority 2: assets `parity/input.bin` and `parity/output_ref.bin`
        val extDir = File(context.getExternalFilesDir(null), "parity")
        val extInput = File(extDir, "input.bin")
        val extRef = File(extDir, "output_ref.bin")

        val inStream: InputStream?
        val refStream: InputStream?

        if (extInput.exists() && extRef.exists()) {
            inStream = FileInputStream(extInput)
            refStream = FileInputStream(extRef)
        } else {
            inStream = try { context.assets.open("parity/input.bin") } catch (e: Exception) { null }
            refStream = try { context.assets.open("parity/output_ref.bin") } catch (e: Exception) { null }
        }

        if (inStream == null || refStream == null) {
            inStream?.close()
            refStream?.close()
            return ParityResult(
                hasReferenceFiles = false,
                passed = false,
                message = "Reference files missing. Push parity/input.bin and parity/output_ref.bin to: " +
                        extDir.absolutePath + " via adb push.",
                maxAbsDiff = 0f,
                meanAbsDiff = 0f,
                countDiffAboveThreshold = 0,
                thresholdUsed = detector.config.parityDiffThreshold,
                passTolerance = detector.config.parityPassMaxAbsDiff,
                totalElements = 0,
                layoutUsed = detector.layoutName,
                boxNormalizationDetected = detector.boxesNormalized
            )
        }

        val expectedInBytes = 4 * 3 * detector.config.inputSize * detector.config.inputSize
        val expectedOutBytes = 4 * (4 + detector.config.numClasses) * detector.config.numCandidates
        val totalElements = (4 + detector.config.numClasses) * detector.config.numCandidates

        val inputBytes = inStream.use { it.readBytes() }
        val refBytes = refStream.use { it.readBytes() }

        if (inputBytes.size != expectedInBytes || refBytes.size != expectedOutBytes) {
            return ParityResult(
                hasReferenceFiles = true,
                passed = false,
                message = "File size mismatch: input ${inputBytes.size} bytes (expected $expectedInBytes), " +
                        "ref ${refBytes.size} bytes (expected $expectedOutBytes)",
                maxAbsDiff = 0f,
                meanAbsDiff = 0f,
                countDiffAboveThreshold = 0,
                thresholdUsed = detector.config.parityDiffThreshold,
                passTolerance = detector.config.parityPassMaxAbsDiff,
                totalElements = totalElements,
                layoutUsed = detector.layoutName,
                boxNormalizationDetected = detector.boxesNormalized
            )
        }

        val inDirectBuf = ByteBuffer.allocateDirect(expectedInBytes).order(ByteOrder.nativeOrder())
        inDirectBuf.put(inputBytes)
        inDirectBuf.rewind()

        val actualOut = detector.runRawTensor(inDirectBuf)

        val refDirectBuf = ByteBuffer.wrap(refBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val refFloats = FloatArray(totalElements)
        refDirectBuf.get(refFloats)

        var maxDiff = 0f
        var sumDiff = 0.0
        var countAbove = 0
        val diffThreshold = detector.config.parityDiffThreshold

        for (i in 0 until totalElements) {
            val a = actualOut[i]
            val r = refFloats[i]
            val diff = abs(a - r)
            if (diff > maxDiff) maxDiff = diff
            sumDiff += diff
            if (diff > diffThreshold) countAbove++
        }

        val meanDiff = (sumDiff / totalElements).toFloat()
        val tolerance = detector.config.parityPassMaxAbsDiff
        val passed = maxDiff <= tolerance

        val msg = if (passed) {
            "PASS: maxDiff=%.6f <= tolerance=%.4f (meanDiff=%.6f, %d/%d > %.4f)".format(
                maxDiff, tolerance, meanDiff, countAbove, totalElements, diffThreshold
            )
        } else {
            "FAIL: maxDiff=%.6f > tolerance=%.4f (meanDiff=%.6f, %d/%d > %.4f)".format(
                maxDiff, tolerance, meanDiff, countAbove, totalElements, diffThreshold
            )
        }

        return ParityResult(
            hasReferenceFiles = true,
            passed = passed,
            message = msg,
            maxAbsDiff = maxDiff,
            meanAbsDiff = meanDiff,
            countDiffAboveThreshold = countAbove,
            thresholdUsed = diffThreshold,
            passTolerance = tolerance,
            totalElements = totalElements,
            layoutUsed = detector.layoutName,
            boxNormalizationDetected = detector.boxesNormalized
        )
    }
}
