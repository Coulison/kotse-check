package org.research.carddamage.detector

import android.content.ContentResolver
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest

class ModelContractException(msg: String) : Exception(msg)

/** Per-stage wall-clock times in milliseconds (System.nanoTime). */
class StageTimings(
    val decodeMs: Double,
    val preprocessMs: Double,
    val inferenceMs: Double,
    val postprocessMs: Double,
    val totalMs: Double,
)

class PipelineResult(
    val imageId: String,
    val origW: Int,
    val origH: Int,
    /** All post-NMS detections with confidence >= loggingFloor, sorted by confidence. */
    val detections: List<Detection>,
    val timings: StageTimings,
    /** EXIF-upright decoded bitmap (may be subsampled), only kept for display. */
    val bitmap: Bitmap?,
    val nmsIou: Float,
    val loggingFloor: Float,
)

/**
 * Owns one LiteRT Interpreter (CPU, XNNPACK) and the reused input/output buffers.
 * Not thread-safe: call only from the single inference dispatcher.
 */
class DamageDetector(private val context: Context, val config: ModelConfig) : Closeable {
    private var interpreter: Interpreter? = null
    private var modelBuffer: MappedByteBuffer? = null

    var threads = 0; private set
    var modelSha256: String? = null; private set
    var modelSizeBytes = -1L; private set
    var inputShape: IntArray? = null; private set
    var outputShape: IntArray? = null; private set
    var inputDtype: String? = null; private set
    var outputDtype: String? = null; private set
    var layoutNchw = true; private set
    /** null until the first inference has been seen. */
    var boxesNormalized: Boolean? = null; private set
    var maxBoxValueSeen: Float? = null; private set
    var inferencesSinceLoad = 0; private set
    var lastLoadMs = Double.NaN; private set

    private val size = config.inputSize
    private val outLen = (4 + config.numClasses) * config.numCandidates
    private val inputBuf: ByteBuffer =
        ByteBuffer.allocateDirect(4 * 3 * size * size).order(ByteOrder.nativeOrder())
    private val inputFloats: FloatBuffer = inputBuf.asFloatBuffer()
    private val outputBuf: ByteBuffer =
        ByteBuffer.allocateDirect(4 * outLen).order(ByteOrder.nativeOrder())
    private val outputFloatsView: FloatBuffer = outputBuf.asFloatBuffer()
    private val outFloats = FloatArray(outLen)
    private val pre = Preprocessor(size, config.padValue, config.decodeTargetLongSide)
    private val post = Postprocessor(
        config.numClasses, config.numCandidates, config.preNmsTopK, config.maxDetections
    )

    val isLoaded: Boolean get() = interpreter != null
    val layoutName: String get() = if (layoutNchw) "NCHW" else "NHWC"

    fun ensureLoaded(threads: Int) {
        if (interpreter == null || this.threads != threads) load(threads)
    }

    /** (Re)creates the interpreter. Returns model load time in ms (mmap + interpreter creation). */
    fun load(threads: Int): Double {
        closeInterpreter()
        val t0 = System.nanoTime()
        val buf = modelBuffer ?: mapModel().also { modelBuffer = it }
        val opts = Interpreter.Options().setNumThreads(threads).setUseXNNPACK(true)
        val itp = try {
            Interpreter(buf, opts)
        } catch (e: Exception) {
            throw ModelContractException("LiteRT could not load '${config.modelFile}': ${e.message}")
        }
        val t1 = System.nanoTime()
        try {
            verify(itp)
        } catch (e: ModelContractException) {
            itp.close()
            throw e
        }
        interpreter = itp
        this.threads = threads
        inferencesSinceLoad = 0
        lastLoadMs = (t1 - t0) / 1e6
        Log.i(TAG, "Model loaded: threads=$threads load_ms=$lastLoadMs input=${inputShape?.contentToString()} " +
                "$inputDtype output=${outputShape?.contentToString()} $outputDtype layout=$layoutName")
        return lastLoadMs
    }

    private fun mapModel(): MappedByteBuffer {
        val afd = try {
            context.assets.openFd(config.modelFile)
        } catch (e: IOException) {
            throw ModelContractException(
                "Model asset '${config.modelFile}' missing or compressed (openFd failed): ${e.message}"
            )
        }
        afd.use { fd ->
            FileInputStream(fd.fileDescriptor).use { fis ->
                modelSizeBytes = fd.declaredLength
                return fis.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }
    }

    private fun verify(itp: Interpreter) {
        if (itp.inputTensorCount != 1 || itp.outputTensorCount != 1) {
            throw ModelContractException(
                "Expected 1 input and 1 output tensor, found ${itp.inputTensorCount} and ${itp.outputTensorCount}"
            )
        }
        val inT = itp.getInputTensor(0)
        val outT = itp.getOutputTensor(0)
        val inShape = inT.shape()
        val outShape = outT.shape()
        inputShape = inShape
        outputShape = outShape
        inputDtype = inT.dataType().toString()
        outputDtype = outT.dataType().toString()
        val nhwc = intArrayOf(1, size, size, 3)
        layoutNchw = when {
            inShape.contentEquals(config.expectedInputShape) -> true
            inShape.contentEquals(nhwc) -> false
            else -> throw ModelContractException(
                "Input shape ${inShape.contentToString()} does not match expected " +
                        "${config.expectedInputShape.contentToString()} (or NHWC ${nhwc.contentToString()})"
            )
        }
        if (!outShape.contentEquals(config.expectedOutputShape)) {
            throw ModelContractException(
                "Output shape ${outShape.contentToString()} does not match expected " +
                        config.expectedOutputShape.contentToString()
            )
        }
        if (inT.dataType() != DataType.FLOAT32 || outT.dataType() != DataType.FLOAT32) {
            throw ModelContractException("Expected FLOAT32 tensors, found $inputDtype -> $outputDtype")
        }
        Log.i(TAG, "Input layout used: $layoutName")
    }

    /** SHA-256 of the mapped model file (computed once, outside any timed section). */
    fun computeSha256(): String {
        modelSha256?.let { return it }
        val buf = (modelBuffer ?: mapModel().also { modelBuffer = it }).duplicate()
        buf.rewind()
        val md = MessageDigest.getInstance("SHA-256")
        md.update(buf)
        val hex = md.digest().joinToString("") { "%02x".format(it) }
        modelSha256 = hex
        return hex
    }

    /**
     * Full pipeline: decode -> letterbox/pack -> invoke -> decode/NMS/un-letterbox.
     * Each stage is timed on its own; nothing is logged inside the timed sections.
     */
    fun runPipeline(
        cr: ContentResolver,
        uri: Uri,
        imageId: String,
        keepBitmap: Boolean,
        loggingFloor: Float,
        nmsIou: Float,
    ): PipelineResult {
        val itp = interpreter ?: throw IllegalStateException("Model not loaded")
        val t0 = System.nanoTime()
        val dec = pre.decode(cr, uri)
        val t1 = System.nanoTime()
        val lb = try {
            pre.letterboxAndPack(dec.bitmap, inputFloats, layoutNchw)
        } catch (e: Throwable) {
            dec.bitmap.recycle(); throw e
        }
        val t2 = System.nanoTime()
        inputBuf.rewind()
        outputBuf.rewind()
        itp.run(inputBuf, outputBuf)
        val t3 = System.nanoTime()
        val firstNormCheck = boxesNormalized == null
        val dets = decodeOutput(lb, dec.bitmap.width, dec.bitmap.height, dec.origW, dec.origH, loggingFloor, nmsIou)
        val t4 = System.nanoTime()
        inferencesSinceLoad++
        if (firstNormCheck) {
            Log.i(TAG, "Box coordinates: max(cx,cy,w,h)=$maxBoxValueSeen -> " +
                    if (boxesNormalized == true) "normalized (x${size})" else "pixels")
        }
        val timings = StageTimings(
            (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - t2) / 1e6, (t4 - t3) / 1e6, (t4 - t0) / 1e6
        )
        val bmp = if (keepBitmap) dec.bitmap else {
            dec.bitmap.recycle(); null
        }
        return PipelineResult(imageId, dec.origW, dec.origH, dets, timings, bmp, nmsIou, loggingFloor)
    }

    private fun decodeOutput(
        lb: Letterbox, srcW: Int, srcH: Int, origW: Int, origH: Int, floor: Float, iou: Float,
    ): List<Detection> {
        outputFloatsView.rewind()
        outputFloatsView.get(outFloats)
        if (boxesNormalized == null) {
            val m = post.maxBoxValue(outFloats)
            maxBoxValueSeen = m
            boxesNormalized = m <= config.boxNormalizedMaxThreshold
        }
        val scale = if (boxesNormalized == true) size.toFloat() else 1f
        val k = post.run(outFloats, floor, iou, scale)
        val names = config.classNames
        return List(k) { j ->
            val c = post.outCls[j]
            Detection(
                classId = c,
                className = names.getOrElse(c) { "class_$c" },
                confidence = post.outConf[j],
                x1 = Coords.modelToOriginal(post.outX1[j], lb.padX, lb.scale, srcW, origW),
                y1 = Coords.modelToOriginal(post.outY1[j], lb.padY, lb.scale, srcH, origH),
                x2 = Coords.modelToOriginal(post.outX2[j], lb.padX, lb.scale, srcW, origW),
                y2 = Coords.modelToOriginal(post.outY2[j], lb.padY, lb.scale, srcH, origH),
            )
        }
    }

    /** Feeds a raw input tensor (already in the interpreter's layout) and returns a copy of the output. */
    fun runRawTensor(input: ByteBuffer): FloatArray {
        val itp = interpreter ?: throw IllegalStateException("Model not loaded")
        input.rewind()
        outputBuf.rewind()
        itp.run(input, outputBuf)
        outputFloatsView.rewind()
        val copy = FloatArray(outLen)
        outputFloatsView.get(copy)
        if (boxesNormalized == null) {
            val m = post.maxBoxValue(copy)
            maxBoxValueSeen = m
            boxesNormalized = m <= config.boxNormalizedMaxThreshold
        }
        return copy
    }

    private fun closeInterpreter() {
        interpreter?.close()
        interpreter = null
    }

    override fun close() {
        closeInterpreter()
        pre.release()
        modelBuffer = null
    }

    companion object {
        const val TAG = "CarDD"
        const val DELEGATE = "cpu_xnnpack"
    }
}
