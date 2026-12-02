package org.research.carddamage.detector

import android.content.ContentResolver
import android.graphics.Bitmap
import android.net.Uri
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.IOException
import java.nio.FloatBuffer
import kotlin.math.max

/** Pixel helpers that do not depend on Android or OpenCV. */
object PixelOps {
    /** EXIF orientations 5..8 swap width and height. */
    fun swapsAxes(orientation: Int): Boolean = orientation in 5..8

    /**
     * Applies an EXIF orientation (1..8) to an ARGB pixel array of size w*h so the result is upright.
     * dst must have w*h elements; its width is h for orientations 5..8, else w.
     */
    fun orient(src: IntArray, w: Int, h: Int, orientation: Int, dst: IntArray) {
        val outW = if (swapsAxes(orientation)) h else w
        for (sy in 0 until h) {
            val row = sy * w
            for (sx in 0 until w) {
                val dx: Int
                val dy: Int
                when (orientation) {
                    2 -> { dx = w - 1 - sx; dy = sy }
                    3 -> { dx = w - 1 - sx; dy = h - 1 - sy }
                    4 -> { dx = sx; dy = h - 1 - sy }
                    5 -> { dx = sy; dy = sx }
                    6 -> { dx = h - 1 - sy; dy = sx }
                    7 -> { dx = h - 1 - sy; dy = w - 1 - sx }
                    8 -> { dx = sy; dy = w - 1 - sx }
                    else -> { dx = sx; dy = sy }
                }
                dst[dy * outW + dx] = src[row + sx]
            }
        }
    }

    /** Largest power-of-two inSampleSize that keeps the longest side >= targetLongSide. */
    fun sampleSizeFor(width: Int, height: Int, targetLongSide: Int): Int {
        val longSide = max(width, height)
        var s = 1
        while (longSide / (s * 2) >= targetLongSide) s *= 2
        return s
    }

    /** Pack ARGB pixels as normalized RGB FLOAT32 values. */
    fun packRgb(pixels: IntArray, size: Int, nchw: Boolean, out: FloatBuffer) {
        val hw = size * size
        if (nchw) {
            val g0 = hw
            val b0 = 2 * hw
            for (i in 0 until hw) {
                val p = pixels[i]
                out.put(i, ((p shr 16) and 0xFF) / 255f)
                out.put(g0 + i, ((p shr 8) and 0xFF) / 255f)
                out.put(b0 + i, (p and 0xFF) / 255f)
            }
        } else {
            for (i in 0 until hw) {
                val p = pixels[i]
                val offset = i * 3
                out.put(offset, ((p shr 16) and 0xFF) / 255f)
                out.put(offset + 1, ((p shr 8) and 0xFF) / 255f)
                out.put(offset + 2, (p and 0xFF) / 255f)
            }
        }
    }

    /** Pack interleaved RGB bytes into a normalized FLOAT32 model buffer. */
    fun packRgbBytes(rgb: ByteArray, size: Int, nchw: Boolean, out: FloatBuffer) {
        val hw = size * size
        if (nchw) {
            val g0 = hw
            val b0 = 2 * hw
            for (i in 0 until hw) {
                val pixel = i * 3
                out.put(i, (rgb[pixel].toInt() and 0xFF) / 255f)
                out.put(g0 + i, (rgb[pixel + 1].toInt() and 0xFF) / 255f)
                out.put(b0 + i, (rgb[pixel + 2].toInt() and 0xFF) / 255f)
            }
        } else {
            for (i in 0 until hw) {
                val pixel = i * 3
                out.put(pixel, (rgb[pixel].toInt() and 0xFF) / 255f)
                out.put(pixel + 1, (rgb[pixel + 1].toInt() and 0xFF) / 255f)
                out.put(pixel + 2, (rgb[pixel + 2].toInt() and 0xFF) / 255f)
            }
        }
    }
}

class DecodedImage(
    val bitmap: Bitmap?,
    /** Full-resolution, upright RGB image used for inference; caller releases it after resize. */
    val rgb: Mat,
    val origW: Int,
    val origH: Int,
)

class ImageDecodeException(msg: String, cause: Throwable? = null) : Exception(msg, cause)

/** OpenCV decode and INTER_LINEAR letterbox, matching reference_decoder.py. */
class Preprocessor(private val size: Int, padValue: Int, private val decodeTargetLongSide: Int) {
    private val pad = Scalar(padValue.toDouble(), padValue.toDouble(), padValue.toDouble())
    private val letterboxCanvas = Mat(size, size, CvType.CV_8UC3, pad)
    private val canvasBytes = ByteArray(size * size * 3)

    /** OpenCV imdecode matches cv2.imread color decode and applies EXIF orientation by default. */
    fun decode(cr: ContentResolver, uri: Uri, keepBitmap: Boolean): DecodedImage {
        val encodedBytes = try {
            val stream = cr.openInputStream(uri) ?: throw ImageDecodeException("Cannot open image")
            stream.use { it.readBytes() }
        } catch (e: ImageDecodeException) {
            throw e
        } catch (e: IOException) {
            throw ImageDecodeException("Cannot read image: ${e.message}", e)
        } catch (e: SecurityException) {
            throw ImageDecodeException("No permission to read image", e)
        } catch (e: OutOfMemoryError) {
            throw ImageDecodeException("Image file is too large to read", e)
        }
        if (encodedBytes.isEmpty()) throw ImageDecodeException("Image file is empty")

        val encoded = Mat(1, encodedBytes.size, CvType.CV_8UC1)
        var bgr: Mat? = null
        var rgb: Mat? = null
        try {
            encoded.put(0, 0, encodedBytes)
            val decodedBgr = Imgcodecs.imdecode(encoded, Imgcodecs.IMREAD_COLOR)
            bgr = decodedBgr
            if (decodedBgr.empty()) throw ImageDecodeException("File is not a decodable image")

            val decodedRgb = Mat()
            rgb = decodedRgb
            Imgproc.cvtColor(decodedBgr, decodedRgb, Imgproc.COLOR_BGR2RGB)
            val width = decodedRgb.cols()
            val height = decodedRgb.rows()
            if (width <= 0 || height <= 0) throw ImageDecodeException("Decoded image has invalid dimensions")

            val bitmap = if (keepBitmap) createPreviewBitmap(decodedRgb) else null
            rgb = null // ownership is transferred to DecodedImage
            return DecodedImage(bitmap, decodedRgb, width, height)
        } catch (e: ImageDecodeException) {
            throw e
        } catch (e: OutOfMemoryError) {
            throw ImageDecodeException("Image is too large to decode", e)
        } catch (e: Exception) {
            throw ImageDecodeException("Could not decode image: ${e.message}", e)
        } finally {
            encoded.release()
            bgr?.release()
            rgb?.release()
        }
    }

    /** Letterboxes a full-resolution RGB Mat with OpenCV's INTER_LINEAR implementation. */
    fun letterboxAndPack(srcRgb: Mat, out: FloatBuffer, nchw: Boolean): Letterbox {
        val lb = Letterbox.compute(srcRgb.cols(), srcRgb.rows(), size)
        val resized = Mat()
        var roi: Mat? = null
        try {
            Imgproc.resize(
                srcRgb,
                resized,
                Size(lb.newW.toDouble(), lb.newH.toDouble()),
                0.0,
                0.0,
                Imgproc.INTER_LINEAR,
            )
            letterboxCanvas.setTo(pad)
            roi = letterboxCanvas.submat(Rect(lb.padX, lb.padY, lb.newW, lb.newH))
            resized.copyTo(roi)
            val read = letterboxCanvas.get(0, 0, canvasBytes)
            if (read != canvasBytes.size) throw ImageDecodeException("Could not read letterbox pixels")
            PixelOps.packRgbBytes(canvasBytes, size, nchw, out)
            return lb
        } finally {
            roi?.release()
            resized.release()
        }
    }

    private fun createPreviewBitmap(rgb: Mat): Bitmap {
        val longest = max(rgb.cols(), rgb.rows())
        var preview: Mat? = null
        val displayMat = if (longest > decodeTargetLongSide) {
            val scale = decodeTargetLongSide.toDouble() / longest
            val width = Math.rint(rgb.cols() * scale).toInt().coerceAtLeast(1)
            val height = Math.rint(rgb.rows() * scale).toInt().coerceAtLeast(1)
            Mat().also {
                preview = it
                Imgproc.resize(rgb, it, Size(width.toDouble(), height.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            }
        } else {
            rgb
        }

        try {
            val width = displayMat.cols()
            val height = displayMat.rows()
            val bytes = ByteArray(width * height * 3)
            if (displayMat.get(0, 0, bytes) != bytes.size) {
                throw ImageDecodeException("Could not read preview pixels")
            }
            val pixels = IntArray(width * height)
            for (i in pixels.indices) {
                val offset = i * 3
                val r = bytes[offset].toInt() and 0xFF
                val g = bytes[offset + 1].toInt() and 0xFF
                val b = bytes[offset + 2].toInt() and 0xFF
                pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
            return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
        } finally {
            preview?.release()
        }
    }

    fun release() {
        letterboxCanvas.release()
    }
}
