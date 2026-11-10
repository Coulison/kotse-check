package org.research.carddamage.detector

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import java.io.IOException
import java.nio.FloatBuffer
import kotlin.math.max

/** Pure pixel operations (no Android types), unit-tested on the JVM. */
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
                    2 -> { dx = w - 1 - sx; dy = sy }               // flip horizontal
                    3 -> { dx = w - 1 - sx; dy = h - 1 - sy }       // rotate 180
                    4 -> { dx = sx; dy = h - 1 - sy }               // flip vertical
                    5 -> { dx = sy; dy = sx }                       // transpose
                    6 -> { dx = h - 1 - sy; dy = sx }               // rotate 90 CW
                    7 -> { dx = h - 1 - sy; dy = w - 1 - sx }       // transverse
                    8 -> { dx = sy; dy = w - 1 - sx }               // rotate 270 CW
                    else -> { dx = sx; dy = sy }                    // 1 / unknown: as stored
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

    /**
     * Packs size*size ARGB pixels into float32 RGB scaled 0..1.
     * NCHW: all R, then all G, then all B. NHWC: RGBRGB...
     * Uses absolute puts, so the buffer position is unchanged.
     */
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
                val o = 3 * i
                out.put(o, ((p shr 16) and 0xFF) / 255f)
                out.put(o + 1, ((p shr 8) and 0xFF) / 255f)
                out.put(o + 2, (p and 0xFF) / 255f)
            }
        }
    }
}

class DecodedImage(val bitmap: Bitmap, val origW: Int, val origH: Int, val exifOrientation: Int)

class ImageDecodeException(msg: String, cause: Throwable? = null) : Exception(msg, cause)

/**
 * Decode (EXIF-aware, subsampled), letterbox and pack. The letterbox bitmap, canvas and
 * pixel array are allocated once and reused for every image.
 */
class Preprocessor(private val size: Int, padValue: Int, private val decodeTargetLongSide: Int) {
    private val lbBitmap: Bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(lbBitmap)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val dstRect = RectF()
    private val padColor = Color.rgb(padValue, padValue, padValue)
    private val pixels = IntArray(size * size)

    fun decode(cr: ContentResolver, uri: Uri): DecodedImage {
        val orientation = try {
            cr.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (e: Exception) {
            ExifInterface.ORIENTATION_NORMAL // no / unreadable EXIF: treat as upright
        }.let { if (it in 1..8) it else 1 }

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        try {
            val s = cr.openInputStream(uri) ?: throw ImageDecodeException("Cannot open image")
            s.use { BitmapFactory.decodeStream(it, null, bounds) }
        } catch (e: IOException) {
            throw ImageDecodeException("Cannot read image: ${e.message}", e)
        } catch (e: SecurityException) {
            throw ImageDecodeException("No permission to read image", e)
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw ImageDecodeException("File is not a decodable image")
        }

        val opts = BitmapFactory.Options().apply {
            inSampleSize = PixelOps.sampleSizeFor(bounds.outWidth, bounds.outHeight, decodeTargetLongSide)
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw: Bitmap = try {
            val s = cr.openInputStream(uri) ?: throw ImageDecodeException("Cannot open image")
            s.use { BitmapFactory.decodeStream(it, null, opts) }
        } catch (e: OutOfMemoryError) {
            throw ImageDecodeException("Image too large to decode", e)
        } catch (e: IOException) {
            throw ImageDecodeException("Cannot read image: ${e.message}", e)
        } ?: throw ImageDecodeException("Image could not be decoded")

        val swap = PixelOps.swapsAxes(orientation)
        val origW = if (swap) bounds.outHeight else bounds.outWidth
        val origH = if (swap) bounds.outWidth else bounds.outHeight
        if (orientation == 1) return DecodedImage(raw, origW, origH, orientation)

        try {
            val w = raw.width
            val h = raw.height
            val src = IntArray(w * h)
            raw.getPixels(src, 0, w, 0, 0, w, h)
            raw.recycle()
            val dst = IntArray(w * h)
            PixelOps.orient(src, w, h, orientation, dst)
            val outW = if (swap) h else w
            val outH = if (swap) w else h
            val upright = Bitmap.createBitmap(dst, outW, outH, Bitmap.Config.ARGB_8888)
            return DecodedImage(upright, origW, origH, orientation)
        } catch (e: OutOfMemoryError) {
            throw ImageDecodeException("Image too large to rotate", e)
        }
    }

    /** Letterboxes [src] into the reused 640x640 canvas and packs it into [out]. */
    fun letterboxAndPack(src: Bitmap, out: FloatBuffer, nchw: Boolean): Letterbox {
        val lb = Letterbox.compute(src.width, src.height, size)
        canvas.drawColor(padColor)
        dstRect.set(
            lb.padX.toFloat(), lb.padY.toFloat(),
            (lb.padX + lb.newW).toFloat(), (lb.padY + lb.newH).toFloat()
        )
        canvas.drawBitmap(src, null, dstRect, paint)
        lbBitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        PixelOps.packRgb(pixels, size, nchw, out)
        return lb
    }

    fun release() {
        lbBitmap.recycle()
    }
}
