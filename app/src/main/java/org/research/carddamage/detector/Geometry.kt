package org.research.carddamage.detector

import kotlin.math.min

/**
 * Letterbox parameters, matching Ultralytics LetterBox(auto=False, center=True):
 * scale = min(S/w, S/h); new size = round(w*scale), round(h*scale);
 * left/top padding = round((S - new)/2 - 0.1). Pure math, unit-tested on the JVM.
 */
data class Letterbox(
    val srcW: Int,
    val srcH: Int,
    val size: Int,
    val scale: Double,
    val newW: Int,
    val newH: Int,
    val padX: Int,
    val padY: Int,
) {
    fun toModelX(x: Float): Float = (x * scale + padX).toFloat()
    fun toModelY(y: Float): Float = (y * scale + padY).toFloat()
    fun fromModelX(xm: Float): Float = ((xm - padX) / scale).toFloat()
    fun fromModelY(ym: Float): Float = ((ym - padY) / scale).toFloat()

    companion object {
        fun compute(srcW: Int, srcH: Int, size: Int): Letterbox {
            require(srcW > 0 && srcH > 0 && size > 0) { "Invalid letterbox input ${srcW}x$srcH -> $size" }
            val scale = min(size.toDouble() / srcW, size.toDouble() / srcH)
            val newW = Math.rint(srcW * scale).toInt().coerceIn(1, size)
            val newH = Math.rint(srcH * scale).toInt().coerceIn(1, size)
            val dw = (size - newW) / 2.0
            val dh = (size - newH) / 2.0
            val padX = Math.round(dw - 0.1).toInt()
            val padY = Math.round(dh - 0.1).toInt()
            return Letterbox(srcW, srcH, size, scale, newW, newH, padX, padY)
        }
    }
}

object Coords {
    /**
     * Model-space coordinate (0..S) -> original-image pixels.
     * Un-letterbox into the decoded bitmap (srcDim, may be subsampled), then scale to the
     * original (EXIF-upright) dimension and clamp to [0, origDim].
     */
    fun modelToOriginal(vm: Float, pad: Int, scale: Double, srcDim: Int, origDim: Int): Float {
        val inSrc = (vm - pad) / scale
        val v = inSrc * (origDim.toDouble() / srcDim)
        return v.coerceIn(0.0, origDim.toDouble()).toFloat()
    }

    /** Inverse of [modelToOriginal] (used by tests and for drawing). */
    fun originalToModel(v: Float, pad: Int, scale: Double, srcDim: Int, origDim: Int): Float {
        val inSrc = v * (srcDim.toDouble() / origDim)
        return (inSrc * scale + pad).toFloat()
    }
}
