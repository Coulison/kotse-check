package org.research.carddamage.detector

import java.util.Arrays
import kotlin.math.max
import kotlin.math.min

/** One detection, in original-image pixel coordinates. */
data class Detection(
    val classId: Int,
    val className: String,
    val confidence: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
)

/**
 * Decodes a YOLOv8 detection output laid out as [1, 4 + C, N] (rows cx, cy, w, h, then class
 * scores; no objectness), then keeps the top-K by score and runs class-aware greedy NMS.
 * Works directly on the flat row-major output: value of row r for candidate i is out[r*N + i],
 * so no transposed copy is made. All working arrays are preallocated.
 * Results (model-space pixels, 0..inputSize) are left in outCls/outConf/outX1.. arrays.
 */
class Postprocessor(
    private val numClasses: Int,
    private val numCandidates: Int,
    private val preNmsTopK: Int,
    val maxDetections: Int,
) {
    private val keys = LongArray(numCandidates)
    private val cx1 = FloatArray(numCandidates)
    private val cy1 = FloatArray(numCandidates)
    private val cx2 = FloatArray(numCandidates)
    private val cy2 = FloatArray(numCandidates)
    private val cScore = FloatArray(numCandidates)
    private val cCls = IntArray(numCandidates)
    private val sel = IntArray(preNmsTopK)
    private val suppressed = BooleanArray(preNmsTopK)

    val outCls = IntArray(maxDetections)
    val outConf = FloatArray(maxDetections)
    val outX1 = FloatArray(maxDetections)
    val outY1 = FloatArray(maxDetections)
    val outX2 = FloatArray(maxDetections)
    val outY2 = FloatArray(maxDetections)

    /** Maximum over all cx, cy, w, h values (used to auto-detect normalized boxes). */
    fun maxBoxValue(out: FloatArray): Float {
        var m = Float.NEGATIVE_INFINITY
        for (i in 0 until 4 * numCandidates) if (out[i] > m) m = out[i]
        return m
    }

    /**
     * @param confFloor candidates whose best class score is below this are dropped
     * @param iouThr same-class boxes with IoU > iouThr are suppressed
     * @param boxScale multiply cx,cy,w,h by this (inputSize if boxes are normalized, else 1)
     * @return number of kept detections (sorted by descending confidence)
     */
    fun run(out: FloatArray, confFloor: Float, iouThr: Float, boxScale: Float): Int {
        val n = numCandidates
        var count = 0
        for (i in 0 until n) {
            var best = -1f
            var bc = 0
            for (c in 0 until numClasses) {
                val s = out[(4 + c) * n + i]
                if (s > best) { best = s; bc = c }
            }
            if (best < confFloor || best < 0f || best.isNaN()) continue
            val cx = out[i] * boxScale
            val cy = out[n + i] * boxScale
            val hw = out[2 * n + i] * boxScale * 0.5f
            val hh = out[3 * n + i] * boxScale * 0.5f
            cx1[i] = cx - hw; cy1[i] = cy - hh; cx2[i] = cx + hw; cy2[i] = cy + hh
            cScore[i] = best
            cCls[i] = bc
            // Non-negative float bits sort like the float itself; low 32 bits carry the index.
            keys[count++] = (java.lang.Float.floatToRawIntBits(best).toLong() shl 32) or i.toLong()
        }
        Arrays.sort(keys, 0, count)
        val k = min(count, preNmsTopK)
        for (j in 0 until k) {
            sel[j] = (keys[count - 1 - j] and 0xFFFFFFFFL).toInt()
            suppressed[j] = false
        }
        var kept = 0
        for (a in 0 until k) {
            if (suppressed[a]) continue
            val ia = sel[a]
            outCls[kept] = cCls[ia]; outConf[kept] = cScore[ia]
            outX1[kept] = cx1[ia]; outY1[kept] = cy1[ia]; outX2[kept] = cx2[ia]; outY2[kept] = cy2[ia]
            kept++
            if (kept >= maxDetections) break
            for (b in a + 1 until k) {
                if (suppressed[b]) continue
                val ib = sel[b]
                if (cCls[ib] == cCls[ia] && iou(ia, ib) > iouThr) suppressed[b] = true
            }
        }
        return kept
    }

    private fun iou(a: Int, b: Int): Float {
        val iw = min(cx2[a], cx2[b]) - max(cx1[a], cx1[b])
        val ih = min(cy2[a], cy2[b]) - max(cy1[a], cy1[b])
        if (iw <= 0f || ih <= 0f) return 0f
        val inter = iw * ih
        val areaA = (cx2[a] - cx1[a]) * (cy2[a] - cy1[a])
        val areaB = (cx2[b] - cx1[b]) * (cy2[b] - cy1[b])
        val union = areaA + areaB - inter
        return if (union <= 0f) 0f else inter / union
    }
}
