package org.research.carddamage.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

class DetectorMathTest {

    @Test
    fun testLetterboxMathAndInverseRoundTrip() {
        val testSizes = listOf(
            Pair(1920, 1080),
            Pair(1080, 1920),
            Pair(640, 640),
            Pair(800, 600),
            Pair(1200, 400),
            Pair(300, 1500)
        )
        val targetSize = 640

        for ((w, h) in testSizes) {
            val lb = Letterbox.compute(w, h, targetSize)
            assertTrue("padX should be non-negative", lb.padX >= 0)
            assertTrue("padY should be non-negative", lb.padY >= 0)
            assertTrue("newW <= targetSize", lb.newW <= targetSize)
            assertTrue("newH <= targetSize", lb.newH <= targetSize)

            // Test points: corners and center
            val points = listOf(
                Pair(0f, 0f),
                Pair(w.toFloat(), h.toFloat()),
                Pair(w / 2f, h / 2f),
                Pair(123.4f, 56.7f)
            )

            for ((px, py) in points) {
                val mx = lb.toModelX(px)
                val my = lb.toModelY(py)
                val rx = lb.fromModelX(mx)
                val ry = lb.fromModelY(my)

                assertEquals("X round-trip should match within 0.1px", px, rx, 0.1f)
                assertEquals("Y round-trip should match within 0.1px", py, ry, 0.1f)

                // Also test Coords modelToOriginal / originalToModel
                val origX = Coords.modelToOriginal(mx, lb.padX, lb.scale, w, w)
                val origY = Coords.modelToOriginal(my, lb.padY, lb.scale, h, h)
                assertEquals("Coords X should roundtrip", px, origX, 0.5f)
                assertEquals("Coords Y should roundtrip", py, origY, 0.5f)
            }
        }
    }

    @Test
    fun testNchwPackingOrder() {
        // 2x2 image = 4 pixels
        val size = 2
        // Pixels in ARGB:
        // p0 = Red (255, 0, 0)
        // p1 = Green (0, 255, 0)
        // p2 = Blue (0, 0, 255)
        // p3 = Gray (128, 128, 128)
        val pixels = intArrayOf(
            (0xFF shl 24) or (255 shl 16) or (0 shl 8) or 0,
            (0xFF shl 24) or (0 shl 16) or (255 shl 8) or 0,
            (0xFF shl 24) or (0 shl 16) or (0 shl 8) or 255,
            (0xFF shl 24) or (128 shl 16) or (128 shl 8) or 128
        )

        val buf = ByteBuffer.allocateDirect(4 * 3 * size * size).order(ByteOrder.nativeOrder()).asFloatBuffer()
        PixelOps.packRgb(pixels, size, nchw = true, out = buf)

        val expectedR = floatArrayOf(255f / 255f, 0f / 255f, 0f / 255f, 128f / 255f)
        val expectedG = floatArrayOf(0f / 255f, 255f / 255f, 0f / 255f, 128f / 255f)
        val expectedB = floatArrayOf(0f / 255f, 0f / 255f, 255f / 255f, 128f / 255f)

        // In NCHW: R plane (indices 0..3), G plane (4..7), B plane (8..11)
        for (i in 0 until 4) {
            assertEquals("R plane mismatch at $i", expectedR[i], buf.get(i), 1e-5f)
            assertEquals("G plane mismatch at $i", expectedG[i], buf.get(4 + i), 1e-5f)
            assertEquals("B plane mismatch at $i", expectedB[i], buf.get(8 + i), 1e-5f)
        }
    }

    @Test
    fun testExifOrientationHandlingAll8() {
        // Create a 2x3 test image with unique values
        val w = 2
        val h = 3
        val src = IntArray(w * h) { it + 1 } // [1, 2, 3, 4, 5, 6]
        // Grid:
        // (0,0)=1, (1,0)=2
        // (0,1)=3, (1,1)=4
        // (0,2)=5, (1,2)=6

        for (orient in 1..8) {
            val dst = IntArray(w * h)
            PixelOps.orient(src, w, h, orient, dst)
            val swap = PixelOps.swapsAxes(orient)
            val outW = if (swap) h else w
            val outH = if (swap) w else h

            // Verify size and that all values 1..6 are preserved
            val dstSet = dst.toSet()
            assertEquals("All pixels must be preserved for orientation $orient", (1..6).toSet(), dstSet)

            when (orient) {
                1 -> { // normal
                    assertEquals(1, dst[0])
                    assertEquals(2, dst[1])
                    assertEquals(6, dst[5])
                }
                2 -> { // flip horizontal
                    // (0,0) becomes (1,0)=1, (1,0) becomes (0,0)=2
                    assertEquals(2, dst[0])
                    assertEquals(1, dst[1])
                }
                3 -> { // rotate 180
                    // top-left becomes bottom-right
                    assertEquals(6, dst[0])
                    assertEquals(5, dst[1])
                    assertEquals(1, dst[5])
                }
                4 -> { // flip vertical
                    assertEquals(5, dst[0])
                    assertEquals(6, dst[1])
                    assertEquals(1, dst[4])
                    assertEquals(2, dst[5])
                }
                6 -> { // rotate 90 CW (w=2, h=3 -> outW=3, outH=2)
                    // (0,0)->(2,0), (1,0)->(2,1), (0,2)->(0,0)
                    assertEquals(3, outW)
                    assertEquals(2, outH)
                    assertEquals(5, dst[0]) // (0,2) rotated is (0,0)
                }
                8 -> { // rotate 270 CW
                    assertEquals(3, outW)
                    assertEquals(2, outH)
                    assertEquals(2, dst[0]) // (1,0) -> (0,0)
                }
            }
        }
    }

    @Test
    fun testPostprocessDecodingAndClassAwareNms() {
        val numClasses = 6
        val numCandidates = 10
        val post = Postprocessor(
            numClasses = numClasses,
            numCandidates = numCandidates,
            preNmsTopK = 10,
            maxDetections = 10
        )

        // Flat layout: [1, 4 + 6, 10] = 100 floats
        // Candidate layout:
        // rows 0..3: cx, cy, w, h
        // rows 4..9: class scores (c0..c5)
        val out = FloatArray((4 + numClasses) * numCandidates)

        // Candidate 0: Class 0 (dent), conf 0.9, box at (100, 100, 50, 50)
        setCandidate(out, numCandidates, idx = 0, cx = 100f, cy = 100f, w = 50f, h = 50f, classId = 0, conf = 0.9f)

        // Candidate 1: Class 0 (dent), conf 0.8, overlapping heavily with 0 (cx=105, cy=105, w=50, h=50) -> should be suppressed by 0
        setCandidate(out, numCandidates, idx = 1, cx = 105f, cy = 105f, w = 50f, h = 50f, classId = 0, conf = 0.8f)

        // Candidate 2: Class 1 (scratch), conf 0.85, same box as 0 (cx=100, cy=100, w=50, h=50) -> DIFFERENT class, should NOT be suppressed
        setCandidate(out, numCandidates, idx = 2, cx = 100f, cy = 100f, w = 50f, h = 50f, classId = 1, conf = 0.85f)

        // Candidate 3: Class 0 (dent), conf 0.75, far away box (cx=400, cy=400, w=50, h=50) -> should NOT be suppressed
        setCandidate(out, numCandidates, idx = 3, cx = 400f, cy = 400f, w = 50f, h = 50f, classId = 0, conf = 0.75f)

        // Candidate 4: Class 2, conf 0.005, below logging floor 0.01 -> should be dropped
        setCandidate(out, numCandidates, idx = 4, cx = 200f, cy = 200f, w = 50f, h = 50f, classId = 2, conf = 0.005f)

        val kept = post.run(out, confFloor = 0.01f, iouThr = 0.5f, boxScale = 1.0f)

        // Expected kept:
        // 1st: cand 0 (cls 0, conf 0.9)
        // 2nd: cand 2 (cls 1, conf 0.85)
        // 3rd: cand 3 (cls 0, conf 0.75)
        // cand 1 suppressed by cand 0
        // cand 4 dropped by floor
        assertEquals(3, kept)
        assertEquals(0, post.outCls[0])
        assertEquals(0.9f, post.outConf[0], 1e-4f)

        assertEquals(1, post.outCls[1])
        assertEquals(0.85f, post.outConf[1], 1e-4f)

        assertEquals(0, post.outCls[2])
        assertEquals(0.75f, post.outConf[2], 1e-4f)
    }

    @Test
    fun topKDoesNotDropDistinctDetections() {
        val n = 500
        val c = 2
        val out = FloatArray((4 + c) * n)
        for (i in 0 until 400) {
            setCandidate(out, n, idx = i, cx = 100f + i * 0.01f, cy = 100f, w = 50f, h = 50f, classId = 0, conf = 0.9f - i * 0.0001f)
        }
        setCandidate(out, n, idx = 450, cx = 400f, cy = 400f, w = 50f, h = 50f, classId = 1, conf = 0.2f)
        val post = Postprocessor(c, n, preNmsTopK = n, maxDetections = 300)
        val kept = post.run(out, confFloor = 0.01f, iouThr = 0.45f, boxScale = 1f)
        assertEquals(2, kept)
        assertTrue((0 until kept).any { post.outCls[it] == 1 })
    }

    @Test
    fun shippedPreNmsTopKIsLargeEnough() {
        val configFile = listOf(
            java.io.File("src/main/assets/model_config.json"),
            java.io.File("app/src/main/assets/model_config.json")
        ).first { it.exists() }
        val text = configFile.readText()
        val k = Regex("\"pre_nms_top_k\"\\s*:\\s*(\\d+)").find(text)!!.groupValues[1].toInt()
        assertTrue("pre_nms_top_k=$k is too small for a 0.01 logging floor", k >= 1000)
    }

    @Test
    fun modelConfigClassNamesMatchLabels() {
        val configFile = listOf(
            java.io.File("src/main/assets/model_config.json"),
            java.io.File("app/src/main/assets/model_config.json")
        ).first { it.exists() }
        val text = configFile.readText()
        val arrayMatch = Regex("\"class_names\"\\s*:\\s*\\[(.*?)]", RegexOption.DOT_MATCHES_ALL).find(text)!!
        val names = Regex("\"([^\"]+)\"").findAll(arrayMatch.groupValues[1]).map { it.groupValues[1] }.toList()
        assertEquals(
            listOf("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"),
            names
        )
    }

    private fun setCandidate(
        arr: FloatArray, n: Int, idx: Int,
        cx: Float, cy: Float, w: Float, h: Float,
        classId: Int, conf: Float
    ) {
        arr[idx] = cx
        arr[n + idx] = cy
        arr[2 * n + idx] = w
        arr[3 * n + idx] = h
        arr[(4 + classId) * n + idx] = conf
    }
}
