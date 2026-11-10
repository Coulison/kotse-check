package org.research.carddamage.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import org.research.carddamage.detector.Detection
import kotlin.math.max
import kotlin.math.min

class AnnotatedImageView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    var bitmap: Bitmap? = null
        set(value) {
            field = value
            requestLayout()
            invalidate()
        }

    var detections: List<Detection> = emptyList()
        set(value) {
            field = value
            invalidate()
        }

    var showAnnotations: Boolean = true
        set(value) {
            field = value
            invalidate()
        }

    var displayConfidenceThreshold: Float = 0.35f
        set(value) {
            field = value
            invalidate()
        }

    var origW: Int = 0
    var origH: Int = 0

    // Distinct colors per class with high contrast
    private val classColors = intArrayOf(
        Color.rgb(0, 188, 212),   // 0 dent: Cyan
        Color.rgb(255, 152, 0),   // 1 scratch: Orange
        Color.rgb(244, 67, 54),   // 2 crack: Red
        Color.rgb(233, 30, 99),   // 3 glass shatter: Pink/Magenta
        Color.rgb(255, 235, 59),  // 4 lamp broken: Yellow
        Color.rgb(76, 175, 80),   // 5 tire flat: Green
        Color.rgb(156, 39, 176)   // fallback
    )

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }

    private val textBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        textSize = 28f
        isFakeBoldText = true
    }

    private val srcRect = Rect()
    private val dstRect = RectF()
    private val textBounds = Rect()

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val bmp = bitmap ?: return

        val viewW = width.toFloat()
        val viewH = height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return

        val bmpW = bmp.width.toFloat()
        val bmpH = bmp.height.toFloat()

        // Fit bitmap inside view while preserving aspect ratio
        val scale = min(viewW / bmpW, viewH / bmpH)
        val drawnW = bmpW * scale
        val drawnH = bmpH * scale
        val offsetX = (viewW - drawnW) / 2f
        val offsetY = (viewH - drawnH) / 2f

        srcRect.set(0, 0, bmp.width, bmp.height)
        dstRect.set(offsetX, offsetY, offsetX + drawnW, offsetY + drawnH)
        canvas.drawBitmap(bmp, srcRect, dstRect, null)

        if (!showAnnotations) return

        val refW = if (origW > 0) origW.toFloat() else bmpW
        val refH = if (origH > 0) origH.toFloat() else bmpH

        val scaleX = drawnW / refW
        val scaleY = drawnH / refH

        for (det in detections) {
            if (det.confidence < displayConfidenceThreshold) continue

            val color = classColors[det.classId.coerceIn(0, classColors.size - 1)]
            boxPaint.color = color
            textBgPaint.color = color

            val bx1 = offsetX + det.x1 * scaleX
            val by1 = offsetY + det.y1 * scaleY
            val bx2 = offsetX + det.x2 * scaleX
            val by2 = offsetY + det.y2 * scaleY

            // Draw bounding box
            canvas.drawRect(bx1, by1, bx2, by2, boxPaint)

            // Text label: "class_name 85%"
            val label = "%s %d%%".format(det.className, (det.confidence * 100).toInt())
            textPaint.getTextBounds(label, 0, label.length, textBounds)

            val textW = textBounds.width().toFloat() + 16f
            val textH = textBounds.height().toFloat() + 10f

            // Position label above box if possible, else inside
            val labelY = if (by1 - textH >= offsetY) by1 - textH else by1
            canvas.drawRect(bx1, labelY, bx1 + textW, labelY + textH, textBgPaint)

            // Ensure text color contrast (black on yellow/cyan, white on dark red/pink)
            textPaint.color = if (det.classId == 4 || det.classId == 0) Color.BLACK else Color.WHITE
            canvas.drawText(label, bx1 + 8f, labelY + textH - 6f, textPaint)
        }
    }
}
