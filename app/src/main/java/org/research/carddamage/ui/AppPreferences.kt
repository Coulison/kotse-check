package org.research.carddamage.ui

import android.content.Context
import android.content.SharedPreferences

class AppPreferences(context: Context) {
    private val prefs: SharedPreferences =
        context.getSharedPreferences("cardd_prefs", Context.MODE_PRIVATE)

    var displayConfidence: Float
        get() = prefs.getFloat(KEY_DISPLAY_CONF, 0.25f)
        set(value) = prefs.edit().putFloat(KEY_DISPLAY_CONF, value).apply()

    var nmsIou: Float
        get() = prefs.getFloat(KEY_NMS_IOU, 0.45f)
        set(value) = prefs.edit().putFloat(KEY_NMS_IOU, value).apply()

    var loggingFloor: Float
        get() = prefs.getFloat(KEY_LOGGING_FLOOR, 0.01f)
        set(value) = prefs.edit().putFloat(KEY_LOGGING_FLOOR, value).apply()

    var threads: Int
        get() = prefs.getInt(KEY_THREADS, 4)
        set(value) = prefs.edit().putInt(KEY_THREADS, value).apply()

    var saveAnnotatedCopies: Boolean
        get() = prefs.getBoolean(KEY_SAVE_ANNOTATED, false)
        set(value) = prefs.edit().putBoolean(KEY_SAVE_ANNOTATED, value).apply()

    companion object {
        private const val KEY_DISPLAY_CONF = "display_confidence"
        private const val KEY_NMS_IOU = "nms_iou"
        private const val KEY_LOGGING_FLOOR = "logging_floor"
        private const val KEY_THREADS = "threads"
        private const val KEY_SAVE_ANNOTATED = "save_annotated_copies"
    }
}
