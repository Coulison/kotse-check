package org.research.carddamage.research

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.util.DisplayMetrics
import android.view.WindowManager
import org.json.JSONArray
import org.json.JSONObject
import org.research.carddamage.detector.DamageDetector
import java.io.File
import java.io.FileFilter

object DeviceInfo {

    fun collect(context: Context, detector: DamageDetector?): JSONObject {
        val o = JSONObject()
        o.put("manufacturer", Build.MANUFACTURER)
        o.put("model", Build.MODEL)
        o.put("device", Build.DEVICE)
        o.put("board", Build.BOARD)
        o.put("hardware", Build.HARDWARE)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            o.put("soc_model", Build.SOC_MODEL)
            o.put("soc_manufacturer", Build.SOC_MANUFACTURER)
        } else {
            o.put("soc_model", JSONObject.NULL)
            o.put("soc_manufacturer", JSONObject.NULL)
        }

        val abis = JSONArray()
        for (abi in Build.SUPPORTED_ABIS) abis.put(abi)
        o.put("supported_abis", abis)

        o.put("cpu_core_count", getCpuCoreCount())
        o.put("total_ram_mb", getTotalRamMb(context))
        o.put("android_release", Build.VERSION.RELEASE)
        o.put("android_sdk", Build.VERSION.SDK_INT)
        o.put("lineageos_build_display", Build.DISPLAY)

        // Screen metrics
        val wm = context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager
        if (wm != null) {
            val dm = DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(dm)
            o.put("screen_width_px", dm.widthPixels)
            o.put("screen_height_px", dm.heightPixels)
            o.put("screen_density_dpi", dm.densityDpi)
        }

        // Offline / No-Google evidence
        o.put("gms_installed", isPackageInstalled(context, "com.google.android.gms"))
        o.put("internet_permission_declared", isInternetPermissionDeclared(context))

        // Model facts
        if (detector != null) {
            o.put("model_file", detector.config.modelFile)
            o.put("model_sha256", detector.computeSha256())
            o.put("model_size_bytes", detector.modelSizeBytes)
            o.put("input_shape", JSONArray(detector.inputShape?.toList() ?: emptyList<Int>()))
            o.put("output_shape", JSONArray(detector.outputShape?.toList() ?: emptyList<Int>()))
            o.put("input_dtype", detector.inputDtype ?: "unknown")
            o.put("output_dtype", detector.outputDtype ?: "unknown")
            o.put("layout_used", detector.layoutName)
            o.put("box_normalization_detected", detector.boxesNormalized ?: JSONObject.NULL)
            o.put("max_box_value_seen", detector.maxBoxValueSeen?.toDouble() ?: JSONObject.NULL)
        }

        return o
    }

    fun isPackageInstalled(context: Context, packageName: String): Boolean {
        return try {
            context.packageManager.getPackageInfo(packageName, 0)
            true
        } catch (e: PackageManager.NameNotFoundException) {
            false
        } catch (e: Exception) {
            false
        }
    }

    fun isInternetPermissionDeclared(context: Context): Boolean {
        return try {
            val info = context.packageManager.getPackageInfo(
                context.packageName,
                PackageManager.GET_PERMISSIONS
            )
            val req = info.requestedPermissions ?: return false
            req.any { it.equals("android.permission.INTERNET", ignoreCase = true) }
        } catch (e: Exception) {
            false
        }
    }

    fun getCpuCoreCount(): Int {
        return try {
            val cpuDir = File("/sys/devices/system/cpu/")
            val files = cpuDir.listFiles(FileFilter { f ->
                f.name.matches(Regex("cpu[0-9]+"))
            })
            if (files != null && files.isNotEmpty()) files.size else Runtime.getRuntime().availableProcessors()
        } catch (e: Exception) {
            Runtime.getRuntime().availableProcessors()
        }
    }

    private fun getTotalRamMb(context: Context): Long {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return -1L
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        return mi.totalMem / (1024 * 1024)
    }
}
