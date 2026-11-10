package org.research.carddamage.research

import android.app.ActivityManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.Process

data class BatterySample(
    val levelPct: Float,
    val tempC: Float,
    val charging: Boolean,
    val chargeCounterUah: Long?
)

data class MemorySample(
    val nativeHeapAllocatedBytes: Long,
    val totalPssKb: Int
) {
    val pssMb: Double get() = totalPssKb / 1024.0
}

object Sensors {

    fun sampleBattery(context: Context): BatterySample {
        val filter = IntentFilter(Intent.ACTION_BATTERY_CHANGED)
        val intent = context.registerReceiver(null, filter)

        var levelPct = -1f
        var tempC = -1f
        var charging = false

        if (intent != null) {
            val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
            val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
            if (level >= 0 && scale > 0) {
                levelPct = (level * 100f) / scale
            }

            val tempTenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
            if (tempTenths >= 0) {
                tempC = tempTenths / 10f
            }

            val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
            charging = (status == BatteryManager.BATTERY_STATUS_CHARGING ||
                    status == BatteryManager.BATTERY_STATUS_FULL)
        }

        val bm = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
        val chargeCounter: Long? = try {
            val c = bm?.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
            if (c != null && c != Long.MIN_VALUE && c > 0) c else null
        } catch (e: Exception) {
            null
        }

        return BatterySample(levelPct, tempC, charging, chargeCounter)
    }

    fun sampleMemory(context: Context): MemorySample {
        val nativeBytes = Debug.getNativeHeapAllocatedSize()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        var pssKb = 0
        if (am != null) {
            try {
                val pids = intArrayOf(Process.myPid())
                val memInfos = am.getProcessMemoryInfo(pids)
                if (memInfos.isNotEmpty()) {
                    pssKb = memInfos[0].totalPss
                }
            } catch (e: Exception) {
                // Ignore and fall back to 0
            }
        }
        return MemorySample(nativeBytes, pssKb)
    }

    /**
     * Thermal status on API 29+ (PowerManager.THERMAL_STATUS_*), or null on older versions.
     */
    fun sampleThermalStatus(context: Context): Int? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
            return pm?.currentThermalStatus
        }
        return null
    }

    fun thermalStatusToString(status: Int?): String {
        if (status == null) return "null"
        return when (status) {
            PowerManager.THERMAL_STATUS_NONE -> "NONE"
            PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
            PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
            PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
            PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN"
            else -> "UNKNOWN($status)"
        }
    }
}
