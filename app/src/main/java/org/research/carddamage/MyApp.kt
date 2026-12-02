package org.research.carddamage

import android.app.Application
import androidx.appcompat.app.AppCompatDelegate
import org.opencv.android.OpenCVLoader

class MyApp : Application() {
    override fun onCreate() {
        super.onCreate()
        check(OpenCVLoader.initLocal()) { "Could not initialize bundled OpenCV runtime" }
        // Force dark (night) mode for the whole app
        AppCompatDelegate.setDefaultNightMode(AppCompatDelegate.MODE_NIGHT_YES)
    }
}
