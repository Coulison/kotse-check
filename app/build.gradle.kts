plugins {
    id("com.android.application")
}

android {
    namespace = "org.research.carddamage"
    compileSdk = 37

    defaultConfig {
        applicationId = "org.research.carddamage"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0.0"
        ndk {
            // 64-bit ARM only. Add "armeabi-v7a" here for 32-bit devices (see README).
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // Research sideload build: signed with the local debug key so `adb install` works.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    androidResources {
        // The model is memory-mapped from the APK; it must be stored uncompressed.
        noCompress += listOf("tflite")
    }

    buildFeatures {
        buildConfig = true
    }
}

dependencies {
    implementation("com.google.android.material:material:1.12.0")
    // Keep JPEG decode and bilinear resize aligned with the OpenCV reference pipeline.
    implementation("org.opencv:opencv:5.1.0")
    // Bundled LiteRT runtime (classic org.tensorflow.lite.Interpreter API, XNNPACK CPU). No Play services.
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    implementation("androidx.activity:activity:1.13.0")
    implementation("androidx.documentfile:documentfile:1.0.1")
    implementation("androidx.exifinterface:exifinterface:1.4.2")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    implementation("androidx.camera:camera-camera2:1.6.2")
    implementation("androidx.camera:camera-lifecycle:1.6.2")
    implementation("androidx.camera:camera-view:1.6.2")

    testImplementation("junit:junit:4.13.2")
}
