# LiteRT / TensorFlow Lite Java API is called from JNI; keep it intact.
-keep class org.tensorflow.lite.** { *; }
-dontwarn org.tensorflow.lite.**
