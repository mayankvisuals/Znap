package com.devmayank.znap

import android.graphics.Bitmap
import android.util.Log

/**
 * JNI bridge to the multi-threaded Native C++ (`znap_photonic`) computational photography engine.
 * Lazily loads `libznap_photonic.so` so JVM unit tests can safely run without native binaries.
 */
internal object NativePhotonicEngine {
    private const val TAG = "ZnapPhotonicBridge"

    @Volatile
    private var loaded: Boolean? = null

    fun ensureLoaded(): Boolean {
        loaded?.let { return it }
        return synchronized(this) {
            loaded ?: runCatching {
                System.loadLibrary("znap_photonic")
                true
            }.onFailure { err ->
                Log.w(TAG, "Native C++ library unavailable, using Kotlin fallback: ${err.message}")
            }.getOrDefault(false).also { loaded = it }
        }
    }

    fun mergeYuvBurstToBitmap(
        framePaths: Array<String>,
        darkFramePath: String?,
        rotationDegrees: Int,
        outBitmap: Bitmap
    ): Boolean {
        if (!ensureLoaded()) return false
        return nativeMergeYuvBurstToBitmap(framePaths, darkFramePath, rotationDegrees, outBitmap)
    }

    fun applyPhotonicGrade(
        bitmap: Bitmap,
        awbScale: Float,
        shadowLift: Float,
        contrastMix: Float,
        vibranceBoost: Float,
        clarityAmount: Float,
        sharpenAmount: Float,
        highlightProtect: Boolean,
        depthMap: FloatArray? = null,
        depthWidth: Int = 0,
        depthHeight: Int = 0,
        leicaLook: Float = 0f,
        denoiseStrength: Float = 0.65f
    ): Boolean {
        if (!ensureLoaded()) return false
        return nativeApplyPhotonicGrade(
            bitmap = bitmap,
            awbScale = awbScale,
            shadowLift = shadowLift,
            contrastMix = contrastMix,
            vibranceBoost = vibranceBoost,
            clarityAmount = clarityAmount,
            sharpenAmount = sharpenAmount,
            highlightProtect = highlightProtect,
            depthMap = depthMap,
            depthWidth = depthWidth,
            depthHeight = depthHeight,
            leicaLook = leicaLook,
            denoiseStrength = denoiseStrength
        )
    }

    fun applyOpticalDeblur(bitmap: Bitmap, iterations: Int = 4): Boolean {
        if (!ensureLoaded()) return false
        return nativeApplyOpticalDeblur(bitmap, iterations)
    }

    private external fun nativeMergeYuvBurstToBitmap(
        framePaths: Array<String>,
        darkFramePath: String?,
        rotationDegrees: Int,
        outBitmap: Bitmap
    ): Boolean

    private external fun nativeApplyPhotonicGrade(
        bitmap: Bitmap,
        awbScale: Float,
        shadowLift: Float,
        contrastMix: Float,
        vibranceBoost: Float,
        clarityAmount: Float,
        sharpenAmount: Float,
        highlightProtect: Boolean,
        depthMap: FloatArray?,
        depthWidth: Int,
        depthHeight: Int,
        leicaLook: Float,
        denoiseStrength: Float
    ): Boolean

    private external fun nativeApplyOpticalDeblur(
        bitmap: Bitmap,
        iterations: Int
    ): Boolean
}
