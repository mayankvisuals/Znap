package com.devmayank.znap

import android.Manifest
import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.hardware.camera2.CaptureRequest
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraControl
import androidx.camera.core.CameraInfo
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.ZoomState
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.extensions.ExtensionsManager
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import kotlinx.coroutines.suspendCancellableCoroutine
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.roundToInt

internal const val ZNAP_ALBUM_NAME = "Znap"
internal const val MAX_JPEG_QUALITY = 100
internal const val YUV_BURST_FRAME_COUNT = 6
private const val ZNYV_MAGIC = 0x56594E5A
private val burstIoExecutor = Executors.newSingleThreadExecutor()
private const val PREFS_NAME = "znap_prefs"
private const val KEY_PRO_ENABLED = "pro_enabled"
private const val KEY_DCT_ENABLED = "dct_enabled"
private const val KEY_DEPTH_ENABLED = "depth_enabled"
private const val KEY_DEBLUR_ENABLED = "deblur_enabled"
private const val KEY_LEGACY_DLSS_ENABLED = "dlss_enabled"
private const val KEY_LEGACY_DLSS_PASSES = "dlss_passes"
private const val KEY_LEGACY_FSR_ENABLED = "fsr_enabled"

/**
 * Available capture post-processing pipelines.
 */
enum class ProcessingMode {
    OFF,
    HDR,
    DCT
}

/**
 * Resolves the effective [ProcessingMode] from persisted toggle flags.
 */
internal fun resolveProcessingMode(
    proEnabled: Boolean,
    dctEnabled: Boolean
): ProcessingMode = when {
    !proEnabled -> ProcessingMode.OFF
    dctEnabled -> ProcessingMode.DCT
    else -> ProcessingMode.HDR
}

/**
 * Returns true when CameraX should bind hardware `ExtensionMode.HDR` (`OFF` and fast `PRO HDR`).
 */
internal fun shouldUseHdrExtensionCapture(mode: ProcessingMode): Boolean =
    mode == ProcessingMode.OFF || mode == ProcessingMode.HDR

/**
 * Returns true when CameraX should capture un-smudged 6-frame `YUV_420_888` burst (`PRO DCT`).
 */
internal fun shouldUseYuvBurstCapture(mode: ProcessingMode): Boolean =
    mode == ProcessingMode.DCT

/**
 * Computes the CameraX exposure-compensation step index targeting [targetEv] (e.g., `-1.6 EV`)
 * within `[lower, upper]` so highlight brackets never exceed hardware bounds.
 */
internal fun computeDarkEvIndex(
    lower: Int,
    upper: Int,
    stepEv: Float,
    targetEv: Float = -1.6f
): Int {
    if (stepEv <= 0f || lower >= 0) return 0
    val desired = (targetEv / stepEv).roundToInt()
    return desired.coerceIn(lower, minOf(0, upper))
}

internal fun isProEnabled(context: Context): Boolean {
    val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    if (prefs.contains(KEY_PRO_ENABLED)) {
        return prefs.getBoolean(KEY_PRO_ENABLED, false)
    }
    return prefs.getBoolean(KEY_LEGACY_DLSS_ENABLED, false)
}

internal fun setProEnabled(context: Context, enabled: Boolean) {
    context.applicationContext
        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .edit()
        .putBoolean(KEY_PRO_ENABLED, enabled)
        .apply()
}

internal fun isDctEnabled(context: Context): Boolean {
    val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    if (prefs.contains(KEY_DCT_ENABLED)) {
        return prefs.getBoolean(KEY_DCT_ENABLED, false)
    }
    return prefs.getInt(KEY_LEGACY_DLSS_PASSES, 1) >= 2 || prefs.getBoolean(KEY_LEGACY_FSR_ENABLED, false)
}

internal fun setDctEnabled(context: Context, enabled: Boolean) {
    context.applicationContext
        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .edit()
        .putBoolean(KEY_DCT_ENABLED, enabled)
        .apply()
}

internal fun isDepthEnabled(context: Context): Boolean =
    context.applicationContext
        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .getBoolean(KEY_DEPTH_ENABLED, false)

internal fun setDepthEnabled(context: Context, enabled: Boolean) {
    context.applicationContext
        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .edit()
        .putBoolean(KEY_DEPTH_ENABLED, enabled)
        .apply()
}

internal fun isDeblurEnabled(context: Context): Boolean =
    context.applicationContext
        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .getBoolean(KEY_DEBLUR_ENABLED, false)

internal fun setDeblurEnabled(context: Context, enabled: Boolean) {
    context.applicationContext
        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .edit()
        .putBoolean(KEY_DEBLUR_ENABLED, enabled)
        .apply()
}

/**
 * Generates a unique JPEG filename for captured photos.
 */
internal fun generatePhotoFileName(
    timestampMillis: Long = System.currentTimeMillis(),
    suffix: String = ""
): String = "Znap_${timestampMillis}${suffix}.jpg"

/**
 * Clamps [requested] zoom ratio safely within `[minZoom, maxZoom]`.
 */
internal fun clampZoomRatio(requested: Float, minZoom: Float, maxZoom: Float): Float {
    val safeMin = minOf(minZoom, maxZoom)
    val safeMax = maxOf(minZoom, maxZoom)
    return requested.coerceIn(safeMin, safeMax)
}

/**
 * Cycles photo flash modes in order: OFF -> AUTO -> ON -> OFF.
 */
internal fun nextFlashMode(currentMode: Int): Int = when (currentMode) {
    ImageCapture.FLASH_MODE_OFF -> ImageCapture.FLASH_MODE_AUTO
    ImageCapture.FLASH_MODE_AUTO -> ImageCapture.FLASH_MODE_ON
    else -> ImageCapture.FLASH_MODE_OFF
}

/**
 * Returns the runtime permissions needed to capture and save photos on [sdkInt].
 */
internal fun requiredPhotoPermissions(sdkInt: Int = Build.VERSION.SDK_INT): List<String> =
    if (sdkInt <= Build.VERSION_CODES.P) {
        listOf(Manifest.permission.CAMERA, Manifest.permission.WRITE_EXTERNAL_STORAGE)
    } else {
        listOf(Manifest.permission.CAMERA)
    }

/**
 * Builds a [ResolutionSelector] tuned for full-sensor 4:3 still-photo resolution.
 */
internal fun buildMaxQualityResolutionSelector(): ResolutionSelector =
    ResolutionSelector.Builder()
        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
        .setResolutionStrategy(ResolutionStrategy.HIGHEST_AVAILABLE_STRATEGY)
        .build()

/**
 * Builds a full-sensor `YUV_420_888` [ImageCapture] instance for fast zero-JPEG-loss multi-frame
 * burst stacking (`@SuppressLint("RestrictedApi")` required because CameraX keeps `setBufferFormat`
 * library-group-annotated despite public YUV `ImageProxy` output support).
 */
@SuppressLint("RestrictedApi")
@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
internal fun buildYuvBurstImageCapture(
    flashMode: Int,
    targetRotation: Int
): ImageCapture {
    val builder = ImageCapture.Builder()
        .setResolutionSelector(buildMaxQualityResolutionSelector())
        .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
        .setBufferFormat(ImageFormat.YUV_420_888)
        .setFlashMode(flashMode)
        .setTargetRotation(targetRotation)

    // Keep edge sharpening OFF (zero halos) while allowing FAST hardware hot-pixel & chroma cleanup
    // before our 6-frame 2D DCT Wiener frequency merge.
    Camera2Interop.Extender(builder)
        .setCaptureRequestOption(
            CaptureRequest.NOISE_REDUCTION_MODE,
            CaptureRequest.NOISE_REDUCTION_MODE_FAST
        )
        .setCaptureRequestOption(
            CaptureRequest.EDGE_MODE,
            CaptureRequest.EDGE_MODE_OFF
        )
        .setCaptureRequestOption(
            CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE,
            CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_HIGH_QUALITY
        )
        .setCaptureRequestOption(
            CaptureRequest.SHADING_MODE,
            CaptureRequest.SHADING_MODE_HIGH_QUALITY
        )

    return builder.build()
}

/**
 * Selects Ultra HDR JPEG output when supported by [cameraInfo], otherwise standard JPEG.
 */
internal fun selectOptimalOutputFormat(cameraInfo: CameraInfo): Int {
    val capabilities = ImageCapture.getImageCaptureCapabilities(cameraInfo)
    return if (capabilities.supportedOutputFormats.contains(ImageCapture.OUTPUT_FORMAT_JPEG_ULTRA_HDR)) {
        ImageCapture.OUTPUT_FORMAT_JPEG_ULTRA_HDR
    } else {
        ImageCapture.OUTPUT_FORMAT_JPEG
    }
}

/**
 * Awaits [ProcessCameraProvider] initialization without blocking the main thread.
 */
internal suspend fun Context.getCameraProvider(): ProcessCameraProvider =
    suspendCancellableCoroutine { continuation ->
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener(
            {
                try {
                    continuation.resume(future.get())
                } catch (e: Exception) {
                    continuation.resumeWithException(e)
                }
            },
            ContextCompat.getMainExecutor(this)
        )
    }

/**
 * Resolves [ExtensionsManager] cleanly without crashing if vendor extensions are unavailable.
 */
internal suspend fun Context.getExtensionsManager(cameraProvider: ProcessCameraProvider): ExtensionsManager? =
    suspendCancellableCoroutine { continuation ->
        val future = ExtensionsManager.getInstanceAsync(this, cameraProvider)
        future.addListener(
            {
                try {
                    continuation.resume(future.get())
                } catch (_: Throwable) {
                    continuation.resume(null)
                }
            },
            ContextCompat.getMainExecutor(this)
        )
    }

/**
 * Captures a maximum-quality photo directly into `Pictures/Znap` across API 24-35+.
 */
internal fun captureMaxQualityPhoto(
    imageCapture: ImageCapture,
    context: Context,
    onSaved: (Uri?) -> Unit,
    onError: (String) -> Unit
) {
    val fileName = generatePhotoFileName()
    val appContext = context.applicationContext

    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
            put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/$ZNAP_ALBUM_NAME")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val outputOptions = ImageCapture.OutputFileOptions.Builder(
            appContext.contentResolver,
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            contentValues
        ).build()

        imageCapture.takePicture(
            outputOptions,
            ContextCompat.getMainExecutor(appContext),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    val savedUri = outputFileResults.savedUri
                    if (savedUri != null) {
                        val publishValues = ContentValues().apply {
                            put(MediaStore.Images.Media.IS_PENDING, 0)
                        }
                        appContext.contentResolver.update(savedUri, publishValues, null, null)
                    }
                    onSaved(savedUri)
                }

                override fun onError(exception: ImageCaptureException) {
                    onError(exception.message ?: "Unknown capture error")
                }
            }
        )
    } else {
        @Suppress("DEPRECATION")
        val picturesDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES)
        val albumDir = File(picturesDir, ZNAP_ALBUM_NAME)
        if (!albumDir.exists() && !albumDir.mkdirs()) {
            onError("Unable to create $ZNAP_ALBUM_NAME directory")
            return
        }
        val outputFile = File(albumDir, fileName)
        val outputOptions = ImageCapture.OutputFileOptions.Builder(outputFile).build()

        imageCapture.takePicture(
            outputOptions,
            ContextCompat.getMainExecutor(appContext),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    MediaScannerConnection.scanFile(
                        appContext,
                        arrayOf(outputFile.absolutePath),
                        arrayOf("image/jpeg"),
                        null
                    )
                    onSaved(outputFileResults.savedUri ?: Uri.fromFile(outputFile))
                }

                override fun onError(exception: ImageCaptureException) {
                    if (outputFile.exists()) {
                        outputFile.delete()
                    }
                    onError(exception.message ?: "Unknown capture error")
                }
            }
        )
    }
}

/**
 * Captures a single maximum-quality photo into app cache for offline post-processing.
 */
internal fun capturePhotoToTempFile(
    imageCapture: ImageCapture,
    context: Context,
    suffix: String = "_raw",
    onCaptured: (File) -> Unit,
    onError: (String) -> Unit
) {
    val appContext = context.applicationContext
    val tempDir = File(appContext.cacheDir, "ai_queue").apply { mkdirs() }
    val tempFile = File(tempDir, generatePhotoFileName(suffix = suffix))
    val outputOptions = ImageCapture.OutputFileOptions.Builder(tempFile).build()

    imageCapture.takePicture(
        outputOptions,
        ContextCompat.getMainExecutor(appContext),
        object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                onCaptured(tempFile)
            }

            override fun onError(exception: ImageCaptureException) {
                if (tempFile.exists()) {
                    tempFile.delete()
                }
                onError(exception.message ?: "Unknown capture error")
            }
        }
    )
}

/**
 * Captures a 2-frame AE-bracketed HDR pair (`-1.6 EV` for unclipped sky/highlights + `0 EV` for
 * bright buildings/foreground). Falls back cleanly to a single `0 EV` frame if EV compensation is
 * unsupported on the device.
 */
internal fun captureHdrBracketPair(
    imageCapture: ImageCapture,
    cameraControl: CameraControl?,
    cameraInfo: CameraInfo?,
    context: Context,
    onCaptured: (primaryFile: File, darkHighlightFile: File?) -> Unit,
    onError: (String) -> Unit
) {
    val appContext = context.applicationContext
    val mainExecutor = ContextCompat.getMainExecutor(appContext)
    val expState = cameraInfo?.exposureState

    val darkIndex = if (expState != null && expState.isExposureCompensationSupported) {
        computeDarkEvIndex(
            lower = expState.exposureCompensationRange.lower,
            upper = expState.exposureCompensationRange.upper,
            stepEv = expState.exposureCompensationStep.toFloat(),
            targetEv = -1.6f
        )
    } else {
        0
    }

    if (cameraControl == null || darkIndex >= 0) {
        capturePhotoToTempFile(
            imageCapture = imageCapture,
            context = appContext,
            suffix = "_raw",
            onCaptured = { file -> onCaptured(file, null) },
            onError = onError
        )
        return
    }

    // Frame 1: Under-exposed bracket (-1.6 EV) to preserve blue sky & cloud texture
    val darkFuture = cameraControl.setExposureCompensationIndex(darkIndex)
    darkFuture.addListener(
        {
            capturePhotoToTempFile(
                imageCapture = imageCapture,
                context = appContext,
                suffix = "_hdr_dark",
                onCaptured = { darkFile ->
                    // Frame 2: Normal 0 EV bracket for clean bright foreground & buildings
                    val resetFuture = cameraControl.setExposureCompensationIndex(0)
                    resetFuture.addListener(
                        {
                            capturePhotoToTempFile(
                                imageCapture = imageCapture,
                                context = appContext,
                                suffix = "_hdr_norm",
                                onCaptured = { normFile ->
                                    onCaptured(normFile, darkFile)
                                },
                                onError = { err ->
                                    darkFile.delete()
                                    onError(err)
                                }
                            )
                        },
                        mainExecutor
                    )
                },
                onError = { err ->
                    cameraControl.setExposureCompensationIndex(0)
                    onError(err)
                }
            )
        },
        mainExecutor
    )
}

/**
 * Writes a tightly-packed `ZNYV` binary plane file `[magic, width, height, Y, U, V]` from a
 * CameraX `YUV_420_888` [ImageProxy] so Native C++ can align & merge without JPEG artifacts.
 */
private fun writeImageProxyAsZnyv(image: ImageProxy, outFile: File): Int {
    check(image.format == ImageFormat.YUV_420_888 && image.planes.size >= 3) {
        "Expected YUV_420_888 frame (got format=${image.format})"
    }
    val w = image.width
    val h = image.height
    val uvW = (w + 1) / 2
    val uvH = (h + 1) / 2
    val rotationDegrees = image.imageInfo.rotationDegrees

    val yPlane = image.planes[0]
    val uPlane = image.planes[1]
    val vPlane = image.planes[2]

    BufferedOutputStream(FileOutputStream(outFile), 256 * 1024).use { bos ->
        val header = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(ZNYV_MAGIC)
            .putInt(w)
            .putInt(h)
            .array()
        bos.write(header)

        copyPlaneToStream(yPlane.buffer, yPlane.rowStride, yPlane.pixelStride, w, h, bos)
        copyPlaneToStream(uPlane.buffer, uPlane.rowStride, uPlane.pixelStride, uvW, uvH, bos)
        copyPlaneToStream(vPlane.buffer, vPlane.rowStride, vPlane.pixelStride, uvW, uvH, bos)
    }
    return rotationDegrees
}

private fun copyPlaneToStream(
    buffer: ByteBuffer,
    rowStride: Int,
    pixelStride: Int,
    planeWidth: Int,
    planeHeight: Int,
    bos: BufferedOutputStream
) {
    val src = buffer.duplicate()
    src.rewind()
    val scratch = ByteArray(maxOf(rowStride, planeWidth))
    val packed = ByteArray(planeWidth)

    for (row in 0 until planeHeight) {
        val rowOffset = row * rowStride
        val remaining = src.capacity() - rowOffset
        if (remaining <= 0) break
        src.position(rowOffset)

        if (pixelStride == 1) {
            val len = minOf(planeWidth, remaining)
            src.get(packed, 0, len)
            bos.write(packed, 0, len)
            if (len < planeWidth) {
                bos.write(ByteArray(planeWidth - len))
            }
        } else {
            val readLen = minOf(rowStride, remaining)
            src.get(scratch, 0, readLen)
            var dst = 0
            var srcIdx = 0
            while (dst < planeWidth && srcIdx < readLen) {
                packed[dst++] = scratch[srcIdx]
                srcIdx += pixelStride
            }
            while (dst < planeWidth) packed[dst++] = 0
            bos.write(packed, 0, planeWidth)
        }
    }
}

/**
 * Captures [frameCount] uncompressed `YUV_420_888` burst frames back-to-back plus an optional
 * `-1.6 EV` under-exposed YUV highlight frame (`includeDarkBracket`) for halo-free Laplacian HDR.
 */
internal fun captureYuvBurstToCache(
    imageCapture: ImageCapture,
    cameraControl: CameraControl?,
    cameraInfo: CameraInfo?,
    context: Context,
    frameCount: Int = YUV_BURST_FRAME_COUNT,
    includeDarkBracket: Boolean = false,
    onFrameProgress: (captured: Int, total: Int) -> Unit = { _, _ -> },
    onCaptured: (burstFiles: List<File>, darkFile: File?, rotationDegrees: Int) -> Unit,
    onError: (String) -> Unit
) {
    val appContext = context.applicationContext
    val mainExecutor = ContextCompat.getMainExecutor(appContext)
    val tempDir = File(appContext.cacheDir, "ai_queue").apply { mkdirs() }
    val stamp = System.currentTimeMillis()
    val capturedFiles = ArrayList<File>(frameCount)
    var rotationDegrees = 0
    val hasDarkExpected = includeDarkBracket &&
        cameraControl != null &&
        cameraInfo?.exposureState?.isExposureCompensationSupported == true
    val totalSteps = frameCount + if (hasDarkExpected) 1 else 0

    fun cleanupAll(dark: File? = null) {
        capturedFiles.forEach { it.delete() }
        dark?.delete()
    }

    fun captureOptionalDarkAndFinish() {
        val expState = cameraInfo?.exposureState
        val darkIndex = if (includeDarkBracket && expState != null && expState.isExposureCompensationSupported) {
            computeDarkEvIndex(
                lower = expState.exposureCompensationRange.lower,
                upper = expState.exposureCompensationRange.upper,
                stepEv = expState.exposureCompensationStep.toFloat(),
                targetEv = -1.6f
            )
        } else {
            0
        }

        if (cameraControl == null || darkIndex >= 0) {
            mainExecutor.execute { onCaptured(capturedFiles, null, rotationDegrees) }
            return
        }

        val darkFuture = cameraControl.setExposureCompensationIndex(darkIndex)
        darkFuture.addListener(
            {
                // Allow Camera2 sensor AE pipeline ~220ms to settle to -1.6 EV before firing
                Handler(Looper.getMainLooper()).postDelayed(
                    {
                        imageCapture.takePicture(
                            burstIoExecutor,
                            object : ImageCapture.OnImageCapturedCallback() {
                                override fun onCaptureSuccess(image: ImageProxy) {
                                    val darkFile = File(tempDir, "Znap_${stamp}_dark.znyv")
                                    try {
                                        writeImageProxyAsZnyv(image, darkFile)
                                    } catch (_: Throwable) {
                                        darkFile.delete()
                                    } finally {
                                        image.close()
                                        cameraControl.setExposureCompensationIndex(0)
                                    }
                                    mainExecutor.execute {
                                        onFrameProgress(totalSteps, totalSteps)
                                        onCaptured(capturedFiles, if (darkFile.exists()) darkFile else null, rotationDegrees)
                                    }
                                }

                                override fun onError(exception: ImageCaptureException) {
                                    cameraControl.setExposureCompensationIndex(0)
                                    mainExecutor.execute { onCaptured(capturedFiles, null, rotationDegrees) }
                                }
                            }
                        )
                    },
                    220L
                )
            },
            mainExecutor
        )
    }

    fun captureNext(index: Int) {
        if (index >= frameCount) {
            captureOptionalDarkAndFinish()
            return
        }
        imageCapture.takePicture(
            burstIoExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val outFile = File(tempDir, "Znap_${stamp}_b${index}.znyv")
                    val writeResult = runCatching {
                        val rot = writeImageProxyAsZnyv(image, outFile)
                        if (index == 0) rotationDegrees = rot
                    }
                    image.close()

                    if (writeResult.isFailure) {
                        outFile.delete()
                        if (capturedFiles.isNotEmpty()) {
                            // Proceed cleanly with already-captured frames
                            captureOptionalDarkAndFinish()
                        } else {
                            cleanupAll()
                            val msg = writeResult.exceptionOrNull()?.message ?: "YUV capture error"
                            mainExecutor.execute { onError(msg) }
                        }
                        return
                    }
                    capturedFiles.add(outFile)
                    val doneCount = index + 1
                    mainExecutor.execute { onFrameProgress(doneCount, totalSteps) }
                    captureNext(index + 1)
                }

                override fun onError(exception: ImageCaptureException) {
                    if (capturedFiles.isNotEmpty()) {
                        captureOptionalDarkAndFinish()
                    } else {
                        cleanupAll()
                        mainExecutor.execute { onError(exception.message ?: "YUV burst failed") }
                    }
                }
            }
        )
    }

    captureNext(0)
}

/**
 * Saves an enhanced [bitmap] into `Pictures/Znap` as a maximum-quality JPEG and returns its [Uri].
 */
internal fun saveBitmapToGallery(
    bitmap: Bitmap,
    context: Context,
    fileName: String = generatePhotoFileName(suffix = "_DLSS")
): Uri? {
    val appContext = context.applicationContext
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val resolver = appContext.contentResolver
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
            put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/$ZNAP_ALBUM_NAME")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, contentValues)
            ?: return null
        return try {
            resolver.openOutputStream(uri)?.use { stream ->
                check(bitmap.compress(Bitmap.CompressFormat.JPEG, MAX_JPEG_QUALITY, stream)) {
                    "Bitmap JPEG compression failed"
                }
            } ?: error("Unable to open MediaStore output stream")
            val publishValues = ContentValues().apply {
                put(MediaStore.Images.Media.IS_PENDING, 0)
            }
            resolver.update(uri, publishValues, null, null)
            uri
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
    } else {
        @Suppress("DEPRECATION")
        val picturesDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES)
        val albumDir = File(picturesDir, ZNAP_ALBUM_NAME)
        if (!albumDir.exists() && !albumDir.mkdirs()) {
            error("Unable to create $ZNAP_ALBUM_NAME directory")
        }
        val outputFile = File(albumDir, fileName)
        FileOutputStream(outputFile).use { stream ->
            check(bitmap.compress(Bitmap.CompressFormat.JPEG, MAX_JPEG_QUALITY, stream)) {
                "Bitmap JPEG compression failed"
            }
        }
        MediaScannerConnection.scanFile(
            appContext,
            arrayOf(outputFile.absolutePath),
            arrayOf("image/jpeg"),
            null
        )
        return Uri.fromFile(outputFile)
    }
}

/**
 * Fallback helper that copies a raw JPEG file directly to `Pictures/Znap` if processing fails.
 */
internal fun saveJpegFileToGallery(
    sourceFile: File,
    context: Context,
    fileName: String = generatePhotoFileName()
): Uri? {
    val appContext = context.applicationContext
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val resolver = appContext.contentResolver
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
            put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/$ZNAP_ALBUM_NAME")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, contentValues)
            ?: return null
        return try {
            resolver.openOutputStream(uri)?.use { out ->
                sourceFile.inputStream().use { input -> input.copyTo(out) }
            } ?: error("Unable to open MediaStore output stream")
            resolver.update(
                uri,
                ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) },
                null,
                null
            )
            uri
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
    } else {
        @Suppress("DEPRECATION")
        val picturesDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES)
        val albumDir = File(picturesDir, ZNAP_ALBUM_NAME)
        if (!albumDir.exists() && !albumDir.mkdirs()) {
            return null
        }
        val outputFile = File(albumDir, fileName)
        sourceFile.copyTo(outputFile, overwrite = true)
        MediaScannerConnection.scanFile(
            appContext,
            arrayOf(outputFile.absolutePath),
            arrayOf("image/jpeg"),
            null
        )
        return Uri.fromFile(outputFile)
    }
}
