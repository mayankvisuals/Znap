package com.devmayank.znap

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.util.Log
import androidx.core.graphics.createBitmap
import androidx.core.graphics.scale
import androidx.exifinterface.media.ExifInterface
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.roundToInt

private const val TAG = "ZnapEngine"

internal const val SUPER_RES_MODEL_ASSET = "realesr_general_x4v3.tflite"
internal const val LIGHTING_MODEL_ASSET = "zerodce_512_fp16.tflite"
internal const val DEPTH_MODEL_ASSET = "midas_small_256_fp16.tflite"

internal const val TILE_INPUT_SIZE = 128
internal const val TILE_OVERLAP = 16
internal const val UPSCALE_FACTOR = 4
internal const val TILE_OUTPUT_SIZE = TILE_INPUT_SIZE * UPSCALE_FACTOR // 512
internal const val OUTPUT_OVERLAP = TILE_OVERLAP * UPSCALE_FACTOR // 64

internal const val DEPTH_INPUT_SIZE = 256
internal const val NAFNET_TILE_SIZE = 256
internal const val MIN_PASSES = 1
internal const val MAX_PASSES = 2
internal const val NAFNET_TILE_OVERLAP = 32
internal const val LIGHTING_INPUT_SIZE = 512
internal const val ZOOM_THRESHOLD = 1.5f
internal const val HIGH_ZOOM_THRESHOLD = 2.8f
internal const val FSR_QUADRANT_OVERLAP = 32

/**
 * Crop bounds for one quadrant of an image.
 */
internal data class QuadrantCrop(
    val index: Int,
    val left: Int,
    val top: Int,
    val width: Int,
    val height: Int
)

/**
 * Computes 4 equal overlapping quadrants covering `[0, width) x [0, height)` with [overlap] px
 * margin across the center cross so merged regions blend with zero visible seams.
 */
internal fun computeQuadrantRects(
    width: Int,
    height: Int,
    overlap: Int = FSR_QUADRANT_OVERLAP
): List<QuadrantCrop> {
    val halfW = (width / 2).coerceAtLeast(1)
    val halfH = (height / 2).coerceAtLeast(1)
    val padX = overlap.coerceIn(0, halfW / 2)
    val padY = overlap.coerceIn(0, halfH / 2)

    val tlW = (halfW + padX).coerceAtMost(width)
    val tlH = (halfH + padY).coerceAtMost(height)

    val trLeft = (halfW - padX).coerceAtLeast(0)
    val trW = (width - trLeft).coerceAtLeast(1)

    val blTop = (halfH - padY).coerceAtLeast(0)
    val blH = (height - blTop).coerceAtLeast(1)

    return listOf(
        QuadrantCrop(index = 0, left = 0, top = 0, width = tlW, height = tlH),
        QuadrantCrop(index = 1, left = trLeft, top = 0, width = trW, height = tlH),
        QuadrantCrop(index = 2, left = 0, top = blTop, width = tlW, height = blH),
        QuadrantCrop(index = 3, left = trLeft, top = blTop, width = trW, height = blH)
    )
}

/**
 * Per-pass tuning weights for `DLSS` (`1x / 2x`) and `FSR` stages.
 */
internal data class DlssPassProfile(
    val awbScale: Float,
    val lightingScale: Float,
    val shadowLiftAmount: Float,
    val toneContrastMix: Float,
    val vibranceMaxBoost: Float,
    val fineSharpen: Float,
    val clarityAmount: Float,
    val denoiseScale: Float
)

/**
 * Returns calibrated parameters for DLSS [passIndex] (`1` or `2`) out of [totalPasses] (`1..2`).
 */
internal fun getDlssPassProfile(passIndex: Int, totalPasses: Int, isZoomed: Boolean): DlssPassProfile {
    val safeTotal = totalPasses.coerceIn(MIN_PASSES, MAX_PASSES)
    val isFinalPass = passIndex >= safeTotal
    return when (passIndex) {
        1 -> DlssPassProfile(
            awbScale = 1.0f,
            lightingScale = if (safeTotal == 1) 1.0f else 0.78f,
            shadowLiftAmount = if (safeTotal == 1) 0.11f else 0.08f,
            toneContrastMix = if (safeTotal == 1) 0.14f else 0.11f,
            vibranceMaxBoost = if (safeTotal == 1) 60f else 42f,
            fineSharpen = when {
                isFinalPass && isZoomed -> 0.44f
                isFinalPass -> 0.50f
                else -> 0.22f
            },
            clarityAmount = if (isFinalPass) 0.20f else 0.12f,
            denoiseScale = 1.0f
        )
        else -> DlssPassProfile(
            awbScale = 0.25f,
            lightingScale = 0.16f,
            shadowLiftAmount = 0.02f,
            toneContrastMix = 0.20f,
            vibranceMaxBoost = 42f,
            fineSharpen = if (isZoomed) 0.46f else 0.52f,
            clarityAmount = 0.28f,
            denoiseScale = 0.45f
        )
    }
}

/**
 * Returns tuned profiles for the Smart Hybrid **DLSS 2x + FSR** pipeline:
 * - Stages 1..4 (quadrants): Denoising + shared-anchor regional Zero-DCE HDR (zero AWB/vibrance/sharpen)
 * - Stage 5 (merged full image): Global AWB, skin-safe vibrance, contrast, chroma polish & sharpness
 */
internal fun getFsrStageProfile(isFinalMergeStage: Boolean, isZoomed: Boolean): DlssPassProfile =
    if (!isFinalMergeStage) {
        DlssPassProfile(
            awbScale = 0.0f,
            lightingScale = 0.68f,
            shadowLiftAmount = 0.05f,
            toneContrastMix = 0.05f,
            vibranceMaxBoost = 0f,
            fineSharpen = 0f,
            clarityAmount = 0f,
            denoiseScale = 1.10f
        )
    } else {
        DlssPassProfile(
            awbScale = 0.75f,
            lightingScale = 0.18f,
            shadowLiftAmount = 0.02f,
            toneContrastMix = 0.20f,
            vibranceMaxBoost = 44f,
            fineSharpen = if (isZoomed) 0.44f else 0.50f,
            clarityAmount = 0.28f,
            denoiseScale = 0.75f
        )
    }

/**
 * Computes starting coordinates along one axis so [tileSize]-px tiles cover `[0, length)`
 * with at least [overlap] pixels of overlap and zero uncovered edge pixels.
 */
internal fun computeTileStarts(
    length: Int,
    tileSize: Int = TILE_INPUT_SIZE,
    overlap: Int = TILE_OVERLAP
): List<Int> {
    if (length <= 0) return emptyList()
    if (length <= tileSize) return listOf(0)

    val stride = (tileSize - overlap).coerceAtLeast(1)
    val starts = mutableListOf<Int>()
    var pos = 0
    while (pos + tileSize < length) {
        starts.add(pos)
        pos += stride
    }
    val lastStart = length - tileSize
    if (starts.lastOrNull() != lastStart) {
        starts.add(lastStart)
    }
    return starts
}

/**
 * Computes optimal working dimensions for Real-ESRGAN 4x super-resolution **only when `zoomRatio >= 1.5x`**.
 * Normal `1x` captures keep full native sensor resolution without downscaling.
 */
internal fun computeWorkingDimensions(
    origWidth: Int,
    origHeight: Int,
    zoomRatio: Float,
    isGpuBackend: Boolean
): Pair<Int, Int> {
    if (zoomRatio < ZOOM_THRESHOLD) {
        return origWidth to origHeight
    }

    val maxTargetSide = when {
        isGpuBackend && zoomRatio >= HIGH_ZOOM_THRESHOLD -> 960
        isGpuBackend -> 1152
        zoomRatio >= HIGH_ZOOM_THRESHOLD -> 640
        else -> 768
    }

    val longest = maxOf(origWidth, origHeight)
    if (longest <= maxTargetSide) {
        return origWidth to origHeight
    }

    val scale = maxTargetSide.toFloat() / longest.toFloat()
    val w = (origWidth * scale).roundToInt().coerceAtLeast(1)
    return w to (origHeight * scale).roundToInt().coerceAtLeast(1)
}

/**
 * Computes how much Real-ESRGAN synthesized pixel weight to preserve on zoomed shots (`>= 1.5x`).
 */
internal fun computeSuperResBlendWeight(zoomRatio: Float): Float = when {
    zoomRatio >= HIGH_ZOOM_THRESHOLD -> 0.44f
    zoomRatio >= ZOOM_THRESHOLD -> 0.36f
    else -> 0.0f
}

/**
 * Computes neutral-protected, skin-tone-safe, shadow-damped vibrance (`0..72` fixed point).
 */
internal fun computeSkinSafeVibranceFixed(
    r: Int,
    g: Int,
    b: Int,
    luma: Int,
    maxBoost: Float
): Int {
    val maxC = maxOf(r, maxOf(g, b))
    val minC = minOf(r, minOf(g, b))
    val saturation = maxC - minC
    if (saturation <= 22 || luma < 24 || maxBoost <= 0f) return 0

    val ramp = ((saturation - 22).coerceAtMost(38)) / 38f
    val headroom = (255 - saturation).coerceAtLeast(0) / 255f
    val shadowDamp = ((luma - 24).coerceAtMost(44)) / 44f

    val isSkinZone = r > g && g > b && (r - b) in 20..120 && (r - g) * 10 <= (g - b) * 22 + 120
    val skinDamp = if (isSkinZone) 0.35f else 1.0f

    return (maxBoost * ramp * headroom * shadowDamp * skinDamp).roundToInt().coerceIn(0, 72)
}

/**
 * Clamps sharpened luminance strictly within `[minNeighbor - overshootMargin, maxNeighbor + overshootMargin]`.
 */
internal fun clampDeRingingLuma(
    sharpenedLuma: Int,
    minNeighborLuma: Int,
    maxNeighborLuma: Int,
    overshootMargin: Int = 3
): Int {
    val low = (minNeighborLuma - overshootMargin).coerceAtLeast(0)
    val high = (maxNeighborLuma + overshootMargin).coerceAtMost(255)
    return sharpenedLuma.coerceIn(low, high)
}

/**
 * Computes a shadow-aware sharpening scale factor (`0..256` fixed point).
 */
internal fun computeShadowSharpenScaleFixed(luma: Int): Int {
    if (luma <= 20) return 64
    if (luma >= 84) return 256
    return 64 + (((luma - 20) * 192) / 64)
}

/**
 * Computes strict Zero-DCE highlight protection (`1.0f` in shadows, `0.0f` at/above `0.58f` luma)
 * regardless of global scene brightness so small sky patches never blow out.
 */
internal fun computeHighlightGuard(luma01: Float): Float =
    ((0.58f - luma01) / 0.22f).coerceIn(0f, 1f)

/**
 * Normalizes a relative inverse-depth tensor onto `[0f, 1f]` using 2nd–98th percentile bounds so
 * extreme outliers never flatten foreground-vs-background 3D separation.
 */
internal fun normalizeDepthMap(rawDepth: FloatArray): FloatArray {
    if (rawDepth.isEmpty()) return FloatArray(0)
    val finiteValues = FloatArray(rawDepth.size)
    var validCount = 0
    for (v in rawDepth) {
        if (v.isFinite()) finiteValues[validCount++] = v
    }
    if (validCount <= 1) return FloatArray(rawDepth.size) { 0.5f }
    val sorted = finiteValues.copyOf(validCount).apply { sort() }
    val lo = sorted[(validCount * 2) / 100]
    val hi = sorted[((validCount - 1) * 98) / 100]
    val span = (hi - lo).coerceAtLeast(1e-4f)
    return FloatArray(rawDepth.size) { idx ->
        val v = rawDepth[idx]
        if (v.isFinite()) ((v - lo) / span).coerceIn(0f, 1f) else 0.5f
    }
}

/**
 * Validates one `256x256` NCHW NAFNet output tile against [nchwIn] inside the valid crop
 * `[0, validW) x [0, validH)`. Rejects `NaN`/`Inf` values, FP16 overflow explosions, and
 * periodic GPU driver checkerboard oscillations before any pixel touches the output bitmap.
 */
internal fun isDeblurTileHealthy(
    nchwIn: FloatArray,
    nchwOut: FloatArray,
    validW: Int,
    validH: Int,
    tileSize: Int = NAFNET_TILE_SIZE
): Boolean {
    if (validW <= 0 || validH <= 0) return false
    val plane = tileSize * tileSize
    val gOff = plane
    val bOff = plane * 2
    if (nchwIn.size < plane * 3 || nchwOut.size < plane * 3) return false

    var sumAbsDiff = 0.0
    var extremeDiffCount = 0
    var hfInSum = 0.0
    var hfOutSum = 0.0
    var hfSamples = 0

    var prevInLumaRow = FloatArray(validW)
    var prevOutLumaRow = FloatArray(validW)

    for (y in 0 until validH) {
        val rowBase = y * tileSize
        var prevInLuma = 0f
        var prevOutLuma = 0f
        for (x in 0 until validW) {
            val idx = rowBase + x
            val rIn = nchwIn[idx]
            val gIn = nchwIn[gOff + idx]
            val bIn = nchwIn[bOff + idx]
            val rOut = nchwOut[idx]
            val gOut = nchwOut[gOff + idx]
            val bOut = nchwOut[bOff + idx]

            if (!rOut.isFinite() || !gOut.isFinite() || !bOut.isFinite()) {
                return false
            }

            val dr = abs(rOut - rIn)
            val dg = abs(gOut - gIn)
            val db = abs(bOut - bIn)
            sumAbsDiff += (dr + dg + db)
            if (maxOf(dr, dg, db) > 0.14f) {
                extremeDiffCount++
            }

            val inLuma = 0.299f * rIn + 0.587f * gIn + 0.114f * bIn
            val outLuma = 0.299f * rOut + 0.587f * gOut + 0.114f * bOut
            if (x > 0) {
                hfInSum += abs(inLuma - prevInLuma)
                hfOutSum += abs(outLuma - prevOutLuma)
                hfSamples++
            }
            if (y > 0) {
                hfInSum += abs(inLuma - prevInLumaRow[x])
                hfOutSum += abs(outLuma - prevOutLumaRow[x])
                hfSamples++
            }
            prevInLuma = inLuma
            prevOutLuma = outLuma
            prevInLumaRow[x] = inLuma
            prevOutLumaRow[x] = outLuma
        }
    }

    val pixelCount = (validW * validH).toFloat()
    val meanAbsDiff = (sumAbsDiff / (3.0 * pixelCount)).toFloat()
    val extremeFrac = extremeDiffCount / pixelCount
    val hfInMean = if (hfSamples > 0) (hfInSum / hfSamples).toFloat() else 0f
    val hfOutMean = if (hfSamples > 0) (hfOutSum / hfSamples).toFloat() else 0f

    return meanAbsDiff <= 0.085f &&
        extremeFrac <= 0.18f &&
        hfOutMean <= (hfInMean * 2.5f + 0.045f)
}

/**
 * Scene white-balance, brightness regime, and dynamic-range statistics computed from `512x512`.
 */
internal data class SceneColorStats(
    val awbRFixed: Int,
    val awbGFixed: Int,
    val awbBFixed: Int,
    val blackPoint: Int,
    val whitePoint: Int,
    val meanLuma: Float,
    val isOutdoor: Boolean
)

/**
 * Builds a gentle HDR filmic tone LUT with smooth highlight compression above `0.72` so
 * bright sky preserves blue tones & clouds while shadows/buildings lift cleanly.
 */
internal fun buildDynamicFilmicToneLut(
    blackPoint: Int,
    whitePoint: Int,
    isOutdoor: Boolean,
    shadowLiftAmount: Double = if (isOutdoor) 0.11 else 0.08,
    contrastMix: Double = if (isOutdoor) 0.14 else 0.15
): IntArray {
    val lut = IntArray(256)
    val span = (whitePoint - blackPoint).coerceAtLeast(180).toDouble()

    for (i in 0..255) {
        val x = ((i - blackPoint) / span).coerceIn(0.0, 1.0)
        val lifted = x + shadowLiftAmount * x * (1.0 - x) * (1.0 - x) * 4.0
        val sCurve = lifted * lifted * (3.0 - 2.0 * lifted)
        val contrasted = lifted * (1.0 - contrastMix) + sCurve * contrastMix
        // Soft highlight shoulder above 0.72 to prevent small sky patches from clipping to 255
        val rolled = if (contrasted > 0.72) {
            val excess = contrasted - 0.72
            0.72 + (excess / (1.0 + excess * 0.65)) * 1.18
        } else {
            contrasted
        }
        lut[i] = (rolled * 255.0).roundToInt().coerceIn(0, 255)
    }
    return lut
}

/**
 * Result metadata returned after processing completes.
 */
internal data class EnhanceResult(
    val bitmap: Bitmap,
    val backendLabel: String,
    val modeTag: String
)

/**
 * Local computational photography engine powering:
 * - **2-frame AE-Bracketed HDR Exposure Fusion**
 * - **NAFNet (`nafnet_fp16.tflite`) GPU Deblurring** (optional toggle)
 * - **Real-ESRGAN (`realesr_general_x4v3.tflite`)** for `>= 1.5x` zoom
 * - **DLSS (`1x / 2x`)** & **FSR (5-Stage Shared-Anchor Quadrant + Master Merge)**
 */
internal class AiPhotoEnhancer(context: Context) : AutoCloseable {

    private val appContext = context.applicationContext
    private var lightingModel: CompiledModel? = null
    private var lightingUsesGpu: Boolean = false

    private var superResModel: CompiledModel? = null
    private var superResUsesGpu: Boolean = false

    private var depthModel: CompiledModel? = null
    private var depthUsesGpu: Boolean = false

    private fun ensureLightingModel(): Boolean {
        if (lightingModel != null) return lightingUsesGpu
        val (model, gpu) = loadCompiledModel(LIGHTING_MODEL_ASSET)
        lightingModel = model
        lightingUsesGpu = gpu
        Log.i(TAG, "Lighting model ready on ${if (gpu) "GPU" else "CPU"}")
        return gpu
    }

    private fun ensureSuperResModel(): Boolean {
        if (superResModel != null) return superResUsesGpu
        val (model, gpu) = loadCompiledModel(SUPER_RES_MODEL_ASSET)
        superResModel = model
        superResUsesGpu = gpu
        Log.i(TAG, "SuperRes model ready on ${if (gpu) "GPU" else "CPU"}")
        return gpu
    }

    private fun ensureDepthModel(): CompiledModel? {
        if (depthModel != null) return depthModel
        return runCatching {
            val (model, gpu) = loadCompiledModel(DEPTH_MODEL_ASSET)
            depthModel = model
            depthUsesGpu = gpu
            Log.i(TAG, "MiDaS depth model ready on ${if (gpu) "GPU" else "CPU"}")
            model
        }.onFailure { err ->
            Log.w(TAG, "Depth model init skipped: ${err.message}")
        }.getOrNull()
    }

    private fun computeNormalizedDepthMap(source: Bitmap): FloatArray? {
        val model = ensureDepthModel() ?: return null
        val small = source.scale(DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE, filter = true)
        val count = DEPTH_INPUT_SIZE * DEPTH_INPUT_SIZE
        val pixels = IntArray(count)
        small.getPixels(pixels, 0, DEPTH_INPUT_SIZE, 0, 0, DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE)
        if (small !== source) small.recycle()

        val nhwc = FloatArray(count * 3)
        val inv255 = 1f / 255f
        val meanR = 0.485f; val meanG = 0.456f; val meanB = 0.406f
        val invStdR = 1f / 0.229f; val invStdG = 1f / 0.224f; val invStdB = 1f / 0.225f
        var dst = 0
        for (px in pixels) {
            nhwc[dst++] = (((px ushr 16) and 0xFF) * inv255 - meanR) * invStdR
            nhwc[dst++] = (((px ushr 8) and 0xFF) * inv255 - meanG) * invStdG
            nhwc[dst++] = ((px and 0xFF) * inv255 - meanB) * invStdB
        }

        val inputBuffers = model.createInputBuffers()
        val outputBuffers = model.createOutputBuffers()
        return try {
            inputBuffers[0].writeFloat(nhwc)
            model.run(inputBuffers, outputBuffers)
            val rawOut = outputBuffers[0].readFloat()
            normalizeDepthMap(rawOut)
        } catch (err: Throwable) {
            Log.w(TAG, "Depth inference failed: ${err.message}")
            null
        } finally {
            inputBuffers.forEach { it.close() }
            outputBuffers.forEach { it.close() }
        }
    }

    private fun loadCompiledModel(assetName: String): Pair<CompiledModel, Boolean> {
        return try {
            val gpuModel = CompiledModel.create(
                appContext.assets,
                assetName,
                CompiledModel.Options(Accelerator.GPU),
                null
            )
            gpuModel to true
        } catch (e: Throwable) {
            Log.w(TAG, "GPU init failed for $assetName, falling back to CPU: ${e.message}")
            val cpuModel = CompiledModel.create(
                appContext.assets,
                assetName,
                CompiledModel.Options(Accelerator.CPU),
                null
            )
            cpuModel to false
        }
    }

    /**
     * Runs fast multi-threaded C++ ARM NEON Richardson-Lucy optical deconvolution (`~150–250ms` on 16MP,
     * completely immune to Mali GPU FP16 checkerboard overflows), falling back cleanly to Kotlin RL if
     * native binaries are unavailable.
     */
    private fun runDeblurPass(
        source: Bitmap,
        onProgress: (done: Int, total: Int) -> Unit
    ): Pair<Bitmap, Boolean> {
        onProgress(1, 3)
        if (NativePhotonicEngine.applyOpticalDeblur(source, iterations = 4)) {
            onProgress(3, 3)
            return source to true
        }
        val optical = applyOpticalRichardsonLucyDeblur(source, onProgress)
        return optical to false
    }

    /**
     * Standalone optical deblurring (used when `Mode == OFF` and `DEBLUR == ON`).
     */
    fun enhanceFileDeblurOnly(
        sourceFile: File?,
        burstFiles: List<File> = emptyList(),
        darkHighlightFile: File? = null,
        rotationDegrees: Int = 0,
        zoomRatio: Float = 1f,
        onProgress: (stageLabel: String, overallPercent: Int) -> Unit
    ): EnhanceResult {
        val t0 = System.nanoTime()
        onProgress("Deblur", 8)

        var workingBitmap = decodeSourceOrMergeBurst(sourceFile, burstFiles, darkHighlightFile, rotationDegrees)
        onProgress("Deblur", 32)
        val (deblurred, usedNative) = runDeblurPass(workingBitmap) { done, total ->
            val pct = 35 + ((done * 60f) / total.coerceAtLeast(1)).toInt()
            onProgress("Deblur", pct.coerceIn(35, 95))
        }
        if (deblurred !== workingBitmap) {
            workingBitmap.recycle()
            workingBitmap = deblurred
        }

        onProgress("Deblur", 100)
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        val backend = if (usedNative) "Native C++" else "Optical CPU"
        Log.i(TAG, "Deblur-only ${workingBitmap.width}x${workingBitmap.height} (zoom=$zoomRatio, $backend) in ${elapsedMs}ms")
        return EnhanceResult(bitmap = workingBitmap, backendLabel = backend, modeTag = "DEBLUR")
    }

    /**
     * Runs **PRO HDR**: Hardware `ExtensionMode.HDR` + optional Depth 3D Pop + optional C++ Deblur
     * + `>= 1.5x` Zoom SR + iOS Filmic Tone, Neutral-Safe Color & Multi-Scale Texture Acutance.
     */
    fun enhanceFileHdr(
        sourceFile: File?,
        burstFiles: List<File> = emptyList(),
        darkHighlightFile: File? = null,
        rotationDegrees: Int = 0,
        zoomRatio: Float = 1f,
        depthEnabled: Boolean = false,
        deblurEnabled: Boolean = false,
        onProgress: (stageLabel: String, overallPercent: Int) -> Unit
    ): EnhanceResult = runPhotonicPipeline(
        sourceFile = sourceFile,
        burstFiles = burstFiles,
        darkHighlightFile = darkHighlightFile,
        rotationDegrees = rotationDegrees,
        zoomRatio = zoomRatio,
        isDctMode = false,
        depthEnabled = depthEnabled,
        deblurEnabled = deblurEnabled,
        onProgress = onProgress
    )

    /**
     * Runs **PRO DCT**: 6-Frame `16x16` Lucky Sharpness + `2D 8x8 DCT` Frequency-Domain Wiener Merge +
     * Wide-Feather `-1.6 EV` Laplacian Sky HDR + optional Depth 3D Pop + optional C++ Deblur +
     * `>= 1.5x` Zoom SR + iOS Filmic Tone & Multi-Scale Texture Acutance.
     */
    fun enhanceFileDct(
        sourceFile: File?,
        burstFiles: List<File> = emptyList(),
        darkHighlightFile: File? = null,
        rotationDegrees: Int = 0,
        zoomRatio: Float = 1f,
        depthEnabled: Boolean = false,
        deblurEnabled: Boolean = false,
        onProgress: (stageLabel: String, overallPercent: Int) -> Unit
    ): EnhanceResult = runPhotonicPipeline(
        sourceFile = sourceFile,
        burstFiles = burstFiles,
        darkHighlightFile = darkHighlightFile,
        rotationDegrees = rotationDegrees,
        zoomRatio = zoomRatio,
        isDctMode = true,
        depthEnabled = depthEnabled,
        deblurEnabled = deblurEnabled,
        onProgress = onProgress
    )

    private fun runPhotonicPipeline(
        sourceFile: File?,
        burstFiles: List<File>,
        darkHighlightFile: File?,
        rotationDegrees: Int,
        zoomRatio: Float,
        isDctMode: Boolean,
        depthEnabled: Boolean,
        deblurEnabled: Boolean,
        onProgress: (stageLabel: String, overallPercent: Int) -> Unit
    ): EnhanceResult {
        val t0 = System.nanoTime()
        onProgress(if (isDctMode) "2D DCT Merge" else "HDR Decode", 8)

        var workingBitmap = decodeSourceOrMergeBurst(sourceFile, burstFiles, darkHighlightFile, rotationDegrees)
        val isZoomed = zoomRatio >= ZOOM_THRESHOLD
        val isHighZoom = zoomRatio >= HIGH_ZOOM_THRESHOLD
        var usedGpu = !isZoomed || ensureSuperResModel()

        if (deblurEnabled) {
            onProgress("Deblur", 28)
            val (deblurred, _) = runDeblurPass(workingBitmap) { done, total ->
                val pct = 28 + ((done * 16f) / total.coerceAtLeast(1)).toInt()
                onProgress("Deblur", pct.coerceIn(28, 44))
            }
            if (deblurred !== workingBitmap) {
                workingBitmap.recycle()
                workingBitmap = deblurred
            }
        }

        if (isZoomed) {
            val srGpu = ensureSuperResModel()
            usedGpu = srGpu
            val srStart = if (deblurEnabled) 44 else 28
            val superResBmp = runZoomSuperResolution(
                source = workingBitmap,
                zoomRatio = zoomRatio,
                isGpu = srGpu,
                onTileProgress = { done, total ->
                    val pct = srStart + ((done * 22f) / total.coerceAtLeast(1)).toInt()
                    onProgress("Zoom SR", pct.coerceIn(srStart, srStart + 22))
                }
            )
            if (superResBmp !== workingBitmap) {
                workingBitmap.recycle()
                workingBitmap = superResBmp
            }
        }

        var depthMap: FloatArray? = null
        if (depthEnabled) {
            onProgress("Depth 3D", 70)
            depthMap = computeNormalizedDepthMap(workingBitmap)
        }

        onProgress("Filmic Grade", 78)
        val sharpMult = if (deblurEnabled) 0.55f else 1.0f
        val zoomSharpMult = if (isZoomed) 0.72f else 1.0f
        val effectiveDenoise = when {
            isHighZoom -> 1.55f
            isZoomed -> 1.30f
            isDctMode -> 0.75f
            else -> 0.80f
        }
        val nativeGraded = NativePhotonicEngine.applyPhotonicGrade(
            bitmap = workingBitmap,
            awbScale = if (isDctMode) 0.22f else 0.16f,
            shadowLift = 0.08f,
            contrastMix = if (isDctMode) 0.40f else 0.28f,
            vibranceBoost = if (isDctMode) 50f else 46f,
            clarityAmount = (if (isDctMode) 0.42f else 0.34f) * sharpMult * zoomSharpMult,
            sharpenAmount = (if (isDctMode) 0.48f else 0.46f) * sharpMult * zoomSharpMult,
            highlightProtect = true,
            depthMap = depthMap,
            depthWidth = if (depthMap != null) DEPTH_INPUT_SIZE else 0,
            depthHeight = if (depthMap != null) DEPTH_INPUT_SIZE else 0,
            leicaLook = if (isDctMode) 1.0f else 0.0f,
            denoiseStrength = effectiveDenoise
        )

        val tag = buildString {
            append(if (isDctMode) "PRO DCT" else "PRO HDR")
            if (depthMap != null) append(" + Depth")
            if (deblurEnabled) append(" + Deblur")
        }

        if (nativeGraded) {
            onProgress(if (isDctMode) "PRO DCT" else "PRO HDR", 100)
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            val backend = buildString {
                append(if (isDctMode) "DCT C++" else "Photonic C++")
                if (depthMap != null) append(if (depthUsesGpu) " + Depth GPU" else " + Depth CPU")
                if (isZoomed) append(if (usedGpu) " + GPU SR" else " + CPU SR")
            }
            Log.i(TAG, "$tag ${workingBitmap.width}x${workingBitmap.height} ($backend) in ${elapsedMs}ms")
            return EnhanceResult(bitmap = workingBitmap, backendLabel = backend, modeTag = tag)
        }

        // Kotlin fallback when native binary is unavailable
        ensureLightingModel()
        val fallbackProfile = getFsrStageProfile(isFinalMergeStage = true, isZoomed = isZoomed)
        val (globalStats, globalGainMap) = analyzeAndComputeLightingMap(workingBitmap, fallbackProfile)
        val finalBitmap = applyFullResEnhancement(
            source = workingBitmap,
            stats = globalStats,
            gainMap512 = globalGainMap,
            profile = fallbackProfile,
            skipLumaDenoise = isZoomed,
            overshootMargin = if (isHighZoom) 6 else 4,
            onStripProgress = { doneRows, totalRows ->
                val pct = 80 + ((doneRows * 19f) / totalRows.coerceAtLeast(1)).toInt()
                onProgress("Filmic Grade", pct.coerceIn(80, 99))
            }
        )
        if (finalBitmap !== workingBitmap) workingBitmap.recycle()
        onProgress(tag, 100)
        return EnhanceResult(bitmap = finalBitmap, backendLabel = "CPU", modeTag = tag)
    }

    private fun decodeSourceOrMergeBurst(
        sourceFile: File?,
        burstFiles: List<File>,
        darkHighlightFile: File?,
        rotationDegrees: Int
    ): Bitmap {
        val validBurst = burstFiles.filter { it.exists() }
        if (validBurst.isNotEmpty()) {
            val dims = readZnyvDimensions(validBurst[0])
            if (dims != null) {
                val (w, h) = dims
                val rot = ((rotationDegrees % 360) + 360) % 360
                val outW = if (rot == 90 || rot == 270) h else w
                val outH = if (rot == 90 || rot == 270) w else h
                val outBmp = createBitmap(outW, outH)
                val darkZnyv = darkHighlightFile?.takeIf {
                    it.exists() && it.name.endsWith(".znyv", ignoreCase = true)
                }?.absolutePath
                val ok = NativePhotonicEngine.mergeYuvBurstToBitmap(
                    framePaths = validBurst.map { it.absolutePath }.toTypedArray(),
                    darkFramePath = darkZnyv,
                    rotationDegrees = rotationDegrees,
                    outBitmap = outBmp
                )
                if (ok) {
                    if (darkZnyv == null && darkHighlightFile != null && darkHighlightFile.exists()) {
                        val darkBmp = runCatching { decodeUprightBitmap(darkHighlightFile) }.getOrNull()
                        if (darkBmp != null) {
                            val fused = fuseHdrBitmaps(darkBmp = darkBmp, normBmp = outBmp)
                            darkBmp.recycle()
                            outBmp.recycle()
                            return fused
                        }
                    }
                    return outBmp
                }
                outBmp.recycle()
            }
        }
        val safeSource = checkNotNull(sourceFile) { "No capture input provided for enhancement" }
        return decodeWithOptionalHdrFusion(safeSource, darkHighlightFile)
    }

    private fun readZnyvDimensions(file: File): Pair<Int, Int>? {
        val header = ByteArray(12)
        val readBytes = runCatching {
            FileInputStream(file).use { it.read(header) }
        }.getOrDefault(-1)
        if (readBytes < 12) return null
        val bb = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
        val magic = bb.int
        val w = bb.int
        val h = bb.int
        if (magic != 0x56594E5A || w <= 0 || h <= 0) return null
        return w to h
    }

    private fun decodeWithOptionalHdrFusion(sourceFile: File, darkHighlightFile: File?): Bitmap {
        val normBmp = decodeUprightBitmap(sourceFile)
        if (darkHighlightFile == null || !darkHighlightFile.exists()) {
            return normBmp
        }
        val darkBmp = runCatching { decodeUprightBitmap(darkHighlightFile) }.getOrNull() ?: return normBmp
        val fused = fuseHdrBitmaps(darkBmp = darkBmp, normBmp = normBmp)
        darkBmp.recycle()
        normBmp.recycle()
        return fused
    }

    /**
     * Runs NAFNet (`nafnet_fp16.tflite`, `256x256` NCHW -> `256x256` NCHW) on a `1024px` working
     * grid, extracts the high-frequency deblur residual, and transfers it smoothly onto full-res [source].
     */
    private fun computeScaledDeblurDimensions(width: Int, height: Int): Pair<Int, Int> {
        val longest = maxOf(width, height)
        val maxWork = 1024
        if (longest <= maxWork) return width to height
        val s = maxWork.toFloat() / longest.toFloat()
        return (width * s).roundToInt().coerceAtLeast(1) to (height * s).roundToInt().coerceAtLeast(1)
    }

    private fun runNafnetResidualDeblurOrNull(
        source: Bitmap,
        model: CompiledModel,
        onTileProgress: (done: Int, total: Int) -> Unit
    ): Bitmap? {
        val (workW, workH) = computeScaledDeblurDimensions(source.width, source.height)
        val workBmp = if (workW != source.width || workH != source.height) {
            source.scale(workW, workH, filter = true)
        } else {
            source
        }

        val xStarts = computeTileStarts(workW, NAFNET_TILE_SIZE, NAFNET_TILE_OVERLAP)
        val yStarts = computeTileStarts(workH, NAFNET_TILE_SIZE, NAFNET_TILE_OVERLAP)
        val totalTiles = xStarts.size * yStarts.size

        val deblurredSmall = createBitmap(workW, workH)
        val inputBuffers = model.createInputBuffers()
        val outputBuffers = model.createOutputBuffers()

        val tileCount = NAFNET_TILE_SIZE * NAFNET_TILE_SIZE
        val tilePixels = IntArray(tileCount)
        val nchwIn = FloatArray(tileCount * 3)
        val tileOutArgb = IntArray(tileCount)
        val overlapStrip = IntArray(NAFNET_TILE_OVERLAP * NAFNET_TILE_SIZE)

        var abortedForDriverArtifact = false
        try {
            var completed = 0
            loopTiles@ for ((rowIdx, y0) in yStarts.withIndex()) {
                val actualH = minOf(NAFNET_TILE_SIZE, workH - y0)
                for ((colIdx, x0) in xStarts.withIndex()) {
                    val actualW = minOf(NAFNET_TILE_SIZE, workW - x0)

                    extractClampedTileDynamic(workBmp, x0, y0, actualW, actualH, NAFNET_TILE_SIZE, tilePixels)
                    argbToNchwFloat(tilePixels, nchwIn, NAFNET_TILE_SIZE)

                    inputBuffers[0].writeFloat(nchwIn)
                    model.run(inputBuffers, outputBuffers)
                    val nchwOut = outputBuffers[0].readFloat()

                    if (!isDeblurTileHealthy(nchwIn, nchwOut, actualW, actualH, NAFNET_TILE_SIZE)) {
                        Log.w(TAG, "NAFNet tile ($colIdx,$rowIdx) failed health check (GPU FP16/checkerboard guard); switching to optical deblur")
                        abortedForDriverArtifact = true
                        break@loopTiles
                    }

                    nchwFloatToArgbDynamic(nchwOut, tileOutArgb, actualW, actualH, NAFNET_TILE_SIZE)

                    if (colIdx > 0) {
                        val prevEndX = xStarts[colIdx - 1] + NAFNET_TILE_SIZE
                        val hOverlap = (prevEndX - x0).coerceIn(0, minOf(NAFNET_TILE_OVERLAP, actualW))
                        if (hOverlap > 0) {
                            deblurredSmall.getPixels(overlapStrip, 0, hOverlap, x0, y0, hOverlap, actualH)
                            blendHorizontalOverlap(overlapStrip, tileOutArgb, hOverlap, actualW, actualH)
                        }
                    }

                    if (rowIdx > 0) {
                        val prevEndY = yStarts[rowIdx - 1] + NAFNET_TILE_SIZE
                        val vOverlap = (prevEndY - y0).coerceIn(0, minOf(NAFNET_TILE_OVERLAP, actualH))
                        if (vOverlap > 0) {
                            deblurredSmall.getPixels(overlapStrip, 0, actualW, x0, y0, actualW, vOverlap)
                            blendVerticalOverlap(overlapStrip, tileOutArgb, actualW, vOverlap)
                        }
                    }

                    deblurredSmall.setPixels(tileOutArgb, 0, actualW, x0, y0, actualW, actualH)
                    completed++
                    onTileProgress(completed, totalTiles)
                }
            }
        } finally {
            inputBuffers.forEach { it.close() }
            outputBuffers.forEach { it.close() }
        }

        if (abortedForDriverArtifact) {
            if (workBmp !== source) workBmp.recycle()
            deblurredSmall.recycle()
            return null
        }

        if (workBmp === source) {
            return deblurredSmall
        }

        return transferDeblurResidualBilinear(
            fullSource = source,
            smallOrig = workBmp,
            smallDeblur = deblurredSmall
        ).also {
            workBmp.recycle()
            deblurredSmall.recycle()
        }
    }

    /**
     * Deterministic CPU FP32 **damped Richardson-Lucy optical deconvolution** fallback.
     * Sharpens slight focus/handshake blur on edges using 4 iterations of separable `[0.2, 0.6, 0.2]`
     * optical PSF deconvolution with local variance noise gating and [clampDeRingingLuma] protection,
     * followed by bilinear residual transfer onto full resolution — completely immune to FP16 overflow.
     */
    private fun applyOpticalRichardsonLucyDeblur(
        source: Bitmap,
        onProgress: (done: Int, total: Int) -> Unit
    ): Bitmap {
        val (workW, workH) = computeScaledDeblurDimensions(source.width, source.height)
        val workBmp = if (workW != source.width || workH != source.height) {
            source.scale(workW, workH, filter = true)
        } else {
            source
        }

        val count = workW * workH
        val pixels = IntArray(count)
        workBmp.getPixels(pixels, 0, workW, 0, 0, workW, workH)

        val origLuma = FloatArray(count)
        val estLuma = FloatArray(count)
        for (i in 0 until count) {
            val px = pixels[i]
            val l = (0.299f * ((px ushr 16) and 0xFF) +
                0.587f * ((px ushr 8) and 0xFF) +
                0.114f * (px and 0xFF)).coerceAtLeast(1f)
            origLuma[i] = l
            estLuma[i] = l
        }

        val blurBuf = FloatArray(count)
        val tmpBuf = FloatArray(count)
        val ratioBuf = FloatArray(count)
        val totalSteps = 5
        onProgress(1, totalSteps)

        // 4 iterations of damped Richardson-Lucy deconvolution with symmetric 3x3 PSF
        for (iter in 0 until 4) {
            blurSeparablePsf3x3(estLuma, tmpBuf, blurBuf, workW, workH)
            for (i in 0 until count) {
                ratioBuf[i] = (origLuma[i] / blurBuf[i].coerceAtLeast(1f)).coerceIn(0.72f, 1.36f)
            }
            blurSeparablePsf3x3(ratioBuf, tmpBuf, blurBuf, workW, workH)
            for (i in 0 until count) {
                estLuma[i] = (estLuma[i] * blurBuf[i]).coerceIn(1f, 255f)
            }
            onProgress(iter + 2, totalSteps)
        }

        // Write deblurred pixels on working grid with flat-noise damping + neighbor de-ringing clamp
        val outSmallPx = IntArray(count)
        for (y in 0 until workH) {
            val row = y * workW
            val yUp = (y - 1).coerceAtLeast(0) * workW
            val yDn = (y + 1).coerceAtMost(workH - 1) * workW
            for (x in 0 until workW) {
                val xL = (x - 1).coerceAtLeast(0)
                val xR = (x + 1).coerceAtMost(workW - 1)
                val idx = row + x

                val cL = origLuma[idx]
                val nU = origLuma[yUp + x]
                val nD = origLuma[yDn + x]
                val nL = origLuma[row + xL]
                val nR = origLuma[row + xR]
                val minN = minOf(cL, minOf(minOf(nU, nD), minOf(nL, nR))).roundToInt()
                val maxN = maxOf(cL, maxOf(maxOf(nU, nD), maxOf(nL, nR))).roundToInt()

                // Suppress flat sensor noise amplification while keeping crisp edge gain
                val localSpread = (maxN - minN).toFloat()
                val edgeWeight = ((localSpread - 3f) / 14f).coerceIn(0.18f, 1.0f)
                val rawTarget = (cL + (estLuma[idx] - cL) * edgeWeight).roundToInt()
                val safeTarget = clampDeRingingLuma(rawTarget, minN, maxN)
                val delta = (safeTarget - cL.roundToInt()).coerceIn(-44, 44)

                val px = pixels[idx]
                val r = (((px ushr 16) and 0xFF) + delta).coerceIn(0, 255)
                val g = (((px ushr 8) and 0xFF) + delta).coerceIn(0, 255)
                val b = ((px and 0xFF) + delta).coerceIn(0, 255)
                outSmallPx[idx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        val deblurredSmall = createBitmap(workW, workH).apply {
            setPixels(outSmallPx, 0, workW, 0, 0, workW, workH)
        }

        if (workBmp === source) {
            return deblurredSmall
        }

        return transferDeblurResidualBilinear(
            fullSource = source,
            smallOrig = workBmp,
            smallDeblur = deblurredSmall
        ).also {
            workBmp.recycle()
            deblurredSmall.recycle()
        }
    }

    private fun blurSeparablePsf3x3(
        src: FloatArray,
        tmp: FloatArray,
        dst: FloatArray,
        w: Int,
        h: Int
    ) {
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val xl = (x - 1).coerceAtLeast(0)
                val xr = (x + 1).coerceAtMost(w - 1)
                tmp[row + x] = 0.2f * src[row + xl] + 0.6f * src[row + x] + 0.2f * src[row + xr]
            }
        }
        for (y in 0 until h) {
            val row = y * w
            val yu = (y - 1).coerceAtLeast(0) * w
            val yd = (y + 1).coerceAtMost(h - 1) * w
            for (x in 0 until w) {
                dst[row + x] = 0.2f * tmp[yu + x] + 0.6f * tmp[row + x] + 0.2f * tmp[yd + x]
            }
        }
    }

    private fun transferDeblurResidualBilinear(
        fullSource: Bitmap,
        smallOrig: Bitmap,
        smallDeblur: Bitmap
    ): Bitmap {
        val workW = smallOrig.width
        val workH = smallOrig.height
        val fullW = fullSource.width
        val fullH = fullSource.height

        val smallOrigPx = IntArray(workW * workH)
        val smallDeblurPx = IntArray(workW * workH)
        smallOrig.getPixels(smallOrigPx, 0, workW, 0, 0, workW, workH)
        smallDeblur.getPixels(smallDeblurPx, 0, workW, 0, 0, workW, workH)

        // Precompute signed residual delta planes on small grid
        val dR = IntArray(workW * workH)
        val dG = IntArray(workW * workH)
        val dB = IntArray(workW * workH)
        for (i in 0 until workW * workH) {
            val oPx = smallOrigPx[i]
            val dPx = smallDeblurPx[i]
            dR[i] = (((dPx ushr 16) and 0xFF) - ((oPx ushr 16) and 0xFF)).coerceIn(-48, 48)
            dG[i] = (((dPx ushr 8) and 0xFF) - ((oPx ushr 8) and 0xFF)).coerceIn(-48, 48)
            dB[i] = ((dPx and 0xFF) - (oPx and 0xFF)).coerceIn(-48, 48)
        }

        val x0Arr = IntArray(fullW)
        val x1Arr = IntArray(fullW)
        val fxArr = IntArray(fullW)
        val denomX = (fullW - 1).coerceAtLeast(1).toFloat()
        for (x in 0 until fullW) {
            val sx = (x.toFloat() / denomX) * (workW - 1)
            val x0 = sx.toInt().coerceIn(0, workW - 1)
            x0Arr[x] = x0
            x1Arr[x] = (x0 + 1).coerceAtMost(workW - 1)
            fxArr[x] = ((sx - x0) * 256f).roundToInt().coerceIn(0, 256)
        }

        val out = createBitmap(fullW, fullH)
        val stripRows = 128
        val fullBuf = IntArray(fullW * stripRows)
        val denomY = (fullH - 1).coerceAtLeast(1).toFloat()

        var y = 0
        while (y < fullH) {
            val rows = minOf(stripRows, fullH - y)
            fullSource.getPixels(fullBuf, 0, fullW, 0, y, fullW, rows)
            for (r in 0 until rows) {
                val sy = ((y + r).toFloat() / denomY) * (workH - 1)
                val y0 = sy.toInt().coerceIn(0, workH - 1)
                val y1 = (y0 + 1).coerceAtMost(workH - 1)
                val fy = ((sy - y0) * 256f).roundToInt().coerceIn(0, 256)
                val invFy = 256 - fy
                val row0 = y0 * workW
                val row1 = y1 * workW
                val fRow = r * fullW

                for (x in 0 until fullW) {
                    val x0 = x0Arr[x]
                    val x1 = x1Arr[x]
                    val fx = fxArr[x]
                    val invFx = 256 - fx

                    val w00 = invFx * invFy
                    val w10 = fx * invFy
                    val w01 = invFx * fy
                    val w11 = fx * fy

                    val i00 = row0 + x0
                    val i10 = row0 + x1
                    val i01 = row1 + x0
                    val i11 = row1 + x1

                    val dr = (dR[i00] * w00 + dR[i10] * w10 + dR[i01] * w01 + dR[i11] * w11) shr 16
                    val dg = (dG[i00] * w00 + dG[i10] * w10 + dG[i01] * w01 + dG[i11] * w11) shr 16
                    val db = (dB[i00] * w00 + dB[i10] * w10 + dB[i01] * w01 + dB[i11] * w11) shr 16

                    val fPx = fullBuf[fRow + x]
                    val rr = (((fPx ushr 16) and 0xFF) + dr).coerceIn(0, 255)
                    val gg = (((fPx ushr 8) and 0xFF) + dg).coerceIn(0, 255)
                    val bb = ((fPx and 0xFF) + db).coerceIn(0, 255)
                    fullBuf[fRow + x] = (0xFF shl 24) or (rr shl 16) or (gg shl 8) or bb
                }
            }
            out.setPixels(fullBuf, 0, fullW, 0, y, fullW, rows)
            y += rows
        }
        return out
    }

    private fun mergeQuadrantsWithFeather(
        fullWidth: Int,
        fullHeight: Int,
        crops: List<QuadrantCrop>,
        quadrants: List<Bitmap>
    ): Bitmap {
        val out = createBitmap(fullWidth, fullHeight)
        val tl = crops[0]
        val tr = crops[1]
        val bl = crops[2]
        val br = crops[3]

        val stripRows = 128
        val rowOut = IntArray(fullWidth * stripRows)
        val bufL = IntArray(tl.width * stripRows)
        val bufR = IntArray(tr.width * stripRows)
        val bufL2 = IntArray(bl.width * stripRows)
        val bufR2 = IntArray(br.width * stripRows)

        val overlapXStart = tr.left
        val overlapXEnd = tl.left + tl.width
        val overlapW = (overlapXEnd - overlapXStart).coerceAtLeast(1)

        val overlapYStart = bl.top
        val overlapYEnd = tl.top + tl.height
        val overlapH = (overlapYEnd - overlapYStart).coerceAtLeast(1)

        var y = 0
        while (y < fullHeight) {
            val rows = minOf(stripRows, fullHeight - y)

            val topRowsEnd = minOf(y + rows, tl.height)
            if (y < tl.height) {
                val topCount = topRowsEnd - y
                quadrants[0].getPixels(bufL, 0, tl.width, 0, y, tl.width, topCount)
                quadrants[1].getPixels(bufR, 0, tr.width, 0, y, tr.width, topCount)
            }

            val botStartY = maxOf(y, bl.top)
            if ((y + rows) > bl.top) {
                val botCount = (y + rows) - botStartY
                quadrants[2].getPixels(bufL2, 0, bl.width, 0, botStartY - bl.top, bl.width, botCount)
                quadrants[3].getPixels(bufR2, 0, br.width, 0, botStartY - br.top, br.width, botCount)
            }

            for (r in 0 until rows) {
                val imgY = y + r
                val outRowOff = r * fullWidth

                if (imgY < overlapYStart) {
                    stitchHorizontalRow(bufL, r * tl.width, bufR, r * tr.width, tr, overlapXStart, overlapXEnd, overlapW, fullWidth, rowOut, outRowOff)
                } else if (imgY >= overlapYEnd) {
                    val bLocalR = imgY - botStartY
                    stitchHorizontalRow(bufL2, bLocalR * bl.width, bufR2, bLocalR * br.width, br, overlapXStart, overlapXEnd, overlapW, fullWidth, rowOut, outRowOff)
                } else {
                    val vAlpha = (imgY - overlapYStart + 0.5f) / overlapH.toFloat()
                    val tOffL = r * tl.width
                    val tOffR = r * tr.width
                    val bLocalR = imgY - botStartY
                    val bOffL = bLocalR * bl.width
                    val bOffR = bLocalR * br.width

                    for (x in 0 until fullWidth) {
                        val topPx = sampleStitchedX(x, bufL, tOffL, bufR, tOffR, tr, overlapXStart, overlapXEnd, overlapW)
                        val botPx = sampleStitchedX(x, bufL2, bOffL, bufR2, bOffR, br, overlapXStart, overlapXEnd, overlapW)
                        rowOut[outRowOff + x] = lerpArgb(topPx, botPx, vAlpha)
                    }
                }
            }

            out.setPixels(rowOut, 0, fullWidth, 0, y, fullWidth, rows)
            y += rows
        }
        return out
    }

    private fun stitchHorizontalRow(
        leftBuf: IntArray,
        leftOff: Int,
        rightBuf: IntArray,
        rightOff: Int,
        rightCrop: QuadrantCrop,
        overlapXStart: Int,
        overlapXEnd: Int,
        overlapW: Int,
        fullWidth: Int,
        outBuf: IntArray,
        outOff: Int
    ) {
        if (overlapXStart > 0) {
            System.arraycopy(leftBuf, leftOff, outBuf, outOff, overlapXStart)
        }
        for (x in overlapXStart until overlapXEnd) {
            val hAlpha = (x - overlapXStart + 0.5f) / overlapW.toFloat()
            outBuf[outOff + x] = lerpArgb(leftBuf[leftOff + x], rightBuf[rightOff + (x - rightCrop.left)], hAlpha)
        }
        val rightTailCount = fullWidth - overlapXEnd
        if (rightTailCount > 0) {
            System.arraycopy(
                rightBuf,
                rightOff + (overlapXEnd - rightCrop.left),
                outBuf,
                outOff + overlapXEnd,
                rightTailCount
            )
        }
    }

    private fun sampleStitchedX(
        x: Int,
        leftBuf: IntArray,
        leftOff: Int,
        rightBuf: IntArray,
        rightOff: Int,
        rightCrop: QuadrantCrop,
        overlapXStart: Int,
        overlapXEnd: Int,
        overlapW: Int
    ): Int {
        if (x < overlapXStart) return leftBuf[leftOff + x]
        if (x >= overlapXEnd) return rightBuf[rightOff + (x - rightCrop.left)]
        val hAlpha = (x - overlapXStart + 0.5f) / overlapW.toFloat()
        return lerpArgb(leftBuf[leftOff + x], rightBuf[rightOff + (x - rightCrop.left)], hAlpha)
    }

    /**
     * Analyzes scene white balance and builds an edge-aware bilateral local HDR + Zero-DCE map.
     * When [anchorStats] is supplied (for FSR quadrants), reuses global anchors so no corner
     * darkens or shifts independently of adjacent quadrants.
     */
    private fun analyzeAndComputeLightingMap(
        source: Bitmap,
        profile: DlssPassProfile,
        anchorStats: SceneColorStats? = null
    ): Pair<SceneColorStats, IntArray> {
        val model = checkNotNull(lightingModel) { "Zero-DCE model not initialized" }
        val scaled = if (source.width != LIGHTING_INPUT_SIZE || source.height != LIGHTING_INPUT_SIZE) {
            source.scale(LIGHTING_INPUT_SIZE, LIGHTING_INPUT_SIZE, filter = true)
        } else {
            source
        }

        val count = LIGHTING_INPUT_SIZE * LIGHTING_INPUT_SIZE
        val pixels = IntArray(count)
        scaled.getPixels(pixels, 0, LIGHTING_INPUT_SIZE, 0, 0, LIGHTING_INPUT_SIZE, LIGHTING_INPUT_SIZE)
        if (scaled !== source) scaled.recycle()

        val luma512 = IntArray(count)
        val stats: SceneColorStats
        if (anchorStats != null) {
            for (i in 0 until count) {
                luma512[i] = fastLuma(pixels[i])
            }
            stats = anchorStats
        } else {
            var sumR = 0L
            var sumG = 0L
            var sumB = 0L
            var validCount = 0L
            var totalLumaSum = 0L
            val lumaHist = IntArray(256)

            for (i in 0 until count) {
                val p = pixels[i]
                val r = (p ushr 16) and 0xFF
                val g = (p ushr 8) and 0xFF
                val b = p and 0xFF
                val luma = (77 * r + 150 * g + 29 * b) ushr 8
                luma512[i] = luma
                lumaHist[luma]++
                totalLumaSum += luma
                if (luma in 24..205) {
                    sumR += r
                    sumG += g
                    sumB += b
                    validCount++
                }
            }

            val meanLuma = (totalLumaSum.toFloat() / count) / 255f
            val isOutdoor = meanLuma >= 0.34f

            val baseAwbStrength = if (isOutdoor) 0.14f else 0.40f
            val awbStrength = baseAwbStrength * profile.awbScale
            val (awbR, awbG, awbB) = if (validCount > 512L && awbStrength > 0.01f) {
                val avgR = (sumR.toFloat() / validCount).coerceAtLeast(1f)
                val avgG = (sumG.toFloat() / validCount).coerceAtLeast(1f)
                val avgB = (sumB.toFloat() / validCount).coerceAtLeast(1f)
                val gray = (avgR + avgG + avgB) / 3f
                Triple(
                    (1f + ((gray / avgR) - 1f) * awbStrength).coerceIn(0.91f, 1.10f),
                    (1f + ((gray / avgG) - 1f) * awbStrength).coerceIn(0.93f, 1.07f),
                    (1f + ((gray / avgB) - 1f) * awbStrength).coerceIn(0.91f, if (isOutdoor) 1.03f else 1.11f)
                )
            } else {
                Triple(1f, 1f, 1f)
            }

            val blackPoint = findPercentileBin(lumaHist, count, 0.008f).coerceIn(0, if (isOutdoor) 12 else 18)
            val whitePoint = findPercentileBin(lumaHist, count, 0.995f).coerceIn(228, 255)
            stats = SceneColorStats(
                awbRFixed = (awbR * 256f).roundToInt(),
                awbGFixed = (awbG * 256f).roundToInt(),
                awbBFixed = (awbB * 256f).roundToInt(),
                blackPoint = blackPoint,
                whitePoint = whitePoint,
                meanLuma = meanLuma,
                isOutdoor = isOutdoor
            )
        }

        val awbR = stats.awbRFixed / 256f
        val awbG = stats.awbGFixed / 256f
        val awbB = stats.awbBFixed / 256f
        val localLuma512 = edgeAwareBilateralBlur512(luma512, radius = 14, rangeThreshold = 34)

        val nhwcIn = FloatArray(count * 3)
        val inv255 = 1f / 255f
        var dst = 0
        for (i in 0 until count) {
            val p = pixels[i]
            val lumaFrac = luma512[i] * inv255
            val hlFade = ((0.85f - lumaFrac) / 0.30f).coerceIn(0f, 1f)
            val rMul = 1f + (awbR - 1f) * hlFade
            val gMul = 1f + (awbG - 1f) * hlFade
            val bMul = 1f + (awbB - 1f) * hlFade

            nhwcIn[dst++] = (((p ushr 16) and 0xFF) * rMul * inv255).coerceIn(0f, 1f)
            nhwcIn[dst++] = (((p ushr 8) and 0xFF) * gMul * inv255).coerceIn(0f, 1f)
            nhwcIn[dst++] = ((p and 0xFF) * bMul * inv255).coerceIn(0f, 1f)
        }

        val inputBuffers = model.createInputBuffers()
        val outputBuffers = model.createOutputBuffers()
        val nhwcOut: FloatArray
        try {
            inputBuffers[0].writeFloat(nhwcIn)
            model.run(inputBuffers, outputBuffers)
            nhwcOut = outputBuffers[0].readFloat()
        } finally {
            inputBuffers.forEach { it.close() }
            outputBuffers.forEach { it.close() }
        }

        val sceneBoost = ((0.62f - stats.meanLuma) / 0.44f).coerceIn(0.26f, 0.86f) * profile.lightingScale
        val isAnchoredQuadrant = anchorStats != null
        val gainMapFixed = IntArray(count)
        var src = 0
        for (i in 0 until count) {
            val r0 = nhwcIn[src]
            val g0 = nhwcIn[src + 1]
            val b0 = nhwcIn[src + 2]

            val r1 = nhwcOut[src].coerceIn(0f, 1f)
            val g1 = nhwcOut[src + 1].coerceIn(0f, 1f)
            val b1 = nhwcOut[src + 2].coerceIn(0f, 1f)
            src += 3

            val inL = 0.299f * r0 + 0.587f * g0 + 0.114f * b0
            val outL = 0.299f * r1 + 0.587f * g1 + 0.114f * b1
            val localL = localLuma512[i] * inv255

            // Strict highlight guard regardless of scene meanLuma so small sky patches never clip!
            val highlightGuard = computeHighlightGuard(inL)
            val shadowMask = (1f - inL).coerceIn(0f, 1f)
            val rawGain = if (inL > 0.025f) (outL / inL).coerceIn(1.0f, 2.20f) else 1.65f
            val dceWeight = sceneBoost * highlightGuard * (0.18f + 0.82f * shadowMask * shadowMask)
            var finalGain = 1f + (rawGain - 1f) * dceWeight

            // Always lift dark foreground regions (buildings/land under sky) without touching bright sky
            if (localL < 0.46f) {
                val fgLift = ((0.46f - localL) / 0.46f) * 0.24f * profile.lightingScale * highlightGuard
                finalGain *= (1f + fgLift)
            } else if (!isAnchoredQuadrant && stats.isOutdoor && localL > 0.68f && inL > 0.58f) {
                val skyRecover = ((localL - 0.68f) / 0.32f).coerceIn(0f, 1f) * 0.10f * profile.lightingScale
                finalGain *= (1f - skyRecover)
            }

            gainMapFixed[i] = (finalGain * 256f).roundToInt().coerceIn(228, 560)
        }
        return stats to gainMapFixed
    }

    private fun runZoomSuperResolution(
        source: Bitmap,
        zoomRatio: Float,
        isGpu: Boolean,
        onTileProgress: (completedTiles: Int, totalTiles: Int) -> Unit
    ): Bitmap {
        val model = checkNotNull(superResModel) { "SuperRes model not initialized" }
        val (workW, workH) = computeWorkingDimensions(source.width, source.height, zoomRatio, isGpu)
        val scaledSource = if (workW != source.width || workH != source.height) {
            source.scale(workW, workH, filter = true)
        } else {
            source
        }

        val workingBitmap = if (zoomRatio >= ZOOM_THRESHOLD) {
            // Pure edge-preserving luma + chroma denoise BEFORE Real-ESRGAN so zoomed sensor grain
            // is eliminated first instead of being 4x amplified into gritty artifacts.
            val cleanInput = if (scaledSource !== source) {
                scaledSource
            } else {
                scaledSource.copy(Bitmap.Config.ARGB_8888, true)
            }
            NativePhotonicEngine.applyPhotonicGrade(
                bitmap = cleanInput,
                awbScale = 0f,
                shadowLift = 0f,
                contrastMix = 0f,
                vibranceBoost = 0f,
                clarityAmount = 0f,
                sharpenAmount = 0f,
                highlightProtect = false,
                leicaLook = 0f,
                denoiseStrength = if (zoomRatio >= HIGH_ZOOM_THRESHOLD) 1.65f else 1.40f
            )
            cleanInput
        } else {
            scaledSource
        }

        val xStarts = computeTileStarts(workW)
        val yStarts = computeTileStarts(workH)
        val totalTiles = xStarts.size * yStarts.size

        val outW = workW * UPSCALE_FACTOR
        val outH = workH * UPSCALE_FACTOR
        val superResBitmap = createBitmap(outW, outH)

        val inputBuffers = model.createInputBuffers()
        val outputBuffers = model.createOutputBuffers()

        val tilePixels = IntArray(TILE_INPUT_SIZE * TILE_INPUT_SIZE)
        val nhwcInput = FloatArray(TILE_INPUT_SIZE * TILE_INPUT_SIZE * 3)
        val tileOutArgb = IntArray(TILE_OUTPUT_SIZE * TILE_OUTPUT_SIZE)
        val overlapStrip = IntArray(OUTPUT_OVERLAP * TILE_OUTPUT_SIZE)

        try {
            var completed = 0
            for ((rowIdx, y0) in yStarts.withIndex()) {
                val actualTileH = minOf(TILE_INPUT_SIZE, workH - y0)
                val outTileH = actualTileH * UPSCALE_FACTOR
                val dstY = y0 * UPSCALE_FACTOR

                for ((colIdx, x0) in xStarts.withIndex()) {
                    val actualTileW = minOf(TILE_INPUT_SIZE, workW - x0)
                    val outTileW = actualTileW * UPSCALE_FACTOR
                    val dstX = x0 * UPSCALE_FACTOR

                    extractClampedTileDynamic(workingBitmap, x0, y0, actualTileW, actualTileH, TILE_INPUT_SIZE, tilePixels)
                    argbToNhwcFloat(tilePixels, nhwcInput)

                    inputBuffers[0].writeFloat(nhwcInput)
                    model.run(inputBuffers, outputBuffers)
                    val nchwOut = outputBuffers[0].readFloat()

                    nchwFloatToArgbDynamic(nchwOut, tileOutArgb, outTileW, outTileH, TILE_OUTPUT_SIZE)

                    if (colIdx > 0) {
                        val prevEndX = (xStarts[colIdx - 1] + TILE_INPUT_SIZE) * UPSCALE_FACTOR
                        val hOverlap = (prevEndX - dstX).coerceIn(0, minOf(OUTPUT_OVERLAP, outTileW))
                        if (hOverlap > 0) {
                            superResBitmap.getPixels(overlapStrip, 0, hOverlap, dstX, dstY, hOverlap, outTileH)
                            blendHorizontalOverlap(overlapStrip, tileOutArgb, hOverlap, outTileW, outTileH)
                        }
                    }

                    if (rowIdx > 0) {
                        val prevEndY = (yStarts[rowIdx - 1] + TILE_INPUT_SIZE) * UPSCALE_FACTOR
                        val vOverlap = (prevEndY - dstY).coerceIn(0, minOf(OUTPUT_OVERLAP, outTileH))
                        if (vOverlap > 0) {
                            superResBitmap.getPixels(overlapStrip, 0, outTileW, dstX, dstY, outTileW, vOverlap)
                            blendVerticalOverlap(overlapStrip, tileOutArgb, outTileW, vOverlap)
                        }
                    }

                    superResBitmap.setPixels(tileOutArgb, 0, outTileW, dstX, dstY, outTileW, outTileH)
                    completed++
                    onTileProgress(completed, totalTiles)
                }
            }
        } finally {
            inputBuffers.forEach { it.close() }
            outputBuffers.forEach { it.close() }
            if (workingBitmap !== source) {
                workingBitmap.recycle()
            }
        }

        val targetLongest = 3584
        val longestOut = maxOf(outW, outH)
        val sizedSr = if (longestOut < targetLongest) {
            val scale = targetLongest.toFloat() / longestOut.toFloat()
            val targetW = (outW * scale).roundToInt().coerceAtLeast(1)
            val targetH = (outH * scale).roundToInt().coerceAtLeast(1)
            val scaled = superResBitmap.scale(targetW, targetH, filter = true)
            if (scaled !== superResBitmap) superResBitmap.recycle()
            scaled
        } else {
            superResBitmap
        }

        val aiWeight = computeSuperResBlendWeight(zoomRatio)
        if (aiWeight >= 0.999f) {
            return sizedSr
        }

        val origAligned = if (source.width != sizedSr.width || source.height != sizedSr.height) {
            source.scale(sizedSr.width, sizedSr.height, filter = true)
        } else {
            source
        }
        val merged = blendBitmapsInStrips(sizedSr, origAligned, aiWeight)
        if (origAligned !== source && origAligned !== merged) origAligned.recycle()
        if (sizedSr !== merged) sizedSr.recycle()
        return merged
    }

    private fun applyFullResEnhancement(
        source: Bitmap,
        stats: SceneColorStats,
        gainMap512: IntArray,
        profile: DlssPassProfile,
        skipLumaDenoise: Boolean = false,
        overshootMargin: Int = 4,
        onStripProgress: (doneRows: Int, totalRows: Int) -> Unit
    ): Bitmap {
        val w = source.width
        val h = source.height
        val out = createBitmap(w, h)

        val toneLut = buildDynamicFilmicToneLut(
            blackPoint = stats.blackPoint,
            whitePoint = stats.whitePoint,
            isOutdoor = stats.isOutdoor,
            shadowLiftAmount = profile.shadowLiftAmount.toDouble(),
            contrastMix = profile.toneContrastMix.toDouble()
        )
        val fineFixed = (profile.fineSharpen * 256f).roundToInt()
        val clarityFixed = (profile.clarityAmount * 256f).roundToInt()

        val stripRows = 128
        val srcBuf = IntArray(w * (stripRows + 4))
        val litBuf = IntArray(w * (stripRows + 4))
        val dstBuf = IntArray(w * stripRows)

        val xIdx0 = IntArray(w)
        val xIdx1 = IntArray(w)
        val xFrac = IntArray(w)
        val xScale = (LIGHTING_INPUT_SIZE - 1).toFloat() / (w - 1).coerceAtLeast(1)
        for (x in 0 until w) {
            val fx = x * xScale
            val i0 = fx.toInt().coerceIn(0, LIGHTING_INPUT_SIZE - 1)
            val i1 = (i0 + 1).coerceAtMost(LIGHTING_INPUT_SIZE - 1)
            xIdx0[x] = i0
            xIdx1[x] = i1
            xFrac[x] = ((fx - i0) * 256f).roundToInt()
        }

        val yScale = (LIGHTING_INPUT_SIZE - 1).toFloat() / (h - 1).coerceAtLeast(1)
        val awbR = stats.awbRFixed
        val awbG = stats.awbGFixed
        val awbB = stats.awbBFixed

        var yStart = 0
        while (yStart < h) {
            val validRows = minOf(stripRows, h - yStart)
            val readTop = (yStart - 2).coerceAtLeast(0)
            val readBottom = (yStart + validRows + 1).coerceAtMost(h - 1)
            val readRows = readBottom - readTop + 1

            source.getPixels(srcBuf, 0, w, 0, readTop, w, readRows)

            for (r in 0 until readRows) {
                val imgY = readTop + r
                val fy = imgY * yScale
                val y0 = fy.toInt().coerceIn(0, LIGHTING_INPUT_SIZE - 1)
                val y1 = (y0 + 1).coerceAtMost(LIGHTING_INPUT_SIZE - 1)
                val yF = ((fy - y0) * 256f).roundToInt()
                val invYF = 256 - yF
                val gainRow0 = y0 * LIGHTING_INPUT_SIZE
                val gainRow1 = y1 * LIGHTING_INPUT_SIZE

                val rowOffset = r * w
                for (x in 0 until w) {
                    val p = srcBuf[rowOffset + x]
                    val rawR = (p ushr 16) and 0xFF
                    val rawG = (p ushr 8) and 0xFF
                    val rawB = p and 0xFF
                    val rawLuma = (77 * rawR + 150 * rawG + 29 * rawB) ushr 8

                    val hlKeepFixed = if (rawLuma <= 145) {
                        256
                    } else if (rawLuma >= 217) {
                        0
                    } else {
                        ((217 - rawLuma) * 256) / 72
                    }
                    val effAwbR = 256 + (((awbR - 256) * hlKeepFixed) shr 8)
                    val effAwbG = 256 + (((awbG - 256) * hlKeepFixed) shr 8)
                    val effAwbB = 256 + (((awbB - 256) * hlKeepFixed) shr 8)

                    var rr = (rawR * effAwbR) ushr 8
                    var gg = (rawG * effAwbG) ushr 8
                    var bb = (rawB * effAwbB) ushr 8

                    val x0 = xIdx0[x]
                    val x1 = xIdx1[x]
                    val xf = xFrac[x]
                    val invXf = 256 - xf

                    val g00 = gainMap512[gainRow0 + x0]
                    val g10 = gainMap512[gainRow0 + x1]
                    val g01 = gainMap512[gainRow1 + x0]
                    val g11 = gainMap512[gainRow1 + x1]

                    val topG = (g00 * invXf + g10 * xf) ushr 8
                    val botG = (g01 * invXf + g11 * xf) ushr 8
                    val gain = (topG * invYF + botG * yF) ushr 8

                    val maxChan = maxOf(rr, maxOf(gg, bb)).coerceAtLeast(1)
                    val maxAfterGain = (maxChan * gain) ushr 8
                    val safeGain = if (maxAfterGain > 255) (255 * 256) / maxChan else gain

                    rr = toneLut[((rr * safeGain) ushr 8).coerceIn(0, 255)]
                    gg = toneLut[((gg * safeGain) ushr 8).coerceIn(0, 255)]
                    bb = toneLut[((bb * safeGain) ushr 8).coerceIn(0, 255)]

                    val luma = (77 * rr + 150 * gg + 29 * bb) ushr 8
                    val boostFixed = computeSkinSafeVibranceFixed(rr, gg, bb, luma, profile.vibranceMaxBoost)
                    if (boostFixed > 0) {
                        rr = (rr + (((rr - luma) * boostFixed) shr 8)).coerceIn(0, 255)
                        gg = (gg + (((gg - luma) * boostFixed) shr 8)).coerceIn(0, 255)
                        bb = (bb + (((bb - luma) * boostFixed) shr 8)).coerceIn(0, 255)
                    }

                    litBuf[rowOffset + x] = (0xFF shl 24) or (rr shl 16) or (gg shl 8) or bb
                }
            }

            val lumaNoiseThresh = 22
            val chromaEdgeThresh = 38
            val denoiseScaleFixed = (profile.denoiseScale * 256f).roundToInt()
            val lumaDenoiseScaleFixed = denoiseScaleFixed.coerceAtMost(295)
            val chromaMix = ((212 * denoiseScaleFixed) ushr 8).coerceIn(190, 232)

            for (vy in 0 until validRows) {
                val imgY = yStart + vy
                val cRow = imgY - readTop
                val p1Row = (cRow - 1).coerceAtLeast(0)
                val n1Row = (cRow + 1).coerceAtMost(readRows - 1)
                val p2Row = (cRow - 2).coerceAtLeast(0)
                val n2Row = (cRow + 2).coerceAtMost(readRows - 1)

                val cOff = cRow * w
                val p1Off = p1Row * w
                val n1Off = n1Row * w
                val p2Off = p2Row * w
                val n2Off = n2Row * w
                val dOff = vy * w

                for (x in 0 until w) {
                    val c = litBuf[cOff + x]
                    val xm1 = (x - 1).coerceAtLeast(0)
                    val xp1 = (x + 1).coerceAtMost(w - 1)
                    val xm2 = (x - 2).coerceAtLeast(0)
                    val xp2 = (x + 2).coerceAtMost(w - 1)

                    val cR = (c ushr 16) and 0xFF
                    val cG = (c ushr 8) and 0xFF
                    val cB = c and 0xFF
                    val lc = (77 * cR + 150 * cG + 29 * cB) ushr 8

                    val pN = litBuf[p1Off + x]
                    val pS = litBuf[n1Off + x]
                    val pW = litBuf[cOff + xm1]
                    val pE = litBuf[cOff + xp1]
                    val pNW = litBuf[p1Off + xm1]
                    val pNE = litBuf[p1Off + xp1]
                    val pSW = litBuf[n1Off + xm1]
                    val pSE = litBuf[n1Off + xp1]

                    val lN = fastLuma(pN)
                    val lS = fastLuma(pS)
                    val lW = fastLuma(pW)
                    val lE = fastLuma(pE)
                    val lNW = fastLuma(pNW)
                    val lNE = fastLuma(pNE)
                    val lSW = fastLuma(pSW)
                    val lSE = fastLuma(pSE)

                    val minNb = minOf(lc, minOf(minOf(lN, lS), minOf(lW, lE)))
                    val maxNb = maxOf(lc, maxOf(maxOf(lN, lS), maxOf(lW, lE)))

                    val lClean = if (skipLumaDenoise) {
                        lc
                    } else {
                        var lSum = lc * 2
                        var lWeight = 2
                        if (abs(lN - lc) <= lumaNoiseThresh) { lSum += lN; lWeight++ }
                        if (abs(lS - lc) <= lumaNoiseThresh) { lSum += lS; lWeight++ }
                        if (abs(lW - lc) <= lumaNoiseThresh) { lSum += lW; lWeight++ }
                        if (abs(lE - lc) <= lumaNoiseThresh) { lSum += lE; lWeight++ }
                        if (abs(lNW - lc) <= lumaNoiseThresh) { lSum += lNW; lWeight++ }
                        if (abs(lNE - lc) <= lumaNoiseThresh) { lSum += lNE; lWeight++ }
                        if (abs(lSW - lc) <= lumaNoiseThresh) { lSum += lSW; lWeight++ }
                        if (abs(lSE - lc) <= lumaNoiseThresh) { lSum += lSE; lWeight++ }
                        val lBilateral = lSum / lWeight

                        val baseDenoise = when {
                            lc < 72 -> 128
                            lc < 115 -> 64
                            else -> 24
                        }
                        val denoiseBlend = ((baseDenoise * lumaDenoiseScaleFixed) ushr 8).coerceIn(0, 160)
                        (lc * (256 - denoiseBlend) + lBilateral * denoiseBlend) ushr 8
                    }

                    var cbSum = cB - lc
                    var crSum = cR - lc
                    var cCount = 1
                    if (abs(lN - lc) <= chromaEdgeThresh) { cbSum += (pN and 0xFF) - lN; crSum += ((pN ushr 16) and 0xFF) - lN; cCount++ }
                    if (abs(lS - lc) <= chromaEdgeThresh) { cbSum += (pS and 0xFF) - lS; crSum += ((pS ushr 16) and 0xFF) - lS; cCount++ }
                    if (abs(lW - lc) <= chromaEdgeThresh) { cbSum += (pW and 0xFF) - lW; crSum += ((pW ushr 16) and 0xFF) - lW; cCount++ }
                    if (abs(lE - lc) <= chromaEdgeThresh) { cbSum += (pE and 0xFF) - lE; crSum += ((pE ushr 16) and 0xFF) - lE; cCount++ }
                    if (abs(lNW - lc) <= chromaEdgeThresh) { cbSum += (pNW and 0xFF) - lNW; crSum += ((pNW ushr 16) and 0xFF) - lNW; cCount++ }
                    if (abs(lNE - lc) <= chromaEdgeThresh) { cbSum += (pNE and 0xFF) - lNE; crSum += ((pNE ushr 16) and 0xFF) - lNE; cCount++ }
                    if (abs(lSW - lc) <= chromaEdgeThresh) { cbSum += (pSW and 0xFF) - lSW; crSum += ((pSW ushr 16) and 0xFF) - lSW; cCount++ }
                    if (abs(lSE - lc) <= chromaEdgeThresh) { cbSum += (pSE and 0xFF) - lSE; crSum += ((pSE ushr 16) and 0xFF) - lSE; cCount++ }

                    val cleanCb = cbSum / cCount
                    val cleanCr = crSum / cCount
                    val origCb = cB - lc
                    val origCr = cR - lc
                    val finalCb = (origCb * (256 - chromaMix) + cleanCb * chromaMix) shr 8
                    val finalCr = (origCr * (256 - chromaMix) + cleanCr * chromaMix) shr 8

                    val cleanR = (lClean + finalCr).coerceIn(0, 255)
                    val cleanB = (lClean + finalCb).coerceIn(0, 255)
                    val cleanG = ((256 * lClean - 77 * cleanR - 29 * cleanB) / 150).coerceIn(0, 255)

                    val fineAvg = (lN + lS + lW + lE) ushr 2
                    val fineDetail = lClean - fineAvg

                    val medAvg = (
                        fastLuma(litBuf[p2Off + x]) +
                            fastLuma(litBuf[n2Off + x]) +
                            fastLuma(litBuf[cOff + xm2]) +
                            fastLuma(litBuf[cOff + xp2]) +
                            lNW + lNE + lSW + lSE
                        ) ushr 3
                    val medDetail = lClean - medAvg

                    val sharpScale = computeShadowSharpenScaleFixed(lClean)
                    val fineTerm = if (abs(fineDetail) > 4) ((fineDetail * fineFixed * sharpScale) shr 8) else 0
                    val medTerm = if (abs(medDetail) > 5) ((medDetail * clarityFixed * sharpScale) shr 8) else 0
                    val rawDelta = ((fineTerm + medTerm) shr 8).coerceIn(-28, 28)
                    val clampedLuma = clampDeRingingLuma(lClean + rawDelta, minNb, maxNb, overshootMargin)
                    val finalDelta = clampedLuma - lClean

                    val rr = (cleanR + finalDelta).coerceIn(0, 255)
                    val gg = (cleanG + finalDelta).coerceIn(0, 255)
                    val bb = (cleanB + finalDelta).coerceIn(0, 255)
                    dstBuf[dOff + x] = (0xFF shl 24) or (rr shl 16) or (gg shl 8) or bb
                }
            }

            out.setPixels(dstBuf, 0, w, 0, yStart, w, validRows)
            yStart += validRows
            onStripProgress(yStart, h)
        }

        return out
    }

    override fun close() {
        lightingModel?.close()
        lightingModel = null
        superResModel?.close()
        superResModel = null
        depthModel?.close()
        depthModel = null
    }
}

private fun preSharpenBitmap(source: Bitmap, strength: Float): Bitmap {
    val w = source.width
    val h = source.height
    val out = createBitmap(w, h)
    val src = IntArray(w * h)
    val dst = IntArray(w * h)
    source.getPixels(src, 0, w, 0, 0, w, h)
    val strengthFixed = (strength * 256f).roundToInt()

    for (y in 0 until h) {
        val ym = (y - 1).coerceAtLeast(0)
        val yp = (y + 1).coerceAtMost(h - 1)
        val row = y * w
        val rUp = ym * w
        val rDn = yp * w
        for (x in 0 until w) {
            val xm = (x - 1).coerceAtLeast(0)
            val xp = (x + 1).coerceAtMost(w - 1)
            val c = src[row + x]
            val lc = fastLuma(c)
            val lAvg = (
                fastLuma(src[rUp + x]) +
                    fastLuma(src[rDn + x]) +
                    fastLuma(src[row + xm]) +
                    fastLuma(src[row + xp])
                ) ushr 2
            val detail = lc - lAvg
            if (abs(detail) <= 2) {
                dst[row + x] = c
            } else {
                val d = ((detail * strengthFixed) shr 8).coerceIn(-28, 28)
                val rr = (((c ushr 16) and 0xFF) + d).coerceIn(0, 255)
                val gg = (((c ushr 8) and 0xFF) + d).coerceIn(0, 255)
                val bb = ((c and 0xFF) + d).coerceIn(0, 255)
                dst[row + x] = (0xFF shl 24) or (rr shl 16) or (gg shl 8) or bb
            }
        }
    }
    out.setPixels(dst, 0, w, 0, 0, w, h)
    return out
}

private fun edgeAwareBilateralBlur512(src: IntArray, radius: Int, rangeThreshold: Int): IntArray {
    val size = LIGHTING_INPUT_SIZE
    val out = IntArray(src.size)
    val step = (radius / 2).coerceAtLeast(3)

    for (y in 0 until size) {
        val row = y * size
        for (x in 0 until size) {
            val center = src[row + x]
            var sum = center * 2
            var count = 2

            var dy = -radius
            while (dy <= radius) {
                val sy = (y + dy).coerceIn(0, size - 1)
                val sRow = sy * size
                var dx = -radius
                while (dx <= radius) {
                    val sx = (x + dx).coerceIn(0, size - 1)
                    val v = src[sRow + sx]
                    if (abs(v - center) <= rangeThreshold) {
                        sum += v
                        count++
                    }
                    dx += step
                }
                dy += step
            }
            out[row + x] = sum / count
        }
    }
    return out
}

private fun findPercentileBin(hist: IntArray, total: Int, fraction: Float): Int {
    val target = (total * fraction).toInt()
    var accum = 0
    for (i in 0..255) {
        accum += hist[i]
        if (accum >= target) return i
    }
    return 255
}

private fun fastLuma(argb: Int): Int =
    (77 * ((argb ushr 16) and 0xFF) + 150 * ((argb ushr 8) and 0xFF) + 29 * (argb and 0xFF)) ushr 8

private fun blendBitmapsInStrips(ai: Bitmap, orig: Bitmap, aiWeight: Float): Bitmap {
    val w = ai.width
    val h = ai.height
    val out = createBitmap(w, h)
    val stripRows = 128
    val aiBuf = IntArray(w * stripRows)
    val origBuf = IntArray(w * stripRows)

    var y = 0
    while (y < h) {
        val rows = minOf(stripRows, h - y)
        ai.getPixels(aiBuf, 0, w, 0, y, w, rows)
        orig.getPixels(origBuf, 0, w, 0, y, w, rows)
        val count = rows * w
        for (i in 0 until count) {
            aiBuf[i] = lerpArgb(origBuf[i], aiBuf[i], aiWeight)
        }
        out.setPixels(aiBuf, 0, w, 0, y, w, rows)
        y += rows
    }
    return out
}

private fun decodeUprightBitmap(file: File): Bitmap {
    val options = BitmapFactory.Options().apply {
        inPreferredConfig = Bitmap.Config.ARGB_8888
    }
    val raw = checkNotNull(BitmapFactory.decodeFile(file.absolutePath, options)) {
        "Unable to decode captured image"
    }
    val exif = ExifInterface(file.absolutePath)
    val orientation = exif.getAttributeInt(
        ExifInterface.TAG_ORIENTATION,
        ExifInterface.ORIENTATION_NORMAL
    )
    val matrix = Matrix()
    when (orientation) {
        ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
        ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
        ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
        ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
        ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
        else -> return raw
    }
    val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
    if (rotated !== raw) raw.recycle()
    return rotated
}

private fun extractClampedTileDynamic(
    source: Bitmap,
    x0: Int,
    y0: Int,
    validW: Int,
    validH: Int,
    tileSize: Int,
    outTilePixels: IntArray
) {
    source.getPixels(outTilePixels, 0, tileSize, x0, y0, validW, validH)
    if (validW < tileSize) {
        for (y in 0 until validH) {
            val rowOffset = y * tileSize
            val edgePixel = outTilePixels[rowOffset + validW - 1]
            for (x in validW until tileSize) {
                outTilePixels[rowOffset + x] = edgePixel
            }
        }
    }
    if (validH < tileSize) {
        val lastRowOffset = (validH - 1) * tileSize
        for (y in validH until tileSize) {
            System.arraycopy(outTilePixels, lastRowOffset, outTilePixels, y * tileSize, tileSize)
        }
    }
}

private fun argbToNhwcFloat(argb: IntArray, nhwc: FloatArray) {
    val inv255 = 1f / 255f
    var dst = 0
    for (pixel in argb) {
        nhwc[dst++] = ((pixel ushr 16) and 0xFF) * inv255
        nhwc[dst++] = ((pixel ushr 8) and 0xFF) * inv255
        nhwc[dst++] = (pixel and 0xFF) * inv255
    }
}

private fun argbToNchwFloat(argb: IntArray, nchw: FloatArray, tileSize: Int) {
    val plane = tileSize * tileSize
    val gOff = plane
    val bOff = plane * 2
    val inv255 = 1f / 255f
    for (i in 0 until plane) {
        val p = argb[i]
        nchw[i] = ((p ushr 16) and 0xFF) * inv255
        nchw[gOff + i] = ((p ushr 8) and 0xFF) * inv255
        nchw[bOff + i] = (p and 0xFF) * inv255
    }
}

private fun nchwFloatToArgbDynamic(
    nchw: FloatArray,
    argbOut: IntArray,
    validOutW: Int,
    validOutH: Int,
    tileOutSize: Int
) {
    val planeSize = tileOutSize * tileOutSize
    val gOffset = planeSize
    val bOffset = planeSize * 2

    var dstIdx = 0
    for (y in 0 until validOutH) {
        val rowBase = y * tileOutSize
        for (x in 0 until validOutW) {
            val srcIdx = rowBase + x
            val r = (nchw[srcIdx].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            val g = (nchw[gOffset + srcIdx].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            val b = (nchw[bOffset + srcIdx].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            argbOut[dstIdx++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
    }
}

private fun blendHorizontalOverlap(
    existing: IntArray,
    incoming: IntArray,
    overlapWidth: Int,
    tileWidth: Int,
    tileHeight: Int
) {
    for (y in 0 until tileHeight) {
        val exRow = y * overlapWidth
        val inRow = y * tileWidth
        for (x in 0 until overlapWidth) {
            val alpha = (x + 1f) / (overlapWidth + 1f)
            incoming[inRow + x] = lerpArgb(existing[exRow + x], incoming[inRow + x], alpha)
        }
    }
}

private fun blendVerticalOverlap(
    existing: IntArray,
    incoming: IntArray,
    tileWidth: Int,
    overlapHeight: Int
) {
    for (y in 0 until overlapHeight) {
        val alpha = (y + 1f) / (overlapHeight + 1f)
        val rowOffset = y * tileWidth
        for (x in 0 until tileWidth) {
            val idx = rowOffset + x
            incoming[idx] = lerpArgb(existing[idx], incoming[idx], alpha)
        }
    }
}

private fun lerpArgb(a: Int, b: Int, t: Float): Int {
    val inv = 1f - t
    val r = (((a ushr 16) and 0xFF) * inv + ((b ushr 16) and 0xFF) * t + 0.5f).toInt().coerceIn(0, 255)
    val g = (((a ushr 8) and 0xFF) * inv + ((b ushr 8) and 0xFF) * t + 0.5f).toInt().coerceIn(0, 255)
    val bl = ((a and 0xFF) * inv + (b and 0xFF) * t + 0.5f).toInt().coerceIn(0, 255)
    return (0xFF shl 24) or (r shl 16) or (g shl 8) or bl
}
