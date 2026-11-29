package com.devmayank.znap

import android.graphics.Bitmap
import androidx.core.graphics.createBitmap
import androidx.core.graphics.scale
import kotlin.math.abs
import kotlin.math.roundToInt

private const val ALIGN_WIDTH = 192
private const val ALIGN_SEARCH_RADIUS = 8

/**
 * Finds the integer `(dx, dy)` pixel translation aligning [darkLuma] onto [normLuma] using
 * Sum of Absolute Differences (SAD) normalized by mean brightness difference.
 */
internal fun findTranslationOffset(
    darkLuma: IntArray,
    normLuma: IntArray,
    width: Int,
    height: Int,
    searchRadius: Int = ALIGN_SEARCH_RADIUS
): Pair<Int, Int> {
    if (width <= searchRadius * 2 + 4 || height <= searchRadius * 2 + 4) {
        return 0 to 0
    }

    // Match mean brightness on inner ROI so EV difference doesn't distort SAD
    var darkSum = 0L
    var normSum = 0L
    var roiCount = 0L
    for (y in searchRadius until (height - searchRadius) step 2) {
        val row = y * width
        for (x in searchRadius until (width - searchRadius) step 2) {
            darkSum += darkLuma[row + x]
            normSum += normLuma[row + x]
            roiCount++
        }
    }
    val evScaleFixed = if (darkSum > 0L) {
        ((normSum.toFloat() / darkSum.toFloat()) * 256f).roundToInt().coerceIn(256, 1024)
    } else {
        256
    }

    var bestDx = 0
    var bestDy = 0
    var bestSad = Long.MAX_VALUE

    for (dy in -searchRadius..searchRadius) {
        for (dx in -searchRadius..searchRadius) {
            var sad = 0L
            for (y in searchRadius until (height - searchRadius) step 2) {
                val nRow = y * width
                val dRow = (y + dy) * width
                for (x in searchRadius until (width - searchRadius) step 2) {
                    val dVal = ((darkLuma[dRow + x + dx] * evScaleFixed) ushr 8).coerceAtMost(255)
                    sad += abs(normLuma[nRow + x] - dVal)
                }
            }
            if (sad < bestSad) {
                bestSad = sad
                bestDx = dx
                bestDy = dy
            }
        }
    }
    return bestDx to bestDy
}

/**
 * Computes highlight-blend weight `0..256` from [normLuma] so well-exposed foreground pixels
 * come from the `0 EV` frame while bright sky / clipped highlights pull clean detail from `-1.6 EV`.
 */
internal fun computeHighlightFusionWeightFixed(normLuma: Int): Int {
    if (normLuma <= 156) return 0
    if (normLuma >= 232) return 256
    return ((normLuma - 156) * 256) / 76
}

/**
 * Aligns [darkBmp] (`-1.6 EV`) to [normBmp] (`0 EV`) and fuses bright sky/highlights from
 * [darkBmp] with clean foreground buildings/land from [normBmp] in low-memory 128-row strips.
 */
internal fun fuseHdrBitmaps(darkBmp: Bitmap, normBmp: Bitmap): Bitmap {
    val w = normBmp.width
    val h = normBmp.height
    val alignedDark = if (darkBmp.width != w || darkBmp.height != h) {
        darkBmp.scale(w, h, filter = true)
    } else {
        darkBmp
    }

    // Fast alignment on 192px wide grayscale thumbnails
    val alignH = ((ALIGN_WIDTH.toFloat() / w.toFloat()) * h).roundToInt().coerceAtLeast(32)
    val smallNorm = normBmp.scale(ALIGN_WIDTH, alignH, filter = true)
    val smallDark = alignedDark.scale(ALIGN_WIDTH, alignH, filter = true)

    val smallCount = ALIGN_WIDTH * alignH
    val normPx = IntArray(smallCount)
    val darkPx = IntArray(smallCount)
    smallNorm.getPixels(normPx, 0, ALIGN_WIDTH, 0, 0, ALIGN_WIDTH, alignH)
    smallDark.getPixels(darkPx, 0, ALIGN_WIDTH, 0, 0, ALIGN_WIDTH, alignH)
    smallNorm.recycle()
    smallDark.recycle()

    val normLumaSmall = IntArray(smallCount) { p ->
        val c = normPx[p]
        (77 * ((c ushr 16) and 0xFF) + 150 * ((c ushr 8) and 0xFF) + 29 * (c and 0xFF)) ushr 8
    }
    val darkLumaSmall = IntArray(smallCount) { p ->
        val c = darkPx[p]
        (77 * ((c ushr 16) and 0xFF) + 150 * ((c ushr 8) and 0xFF) + 29 * (c and 0xFF)) ushr 8
    }

    val (dxSmall, dySmall) = findTranslationOffset(darkLumaSmall, normLumaSmall, ALIGN_WIDTH, alignH)
    val shiftX = ((dxSmall.toFloat() / ALIGN_WIDTH) * w).roundToInt()
    val shiftY = ((dySmall.toFloat() / alignH) * h).roundToInt()

    val out = createBitmap(w, h)
    val stripRows = 128
    val normBuf = IntArray(w * stripRows)
    val darkBuf = IntArray(w * stripRows)

    var y = 0
    while (y < h) {
        val rows = minOf(stripRows, h - y)
        normBmp.getPixels(normBuf, 0, w, 0, y, w, rows)

        val srcDarkY = (y + shiftY).coerceIn(0, h - 1)
        val availDarkRows = minOf(rows, h - srcDarkY)
        if (availDarkRows > 0) {
            alignedDark.getPixels(darkBuf, 0, w, 0, srcDarkY, w, availDarkRows)
        }
        if (availDarkRows < rows) {
            for (r in availDarkRows until rows) {
                System.arraycopy(darkBuf, (availDarkRows - 1) * w, darkBuf, r * w, w)
            }
        }

        for (r in 0 until rows) {
            val rowOff = r * w
            for (x in 0 until w) {
                val nPx = normBuf[rowOff + x]
                val nR = (nPx ushr 16) and 0xFF
                val nG = (nPx ushr 8) and 0xFF
                val nB = nPx and 0xFF
                val nL = (77 * nR + 150 * nG + 29 * nB) ushr 8

                val blendW = computeHighlightFusionWeightFixed(nL)
                if (blendW <= 0) continue

                val dx = (x + shiftX).coerceIn(0, w - 1)
                val dPx = darkBuf[rowOff + dx]
                val dR = (dPx ushr 16) and 0xFF
                val dG = (dPx ushr 8) and 0xFF
                val dB = dPx and 0xFF

                // Lift dark-bracket sky luminance smoothly (~1.38x, soft-capped at 236) so sky
                // preserves rich blue & cloud detail without looking unnaturally dark gray
                val dL = (77 * dR + 150 * dG + 29 * dB) ushr 8
                val targetL = ((dL * 353) ushr 8).coerceAtMost(236)
                val lScaleFixed = if (dL > 4) ((targetL * 256) / dL).coerceIn(256, 400) else 256

                val liftedR = ((dR * lScaleFixed) ushr 8).coerceIn(0, 255)
                val liftedG = ((dG * lScaleFixed) ushr 8).coerceIn(0, 255)
                val liftedB = ((dB * lScaleFixed) ushr 8).coerceIn(0, 255)

                val invW = 256 - blendW
                val outR = ((nR * invW + liftedR * blendW) ushr 8).coerceIn(0, 255)
                val outG = ((nG * invW + liftedG * blendW) ushr 8).coerceIn(0, 255)
                val outB = ((nB * invW + liftedB * blendW) ushr 8).coerceIn(0, 255)
                normBuf[rowOff + x] = (0xFF shl 24) or (outR shl 16) or (outG shl 8) or outB
            }
        }

        out.setPixels(normBuf, 0, w, 0, y, w, rows)
        y += rows
    }

    if (alignedDark !== darkBmp) alignedDark.recycle()
    return out
}
