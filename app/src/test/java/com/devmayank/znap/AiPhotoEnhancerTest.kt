package com.devmayank.znap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AiPhotoEnhancerTest {

    @Test
    fun computeTileStarts_coversEntireDimensionWithOverlap() {
        assertEquals(listOf(0), computeTileStarts(96))
        assertEquals(listOf(0), computeTileStarts(128))

        val starts = computeTileStarts(300)
        assertEquals(listOf(0, 112, 172), starts)
        assertEquals(300, starts.last() + TILE_INPUT_SIZE)

        for (i in 1 until starts.size) {
            val overlap = (starts[i - 1] + TILE_INPUT_SIZE) - starts[i]
            assertTrue(overlap >= TILE_OVERLAP)
        }
    }

    @Test
    fun computeWorkingDimensions_preservesNativeAt1xAndUsesRealEsrganFrom15xZoom() {
        val (normW, normH) = computeWorkingDimensions(4624, 3468, zoomRatio = 1.0f, isGpuBackend = true)
        assertEquals(4624, normW)
        assertEquals(3468, normH)

        val (near14W, near14H) = computeWorkingDimensions(4624, 3468, zoomRatio = 1.4f, isGpuBackend = true)
        assertEquals(4624, near14W)
        assertEquals(3468, near14H)

        val (z15W, z15H) = computeWorkingDimensions(4624, 3468, zoomRatio = 1.5f, isGpuBackend = true)
        assertEquals(1152, z15W)
        assertEquals(864, z15H)

        val (midZoomW, midZoomH) = computeWorkingDimensions(4624, 3468, zoomRatio = 2.0f, isGpuBackend = true)
        assertEquals(1152, midZoomW)
        assertEquals(864, midZoomH)

        val (highZoomW, highZoomH) = computeWorkingDimensions(4624, 3468, zoomRatio = 5.0f, isGpuBackend = true)
        assertEquals(960, highZoomW)
        assertEquals(720, highZoomH)

        val (cpuZoomW, cpuZoomH) = computeWorkingDimensions(4624, 3468, zoomRatio = 5.0f, isGpuBackend = false)
        assertEquals(640, cpuZoomW)
        assertEquals(480, cpuZoomH)
    }

    @Test
    fun computeSuperResBlendWeight_disablesBelow15xAndPreservesOpticalDetailOnZoom() {
        assertEquals(0.0f, computeSuperResBlendWeight(1.0f), 0.0001f)
        assertEquals(0.0f, computeSuperResBlendWeight(1.49f), 0.0001f)
        assertEquals(0.36f, computeSuperResBlendWeight(1.5f), 0.0001f)
        assertEquals(0.36f, computeSuperResBlendWeight(2.0f), 0.0001f)
        assertEquals(0.44f, computeSuperResBlendWeight(5.0f), 0.0001f)
    }

    @Test
    fun computeSkinSafeVibranceFixed_protectsWhitesShadowsAndSkinTones() {
        assertEquals(0, computeSkinSafeVibranceFixed(200, 200, 200, luma = 200, maxBoost = 64f))
        assertEquals(0, computeSkinSafeVibranceFixed(210, 202, 194, luma = 203, maxBoost = 64f))
        assertEquals(0, computeSkinSafeVibranceFixed(80, 30, 20, luma = 18, maxBoost = 64f))

        val skinBoost = computeSkinSafeVibranceFixed(200, 155, 130, luma = 165, maxBoost = 64f)
        val foliageBoost = computeSkinSafeVibranceFixed(90, 165, 95, luma = 135, maxBoost = 64f)
        assertTrue(skinBoost in 1 until foliageBoost)
    }

    @Test
    fun clampDeRingingLuma_preventsHalosOutsideNeighborRange() {
        assertEquals(123, clampDeRingingLuma(sharpenedLuma = 160, minNeighborLuma = 90, maxNeighborLuma = 120))
        assertEquals(87, clampDeRingingLuma(sharpenedLuma = 50, minNeighborLuma = 90, maxNeighborLuma = 120))
        assertEquals(105, clampDeRingingLuma(sharpenedLuma = 105, minNeighborLuma = 90, maxNeighborLuma = 120))
    }

    @Test
    fun getDlssPassProfile_pass2FocusesOnContrastAndDetailWithoutExtraBrightness() {
        assertEquals(2, MAX_PASSES)
        val p1Of2 = getDlssPassProfile(passIndex = 1, totalPasses = 2, isZoomed = false)
        val p2Of2 = getDlssPassProfile(passIndex = 2, totalPasses = 2, isZoomed = false)

        // Pass 2 should minimize extra brightening while increasing contrast, clarity & sharpness
        assertTrue(p2Of2.lightingScale < p1Of2.lightingScale)
        assertTrue(p2Of2.shadowLiftAmount < p1Of2.shadowLiftAmount)
        assertTrue(p2Of2.toneContrastMix > p1Of2.toneContrastMix)
        assertTrue(p2Of2.clarityAmount > p1Of2.clarityAmount)
        assertTrue(p2Of2.fineSharpen > p1Of2.fineSharpen)
    }

    @Test
    fun computeQuadrantRects_coversFullImageWithCenterOverlap() {
        val quads = computeQuadrantRects(width = 4000, height = 3000, overlap = 32)
        assertEquals(4, quads.size)
        val (tl, tr, bl, br) = quads

        assertEquals(0, tl.left)
        assertEquals(0, tl.top)
        assertEquals(4000, tr.left + tr.width)
        assertEquals(3000, bl.top + bl.height)
        assertEquals(4000, br.left + br.width)
        assertEquals(3000, br.top + br.height)

        // Center overlap exists horizontally and vertically for seamless feather merge
        assertTrue((tl.left + tl.width) - tr.left == 64)
        assertTrue((tl.top + tl.height) - bl.top == 64)
    }

    @Test
    fun getFsrStageProfile_keepsQuadrantsNoiseFreeAndAppliesGradeInFinalStage() {
        val quadProfile = getFsrStageProfile(isFinalMergeStage = false, isZoomed = false)
        val finalProfile = getFsrStageProfile(isFinalMergeStage = true, isZoomed = false)

        // Quadrants must not boost vibrance, AWB, or sharpen to avoid amplifying color noise
        assertEquals(0f, quadProfile.awbScale, 0.0001f)
        assertEquals(0f, quadProfile.vibranceMaxBoost, 0.0001f)
        assertEquals(0f, quadProfile.fineSharpen, 0.0001f)
        assertTrue(quadProfile.denoiseScale >= 1.0f)

        // Final merge stage applies global color, contrast & de-ringed detail polish
        assertTrue(finalProfile.awbScale > 0.5f)
        assertTrue(finalProfile.vibranceMaxBoost > 30f)
        assertTrue(finalProfile.fineSharpen >= 0.45f)
    }

    @Test
    fun resolveProcessingMode_mapsProAndDctFlagsCleanly() {
        assertEquals(ProcessingMode.OFF, resolveProcessingMode(proEnabled = false, dctEnabled = false))
        assertEquals(ProcessingMode.OFF, resolveProcessingMode(proEnabled = false, dctEnabled = true))
        assertEquals(ProcessingMode.HDR, resolveProcessingMode(proEnabled = true, dctEnabled = false))
        assertEquals(ProcessingMode.DCT, resolveProcessingMode(proEnabled = true, dctEnabled = true))
    }

    @Test
    fun captureRouting_usesHdrExtensionForFastModesAndYuvBurstForDctMode() {
        assertTrue(shouldUseHdrExtensionCapture(ProcessingMode.OFF))
        assertTrue(shouldUseHdrExtensionCapture(ProcessingMode.HDR))
        assertFalse(shouldUseHdrExtensionCapture(ProcessingMode.DCT))

        assertFalse(shouldUseYuvBurstCapture(ProcessingMode.OFF))
        assertFalse(shouldUseYuvBurstCapture(ProcessingMode.HDR))
        assertTrue(shouldUseYuvBurstCapture(ProcessingMode.DCT))
    }

    @Test
    fun normalizeDepthMap_rescalesRelativeDepthWithOutlierRobustness() {
        val raw = FloatArray(100) { idx ->
            when (idx) {
                0 -> -50f
                99 -> 500f
                else -> idx.toFloat()
            }
        }
        val norm = normalizeDepthMap(raw)
        assertEquals(100, norm.size)
        assertEquals(0f, norm[0], 0.0001f)
        assertEquals(1f, norm[99], 0.0001f)
        assertTrue(norm[50] in 0.45f..0.55f)
        assertTrue(norm[10] < norm[80])
    }

    @Test
    fun buildDynamicFilmicToneLut_liftsOutdoorShadowsAndProtectsHighlights() {
        val outdoorLut = buildDynamicFilmicToneLut(blackPoint = 0, whitePoint = 255, isOutdoor = true)
        assertEquals(0, outdoorLut[0])
        assertTrue(outdoorLut[64] > 64)
        assertTrue(outdoorLut[230] in 210..255)
        assertTrue(outdoorLut[255] <= 255)
    }

    @Test
    fun computeHighlightGuard_leavesShadowsUnrestrictedAndProtectsBrightPixels() {
        assertEquals(1.0f, computeHighlightGuard(0.20f), 0.0001f)
        assertEquals(1.0f, computeHighlightGuard(0.36f), 0.0001f)
        assertEquals(0.5f, computeHighlightGuard(0.47f), 0.01f)
        assertEquals(0.0f, computeHighlightGuard(0.58f), 0.0001f)
        assertEquals(0.0f, computeHighlightGuard(0.95f), 0.0001f)
    }

    @Test
    fun computeDarkEvIndex_targetsRoughlyMinus16EvWithinSupportedRange() {
        val standardStep = computeDarkEvIndex(lower = -12, upper = 12, stepEv = 1f / 3f, targetEv = -1.6f)
        assertEquals(-5, standardStep)

        val clampedStep = computeDarkEvIndex(lower = -3, upper = 3, stepEv = 0.5f, targetEv = -1.6f)
        assertEquals(-3, clampedStep)

        val zeroStep = computeDarkEvIndex(lower = 0, upper = 0, stepEv = 0.33f, targetEv = -1.6f)
        assertEquals(0, zeroStep)
    }

    @Test
    fun computeHighlightFusionWeightFixed_activatesAbove156AndSaturatesBy232() {
        assertEquals(0, computeHighlightFusionWeightFixed(normLuma = 120))
        assertEquals(0, computeHighlightFusionWeightFixed(normLuma = 156))
        val midWeight = computeHighlightFusionWeightFixed(normLuma = 194)
        assertTrue(midWeight in 120..136)
        assertEquals(256, computeHighlightFusionWeightFixed(normLuma = 232))
        assertEquals(256, computeHighlightFusionWeightFixed(normLuma = 255))
    }

    @Test
    fun findTranslationOffset_recoversZeroShiftOnIdenticalFrames() {
        val size = 64
        val luma = IntArray(size * size) { idx ->
            val x = idx % size
            val y = idx / size
            (x * 7 + y * 11) and 0xFF
        }
        val (dx, dy) = findTranslationOffset(luma, luma, size, size, searchRadius = 6)
        assertEquals(0, dx)
        assertEquals(0, dy)
    }

    @Test
    fun isDeblurTileHealthy_acceptsSubtleCrispDeblurAndRejectsNanOrCheckerboard() {
        val tile = 16
        val plane = tile * tile
        val input = FloatArray(plane * 3) { 0.55f }
        val subtleHealthy = FloatArray(plane * 3) { idx ->
            val p = idx % plane
            if (p % 7 == 0) 0.58f else 0.55f
        }
        assertTrue(isDeblurTileHealthy(input, subtleHealthy, validW = 16, validH = 16, tileSize = tile))

        val withNan = subtleHealthy.copyOf().apply { this[10] = Float.NaN }
        assertFalse(isDeblurTileHealthy(input, withNan, validW = 16, validH = 16, tileSize = tile))

        val checkerboard = FloatArray(plane * 3) { idx ->
            val p = idx % plane
            val x = p % tile
            val y = p / tile
            if (((x / 2 + y / 2) and 1) == 0) 0.15f else 0.95f
        }
        assertFalse(isDeblurTileHealthy(input, checkerboard, validW = 16, validH = 16, tileSize = tile))
    }
}
