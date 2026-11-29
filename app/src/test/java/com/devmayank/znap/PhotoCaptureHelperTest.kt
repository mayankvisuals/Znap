package com.devmayank.znap

import android.Manifest
import android.os.Build
import androidx.camera.core.ImageCapture
import org.junit.Assert.assertEquals
import org.junit.Test

class PhotoCaptureHelperTest {
    @Test
    fun generatePhotoFileName_formatsTimestampWithJpgExtension() {
        assertEquals("Znap_1730000000000.jpg", generatePhotoFileName(1730000000000L))
    }

    @Test
    fun clampZoomRatio_clampsWithinSupportedBounds() {
        assertEquals(1.0f, clampZoomRatio(0.4f, 1.0f, 8.0f), 0.0001f)
        assertEquals(8.0f, clampZoomRatio(12.5f, 1.0f, 8.0f), 0.0001f)
        assertEquals(2.5f, clampZoomRatio(2.5f, 1.0f, 8.0f), 0.0001f)
        assertEquals(0.6f, clampZoomRatio(0.2f, 0.6f, 10.0f), 0.0001f)
    }

    @Test
    fun nextFlashMode_cyclesOffAutoOn() {
        assertEquals(ImageCapture.FLASH_MODE_AUTO, nextFlashMode(ImageCapture.FLASH_MODE_OFF))
        assertEquals(ImageCapture.FLASH_MODE_ON, nextFlashMode(ImageCapture.FLASH_MODE_AUTO))
        assertEquals(ImageCapture.FLASH_MODE_OFF, nextFlashMode(ImageCapture.FLASH_MODE_ON))
    }

    @Test
    fun requiredPhotoPermissions_handlesScopedStorageThreshold() {
        assertEquals(
            listOf(Manifest.permission.CAMERA, Manifest.permission.WRITE_EXTERNAL_STORAGE),
            requiredPhotoPermissions(Build.VERSION_CODES.P)
        )
        assertEquals(
            listOf(Manifest.permission.CAMERA),
            requiredPhotoPermissions(Build.VERSION_CODES.Q)
        )
    }
}
