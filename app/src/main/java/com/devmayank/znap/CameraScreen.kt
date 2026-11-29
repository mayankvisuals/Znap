package com.devmayank.znap

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.SoundPool
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.view.Surface
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageCapture
import androidx.camera.core.Preview
import androidx.camera.core.ZoomState
import androidx.camera.extensions.ExtensionMode
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalInspectionMode
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.Observer
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.delay
import java.util.Locale
import java.util.concurrent.TimeUnit

@Composable
fun PermissionScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val permissions = remember { requiredPhotoPermissions() }
    var hasPermissions by remember {
        mutableStateOf(context.hasAllPermissions(permissions))
    }
    var hasRequestedOnce by remember { mutableStateOf(false) }

    val launcher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        hasRequestedOnce = true
        hasPermissions = permissions.all { perm ->
            results[perm] == true ||
                ContextCompat.checkSelfPermission(context, perm) == PackageManager.PERMISSION_GRANTED
        }
    }

    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) {
        hasPermissions = context.hasAllPermissions(permissions)
    }

    LaunchedEffect(Unit) {
        if (!hasPermissions && !hasRequestedOnce) {
            hasRequestedOnce = true
            launcher.launch(permissions.toTypedArray())
        }
    }

    if (hasPermissions) {
        CameraScreen(modifier = modifier)
    } else {
        PermissionFallbackContent(
            modifier = modifier,
            onRequestPermission = { launcher.launch(permissions.toTypedArray()) },
            onOpenSettings = {
                val intent = Intent(
                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.fromParts("package", context.packageName, null)
                )
                context.startActivity(intent)
            }
        )
    }
}

private fun Context.hasAllPermissions(permissions: List<String>): Boolean =
    permissions.all {
        ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED
    }

@Composable
private fun PermissionFallbackContent(
    modifier: Modifier = Modifier,
    onRequestPermission: () -> Unit,
    onOpenSettings: () -> Unit
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black)
            .padding(horizontal = 32.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            text = stringResource(R.string.camera_permission_title),
            style = MaterialTheme.typography.headlineSmall,
            color = Color.White,
            fontWeight = FontWeight.SemiBold,
            textAlign = TextAlign.Center
        )
        Spacer(modifier = Modifier.height(12.dp))
        Text(
            text = stringResource(R.string.camera_permission_rationale),
            style = MaterialTheme.typography.bodyMedium,
            color = Color.White.copy(alpha = 0.78f),
            textAlign = TextAlign.Center
        )
        Spacer(modifier = Modifier.height(24.dp))
        Button(
            onClick = onRequestPermission,
            colors = ButtonDefaults.buttonColors(
                containerColor = Color.White,
                contentColor = Color.Black
            )
        ) {
            Text(text = stringResource(R.string.grant_permission))
        }
        Spacer(modifier = Modifier.height(10.dp))
        OutlinedButton(onClick = onOpenSettings) {
            Text(text = stringResource(R.string.open_settings), color = Color.White)
        }
    }
}

@Composable
@androidx.compose.ui.tooling.preview.Preview(showBackground = true, backgroundColor = 0xFF000000)
fun CameraScreen(modifier: Modifier = Modifier) {
    val isInspectionMode = LocalInspectionMode.current
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val view = LocalView.current

    var lensFacing by remember { mutableIntStateOf(CameraSelector.LENS_FACING_BACK) }
    var flashMode by remember { mutableIntStateOf(ImageCapture.FLASH_MODE_OFF) }
    var proEnabled by remember {
        mutableStateOf(if (isInspectionMode) false else isProEnabled(context))
    }
    var dctEnabled by remember {
        mutableStateOf(if (isInspectionMode) false else isDctEnabled(context))
    }
    var depthEnabled by remember {
        mutableStateOf(if (isInspectionMode) false else isDepthEnabled(context))
    }
    var deblurEnabled by remember {
        mutableStateOf(if (isInspectionMode) false else isDeblurEnabled(context))
    }
    val processingMode = resolveProcessingMode(proEnabled, dctEnabled)
    val preferYuvBurst = shouldUseYuvBurstCapture(processingMode)
    val preferHdrExtension = shouldUseHdrExtensionCapture(processingMode)
    var hasAlternateLens by remember { mutableStateOf(false) }
    var hasFlashUnit by remember { mutableStateOf(false) }
    var isCapturing by remember { mutableStateOf(false) }
    var captureTotalSec by remember { mutableFloatStateOf(1.8f) }
    var captureRemainingSec by remember { mutableFloatStateOf(0f) }
    var captureFrameStep by remember { mutableStateOf<Pair<Int, Int>?>(null) }
    var showShutterFlash by remember { mutableStateOf(false) }
    var focusTapOffset by remember { mutableStateOf<Offset?>(null) }

    var zoomRatio by remember { mutableFloatStateOf(1f) }
    var minZoomRatio by remember { mutableFloatStateOf(1f) }
    var maxZoomRatio by remember { mutableFloatStateOf(1f) }

    var boundCamera by remember { mutableStateOf<Camera?>(null) }
    var boundImageCapture by remember { mutableStateOf<ImageCapture?>(null) }
    var boundUsesYuvBurst by remember { mutableStateOf(false) }

    val notificationPermissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { _ -> }

    // Preload Discord-inspired shutter chime for zero-latency playback
    val shutterSound = remember(isInspectionMode) {
        if (isInspectionMode) {
            null
        } else {
            val attrs = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
            val pool = SoundPool.Builder()
                .setMaxStreams(2)
                .setAudioAttributes(attrs)
                .build()
            val soundId = pool.load(context, R.raw.shutter_chime, 1)
            pool to soundId
        }
    }

    DisposableEffect(shutterSound) {
        onDispose {
            shutterSound?.first?.release()
        }
    }

    val previewView = remember(isInspectionMode) {
        if (isInspectionMode) {
            null
        } else {
            PreviewView(context).apply {
                scaleType = PreviewView.ScaleType.FIT_CENTER
                implementationMode = PreviewView.ImplementationMode.PERFORMANCE
            }
        }
    }

    val previewUseCase = remember {
        Preview.Builder()
            .setResolutionSelector(buildMaxQualityResolutionSelector())
            .build()
    }

    val displayRotation = view.display?.rotation ?: Surface.ROTATION_0

    if (!isInspectionMode && previewView != null) {
        LaunchedEffect(lensFacing, preferYuvBurst, preferHdrExtension) {
            try {
                val cameraProvider = context.getCameraProvider()
                val primarySelector = CameraSelector.Builder()
                    .requireLensFacing(lensFacing)
                    .build()

                val effectiveSelector = if (cameraProvider.hasCamera(primarySelector)) {
                    primarySelector
                } else {
                    CameraSelector.DEFAULT_BACK_CAMERA
                }

                val alternateFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                    CameraSelector.LENS_FACING_FRONT
                } else {
                    CameraSelector.LENS_FACING_BACK
                }
                hasAlternateLens = cameraProvider.hasCamera(
                    CameraSelector.Builder().requireLensFacing(alternateFacing).build()
                )

                val bindSelector = if (preferHdrExtension && !preferYuvBurst) {
                    val extManager = context.getExtensionsManager(cameraProvider)
                    if (extManager != null && extManager.isExtensionAvailable(effectiveSelector, ExtensionMode.HDR)) {
                        extManager.getExtensionEnabledCameraSelector(effectiveSelector, ExtensionMode.HDR)
                    } else {
                        effectiveSelector
                    }
                } else {
                    effectiveSelector
                }

                val baseCameraInfo = cameraProvider.getCameraInfo(effectiveSelector)
                val outputFormat = selectOptimalOutputFormat(baseCameraInfo)
                hasFlashUnit = baseCameraInfo.hasFlashUnit()

                fun buildJpegCapture(): ImageCapture =
                    ImageCapture.Builder()
                        .setResolutionSelector(buildMaxQualityResolutionSelector())
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                        .setJpegQuality(MAX_JPEG_QUALITY)
                        .setOutputFormat(outputFormat)
                        .setFlashMode(if (hasFlashUnit) flashMode else ImageCapture.FLASH_MODE_OFF)
                        .setTargetRotation(displayRotation)
                        .build()

                fun buildYuvCapture(): ImageCapture =
                    buildYuvBurstImageCapture(
                        flashMode = if (hasFlashUnit) flashMode else ImageCapture.FLASH_MODE_OFF,
                        targetRotation = displayRotation
                    )

                cameraProvider.unbindAll()
                var activeIsYuv = preferYuvBurst
                var imageCapture = if (activeIsYuv) buildYuvCapture() else buildJpegCapture()

                val camera = try {
                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        bindSelector,
                        previewUseCase,
                        imageCapture
                    )
                } catch (_: Exception) {
                    // Clean fallback to standard back selector + JPEG if vendor extension or YUV fails bind
                    cameraProvider.unbindAll()
                    activeIsYuv = false
                    imageCapture = buildJpegCapture()
                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        effectiveSelector,
                        previewUseCase,
                        imageCapture
                    )
                }

                previewUseCase.surfaceProvider = previewView.surfaceProvider
                boundCamera = camera
                boundImageCapture = imageCapture
                boundUsesYuvBurst = activeIsYuv
            } catch (e: Exception) {
                Toast.makeText(
                    context,
                    context.getString(R.string.camera_unavailable, e.message ?: "Unknown error"),
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
    }

    LaunchedEffect(flashMode, boundImageCapture, hasFlashUnit) {
        boundImageCapture?.flashMode = if (hasFlashUnit) flashMode else ImageCapture.FLASH_MODE_OFF
    }

    LaunchedEffect(displayRotation, boundImageCapture) {
        boundImageCapture?.targetRotation = displayRotation
    }

    DisposableEffect(boundCamera) {
        val camera = boundCamera
        if (camera == null) {
            onDispose {}
        } else {
            val observer = Observer<ZoomState> { state ->
                zoomRatio = state.zoomRatio
                minZoomRatio = state.minZoomRatio
                maxZoomRatio = state.maxZoomRatio
            }
            camera.cameraInfo.zoomState.observe(lifecycleOwner, observer)
            onDispose {
                camera.cameraInfo.zoomState.removeObserver(observer)
            }
        }
    }

    LaunchedEffect(focusTapOffset) {
        if (focusTapOffset != null) {
            delay(1200L)
            focusTapOffset = null
        }
    }

    LaunchedEffect(showShutterFlash) {
        if (showShutterFlash) {
            delay(120L)
            showShutterFlash = false
        }
    }

    LaunchedEffect(isCapturing, captureTotalSec) {
        if (isCapturing) {
            val startNs = System.nanoTime()
            while (isCapturing) {
                val elapsedSec = (System.nanoTime() - startNs) / 1_000_000_000f
                captureRemainingSec = (captureTotalSec - elapsedSec).coerceAtLeast(0f)
                delay(40L)
            }
        } else {
            captureRemainingSec = 0f
            captureFrameStep = null
        }
    }

    val shutterScale by animateFloatAsState(
        targetValue = if (isCapturing) 0.88f else 1f,
        label = "shutterScale"
    )

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        TopCameraControls(
            hasFlashUnit = hasFlashUnit,
            flashMode = flashMode,
            proEnabled = proEnabled,
            dctEnabled = dctEnabled,
            depthEnabled = depthEnabled,
            deblurEnabled = deblurEnabled,
            hasAlternateLens = hasAlternateLens,
            onToggleFlash = { flashMode = nextFlashMode(flashMode) },
            onSelectProEnabled = { nextEnabled ->
                proEnabled = nextEnabled
                setProEnabled(context, nextEnabled)
                if (nextEnabled && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    val hasNotifPerm = ContextCompat.checkSelfPermission(
                        context,
                        Manifest.permission.POST_NOTIFICATIONS
                    ) == PackageManager.PERMISSION_GRANTED
                    if (!hasNotifPerm) {
                        notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                    }
                }
            },
            onSelectDctEnabled = { nextDct ->
                dctEnabled = nextDct
                setDctEnabled(context, nextDct)
            },
            onToggleDepth = {
                val nextDepth = !depthEnabled
                depthEnabled = nextDepth
                setDepthEnabled(context, nextDepth)
            },
            onToggleDeblur = {
                val nextDeblur = !deblurEnabled
                deblurEnabled = nextDeblur
                setDeblurEnabled(context, nextDeblur)
                if (nextDeblur && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    val hasNotifPerm = ContextCompat.checkSelfPermission(
                        context,
                        Manifest.permission.POST_NOTIFICATIONS
                    ) == PackageManager.PERMISSION_GRANTED
                    if (!hasNotifPerm) {
                        notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                    }
                }
            },
            onSwitchCamera = {
                lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                    CameraSelector.LENS_FACING_FRONT
                } else {
                    CameraSelector.LENS_FACING_BACK
                }
            }
        )

        // Centered 4:3 viewfinder fitting both portrait and landscape screens
        BoxWithConstraints(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentAlignment = Alignment.Center
        ) {
            val aspectRatio = 3f / 4f
            val boxWidth = if (maxWidth / maxHeight < aspectRatio) maxWidth else maxHeight * aspectRatio
            val boxHeight = boxWidth / aspectRatio

            Box(
                modifier = Modifier
                    .width(boxWidth)
                    .height(boxHeight)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color(0xFF101010))
                    .pointerInput(boundCamera, previewView) {
                        detectTapGestures { offset ->
                            val camera = boundCamera ?: return@detectTapGestures
                            val pv = previewView ?: return@detectTapGestures
                            focusTapOffset = offset
                            val point = pv.meteringPointFactory.createPoint(offset.x, offset.y)
                            val action = FocusMeteringAction.Builder(point)
                                .setAutoCancelDuration(3, TimeUnit.SECONDS)
                                .build()
                            camera.cameraControl.startFocusAndMetering(action)
                        }
                    }
                    .pointerInput(boundCamera, minZoomRatio, maxZoomRatio) {
                        detectTransformGestures { _, _, zoomChange, _ ->
                            val camera = boundCamera ?: return@detectTransformGestures
                            if (zoomChange != 1f) {
                                val target = clampZoomRatio(
                                    zoomRatio * zoomChange,
                                    minZoomRatio,
                                    maxZoomRatio
                                )
                                camera.cameraControl.setZoomRatio(target)
                            }
                        }
                    }
            ) {
                if (previewView != null) {
                    AndroidView(
                        factory = { previewView },
                        modifier = Modifier.fillMaxSize()
                    )
                }

                focusTapOffset?.let { tap ->
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        drawCircle(
                            color = Color.White,
                            radius = 28.dp.toPx(),
                            center = tap,
                            style = Stroke(width = 2.dp.toPx())
                        )
                    }
                }

                androidx.compose.animation.AnimatedVisibility(
                    visible = showShutterFlash,
                    enter = fadeIn(),
                    exit = fadeOut()
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(Color.White.copy(alpha = 0.35f))
                    )
                }

                androidx.compose.animation.AnimatedVisibility(
                    visible = isCapturing,
                    enter = fadeIn(),
                    exit = fadeOut(),
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(bottom = 18.dp)
                ) {
                    val progressFraction = if (captureTotalSec > 0f) {
                        (captureRemainingSec / captureTotalSec).coerceIn(0f, 1f)
                    } else {
                        0f
                    }
                    Surface(
                        color = Color.Black.copy(alpha = 0.84f),
                        shape = RoundedCornerShape(999.dp),
                        modifier = Modifier.border(
                            width = 1.dp,
                            color = Color.White.copy(alpha = 0.28f),
                            shape = RoundedCornerShape(999.dp)
                        )
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Canvas(modifier = Modifier.size(18.dp)) {
                                drawCircle(
                                    color = Color.White.copy(alpha = 0.22f),
                                    style = Stroke(width = 2.5.dp.toPx())
                                )
                                drawArc(
                                    color = Color.White,
                                    startAngle = -90f,
                                    sweepAngle = 360f * progressFraction,
                                    useCenter = false,
                                    style = Stroke(width = 2.5.dp.toPx(), cap = StrokeCap.Round)
                                )
                            }
                            Text(
                                text = stringResource(R.string.keep_phone_steady),
                                color = Color.White,
                                fontSize = 13.sp,
                                fontWeight = FontWeight.Medium
                            )
                            val frameSuffix = captureFrameStep?.let { (done, total) ->
                                " • $done/$total"
                            } ?: ""
                            Text(
                                text = String.format(Locale.US, "%.1fs%s", captureRemainingSec, frameSuffix),
                                color = Color.White,
                                fontSize = 13.sp,
                                fontWeight = FontWeight.Bold,
                                fontFamily = FontFamily.Monospace
                            )
                        }
                    }
                }
            }
        }

        // Quick zoom pills when device supports zoom
        if (maxZoomRatio > minZoomRatio) {
            ZoomSelectorRow(
                currentZoom = zoomRatio,
                minZoom = minZoomRatio,
                maxZoom = maxZoomRatio,
                onSelectZoom = { target ->
                    boundCamera?.cameraControl?.setZoomRatio(
                        clampZoomRatio(target, minZoomRatio, maxZoomRatio)
                    )
                }
            )
        } else {
            Spacer(modifier = Modifier.height(12.dp))
        }

        // Pure monochrome shutter control bar
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 12.dp, bottom = 28.dp),
            contentAlignment = Alignment.Center
        ) {
            val captureInteraction = remember { MutableInteractionSource() }
            Box(
                modifier = Modifier
                    .size(84.dp)
                    .scale(shutterScale)
                    .clip(CircleShape)
                    .border(3.dp, Color.White, CircleShape)
                    .clickable(
                        interactionSource = captureInteraction,
                        indication = null,
                        enabled = !isCapturing && boundImageCapture != null,
                        role = Role.Button,
                        onClickLabel = stringResource(R.string.capture_photo)
                    ) {
                        val imageCapture = boundImageCapture ?: return@clickable
                        shutterSound?.let { (pool, soundId) ->
                            pool.play(soundId, 1f, 1f, 1, 0, 1f)
                        }
                        val activeIsYuvBurst = boundUsesYuvBurst && processingMode == ProcessingMode.DCT
                        captureTotalSec = when {
                            activeIsYuvBurst -> 1.8f
                            processingMode != ProcessingMode.OFF -> 1.0f
                            else -> 0.5f
                        }
                        captureRemainingSec = captureTotalSec
                        captureFrameStep = if (activeIsYuvBurst) 0 to (YUV_BURST_FRAME_COUNT + 1) else null
                        isCapturing = true
                        showShutterFlash = true

                        if (processingMode != ProcessingMode.OFF || deblurEnabled) {
                            val capturedZoom = zoomRatio
                            val activeMode = processingMode
                            val useDepth = activeMode != ProcessingMode.OFF && depthEnabled
                            val useDeblur = deblurEnabled
                            val useBurstNow = boundUsesYuvBurst && activeMode == ProcessingMode.DCT
                            val modeLabel = buildString {
                                when (activeMode) {
                                    ProcessingMode.DCT -> append("PRO DCT")
                                    ProcessingMode.HDR -> append("PRO HDR")
                                    ProcessingMode.OFF -> Unit
                                }
                                if (useDepth) append(" + Depth")
                                if (useDeblur) {
                                    if (isNotEmpty()) append(" + ")
                                    append("Deblur")
                                }
                            }
                            val onJpegQueued: (java.io.File, java.io.File?) -> Unit =
                                { primaryFile, darkFile ->
                                    isCapturing = false
                                    AiEnhanceService.enqueue(
                                        context = context,
                                        tempFile = primaryFile,
                                        darkHighlightFile = darkFile,
                                        zoomRatio = capturedZoom,
                                        mode = activeMode,
                                        depthEnabled = useDepth,
                                        deblurEnabled = useDeblur
                                    )
                                    Toast.makeText(
                                        context,
                                        context.getString(R.string.dlss_queued_toast, modeLabel),
                                        Toast.LENGTH_SHORT
                                    ).show()
                                }
                            val onCaptureFailure: (String) -> Unit = { message ->
                                isCapturing = false
                                Toast.makeText(
                                    context,
                                    context.getString(R.string.capture_failed, message),
                                    Toast.LENGTH_SHORT
                                ).show()
                            }

                            if (useBurstNow) {
                                captureYuvBurstToCache(
                                    imageCapture = imageCapture,
                                    cameraControl = boundCamera?.cameraControl,
                                    cameraInfo = boundCamera?.cameraInfo,
                                    context = context,
                                    frameCount = YUV_BURST_FRAME_COUNT,
                                    includeDarkBracket = true,
                                    onFrameProgress = { captured, total ->
                                        captureFrameStep = captured to total
                                    },
                                    onCaptured = { burstFiles, darkFile, rotDeg ->
                                        isCapturing = false
                                        captureFrameStep = null
                                        AiEnhanceService.enqueue(
                                            context = context,
                                            burstFiles = burstFiles,
                                            darkHighlightFile = darkFile,
                                            rotationDegrees = rotDeg,
                                            zoomRatio = capturedZoom,
                                            mode = activeMode,
                                            depthEnabled = useDepth,
                                            deblurEnabled = useDeblur
                                        )
                                        Toast.makeText(
                                            context,
                                            context.getString(R.string.dlss_queued_toast, modeLabel),
                                            Toast.LENGTH_SHORT
                                        ).show()
                                    },
                                    onError = onCaptureFailure
                                )
                            } else if (activeMode == ProcessingMode.DCT) {
                                captureHdrBracketPair(
                                    imageCapture = imageCapture,
                                    cameraControl = boundCamera?.cameraControl,
                                    cameraInfo = boundCamera?.cameraInfo,
                                    context = context,
                                    onCaptured = onJpegQueued,
                                    onError = onCaptureFailure
                                )
                            } else {
                                capturePhotoToTempFile(
                                    imageCapture = imageCapture,
                                    context = context,
                                    onCaptured = { tempFile -> onJpegQueued(tempFile, null) },
                                    onError = onCaptureFailure
                                )
                            }
                        } else {
                            captureMaxQualityPhoto(
                                imageCapture = imageCapture,
                                context = context,
                                onSaved = {
                                    isCapturing = false
                                    Toast.makeText(
                                        context,
                                        context.getString(R.string.photo_saved),
                                        Toast.LENGTH_SHORT
                                    ).show()
                                },
                                onError = { message ->
                                    isCapturing = false
                                    Toast.makeText(
                                        context,
                                        context.getString(R.string.capture_failed, message),
                                        Toast.LENGTH_SHORT
                                    ).show()
                                }
                            )
                        }
                    },
                contentAlignment = Alignment.Center
            ) {
                Box(
                    modifier = Modifier
                        .size(70.dp)
                        .background(
                            color = if (isCapturing) Color.White.copy(alpha = 0.65f) else Color.White,
                            shape = CircleShape
                        )
                )
            }
        }
    }
}

@Composable
private fun TopCameraControls(
    hasFlashUnit: Boolean,
    flashMode: Int,
    proEnabled: Boolean,
    dctEnabled: Boolean,
    depthEnabled: Boolean,
    deblurEnabled: Boolean,
    hasAlternateLens: Boolean,
    onToggleFlash: () -> Unit,
    onSelectProEnabled: (Boolean) -> Unit,
    onSelectDctEnabled: (Boolean) -> Unit,
    onToggleDepth: () -> Unit,
    onToggleDeblur: () -> Unit,
    onSwitchCamera: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 8.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (hasFlashUnit) {
                val (iconRes, descRes) = when (flashMode) {
                    ImageCapture.FLASH_MODE_AUTO -> R.drawable.ic_flash_auto to R.string.flash_auto
                    ImageCapture.FLASH_MODE_ON -> R.drawable.ic_flash_on to R.string.flash_on
                    else -> R.drawable.ic_flash_off to R.string.flash_off
                }
                val flashActive = flashMode != ImageCapture.FLASH_MODE_OFF
                IconButton(
                    onClick = onToggleFlash,
                    modifier = Modifier
                        .size(40.dp)
                        .clip(CircleShape)
                        .background(if (flashActive) Color.White else Color.Transparent)
                ) {
                    Icon(
                        painter = painterResource(id = iconRes),
                        contentDescription = stringResource(id = descRes),
                        tint = if (flashActive) Color.Black else Color.White
                    )
                }
            } else {
                Spacer(modifier = Modifier.size(40.dp))
            }

            // Monochrome OFF | PRO selector
            Surface(
                color = Color.White.copy(alpha = 0.14f),
                shape = RoundedCornerShape(50)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 4.dp, vertical = 3.dp),
                    horizontalArrangement = Arrangement.spacedBy(2.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val options = listOf(
                        false to stringResource(R.string.mode_off),
                        true to stringResource(R.string.mode_pro)
                    )
                    options.forEach { (isOn, label) ->
                        val selected = proEnabled == isOn
                        Surface(
                            color = if (selected) Color.White else Color.Transparent,
                            shape = RoundedCornerShape(50),
                            modifier = Modifier
                                .clip(RoundedCornerShape(50))
                                .clickable { onSelectProEnabled(isOn) }
                        ) {
                            Text(
                                text = label,
                                color = if (selected) Color.Black else Color.White,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 5.dp)
                            )
                        }
                    }
                }
            }

            if (hasAlternateLens) {
                IconButton(
                    onClick = onSwitchCamera,
                    modifier = Modifier.size(40.dp)
                ) {
                    Icon(
                        painter = painterResource(id = R.drawable.ic_flip_camera),
                        contentDescription = stringResource(R.string.switch_camera),
                        tint = Color.White
                    )
                }
            } else {
                Spacer(modifier = Modifier.size(40.dp))
            }
        }

        // Monochrome HDR | DCT + DEPTH + independent DEBLUR sub-row
        Spacer(modifier = Modifier.height(6.dp))
        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (proEnabled) {
                Surface(
                    color = Color.White.copy(alpha = 0.12f),
                    shape = RoundedCornerShape(50)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 4.dp, vertical = 3.dp),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        val subOptions = listOf(
                            false to stringResource(R.string.mode_hdr),
                            true to stringResource(R.string.mode_dct)
                        )
                        subOptions.forEach { (isDct, label) ->
                            val selected = dctEnabled == isDct
                            Surface(
                                color = if (selected) Color.White else Color.Transparent,
                                shape = RoundedCornerShape(50),
                                modifier = Modifier
                                    .clip(RoundedCornerShape(50))
                                    .clickable { onSelectDctEnabled(isDct) }
                            ) {
                                Text(
                                    text = label,
                                    color = if (selected) Color.Black else Color.White,
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Bold,
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 3.dp)
                                )
                            }
                        }
                    }
                }

                Surface(
                    color = if (depthEnabled) Color.White else Color.White.copy(alpha = 0.14f),
                    shape = RoundedCornerShape(50),
                    modifier = Modifier
                        .clip(RoundedCornerShape(50))
                        .clickable { onToggleDepth() }
                ) {
                    Text(
                        text = stringResource(R.string.mode_depth),
                        color = if (depthEnabled) Color.Black else Color.White,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }

            Surface(
                color = if (deblurEnabled) Color.White else Color.White.copy(alpha = 0.14f),
                shape = RoundedCornerShape(50),
                modifier = Modifier
                    .clip(RoundedCornerShape(50))
                    .clickable { onToggleDeblur() }
            ) {
                Text(
                    text = stringResource(R.string.mode_deblur),
                    color = if (deblurEnabled) Color.Black else Color.White,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                )
            }
        }
    }
}

@Composable
private fun ZoomSelectorRow(
    currentZoom: Float,
    minZoom: Float,
    maxZoom: Float,
    onSelectZoom: (Float) -> Unit
) {
    val presets = remember(minZoom, maxZoom) {
        buildList {
            if (minZoom < 0.9f) add(minZoom)
            add(1f)
            if (maxZoom >= 2f) add(2f)
            if (maxZoom >= 5f) add(5f)
        }.distinct()
    }

    Row(
        modifier = Modifier.padding(top = 12.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        presets.forEach { preset ->
            val isSelected = kotlin.math.abs(currentZoom - preset) < 0.15f
            val label = if (preset < 1f) {
                String.format(Locale.US, "%.1fx", preset)
            } else {
                "${preset.toInt()}x"
            }
            Surface(
                color = if (isSelected) Color.White else Color.White.copy(alpha = 0.14f),
                shape = RoundedCornerShape(50),
                modifier = Modifier
                    .clip(RoundedCornerShape(50))
                    .clickable { onSelectZoom(preset) }
            ) {
                Text(
                    text = label,
                    color = if (isSelected) Color.Black else Color.White,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                )
            }
        }
    }
}
