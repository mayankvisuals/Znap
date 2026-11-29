package com.devmayank.znap

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Build
import android.os.IBinder
import android.os.Process
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * Foreground service that executes queued local **DLSS (`1x / 2x`)** and **FSR (5-stage)**
 * processing jobs on a background worker thread with live progress-bar notifications.
 */
class AiEnhanceService : Service() {

    private data class EnhanceJob(
        val startId: Int,
        val filePath: String?,
        val burstPaths: List<String>,
        val darkFilePath: String?,
        val rotationDegrees: Int,
        val zoomRatio: Float,
        val mode: ProcessingMode,
        val depthEnabled: Boolean,
        val deblurEnabled: Boolean
    )

    private val workerExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(
            {
                Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                runnable.run()
            },
            "ZnapOpticsWorker"
        )
    }
    private val serviceScope = CoroutineScope(SupervisorJob() + workerExecutor.asCoroutineDispatcher())
    private val jobQueue = Channel<EnhanceJob>(Channel.UNLIMITED)
    private val pendingJobs = AtomicInteger(0)
    private val nextCompletionNotifId = AtomicInteger(COMPLETION_NOTIF_BASE_ID)

    private lateinit var notificationManager: NotificationManager
    private lateinit var enhancer: AiPhotoEnhancer

    override fun onCreate() {
        super.onCreate()
        notificationManager = getSystemService(NotificationManager::class.java)
        enhancer = AiPhotoEnhancer(this)
        ensureNotificationChannel()

        serviceScope.launch {
            for (job in jobQueue) {
                try {
                    processJob(job)
                } finally {
                    if (pendingJobs.decrementAndGet() <= 0) {
                        stopForeground(STOP_FOREGROUND_REMOVE)
                        stopSelf(job.startId)
                    }
                }
            }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val filePath = intent?.getStringExtra(EXTRA_FILE_PATH)
        val burstPaths = intent?.getStringArrayListExtra(EXTRA_BURST_PATHS)?.toList().orEmpty()
        val darkFilePath = intent?.getStringExtra(EXTRA_DARK_FILE_PATH)
        val rotationDegrees = intent?.getIntExtra(EXTRA_ROTATION_DEGREES, 0) ?: 0
        val zoomRatio = intent?.getFloatExtra(EXTRA_ZOOM_RATIO, 1f) ?: 1f
        val modeName = intent?.getStringExtra(EXTRA_MODE) ?: ProcessingMode.OFF.name
        val mode = ProcessingMode.entries.firstOrNull { it.name == modeName } ?: ProcessingMode.OFF
        val depthEnabled = intent?.getBooleanExtra(EXTRA_DEPTH_ENABLED, false) ?: false
        val deblurEnabled = intent?.getBooleanExtra(EXTRA_DEBLUR_ENABLED, false) ?: false

        val modeLabel = formatModeLabel(mode = mode, depthEnabled = depthEnabled, deblurEnabled = deblurEnabled)
        val initialNotification = buildProgressNotification(
            contentText = getString(R.string.dlss_notif_preparing, modeLabel),
            progress = 0,
            max = 100,
            indeterminate = true
        )

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                PROGRESS_NOTIF_ID,
                initialNotification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            )
        } else {
            startForeground(PROGRESS_NOTIF_ID, initialNotification)
        }

        if (!filePath.isNullOrBlank() || burstPaths.isNotEmpty()) {
            pendingJobs.incrementAndGet()
            jobQueue.trySend(
                EnhanceJob(
                    startId = startId,
                    filePath = filePath,
                    burstPaths = burstPaths,
                    darkFilePath = darkFilePath,
                    rotationDegrees = rotationDegrees,
                    zoomRatio = zoomRatio,
                    mode = mode,
                    depthEnabled = depthEnabled,
                    deblurEnabled = deblurEnabled
                )
            )
        } else {
            if (!darkFilePath.isNullOrBlank()) {
                runCatching { File(darkFilePath).delete() }
            }
            if (pendingJobs.get() <= 0) {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf(startId)
            }
        }

        return START_NOT_STICKY
    }

    private fun formatModeLabel(mode: ProcessingMode, depthEnabled: Boolean, deblurEnabled: Boolean): String =
        buildString {
            when (mode) {
                ProcessingMode.DCT -> append("PRO DCT")
                ProcessingMode.HDR -> append("PRO HDR")
                ProcessingMode.OFF -> Unit
            }
            if (mode != ProcessingMode.OFF && depthEnabled) {
                append(" + Depth")
            }
            if (deblurEnabled) {
                if (isNotEmpty()) append(" + ")
                append("Deblur")
            }
        }.ifBlank { "Znap" }

    private fun processJob(job: EnhanceJob) {
        val sourceFile = job.filePath?.takeIf { it.isNotBlank() }?.let(::File)?.takeIf { it.exists() }
        val burstFiles = job.burstPaths.map(::File).filter { it.exists() }
        val darkFile = job.darkFilePath?.takeIf { it.isNotBlank() }?.let(::File)?.takeIf { it.exists() }
        if (sourceFile == null && burstFiles.isEmpty()) {
            darkFile?.delete()
            return
        }

        val startMs = SystemClock.elapsedRealtime()
        var lastUpdateMs = 0L
        val modeLabel = formatModeLabel(mode = job.mode, depthEnabled = job.depthEnabled, deblurEnabled = job.deblurEnabled)

        fun updateProgress(@Suppress("UNUSED_PARAMETER") stageLabel: String, percent: Int) {
            val clamped = percent.coerceIn(0, 100)
            val now = SystemClock.elapsedRealtime()
            if (clamped <= 6 || clamped >= 100 || now - lastUpdateMs >= 180L) {
                lastUpdateMs = now
                val elapsedSec = (now - startMs) / 1000f
                val notif = buildProgressNotification(
                    contentText = getString(
                        R.string.dlss_notif_processing,
                        modeLabel,
                        clamped,
                        elapsedSec
                    ),
                    progress = clamped,
                    max = 100,
                    indeterminate = false
                )
                notificationManager.notify(PROGRESS_NOTIF_ID, notif)
            }
        }

        try {
            val result = when (job.mode) {
                ProcessingMode.DCT -> enhancer.enhanceFileDct(
                    sourceFile = sourceFile,
                    burstFiles = burstFiles,
                    darkHighlightFile = darkFile,
                    rotationDegrees = job.rotationDegrees,
                    zoomRatio = job.zoomRatio,
                    depthEnabled = job.depthEnabled,
                    deblurEnabled = job.deblurEnabled,
                    onProgress = { stageLabel, percent -> updateProgress(stageLabel, percent) }
                )
                ProcessingMode.HDR -> enhancer.enhanceFileHdr(
                    sourceFile = sourceFile,
                    burstFiles = burstFiles,
                    darkHighlightFile = darkFile,
                    rotationDegrees = job.rotationDegrees,
                    zoomRatio = job.zoomRatio,
                    depthEnabled = job.depthEnabled,
                    deblurEnabled = job.deblurEnabled,
                    onProgress = { stageLabel, percent -> updateProgress(stageLabel, percent) }
                )
                ProcessingMode.OFF -> enhancer.enhanceFileDeblurOnly(
                    sourceFile = sourceFile,
                    burstFiles = burstFiles,
                    darkHighlightFile = darkFile,
                    rotationDegrees = job.rotationDegrees,
                    zoomRatio = job.zoomRatio,
                    onProgress = { stageLabel, percent -> updateProgress(stageLabel, percent) }
                )
            }

            notificationManager.notify(
                PROGRESS_NOTIF_ID,
                buildProgressNotification(
                    contentText = getString(R.string.dlss_notif_saving),
                    progress = 100,
                    max = 100,
                    indeterminate = true
                )
            )

            val fileSuffix = buildString {
                when (job.mode) {
                    ProcessingMode.DCT -> append("_PRO_DCT")
                    ProcessingMode.HDR -> append("_PRO_HDR")
                    ProcessingMode.OFF -> Unit
                }
                if (job.mode != ProcessingMode.OFF && job.depthEnabled) append("_DEPTH")
                if (job.deblurEnabled) append("_DEBLUR")
            }.ifBlank { "_PROCESSED" }
            val savedUri = saveBitmapToGallery(
                bitmap = result.bitmap,
                context = this,
                fileName = generatePhotoFileName(suffix = fileSuffix)
            )
            result.bitmap.recycle()
            val totalSec = (SystemClock.elapsedRealtime() - startMs) / 1000f
            postCompletionNotification(
                savedUri = savedUri,
                modeTag = result.modeTag,
                text = getString(R.string.dlss_notif_done_text, totalSec)
            )
        } catch (_: Throwable) {
            val fallbackUri = if (sourceFile != null) {
                runCatching { saveJpegFileToGallery(sourceFile, this) }.getOrNull()
            } else {
                null
            }
            postCompletionNotification(
                savedUri = fallbackUri,
                modeTag = modeLabel,
                text = getString(R.string.dlss_notif_fallback_text)
            )
        } finally {
            sourceFile?.delete()
            burstFiles.forEach { it.delete() }
            darkFile?.delete()
        }
    }

    private fun buildProgressNotification(
        contentText: String,
        progress: Int,
        max: Int,
        indeterminate: Boolean
    ) = NotificationCompat.Builder(this, CHANNEL_ID)
        .setSmallIcon(R.drawable.ic_ai_enhance)
        .setContentTitle(getString(R.string.app_name))
        .setContentText(contentText)
        .setOngoing(true)
        .setOnlyAlertOnce(true)
        .setSilent(true)
        .setProgress(max, progress, indeterminate)
        .setCategory(NotificationCompat.CATEGORY_PROGRESS)
        .build()

    private fun postCompletionNotification(savedUri: Uri?, modeTag: String, text: String) {
        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_ai_enhance)
            .setContentTitle(getString(R.string.dlss_notif_done_title, modeTag))
            .setContentText(text)
            .setAutoCancel(true)
            .setOngoing(false)

        if (savedUri != null) {
            val viewIntent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(savedUri, "image/jpeg")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            val pendingIntent = PendingIntent.getActivity(
                this,
                nextCompletionNotifId.get(),
                viewIntent,
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
            )
            builder.setContentIntent(pendingIntent)
        }

        notificationManager.notify(nextCompletionNotifId.getAndIncrement(), builder.build())
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                getString(R.string.dlss_channel_name),
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = getString(R.string.dlss_channel_description)
                setShowBadge(false)
            }
            notificationManager.createNotificationChannel(channel)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        jobQueue.close()
        serviceScope.cancel()
        workerExecutor.execute { enhancer.close() }
        workerExecutor.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL_ID = "znap_dlss_enhance"
        private const val PROGRESS_NOTIF_ID = 1001
        private const val COMPLETION_NOTIF_BASE_ID = 2000
        private const val EXTRA_FILE_PATH = "extra_file_path"
        private const val EXTRA_BURST_PATHS = "extra_burst_paths"
        private const val EXTRA_DARK_FILE_PATH = "extra_dark_file_path"
        private const val EXTRA_ROTATION_DEGREES = "extra_rotation_degrees"
        private const val EXTRA_ZOOM_RATIO = "extra_zoom_ratio"
        private const val EXTRA_MODE = "extra_mode"
        private const val EXTRA_DEPTH_ENABLED = "extra_depth_enabled"
        private const val EXTRA_DEBLUR_ENABLED = "extra_deblur_enabled"

        fun enqueue(
            context: Context,
            tempFile: File? = null,
            burstFiles: List<File> = emptyList(),
            darkHighlightFile: File? = null,
            rotationDegrees: Int = 0,
            zoomRatio: Float,
            mode: ProcessingMode,
            depthEnabled: Boolean = false,
            deblurEnabled: Boolean = false
        ) {
            val intent = Intent(context, AiEnhanceService::class.java).apply {
                if (tempFile != null) {
                    putExtra(EXTRA_FILE_PATH, tempFile.absolutePath)
                }
                if (burstFiles.isNotEmpty()) {
                    putStringArrayListExtra(EXTRA_BURST_PATHS, ArrayList(burstFiles.map { it.absolutePath }))
                }
                if (darkHighlightFile != null) {
                    putExtra(EXTRA_DARK_FILE_PATH, darkHighlightFile.absolutePath)
                }
                putExtra(EXTRA_ROTATION_DEGREES, rotationDegrees)
                putExtra(EXTRA_ZOOM_RATIO, zoomRatio)
                putExtra(EXTRA_MODE, mode.name)
                putExtra(EXTRA_DEPTH_ENABLED, depthEnabled)
                putExtra(EXTRA_DEBLUR_ENABLED, deblurEnabled)
            }
            ContextCompat.startForegroundService(context, intent)
        }
    }
}
