package com.devang.speechimprover

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationCompat
import com.konovalov.vad.silero.Vad
import com.konovalov.vad.silero.VadSilero
import com.konovalov.vad.silero.config.FrameSize
import com.konovalov.vad.silero.config.Mode
import com.konovalov.vad.silero.config.SampleRate
import java.util.ArrayDeque
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Lightweight Android 16 Foreground Service running Silero VAD on 32ms (512-sample) frames.
 * - Writes ZERO audio during silence (saves battery & storage in pocket).
 * - Maintains a 500ms pre-speech ring buffer so sentence starts are never clipped.
 * - Releases AudioRecord AND WakeLock immediately when paused (turns off green mic dot
 *   and allows Android deep sleep with zero polling overhead).
 */
class VadRecorderService : Service() {

    companion object {
        private const val TAG = "VadRecorderService"
        const val CHANNEL_ID = "speech_improver_vad"
        const val NOTIF_ID = 1042

        const val ACTION_START = "com.devang.speechimprover.ACTION_START"
        const val ACTION_PAUSE = "com.devang.speechimprover.ACTION_PAUSE"
        const val ACTION_RESUME = "com.devang.speechimprover.ACTION_RESUME"
        const val ACTION_STOP = "com.devang.speechimprover.ACTION_STOP"

        private const val SAMPLE_RATE = 16000
        private const val FRAME_SAMPLES = 512 // 32ms @ 16kHz
        private const val PRE_BUFFER_FRAMES = 16 // ~512ms pre-speech ring buffer
        private const val SILENCE_END_FRAMES = 24 // ~0.77s trailing silence closes chunk
        private const val MIN_SPEECH_SAMPLES = 9600 // 0.6s minimum chunk
        private const val MAX_CHUNK_SAMPLES = SAMPLE_RATE * 45 // 45s max chunk

        // Conservative dead-silence RMS/peak pre-gate (~-52 dBFS RMS / ~-43 dBFS peak) to skip
        // ONNX Silero inference during quiet periods without blocking soft pocket speech or fillers.
        private const val RMS_GATE_THRESHOLD = 85.0
        private const val PEAK_GATE_THRESHOLD = 240
        private const val VAD_HANGOVER_FRAMES = 32 // ~1.0s ONNX keep-warm after sound drops below gate

        @Volatile
        var isRunning: Boolean = false
            private set

        @Volatile
        var isPaused: Boolean = false
            private set

        @Volatile
        var isSpeechActive: Boolean = false
            private set

        val chunksSavedCount = AtomicInteger(0)
    }

    private val lifecycleLock = Any()
    private val pauseLock = Object()
    private val shouldRun = AtomicBoolean(false)
    private val pausedFlag = AtomicBoolean(false)
    private var workerThread: Thread? = null
    private val writerExecutor = Executors.newSingleThreadExecutor()
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onTaskRemoved(rootIntent: Intent?) {
        // Keep pocket microphone service alive when the user swipes the UI card out of Recents
        if (shouldRun.get()) {
            Log.i(TAG, "Task removed from Recents; keeping pocket VAD service active")
        }
        super.onTaskRemoved(rootIntent)
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                getSharedPreferences("prefs", MODE_PRIVATE).edit().putBoolean("auto_start", false).apply()
                stopCapture()
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_PAUSE -> {
                synchronized(lifecycleLock) {
                    if (!isRunning) {
                        stopSelf()
                        return START_NOT_STICKY
                    }
                    pausedFlag.set(true)
                    isPaused = true
                    isSpeechActive = false
                }
                releaseWakeLock()
                updateNotification("Paused — mic released")
                return START_STICKY
            }
            ACTION_RESUME -> {
                if (!hasMicPermission()) {
                    Log.e(TAG, "Cannot resume without RECORD_AUDIO permission")
                    stopSelf()
                    return START_NOT_STICKY
                }
                pausedFlag.set(false)
                isPaused = false
                if (!isRunning) {
                    if (!startForegroundSafe("Listening (Silero VAD idle)")) {
                        stopSelf()
                        return START_NOT_STICKY
                    }
                    startCaptureIfNeeded()
                } else {
                    acquireWakeLock()
                    synchronized(pauseLock) { pauseLock.notifyAll() }
                    updateNotification("Listening (Silero VAD idle)")
                }
                return START_STICKY
            }
            else -> {
                if (!hasMicPermission()) {
                    Log.e(TAG, "Missing RECORD_AUDIO permission; refusing to start FGS")
                    stopSelf()
                    return START_NOT_STICKY
                }
                pausedFlag.set(false)
                isPaused = false
                if (!startForegroundSafe("Listening (Silero VAD idle)")) {
                    stopSelf()
                    return START_NOT_STICKY
                }
                startCaptureIfNeeded()
                return START_STICKY
            }
        }
    }

    override fun onDestroy() {
        stopCapture()
        writerExecutor.shutdown()
        try {
            writerExecutor.awaitTermination(3, TimeUnit.SECONDS)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        super.onDestroy()
    }

    private fun hasMicPermission(): Boolean {
        return ActivityCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
    }

    private fun startForegroundSafe(statusText: String): Boolean {
        val notif = buildNotification(statusText)
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
            } else {
                startForeground(NOTIF_ID, notif)
            }
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to enter microphone foreground service", e)
            false
        }
    }

    private fun acquireWakeLock() {
        synchronized(lifecycleLock) {
            if (wakeLock == null) {
                val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SpeechImprover::VadLock").apply {
                    setReferenceCounted(false)
                }
            }
            wakeLock?.let { if (!it.isHeld) it.acquire() }
        }
    }

    private fun releaseWakeLock() {
        synchronized(lifecycleLock) {
            wakeLock?.let { if (it.isHeld) it.release() }
        }
    }

    private fun startCaptureIfNeeded() {
        var alreadyRunning = false
        synchronized(lifecycleLock) {
            if (shouldRun.getAndSet(true)) {
                alreadyRunning = true
            } else {
                isRunning = true
                acquireWakeLock()

                val t = Thread({ captureLoop() }, "SpeechImprover-VAD").apply {
                    priority = Thread.NORM_PRIORITY
                }
                workerThread = t
                t.start()
            }
        }
        if (alreadyRunning) {
            acquireWakeLock()
            synchronized(pauseLock) { pauseLock.notifyAll() }
        }
    }

    private fun stopCapture() {
        val toJoin: Thread?
        synchronized(lifecycleLock) {
            shouldRun.set(false)
            pausedFlag.set(false)
            isRunning = false
            isPaused = false
            isSpeechActive = false
            toJoin = workerThread
            workerThread = null
        }
        synchronized(pauseLock) { pauseLock.notifyAll() }
        toJoin?.interrupt()
        if (toJoin != null && toJoin !== Thread.currentThread()) {
            try {
                toJoin.join(1500)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        releaseWakeLock()
    }

    private fun captureLoop() {
        val currentThread = Thread.currentThread()
        if (!hasMicPermission()) {
            Log.e(TAG, "Missing RECORD_AUDIO permission")
            stopSelf()
            return
        }

        var vad: VadSilero? = null
        try {
            vad = Vad.builder()
                .setContext(applicationContext)
                .setSampleRate(SampleRate.SAMPLE_RATE_16K)
                .setFrameSize(FrameSize.FRAME_SIZE_512)
                .setMode(Mode.NORMAL)
                .setSilenceDurationMs(300)
                .setSpeechDurationMs(250)
                .build()

            while (shouldRun.get()) {
                if (pausedFlag.get()) {
                    synchronized(pauseLock) {
                        while (shouldRun.get() && pausedFlag.get()) {
                            try {
                                pauseLock.wait()
                            } catch (_: InterruptedException) {
                                break
                            }
                        }
                    }
                    continue
                }

                val minBuf = AudioRecord.getMinBufferSize(
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                )
                val bufBytes = maxOf(minBuf * 2, FRAME_SAMPLES * 2 * 8)

                // VOICE_RECOGNITION applies gentle AGC + high-pass filter ideal for pocket mic
                val recorder = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufBytes,
                )
                if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                    Log.w(TAG, "AudioRecord failed to initialize; retrying in 2s")
                    recorder.release()
                    try {
                        Thread.sleep(2000)
                    } catch (_: InterruptedException) {
                        break
                    }
                    continue
                }

                val preRing = ArrayDeque<ShortArray>(PRE_BUFFER_FRAMES + 1)
                val activeFrames = ArrayList<ShortArray>()
                var activeSamples = 0
                var inSpeech = false
                var silenceFrames = 0
                // Start warm on each session so any pre-pause Silero hysteresis flushes cleanly on resume
                var hangoverFrames = VAD_HANGOVER_FRAMES
                var gatedFramesSkipped = 0
                var chunkStartMs = 0L

                try {
                    recorder.startRecording()
                    val frameBuf = ShortArray(FRAME_SAMPLES)

                    while (shouldRun.get() && !pausedFlag.get()) {
                        val read = recorder.read(frameBuf, 0, FRAME_SAMPLES)
                        if (read != FRAME_SAMPLES) {
                            if (read < 0) break
                            continue
                        }

                        val copy = frameBuf.copyOf()
                        val speechNow: Boolean
                        if (inSpeech) {
                            // Never energy-gate mid-utterance so trailing-off endings stay intact
                            gatedFramesSkipped = 0
                            hangoverFrames = VAD_HANGOVER_FRAMES
                            speechNow = vad.isSpeech(copy)
                        } else if (exceedsEnergyGate(copy)) {
                            // Only replay tail frames that were actually skipped by the gate (zero duplicate feeds)
                            var warmupSpeech = false
                            if (gatedFramesSkipped > 0 && preRing.isNotEmpty()) {
                                val warmupCount = minOf(2, gatedFramesSkipped, preRing.size)
                                val ringList = preRing.toList()
                                for (i in (ringList.size - warmupCount) until ringList.size) {
                                    if (vad.isSpeech(ringList[i])) {
                                        warmupSpeech = true
                                    }
                                }
                            }
                            gatedFramesSkipped = 0
                            hangoverFrames = VAD_HANGOVER_FRAMES
                            speechNow = vad.isSpeech(copy) || warmupSpeech
                        } else if (hangoverFrames > 0) {
                            hangoverFrames--
                            gatedFramesSkipped = 0
                            speechNow = vad.isSpeech(copy)
                        } else {
                            // Dead silence: skip ONNX inference completely to save phone CPU/battery
                            if (gatedFramesSkipped < Int.MAX_VALUE) {
                                gatedFramesSkipped++
                            }
                            speechNow = false
                        }

                        if (!inSpeech) {
                            if (preRing.size >= PRE_BUFFER_FRAMES) preRing.removeFirst()
                            preRing.addLast(copy)

                            if (speechNow) {
                                inSpeech = true
                                silenceFrames = 0
                                val preMs = preRing.size * 32L
                                chunkStartMs = System.currentTimeMillis() - preMs
                                while (preRing.isNotEmpty()) {
                                    val pre = preRing.removeFirst()
                                    activeFrames.add(pre)
                                    activeSamples += pre.size
                                }
                                var notifyRecording = false
                                synchronized(lifecycleLock) {
                                    if (shouldRun.get() && !pausedFlag.get()) {
                                        isSpeechActive = true
                                        notifyRecording = true
                                    }
                                }
                                if (notifyRecording) {
                                    updateNotification("Recording speech...")
                                }
                            }
                        } else {
                            activeFrames.add(copy)
                            activeSamples += copy.size
                            if (speechNow) {
                                silenceFrames = 0
                            } else {
                                silenceFrames++
                            }

                            if (silenceFrames >= SILENCE_END_FRAMES || activeSamples >= MAX_CHUNK_SAMPLES) {
                                flushChunkAsync(activeFrames, activeSamples, chunkStartMs)
                                activeFrames.clear()
                                activeSamples = 0
                                inSpeech = false
                                silenceFrames = 0
                                var notifyIdle = false
                                synchronized(lifecycleLock) {
                                    isSpeechActive = false
                                    if (shouldRun.get() && !pausedFlag.get()) {
                                        notifyIdle = true
                                    }
                                }
                                if (notifyIdle) {
                                    updateNotification("Listening (Silero VAD idle)")
                                }
                            }
                        }
                    }

                    // Flush partial speech when pausing or stopping
                    if (inSpeech && activeSamples >= MIN_SPEECH_SAMPLES) {
                        flushChunkAsync(activeFrames, activeSamples, chunkStartMs)
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "AudioRecord loop interrupted: ${e.message}")
                } finally {
                    isSpeechActive = false
                    try { recorder.stop() } catch (_: Exception) {}
                    try { recorder.release() } catch (_: Exception) {}
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Fatal VAD recorder error", e)
        } finally {
            try { vad?.close() } catch (_: Exception) {}
            var unexpectedExit = false
            synchronized(lifecycleLock) {
                if (workerThread === currentThread) {
                    unexpectedExit = shouldRun.get()
                    shouldRun.set(false)
                    pausedFlag.set(false)
                    isRunning = false
                    isPaused = false
                    isSpeechActive = false
                    workerThread = null
                }
            }
            releaseWakeLock()
            if (unexpectedExit) {
                stopSelf()
            }
        }
    }

    private fun exceedsEnergyGate(samples: ShortArray): Boolean {
        var sumSq = 0L
        var peak = 0
        for (s in samples) {
            val v = s.toInt()
            val absV = if (v < 0) -v else v
            if (absV > peak) peak = absV
            sumSq += v.toLong() * v.toLong()
        }
        if (peak >= PEAK_GATE_THRESHOLD) return true
        val meanSq = sumSq.toDouble() / samples.size.coerceAtLeast(1)
        return meanSq >= (RMS_GATE_THRESHOLD * RMS_GATE_THRESHOLD)
    }

    private fun flushChunkAsync(frames: List<ShortArray>, totalSamples: Int, startEpochMs: Long) {
        if (totalSamples < MIN_SPEECH_SAMPLES) return
        if (writerExecutor.isShutdown) return
        // Anchor endEpochMs to actual sample length so NTP clock adjustments never distort duration
        val endEpochMs = startEpochMs + (totalSamples * 1000L / SAMPLE_RATE)
        val combined = ShortArray(totalSamples)
        var offset = 0
        for (f in frames) {
            System.arraycopy(f, 0, combined, offset, f.size)
            offset += f.size
        }
        val appCtx = applicationContext
        try {
            writerExecutor.execute {
                val saved = ChunkWriter.writeSpeechChunk(appCtx, combined, startEpochMs, endEpochMs)
                if (saved != null) {
                    chunksSavedCount.incrementAndGet()
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Skipped chunk write during shutdown: ${e.message}")
        }
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notif_channel_name),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = getString(R.string.notif_channel_desc)
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun updateNotification(statusText: String) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIF_ID, buildNotification(statusText))
    }

    private fun buildNotification(statusText: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        val toggleAction = if (pausedFlag.get()) ACTION_RESUME else ACTION_PAUSE
        val toggleLabel = if (pausedFlag.get()) "Resume" else "Pause"
        val toggleIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, VadRecorderService::class.java).setAction(toggleAction),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, VadRecorderService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle("Speech Improver")
            .setContentText("$statusText · ${chunksSavedCount.get()} chunks")
            .setOngoing(true)
            .setSilent(true)
            .setContentIntent(openIntent)
            .addAction(0, toggleLabel, toggleIntent)
            .addAction(0, "Stop", stopIntent)
            .build()
    }
}
