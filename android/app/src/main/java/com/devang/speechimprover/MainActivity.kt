package com.devang.speechimprover

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.provider.MediaStore
import android.provider.Settings
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.ColorRes
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.button.MaterialButton
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class MainActivity : AppCompatActivity() {

    private lateinit var rootContainer: LinearLayout
    private lateinit var statusPill: LinearLayout
    private lateinit var statusDot: View
    private lateinit var tvStatus: TextView
    private lateinit var tvStats: TextView
    private lateinit var cellBattery: LinearLayout
    private lateinit var tvBattery: TextView
    private lateinit var btnToggleStart: MaterialButton
    private lateinit var btnPauseResume: MaterialButton
    private lateinit var tvNotice: TextView

    private var lastPillState: Int = -1
    private var autoStartAttempted: Boolean = false
    private val pendingInboxCount = AtomicInteger(0)
    private val queryInFlight = AtomicBoolean(false)
    private val ioExecutor = Executors.newSingleThreadExecutor()

    private val uiHandler = Handler(Looper.getMainLooper())
    private val uiTicker = object : Runnable {
        override fun run() {
            refreshPendingCountAsync()
            refreshUi()
            uiHandler.postDelayed(this, 1500L)
        }
    }

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        val micOk = results[Manifest.permission.RECORD_AUDIO] == true ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        if (micOk) {
            tvNotice.visibility = View.GONE
            startRecorderService()
        } else {
            tvNotice.text = "Microphone permission required."
            tvNotice.visibility = View.VISIBLE
        }
        refreshUi()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)

        rootContainer = findViewById(R.id.rootContainer)
        statusPill = findViewById(R.id.statusPill)
        statusDot = findViewById(R.id.statusDot)
        tvStatus = findViewById(R.id.tvStatus)
        tvStats = findViewById(R.id.tvStats)
        cellBattery = findViewById(R.id.cellBattery)
        tvBattery = findViewById(R.id.tvBattery)
        btnToggleStart = findViewById(R.id.btnToggleStart)
        btnPauseResume = findViewById(R.id.btnPauseResume)
        tvNotice = findViewById(R.id.tvNotice)

        val baseLeft = rootContainer.paddingLeft
        val baseTop = rootContainer.paddingTop
        val baseRight = rootContainer.paddingRight
        val baseBottom = rootContainer.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(rootContainer) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(
                baseLeft + bars.left,
                baseTop + bars.top,
                baseRight + bars.right,
                baseBottom + bars.bottom,
            )
            insets
        }

        btnToggleStart.setOnClickListener {
            tvNotice.visibility = View.GONE
            if (VadRecorderService.isRunning) {
                val i = Intent(this, VadRecorderService::class.java).setAction(VadRecorderService.ACTION_STOP)
                startService(i)
                getSharedPreferences("prefs", MODE_PRIVATE).edit().putBoolean("auto_start", false).apply()
            } else {
                requestPermissionsAndStart()
            }
            uiHandler.postDelayed({ refreshUi() }, 200L)
        }

        btnPauseResume.setOnClickListener {
            val action = if (VadRecorderService.isPaused) {
                VadRecorderService.ACTION_RESUME
            } else {
                VadRecorderService.ACTION_PAUSE
            }
            startService(Intent(this, VadRecorderService::class.java).setAction(action))
            uiHandler.postDelayed({ refreshUi() }, 200L)
        }

        cellBattery.setOnClickListener {
            val pm = getSystemService(PowerManager::class.java)
            if (pm?.isIgnoringBatteryOptimizations(packageName) != true) {
                val intent = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS).apply {
                    data = Uri.parse("package:$packageName")
                }
                try {
                    startActivity(intent)
                } catch (_: ActivityNotFoundException) {
                    tvNotice.text = "Open Settings to allow unrestricted battery."
                    tvNotice.visibility = View.VISIBLE
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        val autoStart = getSharedPreferences("prefs", MODE_PRIVATE).getBoolean("auto_start", true)
        if (autoStart && !VadRecorderService.isRunning && !autoStartAttempted) {
            autoStartAttempted = true
            requestPermissionsAndStart()
        }
        refreshPendingCountAsync()
        refreshUi()
        uiHandler.removeCallbacks(uiTicker)
        uiHandler.postDelayed(uiTicker, 1500L)
    }

    override fun onPause() {
        uiHandler.removeCallbacksAndMessages(null)
        super.onPause()
    }

    override fun onDestroy() {
        uiHandler.removeCallbacksAndMessages(null)
        ioExecutor.shutdownNow()
        super.onDestroy()
    }

    private fun refreshPendingCountAsync() {
        if (ioExecutor.isShutdown || !queryInFlight.compareAndSet(false, true)) return
        val appCtx = applicationContext
        try {
            ioExecutor.execute {
                try {
                    val count = queryPendingInboxCount(appCtx)
                    val prev = pendingInboxCount.getAndSet(count)
                    if (prev != count) {
                        uiHandler.post { refreshUi() }
                    }
                } finally {
                    queryInFlight.set(false)
                }
            }
        } catch (_: Exception) {
            queryInFlight.set(false)
        }
    }

    private fun queryPendingInboxCount(context: android.content.Context): Int {
        return try {
            val uri = MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            val projection = arrayOf(MediaStore.MediaColumns._ID)
            val selection =
                "${MediaStore.MediaColumns.RELATIVE_PATH} IN (?, ?) " +
                    "AND ${MediaStore.MediaColumns.DISPLAY_NAME} LIKE ? " +
                    "AND ${MediaStore.MediaColumns.IS_PENDING} = 0"
            val selectionArgs = arrayOf(
                "Documents/SpeechImprover/inbox/",
                "Documents/SpeechImprover/inbox",
                "%.m4a",
            )
            context.contentResolver.query(uri, projection, selection, selectionArgs, null)?.use { cursor ->
                cursor.count
            } ?: VadRecorderService.chunksSavedCount.get()
        } catch (_: Exception) {
            VadRecorderService.chunksSavedCount.get()
        }
    }

    private fun requestPermissionsAndStart() {
        val needed = mutableListOf<String>()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            needed.add(Manifest.permission.RECORD_AUDIO)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            needed.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        if (needed.isEmpty()) {
            startRecorderService()
        } else {
            permLauncher.launch(needed.toTypedArray())
        }
    }

    private fun startRecorderService() {
        getSharedPreferences("prefs", MODE_PRIVATE).edit().putBoolean("auto_start", true).apply()
        val intent = Intent(this, VadRecorderService::class.java).setAction(VadRecorderService.ACTION_START)
        ContextCompat.startForegroundService(this, intent)
    }

    private fun refreshUi() {
        if (isDestroyed || isFinishing) return

        val running = VadRecorderService.isRunning
        val paused = VadRecorderService.isPaused
        val speechActive = VadRecorderService.isSpeechActive
        val dp = resources.displayMetrics.density

        tvStats.text = pendingInboxCount.get().toString()

        val pm = getSystemService(PowerManager::class.java)
        val unrestricted = pm?.isIgnoringBatteryOptimizations(packageName) == true
        if (unrestricted) {
            tvBattery.text = "UNRESTRICTED"
            tvBattery.setTextColor(color(R.color.studio_sage))
            cellBattery.isClickable = false
        } else {
            tvBattery.text = "OPTIMIZED · TAP"
            tvBattery.setTextColor(color(R.color.studio_amber))
            cellBattery.isClickable = true
        }

        val stateCode = when {
            !running -> 0
            paused -> 1
            speechActive -> 2
            else -> 3
        }
        if (stateCode == lastPillState) return
        lastPillState = stateCode

        when (stateCode) {
            0 -> {
                styleStatusPill("STOPPED", R.color.studio_muted, R.color.studio_pill_bg, R.color.studio_hairline, dp)
                btnToggleStart.text = "Start"
                btnToggleStart.backgroundTintList = ColorStateList.valueOf(color(R.color.studio_btn_primary_bg))
                btnToggleStart.setTextColor(color(R.color.studio_btn_primary_fg))
                btnToggleStart.strokeWidth = 0

                btnPauseResume.isEnabled = false
                btnPauseResume.alpha = 0.4f
                btnPauseResume.text = "Pause"
            }
            1 -> {
                styleStatusPill("PAUSED", R.color.studio_amber, R.color.studio_amber_soft, R.color.studio_amber, dp)
                styleStopButton(dp)

                btnPauseResume.isEnabled = true
                btnPauseResume.alpha = 1.0f
                btnPauseResume.text = "Resume"
            }
            2 -> {
                styleStatusPill("SPEECH", R.color.studio_signal, R.color.studio_signal_soft, R.color.studio_signal, dp)
                styleStopButton(dp)

                btnPauseResume.isEnabled = true
                btnPauseResume.alpha = 1.0f
                btnPauseResume.text = "Pause"
            }
            else -> {
                styleStatusPill("LISTENING", R.color.studio_sage, R.color.studio_sage_soft, R.color.studio_sage, dp)
                styleStopButton(dp)

                btnPauseResume.isEnabled = true
                btnPauseResume.alpha = 1.0f
                btnPauseResume.text = "Pause"
            }
        }
    }

    private fun styleStopButton(dp: Float) {
        btnToggleStart.text = "Stop"
        btnToggleStart.backgroundTintList = ColorStateList.valueOf(color(R.color.studio_signal_soft))
        btnToggleStart.setTextColor(color(R.color.studio_signal))
        btnToggleStart.strokeColor = ColorStateList.valueOf(color(R.color.studio_signal))
        btnToggleStart.strokeWidth = (1f * dp).toInt().coerceAtLeast(1)
    }

    private fun styleStatusPill(
        label: String,
        @ColorRes fgRes: Int,
        @ColorRes bgRes: Int,
        @ColorRes strokeRes: Int,
        dp: Float,
    ) {
        val fg = color(fgRes)
        val stroke = if (strokeRes == R.color.studio_hairline) {
            color(strokeRes)
        } else {
            Color.argb(115, Color.red(fg), Color.green(fg), Color.blue(fg))
        }
        statusPill.background = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = 999f * dp
            setColor(color(bgRes))
            setStroke((1f * dp).toInt().coerceAtLeast(1), stroke)
        }
        statusDot.backgroundTintList = ColorStateList.valueOf(fg)
        tvStatus.text = label
        tvStatus.setTextColor(fg)
    }

    private fun color(@ColorRes resId: Int): Int = ContextCompat.getColor(this, resId)
}
