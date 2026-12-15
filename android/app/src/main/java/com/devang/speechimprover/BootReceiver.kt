package com.devang.speechimprover

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat

/**
 * Handles BOOT_COMPLETED safely on Android 15/16 (API 35+):
 * Android 15+ strictly prohibits starting a `microphone` foreground service directly from
 * BOOT_COMPLETED (throws ForegroundServiceStartNotAllowedException). Instead, we post a
 * clean 1-tap notification to reopen MainActivity and resume pocket capture.
 */
class BootReceiver : BroadcastReceiver() {
    companion object {
        private const val TAG = "BootReceiver"
        private const val RESUME_NOTIF_ID = 1043
    }

    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != Intent.ACTION_BOOT_COMPLETED) return
        val autoStart = context.getSharedPreferences("prefs", Context.MODE_PRIVATE)
            .getBoolean("auto_start", true)
        if (!autoStart) return

        val hasMic = ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
        if (!hasMic) return

        if (Build.VERSION.SDK_INT >= 35) {
            postTapToResumeNotification(context)
            return
        }

        try {
            val svc = Intent(context, VadRecorderService::class.java)
                .setAction(VadRecorderService.ACTION_START)
            ContextCompat.startForegroundService(context, svc)
        } catch (e: Exception) {
            Log.w(TAG, "Direct FGS start on boot disallowed; posting resume notification", e)
            postTapToResumeNotification(context)
        }
    }

    private fun postTapToResumeNotification(context: Context) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.POST_NOTIFICATIONS,
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            return
        }

        val nm = context.getSystemService(NotificationManager::class.java) ?: return
        val channel = NotificationChannel(
            VadRecorderService.CHANNEL_ID,
            context.getString(R.string.notif_channel_name),
            NotificationManager.IMPORTANCE_LOW,
        )
        nm.createNotificationChannel(channel)

        val openIntent = PendingIntent.getActivity(
            context,
            10,
            Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val notif = NotificationCompat.Builder(context, VadRecorderService.CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle("Speech Improver")
            .setContentText("Phone rebooted — tap to resume pocket VAD recorder")
            .setAutoCancel(true)
            .setContentIntent(openIntent)
            .build()
        nm.notify(RESUME_NOTIF_ID, notif)
    }
}
