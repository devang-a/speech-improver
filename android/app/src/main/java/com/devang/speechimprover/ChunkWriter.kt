package com.devang.speechimprover

import android.content.ContentValues
import android.content.Context
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.provider.MediaStore
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID

/**
 * Encodes 16kHz mono PCM16 speech buffers directly to compact AAC-in-M4A (~24 kbps)
 * using Android's hardware MediaCodec + MediaMuxer, then publishes atomically via
 * MediaStore (IS_PENDING 1 -> 0) into Documents/SpeechImprover/inbox/.
 *
 * Canonical UTC filename matches the Mac deduplicator:
 *   <start_epoch_ms>_<end_epoch_ms>_phone_<uuid8>.m4a
 */
object ChunkWriter {
    private const val TAG = "ChunkWriter"
    private const val SAMPLE_RATE = 16000
    private const val BIT_RATE = 24_000
    private const val RELATIVE_INBOX = "Documents/SpeechImprover/inbox"
    private const val MAX_EOS_TRY_AGAIN = 200 // ~2s cap at 10ms dequeue timeout

    fun writeSpeechChunk(
        context: Context,
        pcmSamples: ShortArray,
        startEpochMs: Long,
        endEpochMs: Long,
    ): String? {
        if (pcmSamples.isEmpty()) return null
        val safeEnd = if (endEpochMs > startEpochMs) {
            endEpochMs
        } else {
            startEpochMs + (pcmSamples.size * 1000L / SAMPLE_RATE)
        }
        val cid = UUID.randomUUID().toString().replace("-", "").take(8)
        val filename = "${startEpochMs}_${safeEnd}_phone_${cid}.m4a"

        // Step 1: encode to an app-private temp file first (MediaMuxer requires a seekable FileDescriptor)
        val tmpFile = File(context.cacheDir, ".${filename}.tmp")
        try {
            encodePcm16ToM4a(pcmSamples, tmpFile)
            if (!tmpFile.exists() || tmpFile.length() == 0L) {
                return null
            }

            // Step 2: publish atomically into shared Documents/SpeechImprover/inbox via MediaStore
            val resolver = context.contentResolver
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, filename)
                put(MediaStore.MediaColumns.MIME_TYPE, "audio/mp4")
                put(MediaStore.MediaColumns.RELATIVE_PATH, RELATIVE_INBOX)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val collection = MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            val uri = resolver.insert(collection, values)
                ?: throw IllegalStateException("MediaStore insert returned null for $filename")

            try {
                resolver.openOutputStream(uri)?.use { out ->
                    tmpFile.inputStream().use { input -> input.copyTo(out) }
                } ?: throw IllegalStateException("Unable to open MediaStore output stream")

                val doneValues = ContentValues().apply {
                    put(MediaStore.MediaColumns.IS_PENDING, 0)
                }
                resolver.update(uri, doneValues, null, null)
                Log.i(TAG, "Saved pocket chunk: $RELATIVE_INBOX/$filename (${tmpFile.length()} bytes)")
                return filename
            } catch (e: Exception) {
                resolver.delete(uri, null, null)
                throw e
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed writing chunk $filename", e)
            return null
        } finally {
            tmpFile.delete()
        }
    }

    private fun encodePcm16ToM4a(pcm: ShortArray, outFile: File) {
        val format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, SAMPLE_RATE, 1).apply {
            setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
            setInteger(MediaFormat.KEY_BIT_RATE, BIT_RATE)
            setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16384)
        }

        var codec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var codecStarted = false
        var muxerStarted = false
        var trackIndex = -1

        try {
            codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
            muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()
            codecStarted = true

            val pcmBytes = ByteArray(pcm.size * 2)
            ByteBuffer.wrap(pcmBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().put(pcm)

            var inputOffset = 0
            var samplesSubmitted = 0L
            var inputDone = false
            var outputDone = false
            var eosTryAgainCount = 0
            var lastPtsUs = 0L
            val bufferInfo = MediaCodec.BufferInfo()

            while (!outputDone) {
                if (!inputDone) {
                    val inIndex = codec.dequeueInputBuffer(10_000)
                    if (inIndex >= 0) {
                        val inBuf = codec.getInputBuffer(inIndex)!!
                        inBuf.clear()
                        val remaining = pcmBytes.size - inputOffset
                        if (remaining <= 0) {
                            val ptsUs = samplesSubmitted * 1_000_000L / SAMPLE_RATE
                            codec.queueInputBuffer(inIndex, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            // Keep chunkLen even so 16-bit PCM samples are never split mid-sample
                            val chunkLen = minOf(remaining, inBuf.capacity()) and 1.inv()
                            if (chunkLen <= 0) {
                                val ptsUs = samplesSubmitted * 1_000_000L / SAMPLE_RATE
                                codec.queueInputBuffer(inIndex, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                inBuf.put(pcmBytes, inputOffset, chunkLen)
                                val ptsUs = samplesSubmitted * 1_000_000L / SAMPLE_RATE
                                codec.queueInputBuffer(inIndex, 0, chunkLen, ptsUs, 0)
                                inputOffset += chunkLen
                                samplesSubmitted += chunkLen / 2
                            }
                        }
                    }
                }

                // Drain all currently available output buffers
                while (true) {
                    val outIndex = codec.dequeueOutputBuffer(bufferInfo, 10_000)
                    when {
                        outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (inputDone) {
                                eosTryAgainCount++
                                if (eosTryAgainCount >= MAX_EOS_TRY_AGAIN) {
                                    Log.w(TAG, "MediaCodec EOS timeout; finalizing muxer")
                                    outputDone = true
                                }
                            }
                            break
                        }
                        outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            if (!muxerStarted) {
                                trackIndex = muxer.addTrack(codec.outputFormat)
                                muxer.start()
                                muxerStarted = true
                            }
                        }
                        outIndex >= 0 -> {
                            eosTryAgainCount = 0
                            val outBuf = codec.getOutputBuffer(outIndex)!!
                            val isCodecConfig = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                            if (!isCodecConfig && bufferInfo.size > 0 && muxerStarted) {
                                // Enforce strictly non-decreasing PTS (some software AAC encoders emit pts=0 on EOS)
                                if (bufferInfo.presentationTimeUs < lastPtsUs) {
                                    bufferInfo.presentationTimeUs = lastPtsUs
                                } else {
                                    lastPtsUs = bufferInfo.presentationTimeUs
                                }
                                outBuf.position(bufferInfo.offset)
                                outBuf.limit(bufferInfo.offset + bufferInfo.size)
                                muxer.writeSampleData(trackIndex, outBuf, bufferInfo)
                            }
                            codec.releaseOutputBuffer(outIndex, false)
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                outputDone = true
                                break
                            }
                        }
                    }
                }
            }
        } finally {
            if (codecStarted) {
                try { codec?.stop() } catch (_: Exception) {}
            }
            try { codec?.release() } catch (_: Exception) {}
            if (muxerStarted) {
                try { muxer?.stop() } catch (_: Exception) {}
            }
            try { muxer?.release() } catch (_: Exception) {}
        }
    }
}
