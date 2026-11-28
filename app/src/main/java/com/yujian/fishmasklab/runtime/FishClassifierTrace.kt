package com.yujian.fishmasklab.runtime

import android.os.SystemClock
import android.util.Log
import java.util.concurrent.ConcurrentLinkedQueue
import org.json.JSONArray
import org.json.JSONObject

data class FishClassifierTraceEvent(
  val name: String,
  val timestampMonoNs: Long,
  val taskId: Long?,
  val photoGenerationId: Long?,
  val cropIdentity: String?,
  val contourIdentity: String?,
  val modelVersion: String,
  val modelSha256: String,
  val status: String,
  val metrics: Map<String, Any>,
) {
  fun toJson(): JSONObject = JSONObject().apply {
    put("name", name)
    put("timestampMonoNs", timestampMonoNs)
    taskId?.let { put("taskId", it) }
    photoGenerationId?.let { put("photoGenerationId", it) }
    cropIdentity?.let { put("cropIdentity", it) }
    contourIdentity?.let { put("contourIdentity", it) }
    put("modelVersion", modelVersion)
    put("modelSha256", modelSha256)
    put("status", status)
    put("metrics", JSONObject(metrics))
  }
}

class FishClassifierTrace(
  private val maxEvents: Int = 512,
) {
  private val events = ConcurrentLinkedQueue<FishClassifierTraceEvent>()

  fun record(
    name: String,
    taskId: Long? = null,
    photoGenerationId: Long? = null,
    cropIdentity: String? = null,
    contourIdentity: String? = null,
    status: String = "RECORDED",
    metrics: Map<String, Any> = emptyMap(),
    timestampMonoNs: Long = SystemClock.elapsedRealtimeNanos(),
    modelVersion: String = FishClassifierAssetAudit.MODEL_ID,
    modelSha256: String = FishClassifierAssetAudit.MODEL_SHA256,
  ) {
    val event = FishClassifierTraceEvent(
      name = name,
      timestampMonoNs = timestampMonoNs,
      taskId = taskId,
      photoGenerationId = photoGenerationId,
      cropIdentity = cropIdentity,
      contourIdentity = contourIdentity,
      modelVersion = modelVersion,
      modelSha256 = modelSha256,
      status = status,
      metrics = metrics,
    )
    events.add(event)
    while (events.size > maxEvents) events.poll()
    Log.i("FishClassifierTrace", event.toJson().toString())
  }

  fun snapshot(): List<FishClassifierTraceEvent> = events.toList()

  fun toJson(): String = JSONArray().apply {
    snapshot().forEach { put(it.toJson()) }
  }.toString(2)
}
