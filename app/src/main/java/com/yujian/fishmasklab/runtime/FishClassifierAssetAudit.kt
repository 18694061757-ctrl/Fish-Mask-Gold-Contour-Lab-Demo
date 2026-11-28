package com.yujian.fishmasklab.runtime

import android.content.Context
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.json.JSONObject

data class FishClassifierModelInfo(
  val modelId: String,
  val datasetId: String,
  val releaseTag: String,
  val releaseId: Long,
  val modelSha256: String,
  val modelBytes: Int,
  val metadataSha256: String,
  val classMapSha256: String,
  val tensorContractSha256: String,
  val classOrder: List<String>,
  val classes: List<FishSpeciesClass>,
  val inputShape: List<Int>,
  val outputShape: List<Int>,
  val inputDtype: String,
  val outputDtype: String,
)

data class FishClassifierAssetAuditResult(
  val modelInfo: FishClassifierModelInfo,
  val modelBytes: ByteArray,
  val verifiedAssetHashes: Map<String, String>,
)

object FishClassifierAssetAudit {
  const val MODEL_ID = "MODEL_CROP_M1_v0.2"
  const val DATASET_ID = "DS_M1_v1.1"
  const val RELEASE_TAG = "mobile-model-v0.2"
  const val RELEASE_ID = 379310749L
  const val MODEL_FILE = "models/fish_classifier_v0_2.tflite"
  const val MODEL_METADATA_FILE = "models/fish_classifier_v0_2.metadata.json"
  const val CLASS_MAP_FILE = "models/class_map.json"
  const val TENSOR_CONTRACT_FILE = "models/tensor_contract.json"
  const val SNAPSHOT_FILE = "models/model_release_contract.json"
  const val MODEL_SHA256 = "29c2f2fd1608178f023b8e35edf632c0dd685df4a7ae1c3562220a7352ccce18"
  const val MODEL_SIZE_BYTES = 6_244_908
  const val METADATA_SHA256 = "ff8e2d9bb1330486f7f2c38252df1f7114d4486e37155c52f7f587f4605f2a4f"
  const val CLASS_MAP_SHA256 = "5f88d39dc7d61b2bc4a9c13b7279a0ad1fff726dc6cf22363d2be17bc3ef40db"
  const val TENSOR_CONTRACT_SHA256 = "9da0cc2cc943a181fa66689bb6ecf092e9e68ab3dd72a41a3baf4d3fa446bca8"
  const val INPUT_DTYPE = "<class 'numpy.float32'>"

  const val MODEL_NAME = "fish_classifier_v0_2.tflite"
  const val METADATA_NAME = "fish_classifier_v0_2.metadata.json"
  const val CLASS_MAP_NAME = "class_map.json"
  const val TENSOR_CONTRACT_NAME = "tensor_contract.json"

  private val EXPECTED_ASSET_HASHES = linkedMapOf(
    MODEL_NAME to MODEL_SHA256,
    METADATA_NAME to METADATA_SHA256,
    CLASS_MAP_NAME to CLASS_MAP_SHA256,
    TENSOR_CONTRACT_NAME to TENSOR_CONTRACT_SHA256,
    "export_report.json" to "24c21259378254eef267feed01e94fb5f8d2506b9a48fafa928b2433e21476a0",
    "metrics.json" to "0fe91fa3a3d2fd3a666e5f85b377978ed38d58e172b890fdadbb3f7e2a5fa6b4",
    "parity_report.json" to "860046fa4f0e4fa9a4592141c2e009c12cb293b9c8dc227624921feda6b0bf7f",
    "preprocess_comparison.json" to "119f5ba138f94dc77f93a8e9832c0dbb9182ce401b8ccf7d49d3d41383eb0eb5",
  )

  fun verify(context: Context): FishClassifierAssetAuditResult {
    val modelBytes = context.assets.open(MODEL_FILE).use { it.readBytes() }
    val hashes = linkedMapOf<String, String>()
    hashes[MODEL_NAME] = sha256(modelBytes).also { actual ->
      check(actual == MODEL_SHA256) { "Classifier model SHA mismatch: $actual" }
      check(modelBytes.size == MODEL_SIZE_BYTES) { "Classifier model size mismatch: ${modelBytes.size}" }
    }
    check(modelBytes.size >= 8 && modelBytes.copyOfRange(4, 8)
      .contentEquals(byteArrayOf(0x54, 0x46, 0x4c, 0x33))) {
      "Classifier model missing TFL3 FlatBuffer identifier"
    }
    val rootOffset = ByteBuffer.wrap(modelBytes, 0, 4).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xffffffffL
    check(rootOffset in 8 until modelBytes.size.toLong()) { "Classifier FlatBuffer root offset is invalid" }

    val rawAssets = linkedMapOf<String, ByteArray>()
    for ((name, expectedHash) in EXPECTED_ASSET_HASHES) {
      if (name == MODEL_NAME) continue
      val bytes = context.assets.open("models/$name").use { it.readBytes() }
      val actualHash = sha256(bytes)
      check(actualHash == expectedHash) { "Classifier asset SHA mismatch for $name: $actualHash" }
      hashes[name] = actualHash
      rawAssets[name] = bytes
    }
    val snapshotBytes = context.assets.open(SNAPSHOT_FILE).use { it.readBytes() }
    val snapshot = JSONObject(snapshotBytes.toString(Charsets.UTF_8))
    val metadata = JSONObject(rawAssets.getValue(METADATA_NAME).toString(Charsets.UTF_8))
    val classMap = JSONObject(rawAssets.getValue(CLASS_MAP_NAME).toString(Charsets.UTF_8))
    val tensorContract = JSONObject(rawAssets.getValue(TENSOR_CONTRACT_NAME).toString(Charsets.UTF_8))

    check(snapshot.getInt("schema_version") == 1)
    check(snapshot.getString("model_id") == MODEL_ID)
    check(snapshot.getString("dataset_id") == DATASET_ID)
    check(snapshot.getString("release_tag") == RELEASE_TAG)
    check(snapshot.getLong("release_id") == RELEASE_ID)
    check(snapshot.getString("sha256") == MODEL_SHA256)
    check(snapshot.getInt("bytes") == MODEL_SIZE_BYTES)
    check(snapshot.getString("metadata_sha256") == METADATA_SHA256)
    check(snapshot.getString("class_map_sha256") == CLASS_MAP_SHA256)
    check(snapshot.getString("tensor_contract_sha256") == TENSOR_CONTRACT_SHA256)
    check(metadata.getString("model_id") == MODEL_ID && metadata.getString("dataset_id") == DATASET_ID)
    check(metadata.getString("published_filename") == MODEL_NAME)
    check(metadata.getString("sha256") == MODEL_SHA256 && metadata.getInt("num_classes") == 15)

    val classesArray = classMap.getJSONArray("classes")
    val classes = (0 until classesArray.length()).map { index ->
      val item = classesArray.getJSONObject(index)
      FishSpeciesClass(
        classIndex = item.getInt("class_index"),
        speciesKey = item.getString("species_key"),
        displayNameZh = item.optString("common_name_zh").trim(),
      )
    }
    check(classes.size == 15 && classes.map { it.classIndex } == (0 until 15).toList())
    check(classes.map { it.speciesKey }.distinct().size == classes.size)
    check(classes.all { it.speciesKey.isNotBlank() && it.displayNameZh.isNotBlank() })
    val classOrderArray = snapshot.getJSONArray("class_order")
    val classOrder = (0 until classOrderArray.length()).map { classOrderArray.getString(it) }
    val metadataOrderArray = metadata.getJSONArray("class_names")
    val metadataOrder = (0 until metadataOrderArray.length()).map { metadataOrderArray.getString(it) }
    check(classOrder == classes.map { it.speciesKey } && metadataOrder == classOrder)
    check(snapshot.getInt("class_count") == classes.size)

    fun shape(json: JSONObject, field: String): List<Int> {
      val array = json.getJSONArray(field)
      return (0 until array.length()).map { array.getInt(it) }
    }
    val inputs = tensorContract.getJSONArray("inputs")
    val outputs = tensorContract.getJSONArray("outputs")
    check(inputs.length() == 1 && outputs.length() == 1)
    val input = inputs.getJSONObject(0)
    val output = outputs.getJSONObject(0)
    val inputShape = shape(input, "shape")
    val outputShape = shape(output, "shape")
    check(inputShape == listOf(1, 3, 224, 224) && outputShape == listOf(1, 15))
    check(input.getString("dtype") == INPUT_DTYPE && output.getString("dtype") == INPUT_DTYPE)
    check(shape(snapshot, "input_shape") == inputShape && shape(snapshot, "output_shape") == outputShape)
    check(snapshot.getString("input_dtype") == INPUT_DTYPE && snapshot.getString("output_dtype") == INPUT_DTYPE)

    val expectedReleaseAssets = setOf(MODEL_NAME, METADATA_NAME, CLASS_MAP_NAME, TENSOR_CONTRACT_NAME)
    val releaseAssets = snapshot.getJSONArray("release_assets")
    check(releaseAssets.length() == expectedReleaseAssets.size)
    val releaseNames = (0 until releaseAssets.length()).map { index ->
      val asset = releaseAssets.getJSONObject(index)
      check(asset.getLong("release_id") == RELEASE_ID)
      val name = asset.getString("name")
      check(asset.optString("filename", name) == name)
      check(asset.getString("sha256") == hashes.getValue(name))
      val expectedBytes = if (name == MODEL_NAME) modelBytes.size else rawAssets.getValue(name).size
      check(asset.getInt("bytes") == expectedBytes)
      name
    }
    check(releaseNames.toSet() == expectedReleaseAssets && releaseNames.distinct().size == releaseNames.size)

    return FishClassifierAssetAuditResult(
      modelInfo = FishClassifierModelInfo(
        modelId = MODEL_ID,
        datasetId = DATASET_ID,
        releaseTag = RELEASE_TAG,
        releaseId = RELEASE_ID,
        modelSha256 = MODEL_SHA256,
        modelBytes = modelBytes.size,
        metadataSha256 = METADATA_SHA256,
        classMapSha256 = CLASS_MAP_SHA256,
        tensorContractSha256 = TENSOR_CONTRACT_SHA256,
        classOrder = classOrder,
        classes = classes,
        inputShape = inputShape,
        outputShape = outputShape,
        inputDtype = INPUT_DTYPE,
        outputDtype = INPUT_DTYPE,
      ),
      modelBytes = modelBytes,
      verifiedAssetHashes = hashes,
    )
  }

  private fun sha256(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
}
