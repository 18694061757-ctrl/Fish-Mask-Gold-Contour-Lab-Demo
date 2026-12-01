package com.yujian.fishmasklab.integration.orb.gl

import android.opengl.GLES30
import java.nio.FloatBuffer

/** Small GLES 3 shader wrapper used by the migrated Water World renderers. */
class GlShaderProgram(vertexSource: String, fragmentSource: String, label: String) {
  val programId: Int
  private val uniformLocations = HashMap<String, Int>()

  init {
    val vertex = compile(GLES30.GL_VERTEX_SHADER, vertexSource, "$label vertex")
    val fragment = compile(GLES30.GL_FRAGMENT_SHADER, fragmentSource, "$label fragment")
    programId = GLES30.glCreateProgram().also { id ->
      check(id != 0) { "$label: glCreateProgram failed" }
      GLES30.glAttachShader(id, vertex)
      GLES30.glAttachShader(id, fragment)
      GLES30.glLinkProgram(id)
      val status = IntArray(1)
      GLES30.glGetProgramiv(id, GLES30.GL_LINK_STATUS, status, 0)
      if (status[0] == 0) {
        val log = GLES30.glGetProgramInfoLog(id)
        GLES30.glDeleteProgram(id)
        throw IllegalStateException("$label: shader link failed: $log")
      }
    }
    GLES30.glDeleteShader(vertex)
    GLES30.glDeleteShader(fragment)
  }

  fun use() = GLES30.glUseProgram(programId)

  /** Exposes the linked-program location for runtime inspection receipts. */
  fun uniformLocation(name: String): Int = location(name)

  fun setInt(name: String, value: Int) = GLES30.glUniform1i(location(name), value)
  fun setFloat(name: String, value: Float) = GLES30.glUniform1f(location(name), value)
  fun setVec2(name: String, x: Float, y: Float) = GLES30.glUniform2f(location(name), x, y)
  fun setVec3(name: String, x: Float, y: Float, z: Float) = GLES30.glUniform3f(location(name), x, y, z)
  fun setVec3(name: String, values: FloatArray) {
    require(values.size >= 3)
    GLES30.glUniform3f(location(name), values[0], values[1], values[2])
  }
  fun setVec4(name: String, x: Float, y: Float, z: Float, w: Float) = GLES30.glUniform4f(location(name), x, y, z, w)
  fun setVec4(name: String, values: FloatArray) {
    require(values.size >= 4)
    GLES30.glUniform4f(location(name), values[0], values[1], values[2], values[3])
  }
  fun setMat3(name: String, values: FloatArray) {
    require(values.size >= 9)
    GLES30.glUniformMatrix3fv(location(name), 1, false, values, 0)
  }
  fun setMat4(name: String, values: FloatArray) {
    require(values.size >= 16)
    GLES30.glUniformMatrix4fv(location(name), 1, false, values, 0)
  }
  fun setFloatArray(name: String, values: FloatArray) =
    GLES30.glUniform1fv(location(name), values.size, values, 0)

  fun release() = GLES30.glDeleteProgram(programId)

  private fun location(name: String): Int = uniformLocations.getOrPut(name) {
    GLES30.glGetUniformLocation(programId, name)
  }

  private fun compile(type: Int, source: String, label: String): Int {
    val shader = GLES30.glCreateShader(type)
    check(shader != 0) { "$label: glCreateShader failed" }
    GLES30.glShaderSource(shader, source)
    GLES30.glCompileShader(shader)
    val status = IntArray(1)
    GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
    if (status[0] == 0) {
      val log = GLES30.glGetShaderInfoLog(shader)
      GLES30.glDeleteShader(shader)
      throw IllegalStateException("$label: shader compile failed: $log")
    }
    return shader
  }
}

object GlBufferUtils {
  fun toFloatBuffer(values: FloatArray): FloatBuffer =
    java.nio.ByteBuffer.allocateDirect(values.size * 4)
      .order(java.nio.ByteOrder.nativeOrder())
      .asFloatBuffer()
      .apply { put(values); position(0) }

  fun toIntBuffer(values: IntArray): java.nio.IntBuffer =
    java.nio.ByteBuffer.allocateDirect(values.size * 4)
      .order(java.nio.ByteOrder.nativeOrder())
      .asIntBuffer()
      .apply { put(values); position(0) }
}
