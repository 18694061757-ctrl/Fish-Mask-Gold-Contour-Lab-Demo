package com.yujian.fishmasklab.integration.waterworld.transition

import android.opengl.GLES30
import com.yujian.fishmasklab.integration.waterworld.WaterWorldProgram
import com.yujian.fishmasklab.integration.waterworld.WaterWorldRenderTargetPool
import com.yujian.fishmasklab.integration.waterworld.WaterWorldSceneBindings
import org.json.JSONObject

/**
 * Post-Final Transition Overlay orchestrator for Tab 3 (`FINAL_SCENE` only).
 *
 * Runs strictly after the 11 canonical Render Graph passes + Final Composite + Bloom + Foreground Bokeh,
 * and strictly before `present()`, without modifying any existing Orb pass or MotionTimeline.
 */
internal class OrbGlyphTransitionRenderer {

    data class TransitionRequest(
        val species: DemoSpeciesCatalog.DemoSpecies,
        val glyphMask: OrbGlyphTextMaskFactory.GlyphMask,
        val seed: Long,
    )

    data class TransitionStatusSnapshot(
        val state: OrbGlyphTransitionController.TransitionState,
        val species: DemoSpeciesCatalog.DemoSpecies?,
        val progress: Float,
        val nearestKeyframe: OrbGlyphTransitionController.KeyframeId,
        val errorCode: OrbGlyphTransitionController.TransitionErrorCode?,
        val errorMessage: String?,
        val particleUploadCount: Int,
        val sourceCaptureCount: Int,
    ) {
        fun toJson(): JSONObject = JSONObject()
            .put("state", state.name)
            .put("speciesKey", species?.speciesKey ?: "")
            .put("displayNameZh", species?.displayNameZh ?: "")
            .put("classIndex", species?.classIndex ?: -1)
            .put("progress", progress.toDouble())
            .put("nearestKeyframe", nearestKeyframe.name)
            .put("errorCode", errorCode?.name ?: JSONObject.NULL)
            .put("errorMessage", errorMessage ?: JSONObject.NULL)
            .put("particleUploadCount", particleUploadCount)
            .put("sourceCaptureCount", sourceCaptureCount)
    }

    val controller = OrbGlyphTransitionController()

    private var backgroundRestoreProgram: WaterWorldProgram? = null
    private val particleRenderer = OrbGlyphParticleRenderer()
    private val finalGlyphRenderer = OrbGlyphFinalRenderer()

    @Volatile
    private var pendingRequest: TransitionRequest? = null

    private var activeTargetRect: OrbGlyphParticleData.TargetRect? = null
    private var sourceCaptureCount: Int = 0
    private var lastNotifiedTerminalState: OrbGlyphTransitionController.TransitionState? = null
    private var onStateChanged: ((TransitionStatusSnapshot) -> Unit)? = null

    fun setOnStateChangedListener(listener: ((TransitionStatusSnapshot) -> Unit)?) {
        onStateChanged = listener
    }

    fun submitRequest(request: TransitionRequest) {
        val prev = pendingRequest
        if (prev != null && prev !== request) {
            prev.glyphMask.recycle()
        }
        pendingRequest = request
        lastNotifiedTerminalState = null
        controller.beginCapturePending(request.species, System.nanoTime())
        notifyListener(OrbGlyphTransitionController.evaluateAtElapsedMs(0f, controller.durationMs, controller.state))
    }

    fun reportPreGlFailure(
        code: OrbGlyphTransitionController.TransitionErrorCode,
        detail: String,
    ) {
        controller.fail(code, detail)
        val snap = statusSnapshot(
            OrbGlyphTransitionController.evaluateAtElapsedMs(0f, controller.durationMs, controller.state)
        )
        onStateChanged?.invoke(snap)
    }

    fun renderPostFinalIfActive(
        pool: WaterWorldRenderTargetPool,
        opt: WaterWorldSceneBindings.OpticalConfig,
        fullscreenVao: Int,
        nowNs: Long = System.nanoTime(),
    ): TransitionStatusSnapshot {
        val pending = pendingRequest
        if (pending != null) {
            pendingRequest = null
            prepareTransitionResourcesOnGlThread(pending, pool, opt, nowNs)
        }

        val frame = controller.update(nowNs)

        if (controller.state == OrbGlyphTransitionController.TransitionState.RUNNING ||
            controller.state == OrbGlyphTransitionController.TransitionState.COMPLETE
        ) {
            val targetRect = activeTargetRect
            if (targetRect != null && sourceCaptureCount > 0) {
                try {
                    drawTransitionOverlay(
                        pool = pool,
                        opt = opt,
                        fullscreenVao = fullscreenVao,
                        targetRect = targetRect,
                        frame = frame,
                    )
                } catch (err: OrbGlyphTransitionException) {
                    controller.fail(err.errorCode, err.message ?: err.errorCode.name)
                } catch (err: Throwable) {
                    controller.fail(
                        OrbGlyphTransitionController.TransitionErrorCode.GL_ERROR,
                        err.message ?: err.javaClass.simpleName,
                    )
                }
            }
        }

        val terminalState = controller.state
        if ((terminalState == OrbGlyphTransitionController.TransitionState.COMPLETE ||
                terminalState == OrbGlyphTransitionController.TransitionState.FAILED) &&
            lastNotifiedTerminalState != terminalState
        ) {
            lastNotifiedTerminalState = terminalState
            notifyListener(frame)
        }

        return statusSnapshot(frame)
    }

    private fun prepareTransitionResourcesOnGlThread(
        request: TransitionRequest,
        pool: WaterWorldRenderTargetPool,
        opt: WaterWorldSceneBindings.OpticalConfig,
        nowNs: Long,
    ) {
        try {
            if (backgroundRestoreProgram == null) {
                backgroundRestoreProgram = OrbGlyphShaders.compileProgram(
                    fragmentSource = OrbGlyphShaders.BACKGROUND_RESTORE_FRAGMENT,
                )
            }
            val canvasSize = pool.fullSize.toFloat()
            val particleData = OrbGlyphParticleData.build(
                targetSamples = request.glyphMask.targetSamples,
                glyphAspectRatio = request.glyphMask.aspectRatio,
                sphereCenterX = opt.sphereCenterPx[0],
                sphereCenterY = opt.sphereCenterPx[1],
                sphereRadiusPx = opt.sphereOuterRadiusPx,
                canvasSize = canvasSize,
                seed = request.seed,
            )
            particleRenderer.uploadParticles(particleData)
            finalGlyphRenderer.uploadGlyphMask(request.glyphMask)

            val src = pool.finalTarget
            val dst = pool.transitionSource
            if (src.texture == dst.texture) {
                throw OrbGlyphTransitionException(
                    OrbGlyphTransitionController.TransitionErrorCode.FBO_FEEDBACK,
                    "FBO_FEEDBACK: finalTarget and transitionSource share textureId=${src.texture}",
                )
            }
            try {
                pool.copyColor(source = src, destination = dst, label = "orb_glyph_source_capture")
            } catch (err: Throwable) {
                throw OrbGlyphTransitionException(
                    OrbGlyphTransitionController.TransitionErrorCode.SOURCE_CAPTURE_FAILED,
                    "SOURCE_CAPTURE_FAILED: ${err.message ?: err.javaClass.simpleName}",
                    err,
                )
            }

            activeTargetRect = particleData.targetRect
            sourceCaptureCount++
            controller.startRunning(nowNs)
        } catch (err: OrbGlyphTransitionException) {
            request.glyphMask.recycle()
            controller.fail(err.errorCode, err.message ?: err.errorCode.name)
        } catch (err: Throwable) {
            request.glyphMask.recycle()
            controller.fail(
                OrbGlyphTransitionController.TransitionErrorCode.SOURCE_CAPTURE_FAILED,
                "SOURCE_CAPTURE_FAILED: ${err.message ?: err.javaClass.simpleName}",
            )
        }
    }

    private fun drawTransitionOverlay(
        pool: WaterWorldRenderTargetPool,
        opt: WaterWorldSceneBindings.OpticalConfig,
        fullscreenVao: Int,
        targetRect: OrbGlyphParticleData.TargetRect,
        frame: OrbGlyphTransitionController.FrameParams,
    ) {
        val sourceTex = pool.transitionSource.texture
        pool.assertNoFeedback(listOf(sourceTex), pool.finalTarget, "orb_glyph_overlay")
        pool.finalTarget.bind()

        val canvasSize = pool.fullSize.toFloat()
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthMask(false)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)

        if (frame.orbErase > 0.001f) {
            val bgProg = checkNotNull(backgroundRestoreProgram) { "Background restore shader not initialized" }
            bgProg.use()
            GLES30.glUniform2f(bgProg.uniform("uCanvas"), canvasSize, canvasSize)
            GLES30.glUniform2f(bgProg.uniform("uSphereCenter"), opt.sphereCenterPx[0], opt.sphereCenterPx[1])
            GLES30.glUniform1f(bgProg.uniform("uSphereRadius"), opt.sphereInnerRadiusPx + 12f)
            GLES30.glUniform1f(bgProg.uniform("uEraseProgress"), frame.orbErase)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, sourceTex)
            GLES30.glUniform1i(bgProg.uniform("uSourceTex"), 0)

            GLES30.glBindVertexArray(fullscreenVao)
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
            GLES30.glBindVertexArray(0)
        }

        if (frame.particleAlpha > 0.001f) {
            particleRenderer.draw(
                sourceTextureId = sourceTex,
                canvasSize = canvasSize,
                targetRect = targetRect,
                morph = frame.particleMorph,
                pointAlpha = frame.particleAlpha,
            )
        }

        if (frame.glyphOpacity > 0.001f) {
            finalGlyphRenderer.draw(
                fullscreenVao = fullscreenVao,
                canvasSize = canvasSize,
                targetRect = targetRect,
                glyphOpacity = frame.glyphOpacity,
            )
        }

        OrbGlyphShaders.checkGlErrorOrThrow("OrbGlyphTransitionRenderer.drawTransitionOverlay")
    }

    fun statusSnapshot(frame: OrbGlyphTransitionController.FrameParams = controller.update()): TransitionStatusSnapshot =
        TransitionStatusSnapshot(
            state = controller.state,
            species = controller.currentSpecies,
            progress = frame.progress,
            nearestKeyframe = frame.nearestKeyframe,
            errorCode = controller.lastErrorCode,
            errorMessage = controller.lastErrorMessage,
            particleUploadCount = particleRenderer.currentUploadCount,
            sourceCaptureCount = sourceCaptureCount,
        )

    private fun notifyListener(frame: OrbGlyphTransitionController.FrameParams) {
        onStateChanged?.invoke(statusSnapshot(frame))
    }

    fun release() {
        pendingRequest?.glyphMask?.recycle()
        pendingRequest = null
        activeTargetRect = null
        backgroundRestoreProgram?.release()
        backgroundRestoreProgram = null
        particleRenderer.release()
        finalGlyphRenderer.release()
    }
}
