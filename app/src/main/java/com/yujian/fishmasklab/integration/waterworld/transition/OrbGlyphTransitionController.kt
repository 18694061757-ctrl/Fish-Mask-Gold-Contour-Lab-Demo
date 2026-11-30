package com.yujian.fishmasklab.integration.waterworld.transition

internal class OrbGlyphTransitionException(
    val errorCode: OrbGlyphTransitionController.TransitionErrorCode,
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

/**
 * Deterministic 2300ms state machine & curve evaluator for Tab 3 Orb-dissolve -> Chinese glyph formation.
 *
 * Driven strictly by `System.nanoTime()` and isolated from the Water World motion clock.
 */
internal class OrbGlyphTransitionController(
    val durationMs: Long = DEFAULT_DURATION_MS,
    val timeoutMs: Long = DEFAULT_TIMEOUT_MS,
) {
    enum class TransitionState {
        IDLE,
        CAPTURE_PENDING,
        RUNNING,
        COMPLETE,
        FAILED,
    }

    enum class TransitionErrorCode {
        SOURCE_CAPTURE_FAILED,
        GLYPH_MASK_EMPTY,
        SHADER_COMPILE_FAILED,
        SHADER_LINK_FAILED,
        FBO_FEEDBACK,
        GL_ERROR,
        PARTICLE_BUFFER_FAILED,
        TRANSITION_TIMEOUT,
    }

    enum class KeyframeId(val timeMs: Long) {
        ORB_COMPLETE(0L),
        PARTICLE_RELEASE(250L),
        ORB_DISSOLVE(800L),
        PARTICLE_CONVERGE(1300L),
        GLYPH_FORM(1850L),
        GLYPH_STABLE(2300L),
    }

    data class FrameParams(
        val state: TransitionState,
        val elapsedMs: Float,
        val progress: Float,
        val orbErase: Float,
        val particleIn: Float,
        val particleOut: Float,
        val particleAlpha: Float,
        val glyphOpacity: Float,
        val particleMorph: Float,
        val nearestKeyframe: KeyframeId,
    )

    @Volatile
    var state: TransitionState = TransitionState.IDLE
        private set

    @Volatile
    var currentSpecies: DemoSpeciesCatalog.DemoSpecies? = null
        private set

    @Volatile
    var lastErrorCode: TransitionErrorCode? = null
        private set

    @Volatile
    var lastErrorMessage: String? = null
        private set

    private var pendingStartNs: Long = 0L
    private var runStartNs: Long = 0L

    val isAnimating: Boolean
        get() = state == TransitionState.CAPTURE_PENDING || state == TransitionState.RUNNING

    val isOverlayActive: Boolean
        get() = state == TransitionState.RUNNING || state == TransitionState.COMPLETE

    fun beginCapturePending(species: DemoSpeciesCatalog.DemoSpecies, nowNs: Long = System.nanoTime()) {
        currentSpecies = species
        lastErrorCode = null
        lastErrorMessage = null
        pendingStartNs = nowNs
        runStartNs = 0L
        state = TransitionState.CAPTURE_PENDING
    }

    fun startRunning(nowNs: Long = System.nanoTime()) {
        runStartNs = nowNs
        state = TransitionState.RUNNING
    }

    fun update(nowNs: Long = System.nanoTime()): FrameParams {
        return when (state) {
            TransitionState.IDLE -> zeroFrame(TransitionState.IDLE)
            TransitionState.FAILED -> zeroFrame(TransitionState.FAILED)
            TransitionState.CAPTURE_PENDING -> {
                val pendingElapsedMs = ((nowNs - pendingStartNs).coerceAtLeast(0L)) / 1_000_000f
                if (pendingElapsedMs > timeoutMs.toFloat()) {
                    fail(
                        TransitionErrorCode.TRANSITION_TIMEOUT,
                        "TRANSITION_TIMEOUT: capture pending exceeded ${timeoutMs}ms",
                    )
                    zeroFrame(TransitionState.FAILED)
                } else {
                    zeroFrame(TransitionState.CAPTURE_PENDING)
                }
            }
            TransitionState.RUNNING -> {
                val elapsedMs = ((nowNs - runStartNs).coerceAtLeast(0L)) / 1_000_000f
                if (elapsedMs > timeoutMs.toFloat()) {
                    fail(
                        TransitionErrorCode.TRANSITION_TIMEOUT,
                        "TRANSITION_TIMEOUT: transition elapsed ${elapsedMs}ms > ${timeoutMs}ms",
                    )
                    zeroFrame(TransitionState.FAILED)
                } else if (elapsedMs >= durationMs.toFloat()) {
                    state = TransitionState.COMPLETE
                    evaluateAtElapsedMs(durationMs.toFloat(), durationMs, TransitionState.COMPLETE)
                } else {
                    evaluateAtElapsedMs(elapsedMs, durationMs, TransitionState.RUNNING)
                }
            }
            TransitionState.COMPLETE -> evaluateAtElapsedMs(
                elapsedMs = durationMs.toFloat(),
                durationMs = durationMs,
                state = TransitionState.COMPLETE,
            )
        }
    }

    fun fail(code: TransitionErrorCode, detail: String) {
        lastErrorCode = code
        lastErrorMessage = detail
        state = TransitionState.FAILED
    }

    fun resetToIdle() {
        state = TransitionState.IDLE
        lastErrorCode = null
        lastErrorMessage = null
        pendingStartNs = 0L
        runStartNs = 0L
    }

    companion object {
        const val DEFAULT_DURATION_MS = 2300L
        const val DEFAULT_TIMEOUT_MS = 10_000L

        fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
            if (edge1 <= edge0) return if (x >= edge1) 1f else 0f
            val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
            return t * t * (3f - 2f * t)
        }

        fun evaluateAtElapsedMs(
            elapsedMs: Float,
            durationMs: Long = DEFAULT_DURATION_MS,
            state: TransitionState = if (elapsedMs >= durationMs) TransitionState.COMPLETE else TransitionState.RUNNING,
        ): FrameParams {
            val clampedMs = elapsedMs.coerceIn(0f, durationMs.toFloat())
            val p = (clampedMs / durationMs.toFloat()).coerceIn(0f, 1f)
            val orbErase = smoothstep(0.08f, 0.40f, p)
            val particleIn = smoothstep(0.06f, 0.18f, p)
            val particleOut = 1f - smoothstep(0.80f, 0.95f, p)
            val particleAlpha = (particleIn * particleOut).coerceIn(0f, 1f)
            val glyphOpacity = smoothstep(0.68f, 0.90f, p)
            val particleMorph = smoothstep(0.08f, 0.84f, p)
            val nearest = KeyframeId.entries.minBy { kotlin.math.abs(it.timeMs - clampedMs) }
            return FrameParams(
                state = state,
                elapsedMs = clampedMs,
                progress = p,
                orbErase = orbErase,
                particleIn = particleIn,
                particleOut = particleOut,
                particleAlpha = particleAlpha,
                glyphOpacity = glyphOpacity,
                particleMorph = particleMorph,
                nearestKeyframe = nearest,
            )
        }

        private fun zeroFrame(state: TransitionState): FrameParams = FrameParams(
            state = state,
            elapsedMs = 0f,
            progress = 0f,
            orbErase = 0f,
            particleIn = 0f,
            particleOut = 1f,
            particleAlpha = 0f,
            glyphOpacity = 0f,
            particleMorph = 0f,
            nearestKeyframe = KeyframeId.ORB_COMPLETE,
        )
    }
}
