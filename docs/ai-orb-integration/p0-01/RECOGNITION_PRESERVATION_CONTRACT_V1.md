# Recognition Preservation Contract V1

P0-01 changes no production recognition code. Preserve current FishMaskViewModel/RecognitionPipelineCoordinator, YOLOX, SlimSAM Q8 Encoder/Decoder, mask postprocess/quality gate, ContourGeometry, TFLite 15-class classifier, crop/preprocess/threshold, FishSpeciesRevealPolicy and photo selection/cancel/replay/error/UNKNOWN behavior. Segmentation and classification remain independent parallel jobs. Visual rendering cannot delay inference.

Only current photo generation and quality-gated real ContourData can start branch. Existing true contour must draw and remain stable via actual receipt for 1 second before ready Chinese class reveal. No fabricated species or fake mask. Replay changes visual clock/state only; do not rerun YOLOX/SlimSAM/TFLite unless existing user flow explicitly requests recognition. Model bytes are external frozen dependencies; no model bytes or parameters changed. Four-image Android/model tests are NOT_TESTED by P0-01.
