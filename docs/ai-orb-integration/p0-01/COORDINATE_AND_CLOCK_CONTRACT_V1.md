# Coordinate and Clock Contract V1

Coordinate chain: EXIF-corrected original image pixels → target ImageCoordinateMapper.DisplayPhotoRect with ContentScale.Fit → Compose viewport pixels → GLSurfaceView-local physical pixels → explicit GL NDC. Image/Compose/GL coordinates have top-left origin, +X right, +Y down until conversion. GL conversion: xNdc=2*x/viewportWidth-1; yNdc=1-2*y/viewportHeight. Do not use fixed screenshot or demo proportions.

The source PhotoTextureRenderer has a CENTER_CROP-capable path; adapt to target Fit mapping without changing target mapper or inference image. Existing contour points are original pixels, and current Canvas transforms by displayRect scale/offset. PhotoFrameGeometry, PerimeterPathGeometry and arc-length table share the same live frame.

One monotonic System.nanoTime epoch is shared by Orb, Task Energy, perimeter and branch; each photo has photoGenerationId. Pause freezes accumulated time; resume rebases wall clock without a phase jump. Replay resets visual state only and does not rerun models. Proposed immutable interfaces: RecognitionVisualClockContract, RecognitionVisualSnapshot, OrbEnergySnapshot, PhotoPerimeterSnapshot, FishEnergyBranchSnapshot, FishContourSnapshot. They are design-only and NOT_TESTED.
