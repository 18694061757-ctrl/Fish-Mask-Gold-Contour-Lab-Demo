# Bitmap and GL Lifecycle Contract V1

FishMaskViewModel.displayBitmap is the only Bitmap owner. Upload request carries photoGenerationId, the same EXIF-corrected Bitmap, original dimensions, ImageCoordinateMapper and timestamp. GL returns generation-scoped texture/upload receipt. The renderer may borrow until upload finishes; it must never recycle the Bitmap. Only the newest generation publishes. A stale late upload is discarded and texture deleted on GL thread. ViewModel releases an old Bitmap only after upload is finished or safely cancelled. Retain last good frame or explicit placeholder during switch; no black frame.

Do not use source PhotoSourceDecoder for the URI already decoded by ExifPhotoLoader. Do not rotate, crop or decode again. GL textures/programs/FBOs are owned and released on GL thread. After context loss recreate resources and upload the current generation only. Cache staging remains background I/O. A/B/C rapid switch and context-loss tests are NOT_TESTED.
