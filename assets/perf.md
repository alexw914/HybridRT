# Performance changes

Before/after optimization records, newest first. Current benchmark results and reproduction commands are in [benchmark.md](benchmark.md).

Each entry states the cause/change, measurement conditions, data, and validation or limits. Values are historical for that source revision; later entries may supersede them. Missing historical settings are marked rather than inferred.

## 2027-01-01: reduce postprocess hot-path allocations and redundant work

### Bottlenecks and changes

Code audit of `source/postprocess/` identified repeated per-call/per-object
allocations and work performed before NMS or over unused regions:

- `nms.cpp`: `rotated_iou()` now reuses a caller-owned `Vector<cv::Point2f>`
  scratch buffer instead of allocating per pair; `nms()` and `nms_rotated()`
  compact kept boxes in place without copying into a temporary vector;
  `nms_indices()` returns early for `size <= 1` and reserves `kept`.
- `common.cpp` (`CellScanner::scan_max_cells()`): NCHW initializes `best` from
  the first class plane via `std::memcpy` instead of filling with `lowest()`;
  NHWC evaluates the per-cell max directly and pushes passing cells without
  allocating or rescanning `best`, using contiguous inner loops when
  `channel_step() == 1`.
- `yolo_keypoint.cpp` & `yolo_segment.cpp`: deferred keypoint decoding and mask
  coefficient reads until after NMS via lightweight `CellRef { head, x, y }`
  entries, avoiding duplicate `decode_ltrb()` on multi-class cells and reusing
  a member `coefficients_` buffer.
- `detr_detect.cpp`: skipped copying class scores into `logits_` when
  `score_activation != Softmax`; for `Sigmoid`, finds the maximum raw logit
  first and applies `core::sigmoid()` once on the winning class.
- `mask_decoder.hpp/.cpp`: replaced `cv::Mat logits_` with flat `Vector<float>`
  to avoid per-object `cv::Mat::create()` reallocation, folded `init_value`
  into the first NCHW channel pass (removing `setTo()`), and inverted NHWC
  `accumulate()` to `y -> x -> j` for contiguous dot products.
- `ocr.cpp`: replaced `cv::Mat mask_` with a reused flat
  `Vector<std::uint8_t> mask_data_` wrapped as a `cv::Mat` inside the DB
  contour loop.
- `general_keypoint.cpp`: `refine_dark()` now applies the 11×11 Gaussian blur
  only to the clipped `[py-7..py+7, px-7..px+7]` (at most 15×15) ROI around the
  peak instead of blurring the entire heatmap.

### Measurements

Apple M5 Pro (15 CPU cores), macOS 27.2.1, Apple Clang 21.0.0, Release (`-O3`),
OpenCV 4.10.0, ONNX Runtime 1.31.0 CPU, Google Benchmark 1.9.5, single thread,
no affinity. Before is `d65fd28`, after is the working tree with all changes
above. Three interleaved pairs in AB, BA, AB order (`hybridrt_bench_postprocess`,
batch 1, ≥0.2 s warmup and ≥0.5 s measurement per run). Real ORT FP32 outputs
reused outside the timed loop. Values are median µs per image; `Paired` is the
median of the three within-pair percentage changes.

| Case (`BM_Type/*/1/real_time`, ONNX FP32) | Before (µs) | After (µs) | Change | Paired | Objects |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Yolo26Keypoint:yolo26n_pose_raw` | 4.252 | 3.235 | -23.9% | -23.5% | 4 |
| `Ocr:ppocrv6_tiny_det` | 181.269 | 172.022 | -5.1% | -5.4% | 37 |
| `Yolo26Segment:yolo26n_segment_raw` | 175.647 | 169.494 | -3.5% | -2.8% | 5 |
| `YoloV8Segment:yolov8n_segment_raw` | 137.178 | 133.519 | -2.7% | -2.7% | 4 |
| `GeneralYoloSegment:yolov8n_segment` | 157.661 | 155.110 | -1.6% | -0.1% | 6 |
| `E2ESegment:yolo26n_e2e_segment` | 121.382 | 119.860 | -1.3% | -0.8% | 4 |
| `DetrDetect:rtdetr_l_detect` | 23.652 | 22.085 | -6.6% | +9.2% | 9 |
| `GeneralDetect:yolov8n_detect` | 24.139 | 23.791 | -1.4% | -0.9% | 5 |
| `YoloV8Rotated:yolov8n_obb_raw` | 103.324 | 102.610 | -0.7% | -0.7% | 11 |
| `GeneralYoloPose:yolov8n_pose` | 0.718 | 0.713 | -0.8% | -0.7% | 4 |
| `YoloV8Detect:yolov8_detect` | 48.294 | 48.033 | -0.5% | -0.5% | 5 |
| `Yolo26Detect:yolo26n_detect_raw` | 43.996 | 43.781 | -0.5% | +1.8% | 5 |
| `YoloV5Detect:yolov5_detect` | 14.913 | 15.196 | +1.9% | +0.1% | 4 |
| `YoloV8Keypoint:yolov8n_face` | 4.679 | 4.746 | +1.4% | +1.7% | 2 |
| `Yolo26Rotated:yolo26n_obb_raw` | 80.565 | 81.848 | +1.6% | +2.2% | 10 |
| `GeneralRotated:yolov8n_obb` | 63.744 | 65.482 | +2.7% | -1.1% | 11 |

`Yolo26Keypoint` (-23.9%) benefits directly from deferring 17-keypoint decoding
until after NMS. `Ocr:ppocrv6_tiny_det` (-5.1%) benefits from removing 37
per-contour `cv::Mat` allocations. The raw segment decoders (`YoloV8Segment`
-2.7%, `Yolo26Segment` -3.5%) combine deferred mask coefficient reads with the
flat `MaskDecoder` buffer and folded `init_value`. Detection and rotated cases
with few candidates are within ~2% run-to-run noise on NCHW FP32.

#### RK3588 (ROCK 5B+, RKNN INT8, Cortex-A76)

ROCK 5B+ (RK3588, Linux 6.1.84 aarch64), GCC 12.2.0, CMake 4.4.3, Release
(`-O3`), OpenCV 4.6.0, RKNN runtime (`librknnrt.so`), Google Benchmark 1.9.5,
single thread pinned to Cortex-A76 core 4 (`taskset -c 4`). Same `d65fd28` vs
working-tree AB, BA, AB protocol (`BM_Type/*/1/1/real_time`, batch 1, ≥0.2 s
warmup and ≥0.5 s measurement per run). Only valid INT8 cases with non-empty
decoded objects are listed (`DetrDetect` skipped; single-output merged INT8
models with 0 decoded objects omitted).

| Case (`BM_Type/*/1/1/real_time`, RKNN INT8) | Before (µs) | After (µs) | Change | Paired | Objects |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Yolo26Keypoint:yolo26n_pose_raw` | 14.643 | 11.316 | -22.7% | -22.6% | 4 |
| `Ocr:ppocrv6_tiny_det` | 835.942 | 765.146 | -8.5% | -8.5% | 38 |
| `YoloV8Detect:yolov8_detect` | 130.885 | 122.151 | -6.7% | -6.5% | 5 |
| `Yolo26Detect:yolo26n_detect_raw` | 124.997 | 117.544 | -6.0% | -6.1% | 5 |
| `YoloV8Keypoint:yolov8n_face` | 13.525 | 12.820 | -5.2% | -5.2% | 2 |
| `Yolo26Segment:yolo26n_segment_raw` | 918.980 | 894.912 | -2.6% | -2.6% | 5 |
| `YoloV8Segment:yolov8n_segment_raw` | 689.089 | 671.448 | -2.6% | -2.7% | 4 |
| `YoloV5Detect:yolov5_detect` | 44.262 | 43.650 | -1.4% | -1.3% | 4 |
| `Yolo26Rotated:yolo26n_obb_raw` | 429.632 | 425.830 | -0.9% | -0.9% | 10 |
| `YoloV8Rotated:yolov8n_obb_raw` | 530.420 | 527.229 | -0.6% | +0.2% | 11 |

On RK3588 INT8 raw-head outputs, `CellScanner`'s `memcpy` initialization and
deferred keypoint/mask decoding show larger gains than on M5 Pro FP32:
`YoloV8Detect` (-6.7%), `Yolo26Detect` (-6.0%), `YoloV8Keypoint` (-5.2%),
`Yolo26Keypoint` (-22.7%), `Ocr:ppocrv6_tiny_det` (-8.5%), and raw segment
decoders (-2.6%).

### Validation and limits

- macOS (Apple M5 Pro): `cmake --build build/release -j` (64/64 targets,
  `-Werror`), `clang-format --dry-run --Werror`, `git diff --check`, and
  `ctest --test-dir build/release --output-on-failure -E "bench_"` (243/243
  passed, 13 skipped).
- RK3588 (ROCK 5B+): native Release build (`build/rk3588-native`, GCC 12.2.0,
  `-Werror`) and `ctest --test-dir build/rk3588-native --output-on-failure -E "bench_"`
  passed **177/177** (11 skipped for unavailable CUDA/Ascend/external OCR
  fixtures), covering DMA-buffer, RGA preprocessing, RKNN engine, and RKNN
  static-batch `ImageModelTest` models.
- All benchmarked cases on both macOS and RK3588 produced identical
  `decoded_objects` counts before and after.
- Not timed locally: heatmap `refine_dark()` (the template `GeneralKeypoint`
  model `rtmpose_m_pose` uses SimCC) and non-macOS/non-RK3588 platforms and
  backends (x86 Linux, Windows, CUDA/TensorRT, Ascend/CANN/DVPP, MNN, ncnn,
  OpenVINO, DirectML, Python pytest).

## 2026-12-30: reuse Metal host mappings and sample exact pixel centers

### Rechecking the earlier single-image result

All old and new runs in this comparison used the same Mac mini (Mac16,10, M4,
24 GB, macOS 27.3.1). The M5 Pro results in the historical entries and
`benchmark.md` are separate. The earlier JSON files identify the same host,
CPU count, benchmark version and Release build on both sides. The Metal host
and embedded shader object files were byte-identical between `f51bb85` and
the CPU/batch changes below. A single host image bypasses batch dispatch and
staging copies, then runs the fused Metal path.

For `BM_Resolution/1920/1080/640/640/1`, dividing independent medians gave
+5.0% in three pairs and +3.2% in five pairs. Taking the median of the
within-pair changes gave -1.58% and +0.57%, respectively. A further 32 runs
of the original two executables used four ABBA and four BAAB blocks. Comparing
the two version means within each block gave a median change of -1.75%, with
seven of eight blocks faster. The median absolute changes between repeats of
the same executable were 1.66% and 4.76%. The earlier slowdown did not
reproduce consistently.

### Bottleneck and changes

Temporary CPU timers around encoding, commit and completion, plus Metal GPU
timestamps, showed a large variable wait. In two 400-call windows of the
unchanged 1080p case, completion took 560 and 700 µs of 575 and 718 µs total.
GPU time inside those waits was 169 and 313 µs. Wrapping the two host buffers
itself took about 11 µs. Timing the wrapper alone misses the cost of submitting
new resources to the driver. The synchronous wait still protects host storage.

Each CPU allocation now retains at most one shared Metal buffer, reused only
on the same device for a covered byte range. Views share the mapping. Resizing
the allocation drops it before freeing the old storage. Concurrent requests
can use a transient mapping. For linear resize with odd integer factors on
both axes, CPU and Metal share the same eligibility check. Metal fetches the
center pixel once instead of reading four neighbors.

In separate four-pair trials at 1080p → 640×640, mapping reuse alone moved
the median from 0.5614 to 0.3959 ms. Adding center sampling to that prototype
moved it from 0.4567 to 0.3527 ms in a separate run. These figures come from
different runs and the percentages cannot be added.

### Integrated measurements

The baseline includes the CPU and batch changes below. Both libraries were
linked against the same benchmark object. Apple Clang 21, CMake 4.4.3,
Release -O3, OpenCV 5.0.0, Google Benchmark 1.9.5, one caller and one OpenCV
thread, no affinity. ABBA then BAAB, at least 0.2 s warmup and 0.5 s timed
per case in each process. Random host BGR uint8 to planar RGB FP32, linear
letterbox, pad 114, std 255. No inference. Times are median wall ms per
call or batch. The last column gives the median of four adjacent paired
changes, calculated before rounding.

| Case (Metal unless marked CPU) | Before | After | Change | Paired change |
| --- | ---: | ---: | ---: | ---: |
| 1920×1080 → 640×640 | 0.5745 | 0.3254 | -43.3% | -43.1% |
| 1920×1080 → 1280×1280 | 1.1380 | 0.6731 | -40.8% | -40.5% |
| 2560×1440 → 640×640 | 0.7325 | 0.4468 | -39.0% | -39.6% |
| 2560×1440 → 1280×1280 | 1.3117 | 0.8287 | -36.8% | -37.9% |
| 3840×2160 → 640×640 | 0.9861 | 0.5039 | -48.9% | -48.7% |
| 3840×2160 → 1280×1280 | 1.6191 | 0.7157 | -55.8% | -55.8% |
| 1080p → 640×640, B1 | 0.5989 | 0.3378 | -43.6% | -43.5% |
| 1080p → 640×640, B4 | 1.7839 | 0.7722 | -56.7% | -55.5% |
| 8 frames, reuse both views | 0.7323 | 0.3663 | -50.0% | -44.3% |
| 8 frames, wrap input each call | 0.6752 | 0.5293 | -21.6% | -23.5% |
| 8 frames, wrap both each call | 0.6266 | 0.6034 | -3.7% | -3.6% |
| CPU control, 1080p → 640×640 | 0.2470 | 0.2502 | +1.3% | +1.4% |
| CPU control, wrap only (ns) | 79.6355 | 80.0418 | +0.5% | +0.4% |

`BM_Resolution` reuses a single image and target. `BM_Batch` times the span
API and reports whole batches. All 24 paired resolution comparisons on Metal
improved. At 1080p → 640×640, process CPU time during Metal preprocessing
fell from 0.1944 to 0.0347 ms. The CPU implementation still had lower single
image latency for that case on this M4. A CPU-only recheck gave 0.2469 → 0.2496 ms
over six pairs (+1.1%). A test rebuild and rerun overlapped the first two
pairs. The four isolated pairs gave 0.2469 → 0.2478 ms (+0.3%).

`BM_MetalFrames/0`, `/1` and `/2` rotate eight 1080p inputs into a 640×640
target and include view construction when requested. All pixel storage is
allocated before timing. Rewrapping both input and output lost the mapping
benefit, with two faster and two slower pairs. Rewrapping the input alone
improved in all four pairs. The cache stores a Metal view of live host pages,
never a copy of the pixels. The CPU-only `BM_ImageLayout/0` control wraps
640×480 RGB with a 1,984-byte row pitch.

Three new Metal tests cover odd ratios and offset crops, changed pixels and
storage reallocation across shared views, and concurrent cropped reads. Each
passed 20 repetitions. A separate comparison against the old Metal code and
shader matched all 1,446 output buffers byte for byte, including padding,
and all source/destination regions and input sizes. It covered BGR, RGB, gray,
NV12 and NV21, planar and interleaved outputs, uint8 and FP32, the three
interpolation modes and the six resolution cases. CTest passed 220 cases,
including all 24 CPU/Metal → ORT CoreML batch pipeline smoke cases within
`bench_pipeline`. Thirteen platform-specific tests skipped. The NHWC check
used the local classifier adaptation described below. The postprocessing
benchmark was excluded. No other hardware was timed.

## 2026-12-30: faster CPU resize, fewer copies and simpler batch preprocessing

At odd integer shrink factors on both axes, each linear sample lands on a source
pixel center. For uint8 inputs the CPU now selects `INTER_NEAREST_EXACT` in this
case using the actual crop and resized region. Other linear ratios keep
`INTER_LINEAR`. Equal-size RGB/BGR swaps, byte-plane split/merge and same-size
fused crops avoid intermediate copies. For full-image, zero-mean interleaved FP32
output, `multiply` preserves the original rounding while removing two passes.
Batches write transforms once and share the copy-back loop after checking the
staged pitches. Direct copies reuse the layout already allocated by `scratch`.

Apple M4, macOS 27.3.1, Apple Clang 21, Release -O3, OpenCV 5.0.0, Google Benchmark
1.9.5. One caller, one OpenCV thread, no affinity. Before is `f51bb85`, after is
the integrated change. Three paired runs in AB, BA, AB order, ≥0.2 s warmup and
≥0.5 s measurement each. Median wall ms per call or whole batch, percentages from
unrounded times. Only preprocessing was timed. CPU unless marked Metal.

Resolution and batch cases use random host BGR uint8, linear letterbox to planar
RGB FP32, pad 114, std 255. Conversion cases use 810×1080 bus.jpg, std 255 for
FP32. Detection and OCR use the template configs. The OCR input is a crop of
ocr_document.png. The supplementary NV12 benchmark uses a seeded random host
frame with the same letterbox settings and checks all output values.

| Case | Before | After | Change |
| --- | ---: | ---: | ---: |
| 1920×1080 → 640×640 | 0.5736 | 0.2482 | -56.7% |
| 1920×1080 → 1280×1280 | 2.0303 | 2.0187 | -0.6% |
| 2560×1440 → 640×640 | 0.5729 | 0.5716 | -0.2% |
| 2560×1440 → 1280×1280 | 1.5572 | 1.5670 | +0.6% |
| 3840×2160 → 640×640 | 0.5782 | 0.5790 | +0.1% |
| 3840×2160 → 1280×1280 | 2.4978 | 1.1277 | -54.9% |
| 1080p → 640×640, B1 | 0.5714 | 0.2484 | -56.5% |
| 1080p → 640×640, B4 | 2.3709 | 1.0250 | -56.8% |
| RGB → BGR uint8 | 0.1238 | 0.0605 | -51.2% |
| RGB → planar RGB uint8 | 0.1591 | 0.1206 | -24.2% |
| RGB → planar BGR uint8 | 0.1632 | 0.1205 | -26.2% |
| BGR → 640×480 planar RGB FP32 | 0.7192 | 0.7185 | -0.1% |
| RGB → 640×480 interleaved BGR FP32 | 1.3547 | 1.2032 | -11.2% |
| 3840×2160 NV12 → 640×640 | 4.7833 | 3.8040 | -20.5% |
| YOLOv8n detect, bus.jpg → 640×480 | 0.4776 | 0.4753 | -0.5% |
| PP-OCRv6 tiny recognition, 241×50 crop → 320×48 | 0.0221 | 0.0221 | -0.3% |
| Metal, 1080p → 640×640 | 0.5541 | 0.5817 | +5.0% |
| Metal, 1080p → 640×640, B4 | 1.6749 | 1.6631 | -0.7% |

Both 3× cases saved over half the time. Other CPU resolution medians moved by
at most 0.6%. The batch result includes the resize gain and does not isolate
dispatch overhead. NV12 results matched the reference exactly, with substantial
timing variance across baseline runs (4.38–5.60 ms).

The Metal single-image median rose 5.0%, so a separate five-pair check repeated
the two Metal cases and added a four-thread CPU batch. Order was BA, AB, BA, AB,
BA with the same timing settings, 1080p → 640×640. The Metal single-image
case was slower in three of five pairs. The ranges overlap (0.5343–0.6097 ms
before and 0.5586–0.5913 ms after). See the same-host recheck above.

| Follow-up, ms | Before | After | Change |
| --- | ---: | ---: | ---: |
| CPU, B4, four OpenCV threads | 0.8734 | 0.4586 | -47.5% |
| Metal, single image | 0.5686 | 0.5869 | +3.2% |
| Metal, B4 | 1.6850 | 1.6563 | -1.7% |

Four new regression tests cover interpolation and crops, strided channel layouts,
full/ROI normalization, and staged batch fusion and fallback. 26 preprocessing
tests passed locally, including Metal. Ten CUDA, RGA and DVPP cases skipped.
All 128 CPU comparisons against the original operators matched byte for byte
and had identical transforms. All 1,088 OpenCV 5 sampling checks matched linear
resize. An additional 3,264 checks using the OpenCV 4.10 Python bindings verified
sampling for 1, 3 and 4 channels. The C++ project was built with OpenCV 5 only.

The pipeline smoke test ran all 24 CPU/Metal → ORT CoreML cases with 32 COCO
images (detect, segment, pose, classify at B1/B4/B8). A separate NHWC check
used a local GeneralClassify export with an input transpose because the original
NHWC fixture was unavailable. Both preprocessors predicted class 608 on bus.jpg.
Maximum difference across 1,000 scores was 4.10e-8 with ORT CPU and 0 with
ORT CoreML (ORT 1.31.0). No end-to-end speedup was measured.

## 2026-12-30: CPU preprocessing experiments before integration

Linear resize computed weights even when every sample landed on a source pixel.
The prototype used `INTER_NEAREST_EXACT` for odd integer shrink factors on both axes,
swapped RGB/BGR directly for equal sizes and split uint8 channels into destination planes.
It also tried a single `convertTo` for zero-mean interleaved float output with equal scales.

Apple M4, macOS 27.3.1, Apple Clang 21, Release -O3, OpenCV 5.0.0, one caller,
one OpenCV thread, no affinity. Google Benchmark 1.9.5, three rounds (AB, BA, AB),
at least 0.2 s warmup and 0.5 s measurement each, median wall ms per call or batch.
A is `f51bb85`, B is an isolated prototype. No inference. Resolution and batch cases
use BGR uint8 to planar RGB FP32 letterbox, pad 114 and std 255. Conversions use
810×1080 bus.jpg. The additional NV12 case used a temporary random-frame benchmark.

| Case | A | B | Change |
| --- | ---: | ---: | ---: |
| 1920×1080 → 640×640 | 0.5749 | 0.2505 | -56.4% |
| 2560×1440 → 640×640 (4× control) | 0.6057 | 0.6162 | +1.7% |
| 3840×2160 → 1280×1280 | 2.6140 | 1.0654 | -59.2% |
| 1920×1080 → 640×640, B4 | 2.5357 | 1.1140 | -56.1% |
| RGB → BGR uint8 | 0.1256 | 0.0618 | -50.8% |
| RGB → planar RGB uint8 | 0.1670 | 0.1299 | -22.2% |
| RGB → 640×480 interleaved BGR FP32, std 255 | 1.3692 | 0.7168 | -47.6% |
| 3840×2160 NV12 → 640×640 | 4.5839 | 3.9124 | -14.6% |

All 1,088 odd-factor sampling comparisons matched linear resize. The interleaved
`convertTo` experiment differed by up to 5.96e-8. A separate run using `multiply`
matched all 128 CPU buffer and transform comparisons. Its three-run medians under
the same conditions were as follows.

| Case | CPU ms |
| --- | ---: |
| 1920×1080 → 640×640 | 0.2547 |
| 2560×1440 → 640×640 | 0.5766 |
| 3840×2160 → 1280×1280 | 1.0311 |
| 1920×1080 → 640×640, B4 | 1.1100 |
| RGB → BGR uint8 | 0.0620 |
| RGB → planar RGB uint8 | 0.1329 |
| RGB → 640×480 interleaved BGR FP32, std 255 | 1.2397 |

22 preprocessing tests passed and 10 CUDA/RGA/DVPP tests skipped. NV12 timings
varied considerably and the 4× control ranges overlapped. An alternate NV12 path
through interleaved BGR changed some samples by about one uint8 level and was
discarded. A manual split-and-normalize loop saved about 2.5% in one 1080p → 640
trial and was also left out. Other platforms unmeasured.

## 2026-12-29: trim hot-path allocations in preprocessing, engines, C API and Python bindings

Several hot paths performed avoidable per-call allocations, redundant passes or extra copies:
- `ImagePreprocessor::process()` allocated `done` before taking the fused-batch branch,
  `process_fused()` pushed into unreserved vectors, and `scratch()` called `reshape()` on
  every frame even when format, size and data type were unchanged.
- `CpuImagePreprocessor::convert_normalize()` converted the whole image before overwriting
  the normalized ROI, and `normalize()` ran separate `cv::subtract` and `cv::multiply` passes
  on planar/gray float32 images instead of a single `convertTo`.
- `RknnEngine::inference()` unconditionally called `sync_to_device()` on `DmaBuffer` inputs
  instead of `device(stream)` (syncing only when `SyncedHead::AtCpu`).
- `NcnnEngine::inference()` wrapped every output with `Memory::wrap()` and `Memory::copy()`
  even when the destination was a same-stride CPU buffer suitable for direct `std::memcpy`.
- `source/capi/hrt.cpp` routed single-image `hrt_model_process()` through the batch path
  (allocating a `std::set` and two `Vector`s per call) and retained unused `HrtResult::value`
  copies for non-segment tasks; `bindings/python/hybridrt/_model.py` called `.astype(np.float32)`
  (copying already-`float32` stacked arrays) and copied temporary keypoint `offsets`.

**Measurement:** Apple M5 Pro, macOS 27.2.1, Apple Clang 21.0.0, Release (`build/release`),
OpenCV 4.10.0, one caller and OpenCV single-threaded, CPU affinity unavailable. Google Benchmark
`hybridrt_bench_preprocess`, 3 repetitions, >=0.5 s each after >=0.2 s warmup; median wall time
in ms. Baseline `5564d06` vs current working tree (non-interleaved).

| Case | Before | After | Change |
| --- | ---: | ---: | ---: |
| `BM_Batch/4/8` (`metal_host_source`, 1920x1080 → 640x640, B4) | 0.892 | 0.812 | -9.0% |
| `BM_Batch/8/8` (`metal_host_source`, 1920x1080 → 640x640, B8) | 1.67 | 1.48 | -11.4% |
| `BM_Convert/5` (`RGB_to_planar_RGB_f32_resize_normalize`) | 0.675 | 0.659 | -2.4% |
| `BM_Convert/6` (`RGB_to_planar_BGR_f32_resize_normalize`) | 0.674 | 0.674 | 0.0% |
| `BM_Convert/7` (`BGR_to_planar_RGB_f32_resize_normalize`) | 0.670 | 0.660 | -1.5% |
| `BM_Convert/8` (`RGB_to_BGR_f32_resize_normalize`) | 1.07 | 1.05 | -1.9% |
| `BM_Task/0` (`detect`, CPU) | 0.419 | 0.424 | +1.2% |
| `BM_Task/1` (`segment`, CPU) | 0.419 | 0.412 | -1.7% |
| `BM_Task/2` (`pose`, CPU) | 0.419 | 0.418 | -0.2% |
| `BM_Batch/4/0` (`cpu_1_thread`, 1920x1080 → 640x640, B4) | 2.19 | 2.22 | +1.4% |

**Validation / limits:** 65/65 targeted CTest cases (`ImagePreprocessorTest`, `HrtTest`,
`hybridrt_test_rust`, `ImageModelTest`, `OcrModelTest`) passed (10 CUDA/RGA/DVPP skipped), and
`python3 -m py_compile` passed. Host CPU time on `BM_Batch/4/8` and `BM_Batch/8/8` dropped
from 0.047 / 0.087 ms to 0.045 / 0.085 ms; part of the Metal wall-time gain may reflect
run-to-run GPU scheduling variation. `BM_Task` and `BM_Batch/4/0` take the already-fused CPU
path and stay within ~1% noise. `scratch()` staging reuse (CUDA/RGA/DVPP), `RknnEngine`
`DMA_BUF_IOCTL_SYNC` reduction (RK3588), `NcnnEngine` direct `memcpy`, C API single-image
allocations and Python binding copies were not timed locally; Linux, Windows, Python pytest and
non-ORT backends remain unverified.

## 2026-10-30: submit Metal preprocessing batches together

Each fused Metal sample previously submitted a command buffer and waited before the next sample.
Encode the batch into one command buffer, then wait once; each sample retains its own buffers and dispatch.

Mac mini Apple M4, 24 GB, macOS 27.2, Apple Clang 21, Release, OpenCV 5.0, Metal,
1920 x 1080 BGR host images to 640 x 640 planar RGB FP32 letterbox, one caller and OpenCV
single-threaded. Google Benchmark BM_Batch, 20 warmup calls plus >=0.2 s warmup, three
alternating runs per version, >=0.5 s each; median wall time in ms per batch. CPU affinity
was unavailable. Baseline 665d135, current working tree.

| Batch | Before | After | Change |
| --- | ---: | ---: | ---: |
| 1 | 0.608 | 0.687 | +12.9% |
| 4 | 2.572 | 1.385 | -46.1% |
| 8 | 5.629 | 2.613 | -53.6% |

Batch 1 measurements varied substantially (before 0.564–0.796 ms, after 0.600–0.687 ms),
so the difference is inconclusive. Batch 4 and 8 gain from fewer submissions and waits;
individual kernel dispatches and shared-memory traffic remain. Metal mixed-format batches
match single calls, and NV12/NV21 YOLOv8n detection with ORT CPU matches CPU preprocessing
for single, full and partial batches. Other platforms and backends were not measured.

## 2026-10-26: check CUDA linear interpolation first

The CUDA preprocessing kernel previously checked Cubic and Nearest before reaching
Linear. The branch order is now Linear, Nearest, Cubic, so the common Linear path
is checked first. Interpolation calculations are unchanged.

**Measurement / limits:** No before/after timing was collected; no speedup is claimed.
The local macOS environment has no CUDA compiler or device, so CUDA build, runtime
correctness and performance remain unverified. Formatting and diff checks passed.

## 2026-10-25: read batch outputs without per-sample view allocations

Batch decoding previously created Memory/Buffer views and copied shape/stride metadata for
every sample and output. Decoders now receive the sample index and address the host output
in place; float access and INT8 scratch conversion operate on that sample. The result vector
is resized and its elements cleared instead of assigning copies of an empty result. Sample
decoding remains serial, and nested mask buffers are still cleared and rebuilt.

**Measurement:** Ryzen 5 5600X, WSL2 Ubuntu 24.04.3, GCC 13.3.0 Release -O3, OpenCV 4.6.0,
ONNX Runtime 1.31.0 CPU. All 26 template groups, native B1/B4/B8 FP32 outputs, the same
bus/airport/OCR inputs and thresholds as `benchmark.md`; one caller, OpenCV and ORT
intra/inter-op threads 1, no affinity. Google Benchmark wall time, median of 3 repetitions
>=0.5 s after >=0.2 s warm-up. Loading, input preparation and inference are untimed.
Before is the preceding same-day view-based run; revisions were not interleaved. Three groups
(YoloV8Detect, YoloV5Rotated, Yolo26Keypoint) were repeated after their initial regressions;
the complete-row recheck supplies all three final batch values, without selecting minima.
Whole-batch ms, before → after:

| Postprocessor | B1 | B4 | B8 |
| --- | ---: | ---: | ---: |
| YoloV8Detect | 0.08627 → 0.08651 | 0.3395 → 0.5376 | 0.9383 → 0.8593 |
| E2EDetect | 0.0006546 → 0.0006106 | 0.003436 → 0.002441 | 0.006499 → 0.004816 |
| GeneralDetect | 0.04245 → 0.03729 | 0.169 → 0.1422 | 0.6691 → 0.4661 |
| YoloV5Rotated † | 0.03412 → 0.04678 | 0.1312 → 0.21 | 0.2655 → 0.3774 |
| GeneralClassify | 5.511e-05 → 6.287e-05 | 0.0007944 → 0.0002516 | 0.001587 → 0.0007444 |
| Embedding | 4.599e-05 → 6.274e-05 | 0.0007449 → 0.0002539 | 0.0015 → 0.000683 |
| Yolo26Keypoint | 0.006712 → 0.007591 | 0.0289 → 0.03092 | 0.05861 → 0.06243 |
| GeneralKeypoint | 0.006109 → 0.005668 | 0.0255 → 0.02198 | 0.05336 → 0.04524 |
| GeneralYoloSegment | 0.3358 → 0.389 | 1.645 → 1.895 | 4.659 → 4.26 |
| SemanticSegment | 0.3928 → 0.3619 | 3.109 → 2.973 | 7.762 → 7.952 |

**Validation / limits:** All 113 related postprocessing tests passed. All 78 measured cases
have FP32 outputs and the same decoded object counts as before. `†` is the user QAT OBB
model with zero objects on airport.jpg: filtering only. GeneralKeypoint B4/B8 decode 4/8
objects; their whole-batch times fall by 13.8%/15.2%. Classification, embedding and E2E
wrappers benefit, while some raw-head cases regress. Large-mask allocation/writes and the
batch working set remain costs; this change does not make every batch faster. Small changes
cannot be separated from run-to-run effects here; raw-head rechecks also showed between-run
variation. RKNN and other platforms were not remeasured.
Local before/after data: `postprocess_fp32_onnx_before_direct_batch.json` and
`postprocess_fp32_after_direct_batch.json` under `assets/test/benchmark_results/`.

## 2026-10-25: decode INT8 outputs as integers and replace the semantic model

On RK3588 several INT8 postprocessors were slower than the FP16 run of the same model. Running
each INT8 output a second time after dequantizing it to float32 (same values, float path)
located the cost in the code path, not the data or memory. Candidate decoding called
`HeadGridView::at()` per element: DFL softmax, YOLOv5 class/box sigmoids and keypoint
visibility dequantized and called `exp` for every value. OCR DB, CTC and SimCC dequantized
whole outputs first; `std::max_element` on int8 runs one value at a time. The LR-ASPP semantic
model upsampled 21 class maps to 512 x 512 in the graph, and its masks were built by a
warpAffine plus one compare per class at source resolution.

- `QuantTables` holds, per INT8 head, the sigmoid of all 256 values, exp(-scale * d) for the
  DFL softmax, and per-class integer score bounds; it is rebuilt only when scale or zero
  point change. YOLOv8/YOLO26 filter class scores as integers and rank NMS by logit; only kept
  boxes take the sigmoid. Single-output heads compare INT8 scores against an exact strict
  integer bound.
- OCR DB binarizes and checks the map as integers and scores boxes by the INT8 mean; CTC and
  SimCC take a vectorized INT8 maximum, then its first position. The DB binarization loop
  itself did not vectorize for float or int8 maps (`&&` in its range check, int32 bounds):
  0.434 of 0.64 ms on the 5600X. Bitwise checks and int8-typed bounds vectorize it.
- `yolo26n_semantic` (YOLO26n-sem, 19 x 80 x 80 logits) replaces `lraspp_voc_segment`. Masks
  are written from per-axis nearest tables in one pass of row runs instead of
  warpAffine + per-class compares; 283 of 874,800 bus.jpg pixels differ from warpAffine
  nearest, all at exact half-pixel rounding.

**Measurement:** RK3588 A76 cores 4-7, cross-built GCC 12.2.1 Release, OpenCV 4.6.0 one thread,
librknnrt 2.3.2, template algos and test images of `assets/benchmark.md`, inputs resized on the
build host. `hybridrt_bench_postprocess` via `run_rknn_postprocess.py`, Google Benchmark wall
time, three repetitions >=0.5 s after >=0.2 s warm-up, median ms. Before is the previous INT8 B1
table measured the same way; the board service stayed running this time.

| Postprocessor | INT8 B1 before | INT8 B1 after | FP16 B1 after |
| --- | ---: | ---: | ---: |
| YoloV8Detect | 0.146 | 0.1239 | 0.3652 |
| Yolo26Detect | 0.114 | 0.1156 | 0.3152 |
| YoloV5Detect | 0.08607 | 0.04357 | 0.07864 |
| YoloV8Rotated | 0.4901 | 0.4283 | 0.6044 |
| Yolo26Rotated | 0.3463 | 0.3487 | 0.4315 |
| YoloV8Keypoint | 0.02534 | 0.01344 | 0.02257 |
| Yolo26Keypoint | 0.02057 | 0.01396 | 0.01788 |
| GeneralKeypoint (simcc) | 0.01993 | 0.00542 | 0.01914 |
| YoloV8Segment | 0.6855 | 0.6709 | 0.9454 |
| Yolo26Segment | 0.8849 | 0.8964 | 1.268 |
| Ocr detection | 1.697 | 0.7688 | 0.7009 |
| Ocr recognition | 0.2935 (in-place path, scalar argmax) | 0.01659 | 0.2434 |
| SemanticSegment | 13.75 (LR-ASPP) | 0.8881 | 1.058 |

Attribution on the board with a one-off harness (5 x 0.5 s, median, core 4): before the change,
INT8 vs the same INT8 data as float32 was 0.0880 vs 0.0764 ms for YoloV5Detect, 0.0259 vs 0.0230
for YoloV8Keypoint, 0.0202 vs 0.0148 for SimCC and 1.578 vs 1.450 for OCR DB. YOLO26n-sem took
9.54 ms FP16 / 8.83 ms INT8 with the previous mask code, against 29.8 / 10.9 for LR-ASPP.

OCR DB on FP32 maps, 5600X (same method, no affinity): 0.6162 -> 0.2974 ms. The INT8 OCR DB map
decodes 38 boxes against 37 for FP16 and costs more downstream; on the same INT8 data the INT8
path takes 0.777 ms and its float32 copy 0.872 ms.

**Validation / limits:** Unit tests cover INT8 DFL/threshold heads, OCR DB/CTC and SimCC. Other
rows of the 5600X FP32 table stayed within 8% of the previous run, about its run-to-run noise. Fused-output INT8 models (`General*`, `E2E*`) still decode no objects; their
times measure filtering only. Raw results are local in `rknn_postprocess_matrix.json` and
`int8_lut_postprocess_5600x.json`.

## 2026-10-25: tighten INT8 score filtering bounds

A floor-rounded quantized threshold admitted the zero-point bin for small positive score
thresholds. SIMD block filtering then entered the scalar loop for almost every zero-confidence
anchor. Compute the first representable INT8 value meeting the threshold, correcting against
the same float dequantization as decoding; final score predicates are unchanged.

**Measurement:** RK3588 A76 cores 4-7, cross-built GCC 12.2.1 Release, OpenCV 4.6.0 one thread,
librknnrt 2.3.2, 640 x 640 batch-1 INT8 YOLOv8n exports, bus.jpg. Google Benchmark wall time,
three repetitions >=0.5 s after >=0.2 s warm-up, median ms; service stopped, frequency scaling enabled.

| Postprocessor | Before | After |
| --- | ---: | ---: |
| GeneralDetect | 2.13893 | 0.06869 |
| GeneralYoloPose | 0.02660 | 0.000868 |

**Validation / limits:** All 256 INT8 values were compared with scalar score predicates at 9,216
threshold/scale/zero-point combinations, including adjacent float rounding boundaries; x86 and
AArch64 passed. The measured detection/segment/pose models decode zero objects: their fused
coordinate/confidence output has scale around 2.57 (pose 3.16), losing confidence precision during
model quantization. The speedup fixes redundant filtering, not model accuracy; these figures do
not compare equivalent detections with FP32 models. Raw results remain local in
`standard640_postprocess_rk3588.json` and `standard640_postprocess_rk3588_tight_bound_b1.json`.
Further testing uses the 5600X; RK measurements above are retained only as this optimization record.

## 2026-10-24: recognize all OCR lines of an image in one call

OCR recognition ran once per detected line. Collecting all line regions in one ImageModel call lets a native batch-8 recognizer process eight lines per inference; tall lines still rotate on the host.

**Measurement:** WSL2, Ryzen 5 5600X / RTX 3060, TensorRT 10.14.1 FP32 noTF32, CUDA preprocessing. hrt-ocr: 20 copies of ocr_document.png, 37 lines each, three runs. ORT CPU: pipeline BM_Ocr, one OpenCV thread, CPUs 2-5, median of 3 repetitions >=0.5 s.

| Recognizer | TensorRT, ms per image | ORT CPU, ms per image |
| --- | ---: | ---: |
| `ppocrv6_tiny_rec` (batch 1) | 52.9 / 56.2 / 50.2 | 228 |
| `ppocrv6_tiny_rec_batch8` | 24.7 / 24.8 / 25.3 | 219 |

**Validation / limits:** All 740 TensorRT lines retain their text, scores within 1e-4. CPU gain is within noise; only the tiny recognizer has a batch fixture. RKNN and Windows were not measured.

## 2026-10-24: decode instance masks on OpenCV's threads

Per-object mask decoding serialized the expensive prototype sampling. MaskBatch queues retained objects and decodes independent stripes with reusable per-thread scratch.

**Measurement:** WSL2 Ryzen 5 5600X, GCC 13 Release, OpenCV 4.6.0, ORT outputs of bus.jpg. postprocess BM_Type, CPUs 2-5; baseline a30868b, alternating 3 rounds x 3 repetitions >=0.5 s; median ms.

| Postprocessor | Before, 1 / 4 threads | After, 1 / 4 threads |
| --- | ---: | ---: |
| GeneralYoloSegment | 0.267 / 0.264 | 0.267 / 0.209 |
| YoloV8Segment (raw heads) | 0.316 / 0.315 | 0.307 / 0.248 |
| Yolo26Segment (raw heads) | 0.395 / 0.401 | 0.370 / 0.324 |
| E2ESegment | 0.278 / 0.279 | 0.277 / 0.179 |

**Validation / limits:** Masks match with one and four OpenCV threads. Only about five objects survive on bus.jpg, limiting scaling; NMS and score scans remain serial. RK3588 was not measured.

## 2026-10-24: launch a fused CUDA batch at once

Per-sample staging alternated uploads and kernel launches. Stage each sample separately, then launch descriptors together, up to 16 samples per CUDA kernel.

**Measurement:** WSL2 Ryzen 5 5600X / RTX 3060, CUDA 13.0, batch of four 1920x1080 frames to 640x640 RGB float32. preprocess BM_Batch, CPUs 2-5; baseline 1b7d231; alternating 5 rounds x 3 repetitions >=0.5 s, median ms/batch.

| Case | Before | After | Change |
| --- | ---: | ---: | ---: |
| NV12 host frames | 1.338 | 1.126 | -16% |
| BGR host frames | 2.292 | 2.097 | -9% |
| BGR device frames | 0.158 | 0.150 | -5% |
| NV12 device frames | 0.154 | 0.148 | -4% |
| Batch 1, all four modes | | | within 1% |

**Validation / limits:** CudaBatchMatchesSingleCalls checks 20 mixed host/device BGR/NV12 samples across two launches. Host uploads still dominate. RKNN, Ascend, Metal and Windows were not measured.

## 2026-10-24: convert NV12 and NV21 in the fused CUDA kernel and drop NPP

NV12/NV21 still used staged NPP conversion. The fused kernel now converts sampled YUV taps with OpenCV BT.601 fixed-point arithmetic; NPP operators and linkage were removed.

**Measurement:** Same WSL2 RTX 3060 environment, CUDA 13.0; distinct 1920x1080 frames to 640x640 RGB float32, CPUs 2-5. Baseline b88a223, alternating 3 rounds x 3 repetitions >=0.5 s; median ms/frame.

| Case | Before | After | Change |
| --- | ---: | ---: | ---: |
| NV12 device frames, batch 4 | 0.321 | 0.040 | -87% |
| NV12 device frames, batch 1 | 0.350 | 0.076 | -78% |
| NV12 host frames, batch 4 | 0.575 | 0.343 | -40% |
| NV12 host frames, batch 1 | 0.620 | 0.364 | -41% |
| BGR host frames, batch 4 | 0.596 | 0.588 | noise |
| BGR device frames, batch 4 | 0.041 | 0.040 | noise |

**Validation / limits:** CPU comparison: differences <=1 uint8 step, >99.8% identical. Unsupported formats kept CPU fallback in this version. Later CUDA changes may supersede those format limits.

## 2026-10-24: replace staged NPP preprocessing with one fused CUDA kernel

About ten NPP launches repeatedly traversed the output. One CUDA kernel combines sampling, padding, channel order and affine normalization; descriptors are passed by value, up to 16 per launch.

**Measurement:** WSL2 Ryzen 5 5600X / RTX 3060, GCC 13 Release, CUDA 13.0. preprocess BM_CudaResolution, CPU 4; baseline aa3f2d9; alternating 5 rounds x 3 repetitions >=0.5 s after 0.2 s warm-up. Linear letterbox, pad 114, planar RGB float32, std 255; median ms.

| Case | Before | After | Change |
| --- | ---: | ---: | ---: |
| 1920 x 1080 to 640 x 640, device source | 0.226 | 0.076 | -66% |
| 1920 x 1080 to 1280 x 1280, device source | 0.643 | 0.151 | -77% |
| 3840 x 2160 to 640 x 640, device source | 0.234 | 0.086 | -63% |
| 1920 x 1080 to 640 x 640, host source | 0.758 | 0.597 | -21% |
| 1920 x 1080 to 1280 x 1280, host source | 1.171 | 0.673 | -43% |
| 3840 x 2160 to 640 x 640, host source | 2.258 | 2.059 | -9% |
| 3840 x 2160 crop to 224 x 224, host source | 0.418 | 0.344 | -18% |
| 1920 x 1080 upload only | 0.538 | 0.527 | noise |

**Validation / limits:** 97x61 random inputs cover formats, crops, resize and normalize modes: 99.87% of 18.8M values identical, all within one uint8 step. Pageable upload dominates host cases; later entries address NV12 and batched launches.

## 2026-10-24: fuse CPU letterbox padding, conversion and normalization

CPU letterbox filled and converted padding twice. Resize into an ROI-sized uint8 scratch, convert only that region, and fill final float padding strips; reuse scratch allocations.

**Measurement:** WSL2 Ryzen 5 5600X, GCC 13 Release, OpenCV 4.6.0, one OpenCV thread, CPU 4. preprocess BM_Task/0 and BM_Resolution; baseline 885505a, alternating 5 rounds x 3 repetitions >=0.5 s after 0.2 s warm-up. Linear letterbox, pad 114, RGB float32, std 255; median ms (round range).

| Case | Before, ms | After, ms | Change |
| --- | ---: | ---: | ---: |
| `BM_Task/0` detect, 810 x 1080 to 640 x 480 | 0.478 (0.454-0.509) | 0.445 (0.441-0.489) | -6.8% |
| 1920 x 1080 to 640 x 360 (no padding) | 0.531 (0.519-0.623) | 0.546 (0.531-0.601) | +2.9% |
| 1920 x 1080 to 640 x 640 | 0.667 (0.647-0.715) | 0.631 (0.576-0.712) | -5.3% |
| 1920 x 1080 to 960 x 960 | 1.187 (1.103-1.316) | 0.951 (0.904-1.016) | -19.9% |
| 3840 x 2160 to 640 x 360 (no padding) | 0.583 (0.556-0.597) | 0.578 (0.545-0.640) | -0.9% |

**Validation / limits:** Byte-value and pipeline tests pass. No-padding cases overlap run-to-run noise. Resize dominates; non-BGR/RGB format pairs and other devices were not measured.

## 2026-10-23: avoid resetting image layouts and rechecking unchanged explicit strides

Image construction temporarily reset an already final layout; explicit-stride resize revalidated unchanged metadata. Preserve final layouts and reuse checked strides while the allocation fits.

**Measurement:** Apple M5 Pro, macOS Release, one caller/OpenCV thread. preprocess BM_ImageLayout, synthetic 640x480 RGB uint8, pitch 1984; baseline 233982d, alternating 3 rounds x 3 repetitions >=0.2 s, median of round medians.

| Case | Before | After |
| --- | ---: | ---: |
| `BM_ImageLayout/0`: wrap padded image, including initialization | 240.24 ns | 174.15 ns |
| `BM_ImageLayout/1`: resize with the same explicit stride | 29.14 ns | 4.23 ns |
| `BM_ImageLayout/2`: reshape with a default stride | 47.27 ns | 47.17 ns |

**Validation / limits:** BM_Convert/0 separately measured 0.03754 -> 0.03637 ms, with overlapping round ranges (before 0.03663-0.03807, after 0.03229-0.03754); no general throughput gain claimed. Default-stride work remains; CUDA/RGA/Ascend hardware unmeasured.

## 2026-10-22: skip score blocks below the threshold and argmax semantic maps in pixel blocks

Decoded score rows branched on every anchor; semantic argmax repeatedly wrote maxima and labels. Skip 16-score blocks below threshold and keep blocked argmax state in NEON/SSE2 registers, with scalar tails.

**Measurement:** Apple M5 Pro, macOS Release, ORT 1.31.0 CPU. postprocess BM_Type, alternating 3 rounds x 3 repetitions >=0.3 s; median of rounds. Other template algos stayed within +/-1 us.

| Type (algo) | Before | After |
| --- | ---: | ---: |
| `GeneralDetect` (`yolov8n_detect`) | 0.159 ms | 0.024 ms |
| `GeneralRotated` (`yolov8n_obb`) | 0.138 ms | 0.074 ms |
| `GeneralYoloSegment` (`yolov8n_segment`) | 0.218 ms | 0.116 ms |
| `GeneralYoloPose` (`yolov8n_pose`) | 0.002 ms | 0.001 ms |
| `SemanticSegment` (`lraspp_voc_segment`) | 2.84 ms | 1.63 ms |

**Validation / limits:** hrt-validate JSON is byte-identical for five affected model types. Standalone semantic argmax: 1.73 -> 0.75 ms blocked scalar -> 0.59 ms NEON. SSE2 correctness checked under Rosetta, not timed; RK3588 unmeasured. Warp/mask construction and OCR remain bottlenecks.

## 2026-10-22: vector int8 dequantization in dequantize_buffer

Whole-output int8 conversion depended on compiler vectorization and repeated row checks. Convert 16 values with NEON tbl/scvtf or SSE2 unpack/shifts, then scalar tails; preserve subtraction/multiplication order.

**Measurement:** Apple M5 Pro, macOS Release Apple clang, one thread. Ad-hoc dequantize_buffer driver, random int8, 15 rounds; baseline/vector/scalar builds interleaved across 3 rounds, medians within 1%.

| Output (int8 to float32) | Before | After | After, scalar loop |
| --- | ---: | ---: | ---: |
| 1 x 1000 (classify) | 0.059 us | 0.059 us | 0.059 us |
| 1 x 40 x 6625 (OCR recognition) | 15.6 us | 15.5 us | 15.6 us |
| 1 x 21 x 512 x 512 (semantic segment) | 325 us | 323 us | 324 us |
| 1 x 40 x 6625, rows padded to 6640 bytes | 18.2 us | 15.6 us | 18.2 us |

**Validation / limits:** Bit-identical to scalar dequantization; contiguous data already vectorizes, so gains are on padded rows. SSE2 checked under Rosetta only. RK3588, native x86 hardware and 32-bit ARM unmeasured.

## 2026-10-20: accumulate mask prototypes in place over the box region

Whole int8 prototypes were dequantized even when few boxes survived. Accumulate coefficient-weighted prototypes only over each box ROI, folding scale/zero point into coefficients; fix NHWC access.

**Measurement:** Apple M5 Pro, macOS Release, ORT 1.31.0 CPU, one OpenCV thread. postprocess BM_Type, alternating 3 rounds x 3 repetitions >=0.3 s, median of rounds.

| Type (algo) | Before | After |
| --- | ---: | ---: |
| `E2ESegment` (`yolo26n_e2e_segment`) | 0.1603 ms | 0.1238 ms |

**Validation / limits:** Four bus.jpg masks are byte-identical; other available algos stayed within +/-0.5%. Int8 models and RK3588 were not timed; NHWC remains strided. Other segmentation fixtures were missing.

## 2026-10-20: read end-to-end rows lazily instead of dequantizing whole outputs

End-to-end decoders copied entire int8/strided outputs before filtering. Read only labels/scores and passing rows through HeadGrid; remove temporary packed buffers and retain scratch only for whole-output consumers.

**Measurement:** Apple M5 Pro, macOS Release, ORT 1.31.0 CPU, one OpenCV thread. postprocess BM_Type, alternating 3 rounds x 3 repetitions >=0.3 s; median of rounds. Available fixtures were float32.

| Type (algo) | Before | After |
| --- | ---: | ---: |
| `E2ESegment` (`yolo26n_e2e_segment`) | 0.1632 ms | 0.1630 ms |
| `GeneralDetect` (`yolov8n_detect`) | 0.1586 ms | 0.1605 ms |
| `GeneralRotated` (`yolov8n_obb`) | 0.1403 ms | 0.1405 ms |
| `GeneralYoloPose` (`yolov8n_pose`) | 0.0025 ms | 0.0025 ms |
| `GeneralClassify` (`yolov8n_classify`) | 0.00006 ms | 0.00006 ms |
| `Ocr` (`ppocrv6_tiny_det`) | 0.3462 ms | 0.3437 ms |

**Validation / limits:** Float32 remains zero-copy and timings are within noise. Int8 end-to-end gains were not measured; several E2E/DETR/RTMO fixtures were missing. Direct classify-result writes were rejected after a 0.056 -> 0.085 us regression.

## 2026-10-20: single-channel cell scans for YOLOv5 objectness and one-class heads

A runtime element-type check slowed YOLOv5 objectness scans. Scan a typed score plane against the raw threshold, then decode passing cells; one-class YOLOv8/26 heads reuse this path.

**Measurement:** Apple M4, macOS Release, ORT 1.31.0 CPU, one OpenCV thread. postprocess BM_Type, alternating 3 rounds x 3 repetitions >=0.3 s; median of rounds.

| Type (algo) | Before (template `HeadGrid`) | After |
| --- | ---: | ---: |
| `YoloV5Detect` (`yolov5_detect`) | 0.0241 ms | 0.0166 ms |
| `YoloV5Rotated` (`yolov5_rotated`) | 0.0647 ms | 0.0335 ms |
| `YoloV8Keypoint` (`yolov8n_face`) | 0.0058 ms | 0.0050 ms |
| `Yolo26Keypoint` (`yolo26n_pose_raw`) | 0.0052 ms | 0.0045 ms |

**Validation / limits:** All 24 image algos and both OCR recognizers keep identical outputs; other types stayed within +/-2.5%. End-to-end models were float32; int8 unit-tested, RK3588 not retimed.

## 2026-10-20: restore non-fused device preprocessing stages

Missing fused support incorrectly forced complete CPU fallback. Check whether every required independent operator is supported before falling back; run existing device stages when possible.

**Measurement:** Xeon Gold 6462C / RTX 4090 GPU 1, Linux Release, driver 550.54.14, CUDA 12.4.131, OpenCV 4.5.4. preprocess BM_CudaResolution: one caller, 20 warm-ups +0.2 s, 3 repetitions >=0.5 s, wall median ms. Synthetic BGR, linear letterbox, pad 114, RGB float32/std 255, CUDA output; host includes upload, all calls synchronize.

| Source -> target | Input location | Before (CPU fallback) | After (NPP stages) |
| --- | --- | ---: | ---: |
| 1920 x 1080 -> 640 x 640 | Host | 1.920 | 0.382 |
| 1920 x 1080 -> 640 x 640 | CUDA | 1.554 | 0.045 |
| 1920 x 1080 -> 1280 x 1280 | Host | 5.453 | 0.445 |
| 1920 x 1080 -> 1280 x 1280 | CUDA | 4.750 | 0.106 |
| 3840 x 2160 -> 640 x 640 | Host | 4.477 | 1.278 |
| 3840 x 2160 -> 640 x 640 | CUDA | 2.609 | 0.046 |
| 3840 x 2160 -> 1280 x 1280 | Host | 8.874 | 1.334 |
| 3840 x 2160 -> 1280 x 1280 | CUDA | 6.581 | 0.106 |

**Validation / limits:** Operator-count and fallback tests pass; CUDA scratch-lifetime regression passed 20 runs, followed by Linux/macOS full CTest. NPP was still multi-stage in this version; later entries replace it. RKNN/RGA and DVPP hardware were not revalidated.

## 2026-10-19: OCR line regions on the source device

OCR cropped every line on the host. Recognize directly from source-image regions; only tall lines need a host conversion and counterclockwise rotation into reused storage.

**Measurement:** RTX 4090 GPU 1, CUDA 12.4, TensorRT 10.16.1.11 FP16, CUDA preprocessing, tiny det+rec. 300 calls after 6 warm-ups, mean of 4 interleaved rounds; 896x528 document (8 lines, one tall) and rotated page (12 tall lines), host/CUDA sources.

| Case | Before | After |
| --- | --- | --- |
| Document, host input | 6.544 ms | 6.544 ms |
| Document, CUDA input | 6.646 ms | 6.573 ms |
| Turned document, host input | 8.630 ms | 8.669 ms |
| Turned document, CUDA input | 8.794 ms | 8.793 ms |

**Validation / limits:** Texts/boxes match except one noise-box score 0.2729 -> 0.2871, consistent with crop-border sampling differences. ORT CPU JSON is byte-identical. Tall lines retain host rotation; later entry batches recognition.

## 2026-10-18: OCR CTC decoding

CTC scanned every class twice per step. One maximum pass plus validation of its probability removes the redundant scan while retaining text and scores.

**Measurement:** Apple M5 Pro, macOS, ORT 1.31.0 CPU/CoreML MLProgram, one OpenCV thread, 3-repetition median. postprocess/pipeline BM_Ocr on 896x528 ocr_document.png (37 lines); one-line crop 241x50 into 320x48.

| Case | Before | After |
| --- | --- | --- |
| CTC postprocess, tiny recognizer, one 241 x 50 line | 0.311 ms | 0.121 ms |
| `OcrModel`, tiny det + tiny rec, ORT CPU | 63.4 ms | 54.9 ms |
| `OcrModel`, tiny det + small rec, ORT CPU | 179 ms | 157 ms |
| `OcrModel`, tiny det + tiny rec, ORT CoreML | not measured | 37.9 ms |
| `OcrModel`, tiny det + small rec, ORT CoreML | not measured | 74.6 ms |

**Validation / limits:** hrt-model-bench engine means: tiny det 11.7 ms CPU / 2.3 CoreML; tiny rec 0.92 / 0.76; small rec 3.5 / 1.3. Recognition still dominated; later entry adds static batching. Long lines remain compressed to width 320.

## 2026-10-17: candidate scans of detection heads

Raw heads and decoded outputs traversed class planes per anchor. Sequential raw-score prefilters visit only passing cells; read decoded rows in place and retain reusable candidate storage.

**Measurement:** Rock5B+ RK3588, librknnrt 2.3.2, CPU 4: 50 warm-ups, best of 3 rounds x300 calls on RKNN outputs. x86 Ryzen 5 5600X, ORT 1.31.0 CPU, pinned postprocess benchmark, 3-repetition median.

| Case | Before | After |
| --- | --- | --- |
| RK3588 `YoloV8Detect`, YOLOv8n raw heads, 80 classes, int8 | 1.078 ms | 0.145 ms |
| RK3588 `YoloV8Detect`, YOLO26n raw heads, 80 classes, int8 | 1.031 ms | 0.112 ms |
| RK3588 `YoloV8Detect`, 2 classes, 1280 input, int8 | 0.415 ms | 0.091 ms |
| RK3588 `YoloV8Rotated`, YOLOv8n-obb raw heads, 15 classes, int8 | 1.003 ms | 0.490 ms |
| RK3588 `YoloV8Keypoint`, YOLOv8n-pose raw heads, int8 | 0.070 ms | 0.044 ms |
| RK3588 `GeneralDetect`, YOLOv8n, fp16 | 0.771 ms | 0.456 ms |
| RK3588 `GeneralRotated`, YOLOv8n-obb, fp16 | 0.457 ms | 0.413 ms |
| RK3588 `GeneralYoloPose`, YOLOv8n-pose, fp16 | 0.051 ms | 0.008 ms |
| RK3588 `GeneralYoloSegment`, YOLOv8n-seg, fp16 | 1.244 ms | 1.257 ms (masks dominate) |
| x86 `GeneralDetect` (yolov8n) | 0.400 ms | 0.225 ms |
| x86 `GeneralYoloSegment` (yolov8n-seg) | 0.661 ms | 0.551 ms |
| x86 `GeneralYoloPose` (yolov8n-pose) | 0.021 ms | 0.004 ms |
| x86 `GeneralRotated` (yolov8n-obb) | 0.223 ms | 0.207 ms |

**Validation / limits:** ORT boxes/scores/keypoints/angles/masks match; int8 vs dequantized results differ by <=6e-5. RK A55 was ~3.5x slower than A76, so affinity matters. Rotated NMS and NPU-output copies (~0.07 ms/MB) remain.

## 2026-10-17: segmentation postprocessing

Semantic argmax read distant planes per pixel; instance masks made repeated full-resolution passes. Use channel-major argmax, per-class candidate scans and separable ROI mask sampling.

**Measurement:** Rock5B+ RK3588/librknnrt 2.3.2, one thread, FP16 models, bus.jpg; mean of 100 calls after 10 warm-ups, public stage API and temporary decoder timers. Desktop Ryzen 5 5600X, ORT 1.31.0 CPU, postprocess BM_Task/1.

| Case | Before | After |
| --- | --- | --- |
| RK3588 `GeneralYoloSegment` postprocess (yolov8n-seg, 640 x 480) | 11.4 ms | 1.2 ms |
| RK3588 `GeneralYoloSegment` `process_sync` | 59.8 ms | 49 ms |
| RK3588 `SemanticSegment` postprocess (LRASPP, 512 x 512, 21 classes) | 54 to 57 ms | 8.7 ms |
| RK3588 `SemanticSegment` `process_sync` | 117 ms | 70.5 ms |
| x86 `GeneralYoloSegment` postprocess (yolov8n-seg) | 2.72 ms | 0.67 ms |

**Validation / limits:** Mask IoU vs previous warpAffine path >=0.991; old sampling quantized coordinates to 1/32 pixel. Semantic per-class masks still cost ~3 ms; other decoded scans were addressed in the next entry.

## 2026-10-14: stage only the source ROI for host images (8f015c5)

Device preprocessing uploaded full host frames for small crops. Stage the interleaved source ROI plus a two-pixel interpolation margin.

**Measurement:** RTX 4090, preprocess BM_CudaResolution host_crop: 480x960 crop from 3840x2160 into 224x224, 3 interleaved runs; 1.25-1.35 -> 0.39-0.40 ms.

**Validation / limits:** YUV, planar and device sources still stage whole in this version; repetition duration and thread settings were not preserved.

## 2026-10-14: preprocess Metal images in place on unified memory (bee3191)

Metal copied unified-memory images through staging buffers. Wrap source/target pages as no-copy Metal buffers with image offsets (~3 us/image).

**Measurement:** Apple M4, preprocess BM_Resolution, wall/process-CPU ms: 4K->1280x1280 1.83/1.14 -> 1.32/0.60; 1080p->640x640 0.61/0.30 -> 0.51/0.20.

**Validation / limits:** Repetition counts and statistic were not preserved; results apply to shared-memory Metal paths.

## 2026-10-13: fuse CPU tensor conversion and normalization (26e8d66)

CPU tensor conversion and normalization traversed float output separately. Fuse uint8 RGB/BGR conversion and per-channel affine normalization.

**Measurement:** Apple M5 Pro, one OpenCV thread: 1080p->640x640 1.06 -> 0.566 ms; 4K->1280x1280 4.38 -> 2.28 ms.

**Validation / limits:** Repetition counts and statistic were not preserved; later CPU letterbox work removes redundant padding conversion.

## 2026-10-12: copy TensorRT host IO through pinned memory (e3455d5)

Pageable TensorRT IO reduced copy bandwidth and per-frame staging allocation added overhead. Use pinned host IO and reusable device staging buffers.

**Measurement:** RTX 4090, YOLOv8n FP16 TensorRT, pipeline_bench median of 3 rounds: CUDA-preprocessed single call 1.51 -> 1.24 ms; 3/2/3 pools with 8 callers 6.33 -> 5.03 ms.

**Validation / limits:** Exact image size, repetition duration and software versions were not preserved in this entry.
