#pragma once

#include <apriltag.h>

#include <memory>

#define APRILTAG_MTL_API __attribute__((visibility("default")))

namespace apriltag_mtl {

struct DetectionsDeleter {
  void operator()(zarray_t* detections) const { apriltag_detections_destroy(detections); }
};

// An array of apriltag_detection_t*, as apriltag_detector_detect() returns.
using Detections = std::unique_ptr<zarray_t, DetectionsDeleter>;

// An AprilTag detector that runs on the GPU. It follows AprilTag's method and
// reports detections in AprilTag's own type, so they can go straight to
// estimate_tag_pose(), but shares no code path with apriltag_detector_t: the
// two find the same tags with corners that differ by a fraction of a pixel.
//
// A detector serves one thread at a time. Detectors do not share state, so
// each camera can have its own.
//
// Throws std::invalid_argument for a frame size or family that it cannot take
// and std::runtime_error if Metal fails.
class APRILTAG_MTL_API Detector {
 public:
  // Frames are `width` x `height`. Quads are found at 1/decimate resolution
  // and their edges then refined at full resolution.
  Detector(int width, int height, int decimate = 2);
  Detector(Detector&&) noexcept;
  Detector& operator=(Detector&&) noexcept;
  ~Detector();

  // Looks for tags of `family`, which must outlive the detector, accepting
  // payloads with up to `max_hamming` wrong bits. As with AprilTag, a blob in
  // a noisy frame now and then passes for a tag with corrected bits. Such
  // detections have a low decision_margin, which is the thing to filter on.
  // A detector takes up to eight families.
  void add_family(apriltag_family_t* family, int max_hamming = 2);

  // The frame to detect in. Its pixels are in memory shared with the GPU, so
  // filling it in is the only copy a frame ever needs. The stride is the
  // width: a frame with no padding between rows can be copied in whole.
  image_u8_t& frame();

  // Starts the GPU on the frame and returns without waiting for it. The frame
  // must not change until collect() returns.
  void submit();

  // Waits for the frame last submitted and returns the tags in it, family by
  // family in the order the families were added.
  Detections collect();

  // With one frame there is nothing to do in between. With a detector for
  // each of several cameras, submitting every frame before collecting any
  // lets the GPU go from one frame to the next without waiting for the host.
  Detections detect() {
    submit();
    return collect();
  }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace apriltag_mtl
