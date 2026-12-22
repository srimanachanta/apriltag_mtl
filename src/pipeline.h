#pragma once

#include "kernel_types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

struct apriltag_family;

namespace apriltag_mtl {

// Everything the detector does on the GPU: one command buffer per frame that
// goes from pixels to the quads in the frame and the payload each one holds.
class Pipeline {
 public:
  Pipeline(int width, int height, int decimate);
  ~Pipeline();

  // The frame's pixels, one byte each and row after row with nothing between,
  // in memory shared with the GPU.
  uint8_t* frame();

  // Has every later frame read out for this family too.
  void add_family(const apriltag_family& family);

  // Starts the GPU on the frame and returns without waiting for it. The GPU
  // reads the frame until collect() returns.
  void submit();

  // Waits for the GPU. The results are valid until the next submit().
  void collect();
  std::span<const Quad> quads() const;
  // One per quad, in the same order.
  std::span<const Code> codes(size_t family) const;

  // For benchmarking: runs the kernels one at a time on the current frame and
  // returns the GPU time each took, in milliseconds. The last entry, "frame",
  // is the time of a whole frame run the usual way.
  std::vector<std::pair<std::string, double>> time_kernels();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace apriltag_mtl
