// Times apriltag_mtl against upstream's CPU detector on the same frames.
// Frames run back to back unless a frame rate is given. A camera delivers
// frames with idle time in between, during which the GPU and CPU drop to lower
// power states, so the paced numbers are the ones a live pipeline sees.

#include "apriltag_mtl.hpp"
#include "images.h"
#include "pipeline.h"

#include <tag36h11.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// A length of time and not a number of frames: the GPU takes about that long
// under load to reach its highest power state, however short the frames are.
constexpr Clock::duration kWarmup = std::chrono::milliseconds(500);
constexpr int kFrames = 200;

// Time from one frame to the next. Zero runs them back to back.
Clock::duration period{};

// Runs frames at the frame rate until kFrames have run after the warm-up,
// telling each whether it is one of those.
template <typename Frame>
void run(Frame&& frame) {
  Clock::time_point next = Clock::now();
  const Clock::time_point warm = next + kWarmup;
  for (int counted = 0; counted < kFrames;) {
    std::this_thread::sleep_until(next += period);
    const bool counts = Clock::now() >= warm;
    frame(counts);
    counted += counts;
  }
}

template <typename Detect>
double median_ms(Detect&& detect) {
  std::vector<double> ms;
  run([&](bool counts) {
    const Clock::time_point start = Clock::now();
    detect();
    if (counts) ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  });
  std::nth_element(ms.begin(), ms.begin() + kFrames / 2, ms.end());
  return ms[kFrames / 2];
}

double upstream_ms(const images::Image& image, int decimate, apriltag_family_t* family, int threads) {
  apriltag_detector_t* td = apriltag_detector_create();
  apriltag_detector_add_family(td, family);
  td->quad_decimate = float(decimate);
  td->nthreads = threads;
  image_u8_t view = image.view;
  const double ms = median_ms([&] { apriltag_detections_destroy(apriltag_detector_detect(td, &view)); });
  apriltag_detector_destroy(td);
  return ms;
}

// Mean GPU time of a frame and of each kernel run on its own.
void print_kernels(const images::Image& image, int decimate, apriltag_family_t* family) {
  apriltag_mtl::Pipeline pipeline(image.width, image.height, decimate);
  pipeline.add_family(*family);
  std::copy(image.pixels.begin(), image.pixels.end(), pipeline.frame());
  std::vector<std::pair<std::string, double>> means;
  run([&](bool counts) {
    const auto times = pipeline.time_kernels();
    if (!counts) return;
    means.resize(times.size());
    for (size_t k = 0; k < times.size(); k++) means[k] = {times[k].first, means[k].second + times[k].second / kFrames};
  });
  std::printf("  GPU          %7.3f ms, of which in microseconds:", means.back().second);
  means.pop_back();
  for (const auto& [name, ms] : means) std::printf(" %s %.0f", name.c_str(), 1e3 * ms);
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::printf("usage: %s <apriltag test data directory> [frames per second]\n", argv[0]);
    return 2;
  }
  if (argc == 3)
    period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1 / std::atof(argv[2])));
  const std::vector<images::Image> photos = images::photos(argv[1]);
  apriltag_family_t* family = tag36h11_create();
  const int threads = int(std::thread::hardware_concurrency());

  for (auto [columns, rows] : {std::pair{1, 1}, {2, 2}, {3, 2}, {5, 4}}) {
    const images::Image image = images::mosaic(photos, columns, rows);
    for (int decimate : {2, 1}) {
      std::printf("%dx%d decimate %d\n", image.width, image.height, decimate);
      for (int n : {1, threads}) std::printf("  upstream x%-2d %7.3f ms\n", n, upstream_ms(image, decimate, family, n));

      apriltag_mtl::Detector detector(image.width, image.height, decimate);
      detector.add_family(family);
      std::copy(image.pixels.begin(), image.pixels.end(), detector.frame().buf);
      std::printf("  metal        %7.3f ms\n", median_ms([&] { detector.detect(); }));
      print_kernels(image, decimate, family);
    }
  }
  tag36h11_destroy(family);
  return 0;
}
