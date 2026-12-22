// Checks apriltag_mtl against upstream AprilTag: on photos it must find the
// tags upstream finds, and on generated scenes with known tags it must find as
// many and place their corners as well.

#include "apriltag_mtl.hpp"
#include "images.h"

#include <tag36h11.h>
#include <tagStandard41h12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  if (ok) return;
  failures++;
  std::printf("FAIL %s\n", what.c_str());
}

struct Sighting {
  apriltag_family_t* family;
  int id;
  int hamming;
  double corners[4][2];

  bool operator==(const Sighting&) const = default;
};

// Sightings further than this from where a tag is are not of that tag.
constexpr double kSameTag = 2;

// Root mean square distance between corresponding corners, in pixels.
double distance(const double a[4][2], const double b[4][2]) {
  double sum = 0;
  for (int i = 0; i < 4; i++) sum += std::pow(a[i][0] - b[i][0], 2) + std::pow(a[i][1] - b[i][1], 2);
  return std::sqrt(sum / 4);
}

std::vector<Sighting> sightings(const apriltag_mtl::Detections& detections) {
  std::vector<Sighting> out;
  for (int i = 0; i < zarray_size(detections.get()); i++) {
    apriltag_detection_t* det;
    zarray_get(detections.get(), i, &det);
    Sighting s{det->family, det->id, det->hamming, {}};
    std::memcpy(s.corners, det->p, sizeof(s.corners));
    out.push_back(s);

    // Pose estimation goes by the homography, which must agree with the corners.
    const double tag[4][2] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
    double projected[4][2];
    for (int c = 0; c < 4; c++) homography_project(det->H, tag[c][0], tag[c][1], &projected[c][0], &projected[c][1]);
    check(distance(projected, det->p) < 1e-6, "a homography does not take the tag's corners to the detection's");
  }
  return out;
}

using Families = std::vector<apriltag_family_t*>;

std::vector<Sighting> upstream(const images::Image& image, int decimate, const Families& families) {
  apriltag_detector_t* td = apriltag_detector_create();
  for (apriltag_family_t* family : families) apriltag_detector_add_family(td, family);
  td->quad_decimate = float(decimate);
  image_u8_t view = image.view;
  const std::vector<Sighting> out = sightings(apriltag_mtl::Detections(apriltag_detector_detect(td, &view)));
  apriltag_detector_destroy(td);
  return out;
}

std::vector<Sighting> metal(const images::Image& image, int decimate, const Families& families) {
  apriltag_mtl::Detector detector(image.width, image.height, decimate);
  for (apriltag_family_t* family : families) detector.add_family(family);
  std::copy(image.pixels.begin(), image.pixels.end(), detector.frame().buf);
  const std::vector<Sighting> first = sightings(detector.detect());
  check(first == sightings(detector.detect()), image.name + ": two runs on one frame differ");
  return first;
}

// Every tag upstream reads without correcting a bit must be found, with its
// corners in the same order. A tag that upstream only just reads may be lost,
// as long as as many tags are found overall.
void compare_with_upstream(const images::Image& image, int decimate, const Families& families) {
  const std::vector<Sighting> expected = upstream(image, decimate, families);
  const std::vector<Sighting> actual = metal(image, decimate, families);
  const std::string name = image.name + " /" + std::to_string(decimate);
  for (const Sighting& e : expected) {
    const bool found = std::any_of(actual.begin(), actual.end(), [&](const Sighting& a) {
      return a.family == e.family && a.id == e.id && distance(a.corners, e.corners) < kSameTag;
    });
    check(found || e.hamming > 0, name + ": tag " + std::to_string(e.id) + " is missing");
  }
  check(actual.size() >= expected.size(), name + ": finds fewer tags than upstream");
}

struct Scenes {
  const char* name;
  std::vector<std::pair<int, int>> frames;
  int repeats;
  // Sides of the tags, as fractions of the frame's height. The smaller is
  // multiplied by the decimation.
  double min_side, max_side;
};

const Sighting* find(const std::vector<Sighting>& seen, const images::Tag& tag) {
  for (const Sighting& s : seen) {
    if (s.id == tag.id && distance(s.corners, tag.corners) < kSameTag) return &s;
  }
  return nullptr;
}

void compare_with_truth(const Scenes& scenes, apriltag_family_t* family, const Families& families, int decimate) {
  // Upstream's, then metal's. The error is summed over the tags that both
  // find, so that the two are measured alike.
  int tags = 0, both = 0, reported[2] = {}, found[2] = {};
  double squared[2] = {};
  std::mt19937 rng(uint32_t(decimate * 1000 + family->nbits));
  for (auto [width, height] : scenes.frames) {
    for (int repeat = 0; repeat < scenes.repeats; repeat++) {
      const images::Scene scene =
          images::tag_scene(width, height, family, scenes.min_side * decimate * height, scenes.max_side * height, rng);
      const std::vector<Sighting> seen[2] = {upstream(scene.image, decimate, families),
                                             metal(scene.image, decimate, families)};
      for (const images::Tag& tag : scene.tags) {
        const Sighting* s[2] = {find(seen[0], tag), find(seen[1], tag)};
        tags++;
        both += s[0] && s[1];
        for (int d = 0; d < 2; d++) {
          found[d] += s[d] != nullptr;
          if (s[0] && s[1]) squared[d] += std::pow(distance(s[d]->corners, tag.corners), 2);
        }
      }
      for (int d = 0; d < 2; d++) reported[d] += int(seen[d].size());
    }
  }
  const std::string name = std::string(scenes.name) + " " + family->name + " /" + std::to_string(decimate);
  const int wrong[2] = {reported[0] - found[0], reported[1] - found[1]};
  const double rms[2] = {std::sqrt(squared[0] / both), std::sqrt(squared[1] / both)};
  std::printf("%-26s %3d tags  upstream finds %3d (%d wrong, rms %.3f px)  metal finds %3d (%d wrong, rms %.3f px)\n",
              name.c_str(), tags, found[0], wrong[0], rms[0], found[1], wrong[1], rms[1]);
  check(found[1] >= found[0] - tags / 100, name + ": finds fewer tags than upstream");
  // A random quad now and then matches a code with errors in two bits, for
  // either detector.
  check(wrong[1] <= wrong[0] + tags / 100, name + ": reports tags that are not there");
  // The true corners are themselves only good to about a hundredth of a pixel.
  check(rms[1] <= 1.05 * rms[0] + 0.01, name + ": corners are less accurate than upstream's");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("usage: %s <apriltag test data directory>\n", argv[0]);
    return 2;
  }
  apriltag_family_t* tag36h11 = tag36h11_create();
  apriltag_family_t* standard41h12 = tagStandard41h12_create();

  std::vector<images::Image> corpus = images::photos(argv[1]);
  corpus.push_back(images::mosaic(corpus, 2, 2));
  for (const images::Image& image : corpus) {
    for (int decimate : {1, 2}) compare_with_upstream(image, decimate, {tag36h11});
  }

  // Frames in flight together, as from several cameras, must not disturb
  // one another.
  std::vector<apriltag_mtl::Detector> cameras;
  for (const images::Image& image : corpus) {
    apriltag_mtl::Detector& camera = cameras.emplace_back(image.width, image.height);
    camera.add_family(tag36h11);
    std::copy(image.pixels.begin(), image.pixels.end(), camera.frame().buf);
    camera.submit();
  }
  for (size_t i = corpus.size(); i-- > 0;) {
    check(sightings(cameras[i].collect()) == metal(corpus[i], 2, {tag36h11}),
          corpus[i].name + ": differs when other frames are in flight");
  }
  check(sightings(apriltag_mtl::Detector(640, 480).detect()).empty(), "found a tag of no family");

  const Scenes small{"small", {{640, 480}, {1280, 720}, {1920, 1080}, {641, 479}, {333, 257}}, 8, 0.02, 0.2};
  const Scenes large{"large", {{1920, 1080}, {3840, 2160}}, 4, 0.15, 0.45};
  for (int decimate : {1, 2}) {
    compare_with_truth(small, tag36h11, {tag36h11}, decimate);
    // A family with a reversed border, and two families at once.
    compare_with_truth(small, standard41h12, {tag36h11, standard41h12}, decimate);
    compare_with_truth(large, tag36h11, {tag36h11}, decimate);
  }

  // Nothing to find, but hard on segmentation: many components, long chains.
  for (auto [width, height] : {std::pair{640, 480}, {97, 131}, {40, 9}}) {
    for (const images::Image& image : images::synthetic(width, height)) {
      for (int decimate : {1, 2, 3}) {
        if (std::min(width, height) < 8 * decimate) continue;
        check(metal(image, decimate, {tag36h11, standard41h12}).empty(), image.name + ": found a tag in a pattern");
      }
    }
  }

  tag36h11_destroy(tag36h11);
  tagStandard41h12_destroy(standard41h12);
  std::printf(failures ? "%d checks failed\n" : "ok\n", failures);
  return failures != 0;
}
