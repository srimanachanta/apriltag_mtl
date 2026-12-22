// Checks that apriltag_mtl finds the tags upstream AprilTag finds, and that on
// scenes with known tags it finds as many and places their corners as well.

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
};

std::vector<Sighting> sightings(zarray_t* detections) {
  std::vector<Sighting> out;
  for (int i = 0; i < zarray_size(detections); i++) {
    apriltag_detection_t* det;
    zarray_get(detections, i, &det);
    Sighting s{det->family, det->id, det->hamming, {}};
    std::memcpy(s.corners, det->p, sizeof(s.corners));
    out.push_back(s);

    // Pose estimation goes by the homography, which must agree with the corners.
    const double tag[4][2] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
    double off = 0;
    for (int c = 0; c < 4; c++) {
      double x, y;
      homography_project(det->H, tag[c][0], tag[c][1], &x, &y);
      off = std::max(off, std::hypot(x - det->p[c][0], y - det->p[c][1]));
    }
    check(off < 1e-6, "a homography does not take the tag's corners to the detection's");
  }
  return out;
}

bool same(const std::vector<Sighting>& a, const std::vector<Sighting>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Sighting& x, const Sighting& y) {
    return x.family == y.family && x.id == y.id && !std::memcmp(x.corners, y.corners, sizeof(x.corners));
  });
}

using Families = std::vector<apriltag_family_t*>;

std::vector<Sighting> upstream(const images::Image& image, int decimate, const Families& families) {
  apriltag_detector_t* td = apriltag_detector_create();
  for (apriltag_family_t* family : families) apriltag_detector_add_family(td, family);
  td->quad_decimate = float(decimate);
  image_u8_t view = image.view;
  apriltag_mtl::Detections detections(apriltag_detector_detect(td, &view));
  std::vector<Sighting> out = sightings(detections.get());
  detections.reset();
  apriltag_detector_destroy(td);
  return out;
}

std::vector<Sighting> metal(const images::Image& image, int decimate, const Families& families) {
  apriltag_mtl::Detector detector(image.width, image.height, decimate);
  for (apriltag_family_t* family : families) detector.add_family(family);
  images::copy(image, detector.frame());
  const std::vector<Sighting> first = sightings(detector.detect().get());
  check(same(first, sightings(detector.detect().get())), image.name + ": two runs on one frame differ");
  return first;
}

// Largest distance between corresponding corners, with `b` taken `shift`
// corners further round.
double distance(const double a[4][2], const double b[4][2], int shift = 0) {
  double worst = 0;
  for (int i = 0; i < 4; i++) {
    worst = std::max(worst, std::hypot(a[i][0] - b[(i + shift) & 3][0], a[i][1] - b[(i + shift) & 3][1]));
  }
  return worst;
}

// Every tag upstream reads without correcting a bit must be found, in the same
// orientation. A tag that upstream only just reads may be lost, as long as as
// many tags are found overall.
void compare_with_upstream(const images::Image& image, int decimate, const Families& families) {
  const std::vector<Sighting> expected = upstream(image, decimate, families);
  const std::vector<Sighting> actual = metal(image, decimate, families);
  double worst = 0, sum = 0;
  size_t matched = 0;
  for (const Sighting& e : expected) {
    double best = 1e9;
    for (const Sighting& a : actual) {
      if (a.family == e.family && a.id == e.id) best = std::min(best, distance(e.corners, a.corners));
    }
    if (best > 2) {
      std::printf("  upstream's tag %d (hamming %d) at %.1f, %.1f is missing\n", e.id, e.hamming, e.corners[0][0],
                  e.corners[0][1]);
      check(e.hamming > 0, image.name + ": a tag upstream reads cleanly is missing");
      continue;
    }
    matched++;
    worst = std::max(worst, best);
    sum += best;
  }
  std::printf("%-22s /%d  upstream %3zu  metal %3zu  corners differ by %.3f px mean, %.3f px max\n", image.name.c_str(),
              decimate, expected.size(), actual.size(), matched ? sum / double(matched) : 0, worst);
  check(actual.size() >= expected.size(), image.name + ": finds fewer tags than upstream");
}

// For each tag of a scene, the squared distance of the sighting's corners from
// the true ones, or a negative number if the tag was not seen. Also counts the
// sightings that are not of any tag of the scene.
std::vector<double> errors(const images::Scene& scene, const std::vector<Sighting>& seen, const char* who, int& wrong) {
  std::vector<double> out;
  std::vector<bool> used(seen.size());
  for (const images::Tag& tag : scene.tags) {
    out.push_back(-1);
    for (size_t s = 0; s < seen.size() && out.back() < 0; s++) {
      if (used[s] || seen[s].id != tag.id) continue;
      int shift = 0;
      for (int i = 1; i < 4; i++) {
        if (distance(seen[s].corners, tag.corners, i) < distance(seen[s].corners, tag.corners, shift)) shift = i;
      }
      if (distance(seen[s].corners, tag.corners, shift) > 3) continue;
      used[s] = true;
      out.back() = 0;
      for (int i = 0; i < 4; i++) {
        const double dx = seen[s].corners[i][0] - tag.corners[(i + shift) & 3][0];
        const double dy = seen[s].corners[i][1] - tag.corners[(i + shift) & 3][1];
        out.back() += dx * dx + dy * dy;
      }
    }
  }
  for (size_t s = 0; s < seen.size(); s++) {
    if (used[s]) continue;
    wrong++;
    std::printf("  %s: %s sees tag %d (hamming %d) at %.1f, %.1f, which is not there\n", scene.image.name.c_str(), who,
                seen[s].id, seen[s].hamming, seen[s].corners[0][0], seen[s].corners[0][1]);
  }
  return out;
}

struct Scenes {
  const char* name;
  std::vector<std::pair<int, int>> frames;
  int repeats;
  // Sides of the tags, as fractions of the frame's height. The smaller is
  // multiplied by the decimation.
  double min_side, max_side;
};

void compare_with_truth(const Scenes& scenes, apriltag_family_t* family, const Families& families, int decimate) {
  int tags = 0, both = 0;
  int found[2] = {}, wrong[2] = {};
  // Over the tags that both detectors find, so the two are measured alike.
  double squared[2] = {};
  std::mt19937 rng(uint32_t(decimate * 1000 + family->nbits));
  for (auto [width, height] : scenes.frames) {
    for (int repeat = 0; repeat < scenes.repeats; repeat++) {
      const images::Scene scene =
          images::tag_scene(width, height, family, scenes.min_side * decimate * height, scenes.max_side * height, rng);
      const std::vector<double> e[2] = {errors(scene, upstream(scene.image, decimate, families), "upstream", wrong[0]),
                                        errors(scene, metal(scene.image, decimate, families), "metal", wrong[1])};
      for (size_t t = 0; t < scene.tags.size(); t++) {
        tags++;
        for (int d = 0; d < 2; d++) found[d] += e[d][t] >= 0;
        if (e[0][t] < 0 || e[1][t] < 0) continue;
        both++;
        for (int d = 0; d < 2; d++) squared[d] += e[d][t];
      }
    }
  }
  const double rms[2] = {std::sqrt(squared[0] / (4 * both)), std::sqrt(squared[1] / (4 * both))};
  const std::string name = std::string(scenes.name) + " " + family->name + " /" + std::to_string(decimate);
  std::printf("%-32s %d tags  upstream finds %d (%d wrong, rms %.3f px)  metal finds %d (%d wrong, rms %.3f px)\n",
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
    images::copy(image, camera.frame());
    camera.submit();
  }
  for (size_t i = corpus.size(); i-- > 0;) {
    check(same(sightings(cameras[i].collect().get()), metal(corpus[i], 2, {tag36h11})),
          corpus[i].name + ": differs when other frames are in flight");
  }
  check(zarray_size(apriltag_mtl::Detector(640, 480).detect().get()) == 0, "found a tag of no family");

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
        const size_t found = metal(image, decimate, {tag36h11, standard41h12}).size();
        check(found == 0, image.name + ": found a tag in a pattern");
      }
    }
  }

  tag36h11_destroy(tag36h11);
  tagStandard41h12_destroy(standard41h12);
  std::printf(failures ? "%d checks failed\n" : "ok\n", failures);
  return failures != 0;
}
