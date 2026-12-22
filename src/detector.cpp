#include "apriltag_mtl.hpp"

#include "pipeline.h"

#include <common/g2d.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace apriltag_mtl {
namespace {

struct Match {
  int id;
  int hamming;
  // Quarter turns between the quad's corner order and the tag's.
  int rotation;
};

// Finds the codeword of a family nearest to a payload.
class Codebook {
 public:
  Codebook(apriltag_family_t* family, int max_hamming)
      : family_(family), max_hamming_(max_hamming), chunk_bits_(std::min(int(family->nbits) / (max_hamming + 1), 24)) {
    for (uint32_t id = 0; id < family->ncodes; id++) {
      for (int c = 0; c <= max_hamming; c++) index_.push_back({key(family->codes[id], c), uint16_t(id)});
    }
    std::sort(index_.begin(), index_.end());
  }

  apriltag_family_t* family() const { return family_; }

  bool find(uint64_t code, Match& best) const {
    best.hamming = max_hamming_ + 1;
    for (int rotation = 0; rotation < 4; rotation++, code = rotate(code)) {
      for (int c = 0; c <= max_hamming_; c++) {
        const uint32_t k = key(code, c);
        auto entry = std::lower_bound(index_.begin(), index_.end(), std::pair{k, uint16_t{0}});
        for (; entry != index_.end() && entry->first == k; ++entry) {
          const int hamming = std::popcount(code ^ family_->codes[entry->second]);
          if (hamming < best.hamming) best = {entry->second, hamming, rotation};
        }
      }
    }
    return best.hamming <= max_hamming_;
  }

 private:
  // A payload within max_hamming bits of a codeword matches it exactly on at
  // least one of any max_hamming + 1 separate chunks of bits, so the index is
  // keyed by chunk.
  uint32_t key(uint64_t code, int chunk) const {
    return uint32_t(chunk) << 24 | (uint32_t(code >> (chunk * chunk_bits_)) & ((1u << chunk_bits_) - 1));
  }

  // The payload of the same tag seen a quarter turn round. Bits are laid out
  // in four rotationally symmetric groups, plus a centre bit if the count is odd.
  uint64_t rotate(uint64_t code) const {
    const int centre = family_->nbits % 4 == 1, quarter = int(family_->nbits) / 4;
    const uint64_t body = code >> centre;
    const uint64_t turned = (body << quarter | body >> (3 * quarter)) << centre | (code & uint64_t(centre));
    return turned & (~uint64_t{0} >> (64 - family_->nbits));
  }

  apriltag_family_t* family_;
  int max_hamming_;
  int chunk_bits_;
  std::vector<std::pair<uint32_t, uint16_t>> index_;
};

// The homography that takes the square from -1 to 1 to four points, scaled so
// that its last element is 1.
matd_t* homography(const double corners[4][2]) {
  const double* q0 = corners[0];
  const double* q1 = corners[1];
  const double* q2 = corners[2];
  const double* q3 = corners[3];
  const double sx = q0[0] - q1[0] + q2[0] - q3[0], sy = q0[1] - q1[1] + q2[1] - q3[1];
  const double d1x = q1[0] - q2[0], d1y = q1[1] - q2[1], d2x = q3[0] - q2[0], d2y = q3[1] - q2[1];
  const double det = d1x * d2y - d2x * d1y;
  const double g = (sx * d2y - d2x * sy) / det, h = (d1x * sy - sx * d1y) / det;
  // From the unit square: columns for u, v and 1.
  const double u[3] = {q1[0] - q0[0] + g * q1[0], q1[1] - q0[1] + g * q1[1], g};
  const double v[3] = {q3[0] - q0[0] + h * q3[0], q3[1] - q0[1] + h * q3[1], h};
  const double w[3] = {q0[0], q0[1], 1};
  double H[9];
  for (int row = 0; row < 3; row++) {
    H[3 * row + 0] = 0.5 * u[row];
    H[3 * row + 1] = 0.5 * v[row];
    H[3 * row + 2] = 0.5 * u[row] + 0.5 * v[row] + w[row];
  }
  for (int i = 0; i < 9; i++) H[i] /= H[8];
  return matd_create_data(3, 3, H);
}

apriltag_detection_t* make_detection(apriltag_family_t* family, const Match& match, float margin, const Quad& quad) {
  auto* det = static_cast<apriltag_detection_t*>(std::calloc(1, sizeof(apriltag_detection_t)));
  det->family = family;
  det->id = match.id;
  det->hamming = match.hamming;
  det->decision_margin = margin;

  // The quad's corners in the tag's own order, starting from its (-1, -1).
  double corners[4][2];
  for (int i = 0; i < 4; i++) {
    const float* from = quad.corners[(i + match.rotation) & 3];
    corners[i][0] = from[0];
    corners[i][1] = from[1];
  }
  det->H = homography(corners);
  det->c[0] = MATD_EL(det->H, 0, 2);
  det->c[1] = MATD_EL(det->H, 1, 2);
  // AprilTag lists corners anticlockwise from the tag's (-1, 1).
  for (int i = 0; i < 4; i++) {
    det->p[i][0] = corners[3 - i][0];
    det->p[i][1] = corners[3 - i][1];
  }
  return det;
}

// Distance from the centre of a detection to its furthest corner.
double radius(const apriltag_detection_t* det) {
  double r = 0;
  for (const double* corner : det->p) r = std::max(r, std::hypot(corner[0] - det->c[0], corner[1] - det->c[1]));
  return r;
}

bool overlap(apriltag_detection_t* a, apriltag_detection_t* b) {
  // Most pairs are far apart, and the exact test allocates.
  if (std::hypot(a->c[0] - b->c[0], a->c[1] - b->c[1]) > radius(a) + radius(b)) return false;
  zarray_t* pa = g2d_polygon_create_data(a->p, 4);
  zarray_t* pb = g2d_polygon_create_data(b->p, 4);
  const bool overlaps = g2d_polygon_overlaps_polygon(pa, pb);
  zarray_destroy(pa);
  zarray_destroy(pb);
  return overlaps;
}

}  // namespace

struct Detector::Impl {
  Impl(int width, int height, int decimate)
      : pipeline(width, height, decimate), frame{width, height, width, pipeline.frame()} {}

  Pipeline pipeline;
  image_u8_t frame;
  std::vector<Codebook> families;
};

Detector::Detector(int width, int height, int decimate) : impl_(std::make_unique<Impl>(width, height, decimate)) {}

Detector::Detector(Detector&&) noexcept = default;
Detector& Detector::operator=(Detector&&) noexcept = default;
Detector::~Detector() = default;

void Detector::add_family(apriltag_family_t* family, int max_hamming) {
  if (family->ncodes > UINT16_MAX || max_hamming < 0 || max_hamming > 3) {
    throw std::invalid_argument("apriltag_mtl: unsupported tag family or hamming distance");
  }
  impl_->pipeline.add_family(*family);
  impl_->families.emplace_back(family, max_hamming);
}

image_u8_t& Detector::frame() {
  return impl_->frame;
}

void Detector::submit() {
  impl_->pipeline.submit();
}

Detections Detector::collect() {
  Pipeline& pipeline = impl_->pipeline;
  pipeline.collect();

  Detections detections(zarray_create(sizeof(apriltag_detection_t*)));
  const std::span<const Quad> quads = pipeline.quads();
  std::vector<apriltag_detection_t*> found;
  for (size_t f = 0; f < impl_->families.size(); f++) {
    const Codebook& codebook = impl_->families[f];
    const std::span<const Code> codes = pipeline.codes(f);
    found.clear();
    for (size_t q = 0; q < quads.size(); q++) {
      Match match;
      if (codes[q].margin < 0 || !codebook.find(uint64_t(codes[q].bits[1]) << 32 | codes[q].bits[0], match)) continue;
      found.push_back(make_detection(codebook.family(), match, codes[q].margin, quads[q]));
    }

    // One tag can be found through more than one quad. Of the sightings of a
    // tag the best comes first and is the one kept. The order also makes the
    // result independent of the order of the quads, which depends on GPU
    // scheduling.
    std::sort(found.begin(), found.end(), [](const apriltag_detection_t* a, const apriltag_detection_t* b) {
      return std::tuple{a->id, a->hamming, -a->decision_margin, a->c[0], a->c[1]} <
             std::tuple{b->id, b->hamming, -b->decision_margin, b->c[0], b->c[1]};
    });
    size_t kept = 0;
    for (apriltag_detection_t* det : found) {
      bool duplicate = false;
      for (size_t i = kept; i-- > 0 && found[i]->id == det->id;) duplicate |= overlap(found[i], det);
      if (duplicate) {
        apriltag_detection_destroy(det);
        continue;
      }
      found[kept++] = det;
      zarray_add(detections.get(), &det);
    }
  }
  return detections;
}

}  // namespace apriltag_mtl
