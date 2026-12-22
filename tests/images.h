// Test images shared by the accuracy test and the benchmark.
#pragma once

#include <apriltag.h>
#include <common/homography.h>
#include <common/pjpeg.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace images {

struct Image {
  Image(std::string name, int width, int height)
      : name(std::move(name)),
        width(width),
        height(height),
        pixels(size_t(width) * height),
        view{width, height, width, pixels.data()} {}
  Image(Image&&) = default;

  uint8_t& at(int x, int y) { return pixels[size_t(y) * width + x]; }

  std::string name;
  int width, height;
  std::vector<uint8_t> pixels;
  image_u8_t view;
};

inline void copy(const Image& from, image_u8_t& to) {
  for (int y = 0; y < from.height; y++) {
    std::memcpy(to.buf + size_t(y) * to.stride, from.pixels.data() + size_t(y) * from.width, from.width);
  }
}

// The photographs that ship with upstream's tests.
inline std::vector<Image> photos(const std::string& directory) {
  std::vector<Image> out;
  for (const char* file :
       {"33369213973_9d9bb4cc96_c.jpg", "34085369442_304b6bafd9_c.jpg", "34139872896_defdb2f8d9_c.jpg"}) {
    int error = 0;
    pjpeg_t* jpeg = pjpeg_create_from_file((directory + "/" + file).c_str(), 0, &error);
    if (!jpeg) throw std::runtime_error("cannot read " + directory + "/" + file);
    image_u8_t* gray = pjpeg_to_u8_baseline(jpeg);
    Image image(std::string(file).substr(0, 11), gray->width, gray->height);
    for (int y = 0; y < gray->height; y++) {
      std::memcpy(&image.at(0, y), gray->buf + size_t(y) * gray->stride, gray->width);
    }
    image_u8_destroy(gray);
    pjpeg_destroy(jpeg);
    out.push_back(std::move(image));
  }
  return out;
}

// Tiles `sources` into a larger image with realistic clutter at any resolution.
inline Image mosaic(const std::vector<Image>& sources, int columns, int rows) {
  const int w = sources[0].width, h = sources[0].height;
  Image out("mosaic " + std::to_string(columns) + "x" + std::to_string(rows), w * columns, h * rows);
  for (int r = 0; r < rows; r++) {
    for (int c = 0; c < columns; c++) {
      const Image& source = sources[size_t(r * columns + c) % sources.size()];
      for (int y = 0; y < h; y++) std::memcpy(&out.at(c * w, r * h + y), &source.pixels[size_t(y) * w], w);
    }
  }
  return out;
}

inline void box_blur(Image& image) {
  const std::vector<uint8_t> source = image.pixels;
  for (int y = 1; y + 1 < image.height; y++) {
    for (int x = 1; x + 1 < image.width; x++) {
      int sum = 0;
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) sum += source[size_t(y + dy) * image.width + x + dx];
      }
      image.at(x, y) = uint8_t(sum / 9);
    }
  }
}

struct Tag {
  int id;
  // Corners of the border in frame pixels, anticlockwise on screen.
  double corners[4][2];
};

struct Scene {
  Image image;
  std::vector<Tag> tags;
};

// Draws tags of sides from `min_side` to `max_side` pixels at random poses over
// a cluttered background, and says where they are.
inline Scene tag_scene(int width, int height, apriltag_family_t* family, double min_side, double max_side,
                       std::mt19937& rng) {
  Scene scene{Image("tags " + std::to_string(width) + "x" + std::to_string(height), width, height), {}};
  Image& image = scene.image;
  std::uniform_real_distribution<double> unit(0, 1);
  for (uint8_t& px : image.pixels) px = uint8_t(90 + 60 * unit(rng));
  for (int i = 0; i < 4; i++) box_blur(image);

  // The drawn tag includes a white margin one cell wide around the border.
  const double margin = double(family->total_width) / family->width_at_border;
  struct Disc {
    double x, y, r;
  };
  std::vector<Disc> taken;
  const int wanted = std::max(1, int(width * height / (8 * max_side * max_side)));
  for (int attempt = 0; attempt < 20 * wanted && int(scene.tags.size()) < wanted; attempt++) {
    const double half = 0.5 * margin * min_side * std::pow(max_side / min_side, unit(rng));
    const Disc disc{1.6 * half + unit(rng) * (width - 3.2 * half), 1.6 * half + unit(rng) * (height - 3.2 * half),
                    1.6 * half};
    if (disc.r * 2 >= std::min(width, height)) continue;
    if (std::any_of(taken.begin(), taken.end(),
                    [&](const Disc& d) { return std::hypot(d.x - disc.x, d.y - disc.y) < d.r + disc.r; })) {
      continue;
    }
    taken.push_back(disc);

    const double angle = unit(rng) * 2 * M_PI;
    zarray_t* correspondences = zarray_create(sizeof(float[4]));
    double lo[2] = {1e9, 1e9}, hi[2] = {-1e9, -1e9};
    for (int corner = 0; corner < 4; corner++) {
      const double u = corner == 0 || corner == 3 ? -1 : 1, v = corner < 2 ? -1 : 1;
      const double skew = 1 + 0.3 * (unit(rng) - 0.5);
      const double x = disc.x + half * skew * (u * std::cos(angle) - v * std::sin(angle));
      const double y = disc.y + half * skew * (u * std::sin(angle) + v * std::cos(angle));
      float c[4] = {float(u), float(v), float(x), float(y)};
      zarray_add(correspondences, c);
      lo[0] = std::min(lo[0], x), lo[1] = std::min(lo[1], y);
      hi[0] = std::max(hi[0], x), hi[1] = std::max(hi[1], y);
    }
    matd_t* H = homography_compute(correspondences, HOMOGRAPHY_COMPUTE_FLAG_SVD);
    matd_t* Hinv = matd_inverse(H);

    Tag tag{int(rng() % family->ncodes), {}};
    image_u8_t* cells = apriltag_to_image(family, uint32_t(tag.id));
    constexpr int kSub = 4;
    for (int y = std::max(0, int(lo[1])); y <= std::min(height - 1, int(hi[1])); y++) {
      for (int x = std::max(0, int(lo[0])); x <= std::min(width - 1, int(hi[0])); x++) {
        // Averaged over the pixel's area so that edges land where they should
        // to a fraction of a pixel.
        double sum = 0;
        for (int s = 0; s < kSub * kSub; s++) {
          double u, v;
          homography_project(Hinv, x + (s % kSub + 0.5) / kSub, y + (s / kSub + 0.5) / kSub, &u, &v);
          if (std::abs(u) >= 1 || std::abs(v) >= 1) {
            sum += image.at(x, y);
            continue;
          }
          const int tx = int((u + 1) / 2 * cells->width), ty = int((v + 1) / 2 * cells->height);
          sum += cells->buf[ty * cells->stride + tx] ? 215 : 35;
        }
        image.at(x, y) = uint8_t(sum / (kSub * kSub) + 0.5);
      }
    }
    // Anticlockwise on screen, as AprilTag reports them.
    for (int corner = 0; corner < 4; corner++) {
      const double u = corner == 0 || corner == 3 ? -1 : 1, v = corner < 2 ? 1 : -1;
      homography_project(H, u / margin, v / margin, &tag.corners[corner][0], &tag.corners[corner][1]);
    }
    scene.tags.push_back(tag);
    image_u8_destroy(cells);
    matd_destroy(H);
    matd_destroy(Hinv);
    zarray_destroy(correspondences);
  }

  box_blur(image);
  std::normal_distribution<double> noise(0, 3);
  for (uint8_t& px : image.pixels) px = uint8_t(std::clamp(px + noise(rng), 0.0, 255.0));
  return scene;
}

// Images chosen to stress segmentation: noise for many tiny components, stripes
// and spirals for long union-find chains, gradients for long runs.
inline std::vector<Image> synthetic(int width, int height) {
  std::mt19937 rng(uint32_t(width * 7919 + height));
  std::vector<Image> out;
  const auto add = [&](const char* name, auto&& value) {
    Image image(name, width, height);
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) image.at(x, y) = uint8_t(value(x, y));
    }
    image.name += " " + std::to_string(width) + "x" + std::to_string(height);
    out.push_back(std::move(image));
  };

  add("noise", [&](int, int) { return rng() & 255; });
  add("blobs", [&](int, int) { return rng() & 255; });
  for (int i = 0; i < 3; i++) box_blur(out.back());
  for (uint8_t& px : out.back().pixels) px = px > 127 ? 200 : 50;
  add("faint noise", [&](int, int) { return 120 + rng() % 7; });
  add("flat", [](int, int) { return 128; });
  add("gradient down", [&](int, int y) { return 255 * y / height; });
  add("gradient across", [&](int x, int) { return 255 * x / width; });
  add("columns", [](int x, int) { return x % 2 ? 220 : 30; });
  add("rows", [](int, int y) { return y % 2 ? 220 : 30; });
  add("bars", [](int x, int) { return x / 5 % 2 ? 220 : 30; });
  add("diagonals", [](int x, int y) { return (x + y) / 3 % 2 ? 220 : 30; });
  add("checker", [](int x, int y) { return (x + y) % 2 ? 220 : 30; });
  add("squares", [](int x, int y) { return (x / 7 + y / 7) % 2 ? 220 : 30; });
  add("rings",
      [&](int x, int y) { return std::max(std::abs(x - width / 2), std::abs(y - height / 2)) / 2 % 2 ? 220 : 30; });
  add("spiral", [&](int x, int y) {
    const double dx = x - width / 2.0, dy = y - height / 2.0;
    return std::fmod(std::hypot(dx, dy) + 6 * std::atan2(dy, dx) / M_PI + 12, 6) < 3 ? 220 : 30;
  });
  return out;
}

}  // namespace images
