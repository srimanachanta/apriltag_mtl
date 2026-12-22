// Layouts and limits shared by the host and the kernels.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

namespace apriltag_mtl {

// Words that the kernels update atomically are plain words to the host.
#ifdef __METAL_VERSION__
typedef metal::atomic_uint AtomicUint;
typedef metal::atomic_int AtomicInt;
#else
typedef uint32_t AtomicUint;
typedef int32_t AtomicInt;
#endif

// Every kernel sees the same buffers at the same indices, so the host binds
// them once.
enum Binding {
  kParams,
  kFrame,
  kMinMax,
  kPlanes,
  kNodes,
  kBig,
  kComponents,
  kBins,
  kCounts,
  kQuads,
  kFamilies,
  kCodes,
  kBindingCount,
};

enum {
  // A union-find node keeps this many bits for a pixel index, which bounds
  // the size of the decimated image.
  kIndexBits = 27,
  // Components smaller than this are noise and take no part in boundaries.
  kMinComponent = 25,
  // Threads in a SIMD group. The kernels that run once per quad spread each
  // quad over whole SIMD groups, whose threads then work as one.
  kLanes = 32,
  // Angular bins that the boundary of a component is gathered into. A power
  // of two. With half as many, small tags are missed; with twice as many,
  // fitting takes twice as long and finds nothing more.
  kBinCount = 64,
  kMaxBits = 64,
  // Widest tag, in cells, including any border.
  kMaxTagWidth = 12,
  // A quad is read as every family in one thread group, a SIMD group each.
  kMaxFamilies = 8,
};

struct Params {
  uint32_t frame_width, frame_height;
  uint32_t decimate;
  // Size of the decimated image that quads are detected in.
  uint32_t width, height;
  // Number of whole 4x4 threshold tiles.
  uint32_t tiles_x, tiles_y;
  // 32-pixel words per row of a bitplane.
  uint32_t words;
  uint32_t component_capacity;
  uint32_t quad_capacity;
  // Bit 0: look for tags with a black border on white. Bit 1: the reverse.
  uint32_t borders;
  uint32_t family_count;
  // Width in decimated pixels of the smallest tag worth reporting.
  float min_tag_width;
};

struct Quad {
  // In frame pixels, clockwise on screen. A pixel spans [x, x + 1).
  float corners[4][2];
  uint32_t reversed_border;
  // Set when refining the edges leaves something that is not a quad.
  uint32_t rejected;
};

// The payload read out of a quad for one family, in an unknown rotation.
struct Code {
  uint32_t bits[2];
  // Mean distance of the cells from the black/white threshold. Negative if
  // the quad cannot be a tag of this family.
  float margin;
};

struct Family {
  uint32_t bit_count;
  int32_t width_at_border;
  int32_t total_width;
  uint32_t reversed_border;
  int8_t bit_x[kMaxBits];
  int8_t bit_y[kMaxBits];
};

// A connected component of at least kMinComponent pixels.
struct Component {
  // Bounding box in decimated pixels, inclusive. box_of() reads the four as
  // one vector, in this order.
  AtomicUint x_min, x_max, y_max;
  uint32_t y_min;
  uint32_t white;
};

// Boundary points of a component that fall in one angular sector around the
// centre of its bounding box: how many, and the sum of their offsets from that
// centre in half pixels.
struct Bin {
  AtomicUint count;
  AtomicInt x, y;
};

// A count the kernels keep as they go, laid out as
// MTLDispatchThreadgroupsIndirectArguments so that the kernels that run once
// per counted thing take their grid straight from it. The host zeroes `n`
// before a frame and keeps the ones.
struct Count {
  AtomicUint n;
  uint32_t ones[2];
};

struct Counts {
  Count components;
  Count quads;
};

}  // namespace apriltag_mtl
