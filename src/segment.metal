// From the frame to the boundary of every component: adaptive threshold,
// connected components, and the boundary points of each component gathered
// into angular bins.
//
// The thresholded image is stored as two bitplanes, 32 pixels per word, and
// every later pass works on whole words. Components are built from horizontal
// runs: a run is represented by its first pixel (its head), and the union-find
// forest has one node per run, stored at the head's pixel index.

#include "box.h"

// A union-find node packs into a word the index of its parent and, above it,
// the pixel count of the tree rooted at it. Only "at least kMinComponent"
// matters, so the count saturates. Once components are labelled, a root whose
// count field reads kLabelled holds its component's label in place of a parent.
constant uint kIndexMask = (1u << kIndexBits) - 1;
constant uint kMaxCount = 30;
constant uint kLabelled = 31;

static uint index_of(uint node) {
  return node & kIndexMask;
}

static uint count_of(uint node) {
  return node >> kIndexBits;
}

static uint with_index(uint node, uint index) {
  return (node & ~kIndexMask) | index;
}

// Not an atomic load, which is several times slower on this GPU. No reader
// needs one: where another thread may be storing to the node, the old value
// and the new both serve, and a compare and swap checks any update made from
// what was read.
static uint load(const device atomic_uint &a) {
  return *(const device uint *)&a;
}

static void store(device atomic_uint &a, uint v) {
  atomic_store_explicit(&a, v, memory_order_relaxed);
}

static bool swap(device atomic_uint &a, thread uint &expected, uint desired) {
  return atomic_compare_exchange_weak_explicit(&a, &expected, desired, memory_order_relaxed, memory_order_relaxed);
}

// Four consecutive pixels of the decimated image. Near the right edge this
// reads past the row and, on the last row, past the frame, which the host
// pads. Callers discard the extra pixels.
static uchar4 load4(const device uchar *frame, constant Params &p, uint x, uint y) {
  const device uchar *s = frame + y * p.decimate * p.frame_width + x * p.decimate;
  return uchar4(s[0], s[p.decimate], s[2 * p.decimate], s[3 * p.decimate]);
}

kernel void tile_minmax(constant Params &p [[buffer(kParams)]],
                        const device uchar *frame [[buffer(kFrame)]],
                        device uchar2 *minmax [[buffer(kMinMax)]],
                        uint2 tile [[thread_position_in_grid]]) {
  uchar4 lo = uchar4(255), hi = uchar4(0);
  for (uint row = 0; row < 4; row++) {
    const uchar4 px = load4(frame, p, 4 * tile.x, 4 * tile.y + row);
    lo = min(lo, px);
    hi = max(hi, px);
  }
  lo.xy = min(lo.xy, lo.zw);
  hi.xy = max(hi.xy, hi.zw);
  minmax[tile.y * p.tiles_x + tile.x] = uchar2(min(lo.x, lo.y), max(hi.x, hi.y));
}

// Min and max over the 3x3 tiles around a tile.
static uchar2 window_minmax(const device uchar2 *minmax, constant Params &p, uint tx, uint ty) {
  uchar2 mm = uchar2(255, 0);
  for (uint y = max(ty, 1u) - 1; y <= min(ty + 1, p.tiles_y - 1); y++) {
    for (uint x = max(tx, 1u) - 1; x <= min(tx + 1, p.tiles_x - 1); x++) {
      const uchar2 t = minmax[y * p.tiles_x + x];
      mm = uchar2(min(mm.x, t.x), max(mm.y, t.y));
    }
  }
  return mm;
}

// Tiles with less contrast than this are left unclassified.
constant uint kMinContrast = 5;

// Each thread thresholds a 32x4 block: eight tiles, one word in four rows.
// Bit i of planes[].x says pixel i has enough local contrast to classify, and
// bit i of planes[].y says it is white.
kernel void threshold(constant Params &p [[buffer(kParams)]],
                      const device uchar *frame [[buffer(kFrame)]],
                      const device uchar2 *minmax [[buffer(kMinMax)]],
                      device uint2 *planes [[buffer(kPlanes)]],
                      uint2 block [[thread_position_in_grid]]) {
  // Pixels past the last whole tile borrow the nearest tile's threshold and
  // are always classified.
  const uint ty = min(block.y, p.tiles_y - 1);
  uchar level[8];
  uint classified = 0;
  for (uint t = 0; t < 8; t++) {
    const uint tx = 8 * block.x + t;
    const uchar2 mm = window_minmax(minmax, p, min(tx, p.tiles_x - 1), ty);
    const uint contrast = mm.y - mm.x;
    level[t] = mm.x + contrast / 2;
    const bool whole_tile = tx < p.tiles_x && block.y < p.tiles_y;
    if (!whole_tile || contrast >= kMinContrast) classified |= 0xfu << (4 * t);
  }

  const uint x0 = 32 * block.x;
  const uint in_image = p.width - x0 >= 32 ? ~0u : (1u << (p.width - x0)) - 1;
  for (uint y = 4 * block.y; y < min(4 * block.y + 4, p.height); y++) {
    uint white = 0;
    for (uint t = 0; t < 8; t++) {
      const bool4 above = load4(frame, p, x0 + 4 * t, y) > uchar4(level[t]);
      const uint4 bits = select(uint4(0), uint4(1, 2, 4, 8), above);
      white |= (bits.x | bits.y | bits.z | bits.w) << (4 * t);
    }
    const uint valid = classified & in_image;
    planes[y * p.words + block.x] = uint2(valid, white & valid);
  }
}

// Bitplane word k of row y, or zero outside the image.
static uint2 word_at(const device uint2 *plane, constant Params &p, uint k, uint y) {
  return k < p.words && y < p.height ? plane[y * p.words + k] : uint2(0);
}

// First pixel of each horizontal run in a word. A run is a maximal stretch of
// same-coloured pixels within one word; runs that continue across a word
// boundary are joined in `merge_runs`.
static uint run_heads(uint2 w) {
  return w.x & ~(w.x << 1 & ~(w.y ^ w.y << 1));
}

// The pixels of the run that starts at bit `head`, given the word's heads.
static uint run_span(uint valid, uint heads, uint head) {
  const uint later = heads & (~1u << head);
  const uint end = later ? (1u << ctz(later)) - 1 : ~0u;
  return valid & end & (~0u << head);
}

// Pixel index of the head of the run that holds bit i of a word, given the
// word's heads and the index of its first pixel.
static uint head_at(uint heads, uint base, uint i) {
  return base + 31 - clz(heads & (~0u >> (31 - i)));
}

kernel void init_runs(constant Params &p [[buffer(kParams)]],
                      const device uint2 *planes [[buffer(kPlanes)]],
                      device atomic_uint *nodes [[buffer(kNodes)]],
                      uint2 gid [[thread_position_in_grid]]) {
  const uint2 w = planes[gid.y * p.words + gid.x];
  const uint heads = run_heads(w);
  const uint base = gid.y * p.width + 32 * gid.x;
  for (uint m = heads; m; m &= m - 1) {
    const uint h = ctz(m);
    const uint count = min(popcount(run_span(w.x, heads, h)), kMaxCount);
    store(nodes[base + h], count << kIndexBits | (base + h));
  }
}

// Root of the tree containing i.
static uint find(const device atomic_uint *nodes, uint i) {
  for (uint up = index_of(load(nodes[i])); up != i; up = index_of(load(nodes[i]))) i = up;
  return i;
}

// As find(), and repoints each visited node at its grandparent to keep trees
// shallow. Only non-roots are written, and a non-root's parent is only ever
// replaced by one of its ancestors, so concurrent calls and unions stay
// correct. Leaves in `node` what the root held.
static uint find_and_shorten(device atomic_uint *nodes, uint i, thread uint &node) {
  node = load(nodes[i]);
  while (index_of(node) != i) {
    const uint up = index_of(node);
    const uint up_node = load(nodes[up]);
    store(nodes[i], with_index(node, index_of(up_node)));
    i = up;
    node = up_node;
  }
  return i;
}

// Lock-free union. The larger root is linked under the smaller, so a
// component's root is its lowest head no matter how threads interleave.
static void unite(device atomic_uint *nodes, uint a, uint b) {
  for (;;) {
    uint a_node, b_node;
    a = find_and_shorten(nodes, a, a_node);
    b = find_and_shorten(nodes, b, b_node);
    if (a == b) return;
    // Fails if the larger root has been linked or counted into since.
    uint node = a > b ? a_node : b_node;
    if (swap(nodes[max(a, b)], node, with_index(node, min(a, b)))) return;
  }
}

// White pixels are 8-connected and black pixels 4-connected, as in AprilTag:
// the white cells of a tag may touch only at corners, and must not be cut
// apart by black cells that do the same. Links that follow from a neighbour's
// links are skipped.
kernel void merge_runs(constant Params &p [[buffer(kParams)]],
                       const device uint2 *planes [[buffer(kPlanes)]],
                       device atomic_uint *nodes [[buffer(kNodes)]],
                       uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, y = gid.y;
  const uint base = y * p.width + 32 * k;

  const uint2 here = word_at(planes, p, k, y), west = word_at(planes, p, k - 1, y);
  const uint2 left = (here << 1) | (west >> 31);
  const uint white = here.y, black = here.x & ~here.y;
  const uint left_white = left.y, left_black = left.x & ~left.y;
  const uint heads = run_heads(here);

  if (((white & left_white) | (black & left_black)) & 1u) {
    unite(nodes, base, head_at(run_heads(west), base - 32, 31));
  }
  if (y == 0) return;

  // The three words above, as one row of 96 bits that starts 32 to the west.
  const uint2 above[3] = {
      word_at(planes, p, k - 1, y - 1),
      word_at(planes, p, k, y - 1),
      word_at(planes, p, k + 1, y - 1),
  };
  const uint above_heads[3] = {run_heads(above[0]), run_heads(above[1]), run_heads(above[2])};
  const uint2 up = above[1];
  const uint2 up_left = (up << 1) | (above[0] >> 31);
  const uint2 up_right = (up >> 1) | (above[2] << 31);
  const uint up_white = up.y, up_black = up.x & ~up.y;
  const uint up_left_black = up_left.x & ~up_left.y;

  // Links to the pixel above, above and to the left, and above and to the right.
  const uint links[3] = {
      (white & up_white & ~(left_white & up_left.y)) | (black & up_black & ~(left_black & up_left_black)),
      white & up_left.y & ~(left_white | up_white),
      white & up_right.y & ~up_white,
  };
  const uint offsets[3] = {32, 31, 33};
  // One loop for the three kinds, so that the threads of a SIMD group, which
  // step together, wait on one union at a time.
  for (uint kind = 0; kind < 3; kind++) {
    for (uint m = links[kind]; m; m &= m - 1) {
      const uint i = ctz(m);
      const uint to = i + offsets[kind];
      const uint word = to >> 5;
      unite(nodes, head_at(heads, base, i), head_at(above_heads[word], base - p.width - 32 + 32 * word, to & 31));
    }
  }
}

// Points every head straight at its root and totals pixel counts there. Each
// head is written by its own thread only: a shortening write from another
// thread could land after the root was stored and undo it.
kernel void flatten(constant Params &p [[buffer(kParams)]],
                    const device uint2 *planes [[buffer(kPlanes)]],
                    device atomic_uint *nodes [[buffer(kNodes)]],
                    uint2 gid [[thread_position_in_grid]]) {
  const uint heads = run_heads(planes[gid.y * p.words + gid.x]);
  const uint base = gid.y * p.width + 32 * gid.x;
  for (uint m = heads; m; m &= m - 1) {
    const uint head = base + ctz(m);
    const uint node = load(nodes[head]);
    if (index_of(node) == head) continue;
    const uint root = find(nodes, index_of(node));
    store(nodes[head], with_index(node, root));
    // Once a root is known to be big enough nothing more is added, so large
    // components stop being contended almost immediately.
    uint total = load(nodes[root]);
    while (count_of(total) < kMinComponent) {
      const uint added = min(count_of(node), kMaxCount - count_of(total));
      if (swap(nodes[root], total, total + (added << kIndexBits))) break;
    }
  }
}

// Gives every component of at least kMinComponent pixels a label, in no
// particular order, and starts its bounding box at its first run. Components
// past the capacity stay unlabelled, which drops them like small ones; the
// host sees the count and runs the frame again with more room.
kernel void label_roots(constant Params &p [[buffer(kParams)]],
                        const device uint2 *planes [[buffer(kPlanes)]],
                        device atomic_uint *nodes [[buffer(kNodes)]],
                        device Counts &counts [[buffer(kCounts)]],
                        device Component *components [[buffer(kComponents)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint2 w = planes[gid.y * p.words + gid.x];
  const uint heads = run_heads(w);
  const uint base = gid.y * p.width + 32 * gid.x;
  for (uint m = heads; m; m &= m - 1) {
    const uint h = ctz(m);
    const uint node = load(nodes[base + h]);
    if (index_of(node) != base + h || count_of(node) < kMinComponent) continue;
    const uint label = atomic_fetch_add_explicit(&counts.components.n, 1, memory_order_relaxed);
    if (label >= p.component_capacity) continue;
    store(nodes[base + h], kLabelled << kIndexBits | label);
    device Component &c = components[label];
    store(c.x_min, 32 * gid.x + h);
    store(c.x_max, 32 * gid.x + h + popcount(run_span(w.x, heads, h)) - 1);
    store(c.y_max, gid.y);
    c.y_min = gid.y;
    c.white = w.y >> h & 1;
  }
}

static void grow(device Component &c, uint x0, uint x1, uint y) {
  // Checked first because most runs lie inside the box, and an unconditional
  // atomic write from every thread would contend on large components.
  const uint3 box = *(const device packed_uint3 *)&c;
  if (x0 < box.x) atomic_fetch_min_explicit(&c.x_min, x0, memory_order_relaxed);
  if (x1 > box.y) atomic_fetch_max_explicit(&c.x_max, x1, memory_order_relaxed);
  if (y > box.z) atomic_fetch_max_explicit(&c.y_max, y, memory_order_relaxed);
}

// Grows the bounding box of each labelled component around its runs. Also
// writes bitplanes of the pixels in labelled components, .x white and .y
// black, so that finding boundary points needs no lookups.
kernel void label_runs(constant Params &p [[buffer(kParams)]],
                       const device uint2 *planes [[buffer(kPlanes)]],
                       const device atomic_uint *nodes [[buffer(kNodes)]],
                       device Component *components [[buffer(kComponents)]],
                       device uint2 *big [[buffer(kBig)]],
                       uint2 gid [[thread_position_in_grid]]) {
  const uint2 w = planes[gid.y * p.words + gid.x];
  const uint heads = run_heads(w);
  const uint base = gid.y * p.width + 32 * gid.x;
  uint keep = 0;
  for (uint m = heads; m; m &= m - 1) {
    const uint h = ctz(m);
    uint node = load(nodes[base + h]);
    if (count_of(node) != kLabelled) node = load(nodes[index_of(node)]);
    if (count_of(node) != kLabelled) continue;
    const uint span = run_span(w.x, heads, h);
    keep |= span;
    grow(components[index_of(node)], 32 * gid.x + h, 32 * gid.x + h + popcount(span) - 1, gid.y);
  }
  big[gid.y * p.words + gid.x] = uint2(w.y, w.x & ~w.y) & keep;
}

// Root of the labelled component that the run with this head is in.
static uint root_of(const device atomic_uint *nodes, uint head) {
  const uint node = load(nodes[head]);
  return count_of(node) == kLabelled ? head : index_of(node);
}

// The heads of the runs in a word of the planes that label_runs writes. Every
// run is in those planes whole or not at all, so its head is still a head.
static uint big_heads(uint2 big) {
  return run_heads(uint2(big.x | big.y, big.x));
}

// The component that the last point went to. Points along a boundary mostly
// share one, which saves looking it up again.
struct Owner {
  uint root;
  uint label;
  Box box;
};

// Adds the boundary point `at`, the middle of the edge between two adjacent
// pixels of opposite colour whose components have roots `a` and `b`.
static void add_point(constant Params &p, const device atomic_uint *nodes, const device Component *components,
                      device Bin *bins, thread Owner &owner, uint a, uint b, bool a_white, int2 at) {
  // A component that encloses another starts higher in the image, so its
  // root, which is its first pixel, comes first: giving each point to the
  // later root hands every component its outer boundary and leaves the
  // boundaries of its holes to the components inside.
  const uint root = max(a, b);
  const bool white = (root == a) == a_white;
  if (!(p.borders >> uint(white) & 1)) return;

  if (root != owner.root) {
    const uint label = index_of(load(nodes[root]));
    owner = Owner{root, label, box_of(components[label])};
  }
  const int2 d = at - owner.box.centre;
  // The angle is measured with the box stretched to a square so that the bins
  // of a long thin component do not crowd at its ends.
  const float turn = atan2(float(d.y * owner.box.size.x), float(d.x * owner.box.size.y)) * (0.5f / M_PI_F) + 0.5f;
  device Bin &bin = bins[owner.label * kBinCount + min(uint(turn * kBinCount), uint(kBinCount - 1))];
  atomic_fetch_add_explicit(&bin.count, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&bin.x, d.x, memory_order_relaxed);
  atomic_fetch_add_explicit(&bin.y, d.y, memory_order_relaxed);
}

static uint opposite(uint2 a, uint2 b) {
  return (a.x & b.y) | (a.y & b.x);
}

kernel void gather_boundaries(constant Params &p [[buffer(kParams)]],
                              const device atomic_uint *nodes [[buffer(kNodes)]],
                              const device uint2 *big [[buffer(kBig)]],
                              const device Component *components [[buffer(kComponents)]],
                              device Bin *bins [[buffer(kBins)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, y = gid.y;
  const uint base = y * p.width + 32 * k;
  const uint2 here = big[y * p.words + k], next = word_at(big, p, k + 1, y), below = word_at(big, p, k, y + 1);
  const uint east = opposite(here, (here >> 1) | (next << 31)), south = opposite(here, below);
  const uint heads = big_heads(here), below_heads = big_heads(below);

  Owner owner = {~0u, 0, Box{int2(0), int2(0)}};
  for (uint m = east | south; m; m &= m - 1) {
    const uint i = ctz(m);
    const uint x = 32 * k + i;
    const uint root = root_of(nodes, head_at(heads, base, i));
    const bool white = here.x >> i & 1;
    if (east >> i & 1) {
      // The pixel to the east starts a run, being of the other colour.
      const uint other = root_of(nodes, base + i + 1);
      add_point(p, nodes, components, bins, owner, root, other, white, int2(2 * x + 2, 2 * y + 1));
    }
    if (south >> i & 1) {
      const uint other = root_of(nodes, head_at(below_heads, base + p.width, i));
      add_point(p, nodes, components, bins, owner, root, other, white, int2(2 * x + 1, 2 * y + 2));
    }
  }
}
