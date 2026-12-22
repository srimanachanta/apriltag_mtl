// For the kernels only: the bounding box that segment.metal gathers the
// boundary of a component around and quads.metal fits a quad in.
#pragma once

#include "kernel_types.h"

using namespace metal;
using namespace apriltag_mtl;

// Centre of a component's bounding box and its size, both in half pixels: the
// centre in image coordinates where pixel x spans [2x, 2x + 2].
struct Box {
  int2 centre;
  int2 size;
};

static Box box_of(const device Component &c) {
  // The four bounds in one load. A thread waits for each load in turn, so
  // field by field would take four times as long.
  const int4 bounds = int4(*(const device packed_uint4 *)&c);
  const int2 lo = bounds.xw, hi = bounds.yz;
  return Box{lo + hi + 1, hi - lo + 1};
}
