// From the boundary of every component to tag payloads: a quad fitted to each
// boundary, its edges refined against the frame, and the cells of each tag
// family read out of it.
//
// A thread waits for each of its loads in turn, so these kernels do not give
// a component or a quad to one thread: they give it whole SIMD groups, whose
// threads each take a small part and combine what they find.

#include "box.h"

static float2 corner(Quad quad, uint i) {
  return float2(quad.corners[i][0], quad.corners[i][1]);
}

constant uint kBinMask = kBinCount - 1;
constant uint kMinPoints = 12;
constant uint kMaxCorners = 6;
// Mean squared distance, in pixels, of a side's points from its line.
constant float kMaxLineError = 10;
// Adjacent sides must meet at more than ten degrees.
constant float kMaxCosine = 0.98480775f;

// Sums over points for fitting a line, in pixels.
struct Moments {
  float n;
  float2 sum;
  // xx, xy, yy.
  float3 squares;
};

static Moments operator+(Moments a, Moments b) {
  return Moments{a.n + b.n, a.sum + b.sum, a.squares + b.squares};
}

static Moments operator-(Moments a, Moments b) {
  return Moments{a.n - b.n, a.sum - b.sum, a.squares - b.squares};
}

// Over the threads of a SIMD group.
static Moments total(Moments m) {
  return Moments{simd_sum(m.n), simd_sum(m.sum), simd_sum(m.squares)};
}

// Over the threads of a SIMD group that come before this one.
static Moments total_before(Moments m) {
  return Moments{
      simd_prefix_exclusive_sum(m.n),
      simd_prefix_exclusive_sum(m.sum),
      simd_prefix_exclusive_sum(m.squares),
  };
}

// Moments of bins `first` to `last` inclusive, going around past the last bin
// if `first` is the greater. prefix[b] holds the moments of the bins before b.
static Moments span(const threadgroup Moments *prefix, uint first, uint last) {
  const Moments m = prefix[last + 1] - prefix[first];
  return first > last ? m + prefix[kBinCount] : m;
}

struct Line {
  // In pixels.
  float2 point;
  float2 normal;
  // Mean squared distance of the points from the line.
  float error;
  float count;
};

static Line fit_line(Moments m) {
  Line line = {float2(0), float2(0), 0, m.n};
  if (m.n < 2) return line;
  line.point = m.sum / m.n;
  const float3 c = m.squares / m.n - line.point.xxy * line.point.xyy;
  const float cxx = c.x, cxy = c.y, cyy = c.z;
  const float spread = sqrt((cxx - cyy) * (cxx - cyy) + 4 * cxy * cxy);
  line.error = max(0.5f * (cxx + cyy - spread), 0.0f);

  const float large = 0.5f * (cxx + cyy + spread);
  const float2 n1 = float2(cxx - large, cxy), n2 = float2(cxy, cyy - large);
  const float2 n = dot(n1, n1) > dot(n2, n2) ? n1 : n2;
  if (dot(n, n) > 0) line.normal = normalize(n);
  return line;
}

// The line through the bins from one corner round to the next.
static Line side(const threadgroup Moments *prefix, uint from, uint to) {
  const uint length = (to - from) & kBinMask;
  // Seen from inside a convex quad, no side takes up more than half the view.
  if (length > kBinCount / 2) return Line{float2(0), float2(0), FLT_MAX, 0};
  // The bin at a corner holds points of both sides that meet there, which
  // would count against either side by an amount that grows with the size of
  // the component, so a side is fitted without them where it has other bins
  // to go on.
  const uint trim = length > 2;
  const Line line = fit_line(span(prefix, (from + trim) & kBinMask, (to - trim) & kBinMask));
  if (trim && dot(line.normal, line.normal) == 0) return fit_line(span(prefix, from, to));
  return line;
}

// Where two lines cross. False if they are parallel.
static bool intersect(Line a, Line b, thread float2 &at) {
  const float2 along = float2(a.normal.y, -a.normal.x);
  const float det = along.x * b.normal.x + along.y * b.normal.y;
  if (abs(det) < 0.001f) return false;
  at = a.point + along * (dot(b.point - a.point, b.normal) / det);
  return true;
}

// Whether four corners make a quad that could be a tag: convex, wound the way
// fit_quads orders corners, with sides that meet at more than ten degrees, and
// not much smaller than a square `width` across.
static bool is_quad(const thread float2 *at, float width) {
  float area = 0;
  for (uint i = 0; i < 4; i++) {
    const float2 a = at[(i + 1) & 3] - at[i], b = at[(i + 2) & 3] - at[(i + 1) & 3];
    const float turn = a.x * b.y - a.y * b.x;
    const float scale = length(a) * length(b);
    if (!(scale > 0) || turn < 0 || abs(dot(a, b)) > kMaxCosine * scale) return false;
    area += 0.5f * (at[i].x * at[(i + 1) & 3].y - at[(i + 1) & 3].x * at[i].y);
  }
  return area >= 0.95f * width * width;
}

// The thread `lane` of a component's SIMD group keeps the bins `lane` and
// `lane + kLanes`, so a value for every bin is a pair in every thread. This
// gives each bin the value of the bin `shift` places further round.
static float2 ahead(float2 value, int shift, uint lane) {
  const float2 turned = simd_shuffle_rotate_down(value, ushort(shift & int(kLanes - 1)));
  const int at = int(lane) + shift;
  return at < 0 || at >= int(kLanes) ? turned.yx : turned;
}

// Every way to pick four of kMaxCorners corners, in order.
constant uchar4 kCorners[15] = {
    {0, 1, 2, 3}, {0, 1, 2, 4}, {0, 1, 2, 5}, {0, 1, 3, 4}, {0, 1, 3, 5}, {0, 1, 4, 5}, {0, 2, 3, 4}, {0, 2, 3, 5},
    {0, 2, 4, 5}, {0, 3, 4, 5}, {1, 2, 3, 4}, {1, 2, 3, 5}, {1, 2, 4, 5}, {1, 3, 4, 5}, {2, 3, 4, 5},
};

// AprilTag's method: order the boundary points by angle, find the points where
// a line fitted to their neighbourhood fits worst, and take the four of those
// that split the boundary into the four straightest sides. Here the points
// arrive already grouped into angular bins, and each bin stands in for its
// points as one point at their mean, weighted by their number.
kernel void fit_quads(constant Params &p [[buffer(kParams)]],
                      const device Component *components [[buffer(kComponents)]],
                      device Bin *bins [[buffer(kBins)]],
                      device Counts &counts [[buffer(kCounts)]],
                      device Quad *quads [[buffer(kQuads)]],
                      uint label [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup Moments prefix[kBinCount + 1];
  threadgroup uint corners[kMaxCorners];
  if (label >= p.component_capacity) return;

  const uint2 bin = uint2(lane, lane + kLanes);
  Moments mine[2];
  for (uint part = 0; part < 2; part++) {
    // Nothing else touches the bins by now, so the count and the two sums are
    // read as one plain vector, and zeroed for the next frame.
    static_assert(sizeof(Bin) == sizeof(packed_int3), "a bin is read as one vector");
    device packed_int3 &sums = *(device packed_int3 *)&bins[label * kBinCount + bin[part]];
    const int3 points = sums;
    sums = int3(0);
    const float n = float(points.x);
    const float2 mean = 0.5f * float2(points.yz) / max(n, 1.0f);
    mine[part] = Moments{n, n * mean, n * mean.xxy * mean.xyy};
  }
  const Moments first_half = total(mine[0]);
  const Moments all = first_half + total(mine[1]);
  if (all.n < float(kMinPoints)) return;
  prefix[bin.x] = total_before(mine[0]);
  prefix[bin.y] = first_half + total_before(mine[1]);
  if (lane == 0) prefix[kBinCount] = all;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // A corner shows in a window of a twelfth of the boundary around it, or of
  // about ten pixels to either side if that is less.
  const uint reach = clamp(10 * kBinCount / uint(all.n), 2u, uint(kBinCount / 12));
  float2 raw;
  for (uint part = 0; part < 2; part++) {
    const Line line = fit_line(span(prefix, (bin[part] - reach) & kBinMask, (bin[part] + reach) & kBinMask));
    raw[part] = line.error * line.count;
  }
  const float blur[4] = {1, 0.60653066f, 0.13533528f, 0.011108997f};
  float2 error = raw;
  for (int j = 1; j < 4; j++) error += blur[j] * (ahead(raw, j, lane) + ahead(raw, -j, lane));
  // A corner between two bins gives both the same error: the first counts.
  const bool2 peak = error > ahead(error, -1, lane) && error >= ahead(error, 1, lane);
  if (simd_sum(uint(peak.x) + uint(peak.y)) < 4) return;

  // The strongest peaks are the candidates for corners.
  const float2 strength = select(float2(-1), error, peak);
  uint2 stronger = 0;
  for (uint turn = 0; turn < kLanes; turn++) {
    const float2 other = simd_shuffle_rotate_down(strength, ushort(turn));
    const uint2 other_bin = ((lane + turn) & (kLanes - 1)) + uint2(0, kLanes);
    for (uint part = 0; part < 2; part++) {
      stronger += uint2(other[part] > strength || (other[part] == strength && other_bin[part] < bin));
    }
  }
  const uint2 corner = uint2(peak && stronger < kMaxCorners);
  const uint in_first_half = simd_sum(corner.x);
  const uint corner_count = in_first_half + simd_sum(corner.y);
  const uint2 ordinal = uint2(simd_prefix_exclusive_sum(corner.x), in_first_half + simd_prefix_exclusive_sum(corner.y));
  for (uint part = 0; part < 2; part++) {
    if (corner[part]) corners[ordinal[part]] = bin[part];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each thread tries one choice of four corners, and the choice whose sides
  // are straightest wins.
  Line sides[4];
  float score = FLT_MAX;
  const uchar4 choice = kCorners[min(uint(lane), 14u)];
  if (lane < 15 && choice.w < corner_count) {
    bool straight = true;
    float sum = 0;
    for (uint i = 0; i < 4; i++) {
      sides[i] = side(prefix, corners[choice[i]], corners[choice[(i + 1) & 3]]);
      straight = straight && sides[i].error <= kMaxLineError;
      sum += sides[i].error * sides[i].count;
    }
    if (straight && abs(dot(sides[0].normal, sides[1].normal)) <= kMaxCosine) score = sum;
  }
  const float best = simd_min(score);
  // Of equal choices, the first.
  const bool won = score == best && simd_prefix_exclusive_sum(uint(score == best)) == 0;
  if (best == FLT_MAX || !won) return;

  float2 at[4];
  for (uint i = 0; i < 4; i++) {
    if (!intersect(sides[i], sides[(i + 1) & 3], at[i])) return;
  }
  if (!is_quad(at, p.min_tag_width)) return;

  const Box box = box_of(components[label]);
  Quad quad;
  for (uint i = 0; i < 4; i++) {
    // Decimated pixel x is frame pixel x * decimate, centre to centre.
    const float2 frame = (0.5f * float2(box.centre) + at[i] - 0.5f) * float(p.decimate) + 0.5f;
    quad.corners[i][0] = frame.x;
    quad.corners[i][1] = frame.y;
  }
  quad.reversed_border = components[label].white;
  quad.rejected = 0;
  const uint slot = atomic_fetch_add_explicit(&counts.quads.n, 1, memory_order_relaxed);
  if (slot < p.quad_capacity) quads[slot] = quad;
}

static bool bilinear(const device uchar *frame, constant Params &p, float2 at, thread float &value) {
  const float2 f = at - 0.5f;
  const int2 i = int2(floor(f));
  if (i.x < 0 || i.y < 0 || i.x + 1 >= int(p.frame_width) || i.y + 1 >= int(p.frame_height)) return false;
  const float2 t = f - float2(i);
  const device uchar *row = frame + uint(i.y) * p.frame_width + uint(i.x);
  value = mix(mix(float(row[0]), float(row[1]), t.x),
              mix(float(row[p.frame_width]), float(row[p.frame_width + 1]), t.x), t.y);
  return true;
}

// Where along the normal through `on_edge` the step from dark to light is,
// looking `reach` pixels either way every `step` pixels. False if there is no
// such step.
static bool locate(const device uchar *frame, constant Params &p, float2 on_edge, float2 normal, float reach,
                   float step, thread float2 &found) {
  float moment = 0, weight = 0;
  for (float n = -reach; n <= reach; n += step) {
    float outside, inside;
    if (!bilinear(frame, p, on_edge + (n + 1) * normal, outside)) continue;
    if (!bilinear(frame, p, on_edge + (n - 1) * normal, inside)) continue;
    if (outside < inside) continue;
    const float w = (outside - inside) * (outside - inside);
    moment += w * n;
    weight += w;
  }
  if (weight <= 0) return false;
  found = on_edge + (moment / weight) * normal;
  return true;
}

// The fitted quad is as coarse as the decimated image. Each edge is located
// again in the frame: at points spread along it, the position across the edge
// is taken where the step from black to white is strongest, and a line is
// fitted through those positions.
//
// A quad gets a SIMD group for each edge. Each thread locates a point or two,
// and the group sums what its threads found.
kernel void refine_quads(constant Params &p [[buffer(kParams)]],
                         const device uchar *frame [[buffer(kFrame)]],
                         device Quad *quads [[buffer(kQuads)]],
                         uint q [[threadgroup_position_in_grid]],
                         ushort edge [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup Line lines[4];
  if (q >= p.quad_capacity) return;
  Quad quad = quads[q];

  // Twice: the first pass has to look as far as decimation can have misplaced
  // an edge, which is far enough to be pulled by a neighbouring edge. The
  // second starts close and looks no further than a pixel, so the first can
  // be coarse.
  for (uint pass = 0; pass < 2; pass++) {
    const float reach = pass == 0 ? float(p.decimate) + 1 : 1, step = pass == 0 ? 0.5f : 0.25f;
    // Sums are taken about the middle of the quad to keep them small.
    const float2 middle = 0.25f * (corner(quad, 0) + corner(quad, 1) + corner(quad, 2) + corner(quad, 3));
    const float2 a = corner(quad, edge), b = corner(quad, (edge + 1) & 3);
    const float span = distance(a, b);
    // Points out of the quad, towards the white side of a black border.
    const float2 normal = float2(b.y - a.y, a.x - b.x) / (quad.reversed_border ? -span : span);

    // Long edges get more points. The ends are left out: corners are the least
    // reliable part of an edge.
    const uint samples = clamp(uint(span / 8), 16u, 2u * kLanes);
    Moments m = {0, float2(0), float3(0)};
    for (uint sample = lane; sample < samples; sample += kLanes) {
      float2 found;
      if (!locate(frame, p, mix(b, a, float(sample + 1) / float(samples + 1)), normal, reach, step, found)) continue;
      const float2 d = found - middle;
      m = m + Moments{1, d, d.xxy * d.xyy};
    }
    const Line line = fit_line(total(m));
    if (lane == 0) lines[edge] = line;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Line fitted[4];
    bool located = true;
    for (uint i = 0; i < 4; i++) {
      fitted[i] = lines[i];
      located = located && fitted[i].count >= 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!located) continue;

    float2 at[4];
    for (uint i = 0; i < 4; i++) {
      at[i] = corner(quad, (i + 1) & 3);
      float2 crossing;
      if (intersect(fitted[i], fitted[(i + 1) & 3], crossing)) at[i] = middle + crossing;
    }
    // The edges of a blob that only passed for a quad end up anywhere.
    if (!is_quad(at, p.min_tag_width * float(p.decimate))) quad.rejected = 1;
    for (uint i = 0; i < 4; i++) {
      quad.corners[(i + 1) & 3][0] = at[i].x;
      quad.corners[(i + 1) & 3][1] = at[i].y;
    }
  }
  if (edge == 0 && lane == 0) quads[q] = quad;
}

// Maps tag coordinates, in which the border of a tag is the square from -1 to
// 1, to the frame.
struct Homography {
  float2 origin;
  float2 a, b, c;
  float g, h;
};

// The projective map that takes the corners of the square to those of a quad.
// The quad is taken relative to its middle to keep the arithmetic exact enough.
static Homography homography(Quad quad) {
  Homography H;
  H.origin = 0.25f * (corner(quad, 0) + corner(quad, 1) + corner(quad, 2) + corner(quad, 3));
  const float2 q0 = corner(quad, 0) - H.origin, q1 = corner(quad, 1) - H.origin;
  const float2 q2 = corner(quad, 2) - H.origin, q3 = corner(quad, 3) - H.origin;
  const float2 sum = q0 - q1 + q2 - q3, d1 = q1 - q2, d2 = q3 - q2;
  const float det = d1.x * d2.y - d2.x * d1.y;
  H.g = (sum.x * d2.y - d2.x * sum.y) / det;
  H.h = (d1.x * sum.y - sum.x * d1.y) / det;
  H.a = q1 - q0 + H.g * q1;
  H.b = q3 - q0 + H.h * q3;
  H.c = q0;
  return H;
}

static float2 project(Homography H, float2 tag) {
  const float2 uv = 0.5f * tag + 0.5f;
  return H.origin + (H.a * uv.x + H.b * uv.y + H.c) / (H.g * uv.x + H.h * uv.y + 1);
}

// A plane fitted to brightness over tag coordinates by least squares.
struct GrayModel {
  float3x3 A;
  float3 B;
};

static void add_sample(thread GrayModel &model, float2 tag, float gray) {
  const float3 j = float3(tag, 1);
  model.A += float3x3(j * j.x, j * j.y, j * j.z);
  model.B += j * gray;
}

// False if the samples do not determine a plane.
static bool solve(GrayModel m, thread float3 &plane) {
  const float det = determinant(m.A);
  if (abs(det) < 1e-6f) return false;
  const float3x3 cofactors = float3x3(cross(m.A[1], m.A[2]), cross(m.A[2], m.A[0]), cross(m.A[0], m.A[1]));
  plane = m.B * cofactors / det;
  return true;
}

constant float kSharpening = 0.25f;
constant uint kCells = kMaxTagWidth * kMaxTagWidth;

// Reads the cells of every family out of every quad. The threshold between
// black and white is a plane fitted to the tag's own border: the black cells
// just inside it and the white ones just outside, or the reverse.
//
// A quad gets a SIMD group for each family, each thread taking a few border
// samples and a cell or two.
kernel void decode_quads(constant Params &p [[buffer(kParams)]],
                         const device uchar *frame [[buffer(kFrame)]],
                         const device Quad *quads [[buffer(kQuads)]],
                         const device Family *families [[buffer(kFamilies)]],
                         device Code *codes [[buffer(kCodes)]],
                         uint q [[threadgroup_position_in_grid]],
                         ushort f [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  // Brightness of each cell relative to the threshold at its position. Zero
  // for the cells that hold no bit.
  threadgroup float cells[kMaxFamilies * kCells];
  if (q >= p.quad_capacity) return;
  const Quad quad = quads[q];
  const device Family &family = families[f];
  const int width_at_border = family.width_at_border, total_width = family.total_width;
  const uint bit_count = family.bit_count;
  const float width = float(width_at_border);
  const Homography H = homography(quad);
  bool is_tag = !quad.rejected && quad.reversed_border == family.reversed_border;

  for (uint i = lane; i < kCells; i += kLanes) cells[f * kCells + i] = 0;

  // The eight rows of border samples are dealt out to the threads in turn:
  // four sides, each with a row just inside the border and one just outside.
  const uint side = lane & 3, outside = lane >> 2 & 1;
  const bool samples_white = bool(outside) != bool(family.reversed_border);
  GrayModel model = {float3x3(0), float3(0)};
  if (is_tag) {
    const float across = (side & 1 ? width : 0) + (bool(side & 1) == bool(outside) ? 0.5f : -0.5f);
    for (int i = lane >> 3; i < width_at_border; i += kLanes >> 3) {
      const float along = float(i) + 0.5f;
      const float2 tag = 2 * (side < 2 ? float2(across, along) : float2(along, across)) / width - 1;
      const int2 at = int2(project(H, tag));
      if (at.x < 0 || at.y < 0 || at.x >= int(p.frame_width) || at.y >= int(p.frame_height)) continue;
      add_sample(model, tag, float(frame[uint(at.y) * p.frame_width + uint(at.x)]));
    }
  }
  float3 planes[2];
  for (uint white = 0; white < 2; white++) {
    const float share = samples_white == bool(white) ? 1 : 0;
    GrayModel sum;
    for (uint c = 0; c < 3; c++) sum.A[c] = simd_sum(share * model.A[c]);
    sum.B = simd_sum(share * model.B);
    is_tag = solve(sum, planes[white]) && is_tag;
  }
  is_tag = is_tag && planes[1].z > planes[0].z;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int first = (width_at_border - total_width) / 2;
  float values[2] = {0, 0};
  for (uint j = 0; j < 2; j++) {
    const uint i = lane + j * kLanes;
    if (!is_tag || i >= bit_count) continue;
    const int2 bit = int2(family.bit_x[i], family.bit_y[i]);
    const float2 tag = 2 * (float2(bit) + 0.5f) / width - 1;
    float value;
    if (!bilinear(frame, p, project(H, tag), value)) continue;
    values[j] = value - 0.5f * dot(planes[0] + planes[1], float3(tag, 1));
    cells[f * kCells + uint(total_width * (bit.y - first) + bit.x - first)] = values[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint2 bits = 0;
  float2 score = 0, count = 0;
  for (uint j = 0; j < 2; j++) {
    const uint i = lane + j * kLanes;
    if (!is_tag || i >= bit_count) continue;
    const int2 cell = int2(family.bit_x[i], family.bit_y[i]) - first;
    const threadgroup float *around = cells + f * kCells + uint(total_width * cell.y + cell.x);
    // Sharpened against the four cells around it, which counters blur.
    float sharpened = 4 * values[j];
    if (cell.x > 0) sharpened -= around[-1];
    if (cell.x + 1 < total_width) sharpened -= around[1];
    if (cell.y > 0) sharpened -= around[-total_width];
    if (cell.y + 1 < total_width) sharpened -= around[total_width];
    const float value = values[j] + kSharpening * sharpened;

    const uint is_white = value > 0;
    const uint place = bit_count - 1 - i;
    bits[place >> 5] |= is_white << (place & 31);
    score[is_white] += abs(value);
    count[is_white] += 1;
  }
  bits = simd_or(bits);
  score = simd_sum(score);
  count = simd_sum(count) + 1;
  if (lane == 0) {
    codes[f * p.quad_capacity + q] = Code{{bits.x, bits.y}, is_tag ? min(score.x / count.x, score.y / count.y) : -1};
  }
}
