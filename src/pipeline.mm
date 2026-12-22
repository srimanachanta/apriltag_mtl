#include "pipeline.h"

#import <Metal/Metal.h>

#include <apriltag.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

extern "C" const unsigned char apriltag_mtl_kernels[];
extern "C" const size_t apriltag_mtl_kernels_size;

namespace apriltag_mtl {
namespace {

constexpr uint32_t kTile = 4;
constexpr uint32_t kWord = 32;

// What a kernel runs one thread for.
enum class Grid {
  kTiles,
  // 32x4 pixels: a word of each of the rows of a row of tiles.
  kBlocks,
  kWords,
  // The rest run once for each thing that the frame turns out to have, with
  // a SIMD group to a component, to each edge of a quad, and to each family
  // that a quad is read as.
  kComponents,
  kEdges,
  kFamilies,
};

struct Pass {
  const char* name;
  Grid grid;
  id<MTLComputePipelineState> pipeline = nil;
};

Params make_params(int width, int height, int decimate) {
  if (decimate < 1 || width < 8 * decimate || height < 8 * decimate) {
    throw std::invalid_argument("apriltag_mtl: unsupported frame size or decimation");
  }
  Params p{};
  p.frame_width = uint32_t(width);
  p.frame_height = uint32_t(height);
  p.decimate = uint32_t(decimate);
  p.width = 1 + (p.frame_width - 1) / p.decimate;
  p.height = 1 + (p.frame_height - 1) / p.decimate;
  p.tiles_x = p.width / kTile;
  p.tiles_y = p.height / kTile;
  p.words = (p.width + kWord - 1) / kWord;
  if (uint64_t(p.width) * p.height > uint64_t{1} << kIndexBits) {
    throw std::invalid_argument("apriltag_mtl: frame too large");
  }
  const uint32_t pixels = p.width * p.height;
  // Enough for ordinary scenes. A frame that needs more runs twice, once to
  // find out how much.
  p.component_capacity = std::clamp(pixels / 64, 1024u, 16384u);
  p.quad_capacity = 1024;
  return p;
}

// The kernels that run once per counted thing are dispatched straight from
// the counts.
static_assert(sizeof(Count) == sizeof(MTLDispatchThreadgroupsIndirectArguments));

std::runtime_error failure(const char* what, NSError* error) {
  return std::runtime_error(std::string("apriltag_mtl: ") + what + "\n" + error.localizedDescription.UTF8String);
}

}  // namespace

struct Pipeline::Impl {
  Impl(int width, int height, int decimate);
  void allocate(Binding binding, size_t bytes);
  // The buffers whose sizes follow from the capacities in the parameters.
  void allocate_capacities();
  void dispatch(id<MTL4ComputeCommandEncoder> encoder, Grid grid) const;
  void commit(std::span<const Pass> run);
  void wait();
  template <typename T>
  T* contents(Binding binding) const {
    return static_cast<T*>(buffers[binding].contents);
  }
  // The kernels read their parameters from memory that the host writes to.
  Params& params() const { return *contents<Params>(kParams); }
  Counts& counts() const { return *contents<Counts>(kCounts); }
  uint32_t quad_count() const { return std::min(counts().quads.n, params().quad_capacity); }

  id<MTLDevice> device;
  id<MTL4CommandQueue> queue;
  id<MTL4CommandAllocator> allocator;
  id<MTL4CommandBuffer> commands;
  // Every kernel's buffers, bound once and for all.
  id<MTL4ArgumentTable> arguments;
  id<MTLResidencySet> residency;
  std::array<id<MTLBuffer>, kBindingCount> buffers;
  std::vector<Pass> passes;

  dispatch_semaphore_t completed = dispatch_semaphore_create(0);
  bool pending = false;
  // Of the last frame to complete.
  NSError* error = nil;
  double gpu_seconds = 0;
};

void Pipeline::Impl::allocate(Binding binding, size_t bytes) {
  if (buffers[binding]) [residency removeAllocation:buffers[binding]];
  buffers[binding] = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!buffers[binding]) throw std::runtime_error("apriltag_mtl: buffer allocation failed");
  [residency addAllocation:buffers[binding]];
  [residency commit];
  [arguments setAddress:buffers[binding].gpuAddress atIndex:binding];
}

void Pipeline::Impl::allocate_capacities() {
  const Params& p = params();
  allocate(kComponents, p.component_capacity * sizeof(Component));
  allocate(kBins, size_t(p.component_capacity) * kBinCount * sizeof(Bin));
  allocate(kQuads, p.quad_capacity * sizeof(Quad));
  allocate(kCodes, size_t(kMaxFamilies) * p.quad_capacity * sizeof(Code));
}

Pipeline::Impl::Impl(int width, int height, int decimate) {
  @autoreleasepool {
    const Params p = make_params(width, height, decimate);
    device = MTLCreateSystemDefaultDevice();
    if (!device) throw std::runtime_error("apriltag_mtl: no Metal device");

    NSError* failed = nil;
    queue = [device newMTL4CommandQueue];
    allocator = [device newCommandAllocator];
    commands = [device newCommandBuffer];
    MTL4ArgumentTableDescriptor* table = [MTL4ArgumentTableDescriptor new];
    table.maxBufferBindCount = kBindingCount;
    arguments = [device newArgumentTableWithDescriptor:table error:&failed];
    residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&failed];
    if (!queue || !allocator || !commands || !arguments || !residency) {
      throw std::runtime_error("apriltag_mtl: Metal 4 is not available");
    }
    [queue addResidencySet:residency];

    const size_t pixels = size_t(p.width) * p.height;
    const size_t words = size_t(p.words) * p.height;
    allocate(kParams, sizeof(Params));
    params() = p;
    // The threshold kernels read whole tiles and words, which can run past the
    // end of the last row.
    allocate(kFrame, size_t(p.frame_width) * p.frame_height + 2 * kWord * p.decimate);
    allocate(kMinMax, size_t(p.tiles_x) * p.tiles_y * 2);
    allocate(kPlanes, words * 8);
    allocate(kNodes, pixels * 4);
    allocate(kBig, words * 8);
    allocate(kCounts, sizeof(Counts));
    counts() = {{0, {1, 1}}, {0, {1, 1}}};
    allocate(kFamilies, kMaxFamilies * sizeof(Family));
    allocate_capacities();

    // The library is static data: the empty destructor keeps dispatch from
    // copying it.
    dispatch_data_t data = dispatch_data_create(apriltag_mtl_kernels, apriltag_mtl_kernels_size, nullptr, ^{});
    id<MTLLibrary> library = [device newLibraryWithData:data error:&failed];
    if (!library) throw failure("cannot load kernels", failed);
    id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&failed];
    if (!compiler) throw failure("cannot build kernels", failed);

    passes = {
        {"tile_minmax", Grid::kTiles},  {"threshold", Grid::kBlocks},        {"init_runs", Grid::kWords},
        {"merge_runs", Grid::kWords},   {"flatten", Grid::kWords},           {"label_roots", Grid::kWords},
        {"label_runs", Grid::kWords},   {"gather_boundaries", Grid::kWords}, {"fit_quads", Grid::kComponents},
        {"refine_quads", Grid::kEdges}, {"decode_quads", Grid::kFamilies},
    };
    for (Pass& pass : passes) {
      MTL4LibraryFunctionDescriptor* function = [MTL4LibraryFunctionDescriptor new];
      function.library = library;
      function.name = @(pass.name);
      MTL4ComputePipelineDescriptor* descriptor = [MTL4ComputePipelineDescriptor new];
      descriptor.computeFunctionDescriptor = function;
      descriptor.label = function.name;
      pass.pipeline = [compiler newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&failed];
      if (!pass.pipeline) throw failure("cannot build kernels", failed);
      if (pass.pipeline.threadExecutionWidth != kLanes) {
        throw std::runtime_error("apriltag_mtl: unsupported GPU");
      }
    }
  }
}

void Pipeline::Impl::dispatch(id<MTL4ComputeCommandEncoder> encoder, Grid grid) const {
  const Params& p = params();
  // One SIMD group to a thread group: the GPU runs the SIMD groups of a larger
  // thread group a few at a time, which is slower for kernels that wait on
  // memory.
  const auto threads = [&](NSUInteger width, NSUInteger height) {
    [encoder dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(kLanes, 1, 1)];
  };
  const auto counted = [&](size_t count, NSUInteger simd_groups) {
    [encoder dispatchThreadgroupsWithIndirectBuffer:buffers[kCounts].gpuAddress + count
                              threadsPerThreadgroup:MTLSizeMake(simd_groups * kLanes, 1, 1)];
  };
  switch (grid) {
    case Grid::kTiles:
      return threads(p.tiles_x, p.tiles_y);
    case Grid::kBlocks:
      return threads(p.words, (p.height + kTile - 1) / kTile);
    case Grid::kWords:
      return threads(p.words, p.height);
    case Grid::kComponents:
      return counted(offsetof(Counts, components), 1);
    case Grid::kEdges:
      return counted(offsetof(Counts, quads), 4);
    case Grid::kFamilies:
      return counted(offsetof(Counts, quads), p.family_count);
  }
}

void Pipeline::Impl::commit(std::span<const Pass> run) {
  // With no family there is nothing to look for, and no SIMD group to read
  // a quad with.
  if (!params().family_count) return;
  @autoreleasepool {
    [allocator reset];
    [commands beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setArgumentTable:arguments];
    for (const Pass& pass : run) {
      [encoder setComputePipelineState:pass.pipeline];
      dispatch(encoder, pass.grid);
      // Each kernel reads what the one before it wrote.
      [encoder barrierAfterEncoderStages:MTLStageDispatch
                     beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
    }
    [encoder endEncoding];
    [commands endCommandBuffer];

    MTL4CommitOptions* options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      error = feedback.error;
      gpu_seconds = feedback.GPUEndTime - feedback.GPUStartTime;
      dispatch_semaphore_signal(completed);
    }];
    [queue commit:&commands count:1 options:options];
    pending = true;
  }
}

void Pipeline::Impl::wait() {
  if (!pending) return;
  dispatch_semaphore_wait(completed, DISPATCH_TIME_FOREVER);
  pending = false;
  if (error) {
    // Every frame relies on the last one having emptied the bins.
    std::memset(buffers[kBins].contents, 0, buffers[kBins].length);
    throw failure("GPU execution failed", error);
  }
}

Pipeline::Pipeline(int width, int height, int decimate) : impl_(std::make_unique<Impl>(width, height, decimate)) {}

Pipeline::~Pipeline() {
  if (impl_->pending) dispatch_semaphore_wait(impl_->completed, DISPATCH_TIME_FOREVER);
}

uint8_t* Pipeline::frame() {
  return impl_->contents<uint8_t>(kFrame);
}

void Pipeline::add_family(const apriltag_family& family) {
  Impl& s = *impl_;
  s.wait();
  Params& p = s.params();
  if (family.nbits > kMaxBits || family.total_width > kMaxTagWidth || p.family_count == kMaxFamilies) {
    throw std::invalid_argument("apriltag_mtl: tag family too large, or too many families");
  }
  Family layout{family.nbits, family.width_at_border, family.total_width, family.reversed_border, {}, {}};
  for (uint32_t i = 0; i < family.nbits; i++) {
    layout.bit_x[i] = int8_t(family.bit_x[i]);
    layout.bit_y[i] = int8_t(family.bit_y[i]);
  }
  s.contents<Family>(kFamilies)[p.family_count++] = layout;

  p.borders |= family.reversed_border ? 2 : 1;
  const float width = float(family.width_at_border) / float(p.decimate);
  p.min_tag_width = std::max(p.family_count == 1 ? width : std::min(p.min_tag_width, width), 3.0f);
}

void Pipeline::submit() {
  Impl& s = *impl_;
  // A frame whose result was never collected still owns the buffers.
  s.wait();
  s.counts().quads.n = 0;
  s.counts().components.n = 0;
  s.commit(s.passes);
}

void Pipeline::collect() {
  Impl& s = *impl_;
  s.wait();

  // The kernels count the components and quads they find but only keep the
  // ones that fit. Scenes that need more room than the default are rare, so
  // rather than reserving the worst case, the buffers grow and the frame runs
  // again.
  Params& p = s.params();
  const uint32_t components = s.counts().components.n, quads = s.counts().quads.n;
  if (components <= p.component_capacity && quads <= p.quad_capacity) return;

  if (components > p.component_capacity) {
    p.component_capacity = std::min(components + components / 4, p.width * p.height / kMinComponent);
  }
  if (quads > p.quad_capacity) p.quad_capacity = quads + quads / 4;
  s.allocate_capacities();
  submit();
  collect();
}

std::span<const Quad> Pipeline::quads() const {
  return {impl_->contents<Quad>(kQuads), impl_->quad_count()};
}

std::span<const Code> Pipeline::codes(size_t family) const {
  return {impl_->contents<Code>(kCodes) + family * impl_->params().quad_capacity, impl_->quad_count()};
}

std::vector<std::pair<std::string, double>> Pipeline::time_kernels() {
  Impl& s = *impl_;
  // Each kernel is timed on what the ones before it left behind.
  s.wait();
  s.counts().quads.n = 0;
  s.counts().components.n = 0;
  std::vector<std::pair<std::string, double>> times;
  for (const Pass& pass : s.passes) {
    s.commit({&pass, 1});
    s.wait();
    times.emplace_back(pass.name, s.gpu_seconds * 1e3);
  }
  submit();
  s.wait();
  times.emplace_back("frame", s.gpu_seconds * 1e3);
  return times;
}

}  // namespace apriltag_mtl
