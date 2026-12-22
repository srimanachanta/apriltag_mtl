project(
  'apriltag_mtl',
  ['c', 'cpp', 'objcpp'],
  version : '0.1.0',
  license : 'Apache-2.0',
  license_files : 'LICENSE',
  meson_version : '>= 1.4.0',
  default_options : [
    'warning_level=3',
    'c_std=c23',
    'cpp_std=c++20',
    'objcpp_std=c++20',
    'buildtype=release',
    'b_ndebug=if-release',
  ],
)

apriltag_dep = subproject('apriltag').get_variable('apriltag_dep')
metal_dep = dependency('appleframeworks', modules : ['Metal', 'Foundation'])

xcrun = find_program('xcrun')
kernel_objects = []
foreach name : ['segment', 'quads']
  kernel_objects += custom_target(
    name + '.air',
    input : 'src' / name + '.metal',
    output : name + '.air',
    depfile : name + '.d',
    command : [
      xcrun, 'metal', '-std=metal4.0', '-Wall', '-Wextra', '-Werror',
      '-MD', '-MF', '@DEPFILE@', '-c', '@INPUT@', '-o', '@OUTPUT@',
    ],
  )
endforeach
kernels = custom_target(
  'kernels.metallib',
  input : kernel_objects,
  output : 'kernels.metallib',
  command : [xcrun, 'metallib', '@INPUT@', '-o', '@OUTPUT@'],
)

lib = library(
  'apriltag_mtl',
  'src/detector.cpp',
  'src/pipeline.mm',
  'src/kernels.c',
  kernels,
  include_directories : include_directories('include'),
  dependencies : [apriltag_dep, metal_dep],
  # Metal 4 needs macOS 26. A lower deployment target fails to build instead
  # of failing to load.
  objcpp_args : ['-fobjc-arc', '-Werror=unguarded-availability-new'],
  # kernels.c embeds the compiled kernels.
  c_args : ['--embed-dir=' + meson.current_build_dir()],
  gnu_symbol_visibility : 'hidden',
)

apriltag_mtl_dep = declare_dependency(
  include_directories : include_directories('include'),
  link_with : lib,
  dependencies : apriltag_dep.partial_dependency(includes : true, compile_args : true),
)
meson.override_dependency('apriltag_mtl', apriltag_mtl_dep)

if meson.is_subproject()
  subdir_done()
endif

data = meson.current_source_dir() / 'subprojects/apriltag/test/data'
test(
  'accuracy',
  executable('accuracy', 'tests/accuracy.cpp', dependencies : apriltag_mtl_dep),
  args : [data],
  timeout : 120,
)

# The benchmark times the kernels one by one, which the public interface has
# no way to ask for.
internals = declare_dependency(
  objects : lib.extract_all_objects(recursive : false),
  include_directories : include_directories('include', 'src'),
  dependencies : [apriltag_dep, metal_dep],
)
executable('bench', 'bench/bench.cpp', dependencies : internals, include_directories : 'tests')
