# apriltag_mtl

An AprilTag detector that runs on the GPU with Metal, for Apple silicon.

It follows the method of [AprilTag 3](https://github.com/AprilRobotics/apriltag) and returns detections in AprilTag's own `apriltag_detection_t`, so they work with `estimate_tag_pose()` and other existing code. The whole detection runs in Metal compute kernels on memory shared with the CPU. It finds the same tags as the CPU detector, with corners that differ by a fraction of a pixel.

## Requirements

- Apple silicon, macOS 26 or later
- Xcode with the Metal toolchain
- Meson 1.4 or later

## Usage

```cpp
#include <apriltag_mtl.hpp>
#include <tag36h11.h>

apriltag_family_t* family = tag36h11_create();
apriltag_mtl::Detector detector(1920, 1200);
detector.add_family(family);

std::memcpy(detector.frame().buf, pixels, 1920 * 1200);
apriltag_mtl::Detections detections = detector.detect();

for (int i = 0; i < zarray_size(detections.get()); i++) {
  apriltag_detection_t* det;
  zarray_get(detections.get(), i, &det);
}
```

With several cameras, give each its own `Detector`, call `submit()` on all of them, then `collect()` on each. See [`include/apriltag_mtl.hpp`](include/apriltag_mtl.hpp) for the full interface.

## Build

```sh
meson setup build
meson test -C build
build/bench subprojects/apriltag/test/data
```

To use it from another Meson project, add it as a subproject and take `dependency('apriltag_mtl')`.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
