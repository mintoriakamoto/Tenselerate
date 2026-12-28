# Volta installation profile

Use this profile only for SM 7.0 (for example a V100). Use a separate build directory and the actual compute capability for CMP hardware.

- Install the [CUDA Toolkit 12.9 series](https://developer.nvidia.com/cuda-toolkit-archive). Prefer the 12.9.2 distribution. nvcc reports its own compiler build, so the preflight checks release 12.9 and native sm_70 code generation. [CUDA 13 removed offline compilation for Volta](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/).
- For profiling only, install [Nsight Compute 2025.2 Update 1](https://developer.nvidia.com/tools-overview/nsight-compute/get-started-2025_4). Support for GV100 ended with 2025.3. Set PROFILE_VOLTA=1 and NCU to the profiler executable to check this version.
- Use a host compiler and CMake supported by the toolkit and this checkout. Python conversion requirements remain independent.

```sh
export CUDA_ROOT=/usr/local/cuda-12.9
bash scripts/build-volta.sh --check
bash scripts/build-volta.sh
"$CUDA_ROOT/bin/cuobjdump" --list-elf build-volta/bin/libggml-cuda.so | grep sm_70
build-volta/bin/llama-cli --list-devices
```

A preflight pass only establishes tool availability. Require a clean build, matching device output, correct model output and GPU execution on hardware before release.
