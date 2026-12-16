# Xavier NX CUDA build, verified 2026-11-28

Target: `10.1.1.80`, L4T R35.6.5, CUDA 11.4, cuDNN 8.6, Python 3.9.5,
architecture `sm_72`. Build host: `dev-sun` (`10.1.1.95`, x86_64).

The working combination is CTranslate2 4.4.0, faster-whisper 1.2.1,
and this repository's Wyoming package 3.9.1. CTranslate2 4.4.0 needs
the patch in this directory for CUDA 11.4: divide the float accumulator
before converting it to bfloat16 in `mean_gpu.cu`.

The original plan needed these corrections:

- CTranslate2 4.4.0 uses `CUDA_ARCH_LIST=7.2`, and OpenBLAS needs
  `WITH_OPENBLAS=ON`.
- This checkout requires faster-whisper 1.2.1 or newer.
- Wyoming defaults to CPU. Set `--device cuda --compute-type int8`.
- `int8_float16` loaded the base model but its first inference failed with
  CUDA out of memory on this NX while another Wyoming container was running.
  `int8` completed inference with both tiny and base models.
- Port 10300 was initially used by an older container. After stopping the
  containers, the new systemd service was moved to port 10300.

## Build record

On the NX, install `python3.9-dev`, `python3.9-venv`, and `libopenblas-dev`.
Clone CTranslate2 v4.4.0 on both machines; the dev-sun checkout needs its
submodules (`git submodule update --init --depth 1 --jobs 4`). Apply
`ctranslate2-4.4.0-cuda11.patch` to the dev-sun checkout with `git apply`.

On dev-sun, the target sysroot was copied from the NX into
`~/whisper-build/nx-rootfs`, including `/usr/include`,
`/usr/lib/aarch64-linux-gnu`, `/lib/aarch64-linux-gnu`, and
`/usr/local/cuda-11.4/targets/aarch64-linux/{include,lib}`.
Absolute symlinks from Ubuntu alternatives must be repaired inside the
*copy*: `cudnn*.h` in `/usr/include`, `cblas.h` and
`openblas_config.h` in `/usr/include/aarch64-linux-gnu`, and
`libpthread.so`, `libcudnn.so`, and `libopenblas.so` in the arm64
library directories. Use relative links to the corresponding files in
the copied sysroot. The NX's installed files do not need modification.

The build used NVIDIA's
`nvcr.io/nvidia/jetpack-linux-aarch64-crosscompile-x86:5.1.2` image.
The proposed 5.1.8 tag was unavailable. The toolchain file mounted as
`/workspace/toolchain-aarch64.cmake` contained:

```cmake
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_SYSROOT /workspace/nx-rootfs)
set(CMAKE_C_COMPILER /usr/bin/aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER /usr/bin/aarch64-linux-gnu-g++)
set(CMAKE_FIND_ROOT_PATH /workspace/nx-rootfs)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
```

The successful CMake configuration used these options (with the source
at `/workspace/CTranslate2`):

```sh
cmake -S /workspace/CTranslate2 -B /workspace/CTranslate2/build-cross \
  -DCMAKE_TOOLCHAIN_FILE=/workspace/toolchain-aarch64.cmake \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/ct2 \
  -DWITH_CUDA=ON -DWITH_CUDNN=ON -DWITH_OPENBLAS=ON -DWITH_MKL=OFF \
  -DOPENMP_RUNTIME=COMP -DCUDA_ARCH_LIST=7.2 \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-11.4 \
  -DCUDA_TOOLKIT_INCLUDE=/workspace/nx-rootfs/usr/local/cuda-11.4/targets/aarch64-linux/include \
  -DCUDA_CUDART_LIBRARY=/workspace/nx-rootfs/usr/local/cuda-11.4/targets/aarch64-linux/lib/libcudart.so \
  -DCUDA_cublas_LIBRARY=/workspace/nx-rootfs/usr/local/cuda-11.4/targets/aarch64-linux/lib/libcublas.so \
  -DCUDNN_INCLUDE_DIR=/workspace/nx-rootfs/usr/include \
  -DCUDNN_LIBRARIES=/workspace/nx-rootfs/usr/lib/aarch64-linux-gnu/libcudnn.so.8.6.0 \
  -DOPENBLAS_INCLUDE_DIR=/workspace/nx-rootfs/usr/include/aarch64-linux-gnu \
  -DOPENBLAS_LIBRARY=/workspace/nx-rootfs/usr/lib/aarch64-linux-gnu/openblas-pthread/libopenblas.so
cmake --build /workspace/CTranslate2/build-cross -j8
DESTDIR=/workspace/staging cmake --install /workspace/CTranslate2/build-cross
```

The staged `/workspace/staging/opt/ct2` directory was copied to
`/opt/ct2` on the NX, and `/opt/ct2/lib` was added to
`/etc/ld.so.conf.d/ctranslate2.conf` followed by `ldconfig`.
On the NX, `CTRANSLATE2_ROOT=/opt/ct2 python setup.py bdist_wheel`
in the v4.4.0 `python` directory built the `cp39` arm64 wheel.
Install that wheel into a Python 3.9 venv before installing this
Wyoming package, so pip keeps the custom GPU build.

## Running result

The NX now runs `/docker/docker-compose.yaml` with
`--model base-int8 --language en --device cuda --compute-type int8`
and `--vad-endpointing 0.7`, listening on `0.0.0.0:10300`.
Its image contains the cross-built CTranslate2 4.4.0 wheel,
faster-whisper 1.2.1, and Wyoming 3.9.1. The former systemd service is
disabled.
The model directory is `/home/pcoiner/whisper-data`.
`ctranslate2.get_cuda_device_count()` returned `1`; `pip check` passed;
base INT8 transcribed the repository sample as
“Turn off the lights please.” With both Docker containers stopped and
the systemd service paused, medium INT8 also transcribed that sample.
`Systran/faster-whisper-large-v3` was tested with CUDA INT8 while the
containers and systemd service were stopped; it failed with CUDA out of
memory while loading the model. A Wyoming protocol request to port 10300
returned “Turn on the living room lamp.”

Use NX host `10.1.1.80`, port `10300` when adding this service to a
Wyoming client. The former container was renamed `faster-whisper-legacy`
and remains stopped. The `echomuse-controller` container is also stopped.

## Xavier CUDA recovery images

From a directory containing both forks on codex/xavier-cuda-guard, build
on the NX using the existing local CUDA base images described above.
The update Dockerfiles replace the Python packages without rebuilding CUDA.
Keep the base images for rollback. The Compose file uses prebuilt tags.

```sh
docker build -f wyoming-voice-match/Dockerfile.xavier-update -t local/wyoming-voice-match-nx:1.9.1-cuda11.4-guard1 wyoming-voice-match
docker build -f wyoming-faster-whisper/jetson/Dockerfile.xavier-update -t local/wyoming-faster-whisper-nx:ct2-4.4.0-guard1 wyoming-faster-whisper
docker compose -p docker -f wyoming-faster-whisper/jetson/docker-compose.xavier-nx.yaml up -d
```

Voice Match tags known voices and forwards unknown voices untagged.
It releases unused PyTorch cache above 128 MiB before forwarding.
Whisper retries a CUDA allocation failure once after 500 ms.
