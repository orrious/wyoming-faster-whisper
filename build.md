# Xavier NX CUDA build (Whisper)

Verified on 2026-11-28. Build host: `dev-sun` (`10.1.1.95`, x86_64). Target: Xavier NX (`10.1.1.80`, JetPack 5 / L4T R35.6.5, CUDA 11.4, cuDNN 8.6, `sm_72`). This records the commands and artifacts actually used. The heavy CTranslate2 C++/CUDA build ran on dev-sun. Its Python 3.9 bindings wheel and the final Whisper Docker image were assembled on the NX; neither step rebuilt the C++ library.

## Source versions and repositories

| Component | Source | Version used |
| --- | --- | --- |
| CTranslate2 | `https://github.com/OpenNMT/CTranslate2` | v4.4.0 (`8f4d134`) plus [`jetson/ctranslate2-4.4.0-cuda11.patch`](jetson/ctranslate2-4.4.0-cuda11.patch) |
| faster-whisper | `https://github.com/SYSTRAN/faster-whisper` | 1.2.1, installed from PyPI |
| Wyoming Faster Whisper | `https://github.com/OHF-Voice/wyoming-faster-whisper` | This checkout, package 3.9.1 |

The original plan named faster-whisper 1.2.0 and JetPack 5.1.8; the working system uses faster-whisper 1.2.1 and L4T R35.6.5. NVIDIA's `jetpack-linux-aarch64-crosscompile-x86:5.1.8` image tag was unavailable; `:5.1.2` worked with the NX sysroot.

## 1. Prepare the NX and dev-sun

On the NX, install `python3.9`, `python3.9-dev`, `python3.9-venv`, and `libopenblas-dev`. The Python wheel requires Python 3.9. Clone CTranslate2 v4.4.0 on both machines, including submodules on dev-sun:

```sh
git clone --branch v4.4.0 https://github.com/OpenNMT/CTranslate2.git
cd CTranslate2
git submodule update --init --depth 1 --jobs 4
```

On dev-sun, stage the relevant NX sysroot under `~/whisper-build/nx-rootfs`: `/usr/include`, `/usr/lib/aarch64-linux-gnu`, `/lib/aarch64-linux-gnu`, and `/usr/local/cuda-11.4/targets/aarch64-linux/{include,lib}`. The copied sysroot must retain the ARM64 architecture. Repair absolute Ubuntu alternatives links **inside the copy**: cuDNN headers, `cblas.h`, `openblas_config.h`, `libpthread.so`, `libcudnn.so`, and `libopenblas.so` must resolve to files in that copy. Do not edit the NX's installed links. The exact target paths depend on the NX package installation; inspect each link before replacing it.

The working CMake toolchain file was `~/whisper-build/toolchain-aarch64.cmake` on dev-sun:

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

## 2. Cross-compile CTranslate2 on dev-sun

Apply the patch in this repository to the dev-sun CTranslate2 checkout. It divides the float accumulator before assigning it to a bfloat16 output, avoiding a CUDA 11.4 compilation error.

```sh
cd ~/whisper-build/CTranslate2
git apply /path/to/wyoming-faster-whisper/jetson/ctranslate2-4.4.0-cuda11.patch
docker pull nvcr.io/nvidia/jetpack-linux-aarch64-crosscompile-x86:5.1.2
docker run --rm -it --privileged --net=host \
  -v "$HOME/whisper-build:/workspace" \
  nvcr.io/nvidia/jetpack-linux-aarch64-crosscompile-x86:5.1.2
```

Inside that container:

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

`WITH_OPENBLAS=ON` and `CUDA_ARCH_LIST=7.2` are required for this target. The installed files land at `~/whisper-build/staging/opt/ct2` on dev-sun. The build log reported `Built target ctranslate2` and `Built target translator`.

## 3. Build the small Python wheel on the NX

Copy the staged `/opt/ct2` directory to `/opt/ct2` on the NX. Add `/opt/ct2/lib` to `/etc/ld.so.conf.d/ctranslate2.conf` and run `ldconfig`. In the NX CTranslate2 v4.4.0 checkout:

```sh
python3.9 -m pip install pybind11 wheel
cd CTranslate2/python
CTRANSLATE2_ROOT=/opt/ct2 python3.9 setup.py bdist_wheel
```

The resulting wheel was `ctranslate2-4.4.0-cp39-cp39-linux_aarch64.whl`. Install it before faster-whisper, so pip recognizes the custom GPU build. The wheel and `/opt/ct2` were copied to `/docker` for image assembly.

## 4. Assemble and run the Whisper image

The exact deployment files are [`jetson/Dockerfile.whisper`](jetson/Dockerfile.whisper) and [`jetson/docker-compose.xavier-nx.yaml`](jetson/docker-compose.xavier-nx.yaml). The Dockerfile used a pre-existing NX base image, `local/faster-whisper:latest`, then installed the custom CT2 wheel, `faster-whisper==1.2.1`, and this Wyoming checkout. The base image is a local prerequisite and is not defined in this repository. The build context expected on the NX is:

```text
/docker/Dockerfile.whisper
/docker/ct2/                         # contents of staged /opt/ct2
/docker/ctranslate2-4.4.0-cp39-cp39-linux_aarch64.whl
/docker/wyoming-faster-whisper/      # this source checkout
/docker/docker-compose.yaml
```

Use the Compose file as `/docker/docker-compose.yaml` and run `cd /docker && docker compose up -d faster-whisper`. The running configuration uses GPU INT8, model `base-int8`, English, VAD endpointing `0.7`, host port `10300`, and `/home/pcoiner/whisper-data` for model data. The former systemd service and older Whisper container were stopped. `int8_float16` failed on the first inference with another Whisper container present; `int8` worked. Large-v3 failed to load with CUDA out of memory even after other services were stopped.

## Verification and limits

On the NX, `ctranslate2.get_cuda_device_count()` returned `1`, `pip check` passed, and base INT8 transcribed the sample “Turn off the lights please.” A Wyoming request to port 10300 returned “Turn on the living room lamp.” Medium INT8 also transcribed a sample when other containers were stopped. The current Compose file also includes Voice Match; see that repository's `build.md` for its separate dev-sun image build.

No source changes were needed in faster-whisper itself. The source change to CTranslate2 belongs on the CTranslate2 branch; the copy of the patch here is retained for a reproducible build.
