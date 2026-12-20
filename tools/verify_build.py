"""Build one profile, test the public API and repeat using a relocated installation."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "cpu": (),
    "cuda": ("CUDA",),
    "opencl": ("OpenCL",),
    "vulkan": ("Vulkan",),
    "portable": ("OpenCL", "Vulkan"),
    "cuda-opencl": ("CUDA", "OpenCL"),
    "float32": (),
    "float64": (),
}


def run(*command, cwd=None):
    print("+", *command, flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--generator", default="Ninja")
    parser.add_argument("-D", dest="definitions", action="append", default=[])
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    profile = args.profile
    build = (args.build_dir or ROOT / "build-matrix" / profile).resolve()
    backends = PROFILES[profile]
    devices = [name.lower() for name in backends]
    if not set(backends).intersection(("OpenCL", "Vulkan")):
        devices.append("no-device")
    if "Vulkan" in backends:
        devices.append("vulkan32")
    features = {
        "WITH_CUDA": "CUDA" in backends,
        "WITH_OPENCL": "OpenCL" in backends,
        "WITH_VULKAN": "Vulkan" in backends,
        "USE_FLOAT": profile != "float64",
        "USE_DOUBLE": profile != "float32",
    }
    components = list(backends)
    if features["USE_FLOAT"]:
        components.append("Float32")
    if features["USE_DOUBLE"]:
        components.append("Float64")
    common = ["-G", args.generator, "-DCMAKE_BUILD_TYPE=Release",
              "-DPLAMATRIX_CONTRACT_DEVICES=" + ";".join(devices)]
    common.extend("-D" + value for value in args.definitions)
    flags = ["-DPLAMATRIX_" + key + ("=ON" if value else "=OFF") for key, value in features.items()]
    os.environ.pop("PLAMATRIX_VULKAN_SHADER_DIR", None)
    os.environ.pop("PLAMATRIX_VULKAN_DISABLE_SHADER_INT64", None)
    os.environ.setdefault("OMP_NUM_THREADS", "4")

    def check(directory):
        run("cmake", "--build", directory, "--config", "Release", "--target", "plamatrix_contract",
            "--parallel", str(args.jobs))
        run("ctest", "-C", "Release", "-V", "--no-tests=error", "-R", r"^PlaMatrix\.Contract\.", cwd=directory)

    run("cmake", "-S", ROOT, "-B", build, *common, *flags, "-DPLAMATRIX_BUILD_CONTRACT_TEST=ON")
    check(build)
    with tempfile.TemporaryDirectory(dir=build, prefix="verify-") as tmp:
        stage = Path(tmp) / "stage"
        moved = Path(tmp) / "relocated"
        consumer = Path(tmp) / "consumer"
        run("cmake", "--install", build, "--config", "Release", "--prefix", stage)
        stage.rename(moved)
        configs = list(moved.rglob("plamatrixConfig.cmake"))
        if len(configs) != 1:
            raise RuntimeError(f"Expected one installed package, got {configs}")
        run("cmake", "-S", ROOT / "test/consumer", "-B", consumer, *common,
            "-Dplamatrix_DIR=" + str(configs[0].parent), "-DREQUIRE_COMPONENTS=" + ";".join(components))
        check(consumer)


if __name__ == "__main__":
    main()
