# rvv-manycore-alexnet

AlexNet inference on a 4x4 NoC-based manycore of RS5 RISC-V cores, with scalar PEs or PEs with the
RISC-V vector extension (Zve32x, VLEN 64, 128 or 256). This repo holds the experiments and the
script that builds their tables and figures from the simulation logs.

## Layout

| Path | Contents |
|---|---|
| `Memphis-V/` | Submodule, branch `alexnet`: the Memphis-V platform (Phivers hardware, MAestro OS, mint), the AlexNet app (`applications/alexnet/`) and the simulation setup (`sim/`) |
| `RS5/` | Submodule, branch `alexnet`: the RS5 core and the single-core AlexNet app (`app/alexnet/`) |
| `tools/alexnet-utils/` | Submodule: quantizes torchvision's AlexNet and ImageNetV2 images into the app's C headers |
| `results/` | `generate.py`, which writes the tables and figures from the runs, and its other inputs |

The manycore app splits the inference into 46 tasks; its `README.md` describes them.

## Setup

```console
git clone --recurse-submodules https://github.com/gaph-pucrs/rvv-manycore-alexnet.git
cd rvv-manycore-alexnet
export MEMPHIS_PATH=$PWD/Memphis-V
pip install -e Memphis-V/mint
```

Building and simulating needs riscv64-elf-gcc, Verilator and Python 3 with pyyaml (see
`Memphis-V/README.md`).

## Weights and input image

The apps' weights (`params/`) and input image (`dataset/`) are generated, not tracked. This needs a
Python with torch, torchvision and numpy. The first run downloads ImageNetV2 (about 1.2 GB, 2.4 GB
once extracted) and the AlexNet weights:

```console
make -C Memphis-V/applications/alexnet headers PYTHON=<python with torch>
make -C RS5/app/alexnet headers PYTHON=<python with torch>
```

## Running on the manycore

From `Memphis-V/sim`, with `<cfg>` = `scalar`, `v64`, `v128` or `v256`:

```console
cd Memphis-V/sim
make hw-<cfg>     # builds the hardware: testcase_4x4_alexnet_<cfg>/
make run-<cfg>    # compiles the app, maps it (min-hop mapping) and simulates it
```

Each run writes one log per PE in `testcase_4x4_alexnet_<cfg>/alexnet_<cfg>_scenario/log/`, and the
scheduler trace in `debug/scheduling_report.txt`.

## Running on a single core

The single-core runs are the reference for the speedups. They need Verilator. From `RS5/sim`, for
each `<cfg>`, with `VEn=0 VLEN=64` for scalar and `VEn=1 VLEN=<64|128|256>` for vector:

```console
cd RS5/sim
mkdir -p ../../results/single_core
make compile-alexnet run-alexnet VEn=1 VLEN=128 | sed -n '/-- RUN/,$p' > ../../results/single_core/v128.log
```

The log has the predicted class, `total_cycles` and the cycles of each layer step (`PIPELINE
STATS`).

## Tables and figures

With the four runs done, from the repo root:

```console
python results/generate.py
```

It needs numpy, pandas and pyyaml, and writes, in `results/`:

- `tab/table2.tex` to `tab/table6.tex` and `fig/figure3.tex` to `fig/figure7.tex`, as LaTeX
  (pgfplots/TikZ);
- `csv/<name>.csv`, the numbers behind each of them.

Besides the manycore runs, it reads the single-core logs (`results/single_core/<cfg>.log`), a
manual mapping whose NoC traffic is compared with the min-hop one (`results/manual_mapping.yaml`),
and the layer shapes (`Memphis-V/applications/alexnet/cnn_std.h`).
