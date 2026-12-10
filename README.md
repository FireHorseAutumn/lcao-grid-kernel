# lcao-grid-kernel

Electronic-structure codes often evaluate atomic orbitals on a real-space grid and accumulate each grid point's contribution to the electron density. In a linear-combination-of-atomic-orbitals calculation, or LCAO, that inner loop combines spherical harmonics with a scatter reduction.

This repository isolates that loop as a CUDA microkernel over a seeded synthetic molecule and grid. It is not a complete density-functional-theory code: there is no self-consistent field iteration, Hamiltonian, pseudopotential, or fitted basis set.

## Skipping work beat fusion alone

Four GPU paths separate two ideas: fusing orbital evaluation with density accumulation, and visiting only grid points inside an orbital's spatial bounding box. The fastest variant uses a separate box for each shell and processes tiles of `8^3` grid points.

At 64 atoms and 1,024 orbitals, only `7.6%` of point-orbital pairs are inside the cutoff. Device-time medians on an RTX 5060 Laptop:

| Grid | Unfused | Fused | Tiled shells | Tiled shells vs fused |
|--:|--:|--:|--:|--:|
| `48^3` | 44.010 ms | 42.138 ms | 22.994 ms | 1.83x |
| `96^3` | 277.233 ms | 258.332 ms | 153.253 ms | 1.69x |
| `128^3` | 632.815 ms | 586.316 ms | 344.016 ms | 1.70x |

The largest measured improvement over the unfused path is **1.91x** at `48^3`. Fusion by itself buys only `1.0x` to `1.1x` at 64 atoms and is roughly neutral at 8 atoms. The useful optimization is reducing visited pairs, not assuming that fusion or FP64 atomics must be the bottleneck.

All timings, observed repetition ranges, tile-size comparisons, and the one losing atom-box configuration are in [docs/RUNGS.md](docs/RUNGS.md). Raw benchmark output is written to `data/lcao_grid_bench.json`.

## Numerical validation

- Closed-form spherical harmonics through degree `l=2` agree at 4,096 seeded directions with maximum error `4.4e-16`.
- Quadrature checks all 49 harmonics through `l=6`: maximum diagonal error `5.8e-15` and off-diagonal error `3.6e-15`.
- All four GPU modes match the CPU reference to `1.4e-15` or better, against a `1e-11` tolerance.
- CTest contains three test targets covering harmonics, the CPU reference, and the GPU modes.

The workload is synthetic and no element-specific fitting is claimed. Results describe the measured shapes on one GPU; they are not a general DFT throughput estimate.

## Build and test

Requires CMake, Ninja, a C++20 compiler, and a CUDA toolchain.

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/bench_grid
```

Spherical harmonics are in `include/lcao/harmonics.hpp`; the synthetic model is in `src/model.cpp`; all GPU variants are in `src/grid_gpu.cu`.

[docs/RUNGS.md](docs/RUNGS.md) contains the workload definition, derivation, validation details, and complete measurements.
