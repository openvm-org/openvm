| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/fibonacci-faafdad8c64976e6a6ba70d3e856b00496e4f3d2.md) | 1,662 |  12,000,265 |  366 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/keccak-faafdad8c64976e6a6ba70d3e856b00496e4f3d2.md) | 9,697 |  18,655,329 |  1,560 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/sha2_bench-faafdad8c64976e6a6ba70d3e856b00496e4f3d2.md) | 5,418 |  14,793,960 |  594 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/regex-faafdad8c64976e6a6ba70d3e856b00496e4f3d2.md) | 701 |  4,137,067 |  217 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/ecrecover-faafdad8c64976e6a6ba70d3e856b00496e4f3d2.md) | 440 |  123,583 |  190 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/pairing-faafdad8c64976e6a6ba70d3e856b00496e4f3d2.md) | 577 |  1,745,757 |  192 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/kitchen_sink-faafdad8c64976e6a6ba70d3e856b00496e4f3d2.md) | 2,314 |  2,579,903 |  498 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/faafdad8c64976e6a6ba70d3e856b00496e4f3d2

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/49891089295)
