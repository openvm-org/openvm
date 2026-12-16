| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/fibonacci-0fc9caec817c332c292a85929e81f88fb6b2c674.md) | 1,706 |  12,000,265 |  374 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/keccak-0fc9caec817c332c292a85929e81f88fb6b2c674.md) | 9,693 |  18,655,329 |  1,554 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/sha2_bench-0fc9caec817c332c292a85929e81f88fb6b2c674.md) | 5,280 |  14,793,960 |  587 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/regex-0fc9caec817c332c292a85929e81f88fb6b2c674.md) | 701 |  4,137,067 |  215 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/ecrecover-0fc9caec817c332c292a85929e81f88fb6b2c674.md) | 440 |  123,583 |  191 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/pairing-0fc9caec817c332c292a85929e81f88fb6b2c674.md) | 640 |  1,745,757 |  197 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/kitchen_sink-0fc9caec817c332c292a85929e81f88fb6b2c674.md) | 2,306 |  2,579,903 |  502 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/0fc9caec817c332c292a85929e81f88fb6b2c674

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/49858852582)
