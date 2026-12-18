| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/fibonacci-c824b5044d49d07cc1df38dd2ea49af6b1b6bab2.md) |<span style='color: green'>(-28 [-1.6%])</span> 1,680 |  12,000,265 | <span style='color: green'>(-12 [-3.2%])</span> 364 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/keccak-c824b5044d49d07cc1df38dd2ea49af6b1b6bab2.md) | 9,642 |  18,655,329 |  1,539 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/sha2_bench-c824b5044d49d07cc1df38dd2ea49af6b1b6bab2.md) | 5,342 |  14,793,960 |  590 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/regex-c824b5044d49d07cc1df38dd2ea49af6b1b6bab2.md) | 704 |  4,137,067 |  218 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/ecrecover-c824b5044d49d07cc1df38dd2ea49af6b1b6bab2.md) | 437 |  123,583 |  192 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/pairing-c824b5044d49d07cc1df38dd2ea49af6b1b6bab2.md) | 590 |  1,745,757 |  196 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/kitchen_sink-c824b5044d49d07cc1df38dd2ea49af6b1b6bab2.md) | 2,298 |  2,579,903 |  497 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/c824b5044d49d07cc1df38dd2ea49af6b1b6bab2

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/50155449842)
