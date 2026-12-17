| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/fibonacci-0d4ba7521faa6e65df6ba23c2cc9ba8dc39db7e9.md) | 1,708 |  12,000,265 |  376 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/keccak-0d4ba7521faa6e65df6ba23c2cc9ba8dc39db7e9.md) |<span style='color: green'>(-54 [-0.6%])</span> 9,588 |  18,655,329 | <span style='color: red'>(+2 [+0.1%])</span> 1,541 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/sha2_bench-0d4ba7521faa6e65df6ba23c2cc9ba8dc39db7e9.md) |<span style='color: red'>(+20 [+0.4%])</span> 5,362 |  14,793,960 |  590 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/regex-0d4ba7521faa6e65df6ba23c2cc9ba8dc39db7e9.md) |<span style='color: green'>(-1 [-0.1%])</span> 703 |  4,137,067 | <span style='color: red'>(+1 [+0.5%])</span> 219 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/ecrecover-0d4ba7521faa6e65df6ba23c2cc9ba8dc39db7e9.md) |<span style='color: red'>(+1 [+0.2%])</span> 438 |  123,583 | <span style='color: green'>(-3 [-1.6%])</span> 189 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/pairing-0d4ba7521faa6e65df6ba23c2cc9ba8dc39db7e9.md) |<span style='color: red'>(+20 [+3.4%])</span> 610 |  1,745,757 | <span style='color: red'>(+2 [+1.0%])</span> 198 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks/kitchen_sink-0d4ba7521faa6e65df6ba23c2cc9ba8dc39db7e9.md) | 2,300 |  2,579,903 |  497 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/0d4ba7521faa6e65df6ba23c2cc9ba8dc39db7e9

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/50155407769)
