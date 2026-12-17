| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/fibonacci-4dae962a6002aa0680dc01afae1dc9023e43a191.md) |<span style='color: green'>(-5 [-0.3%])</span> 1,657 |  12,000,265 | <span style='color: red'>(+2 [+0.5%])</span> 368 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/keccak-4dae962a6002aa0680dc01afae1dc9023e43a191.md) |<span style='color: green'>(-165 [-1.7%])</span> 9,532 |  18,655,329 | <span style='color: green'>(-12 [-0.8%])</span> 1,548 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/sha2_bench-4dae962a6002aa0680dc01afae1dc9023e43a191.md) |<span style='color: green'>(-146 [-2.7%])</span> 5,272 |  14,793,960 | <span style='color: green'>(-6 [-1.0%])</span> 588 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/regex-4dae962a6002aa0680dc01afae1dc9023e43a191.md) |<span style='color: red'>(+13 [+1.9%])</span> 714 |  4,137,067 | <span style='color: red'>(+1 [+0.5%])</span> 218 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/ecrecover-4dae962a6002aa0680dc01afae1dc9023e43a191.md) |<span style='color: green'>(-14 [-3.2%])</span> 426 |  123,583 | <span style='color: green'>(-2 [-1.1%])</span> 188 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/pairing-4dae962a6002aa0680dc01afae1dc9023e43a191.md) |<span style='color: red'>(+8 [+1.4%])</span> 585 |  1,745,757 | <span style='color: red'>(+5 [+2.6%])</span> 197 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/kitchen_sink-4dae962a6002aa0680dc01afae1dc9023e43a191.md) |<span style='color: green'>(-3 [-0.1%])</span> 2,311 |  2,579,903 |  498 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/4dae962a6002aa0680dc01afae1dc9023e43a191

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/50007496912)
