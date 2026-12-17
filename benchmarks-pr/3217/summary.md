| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/fibonacci-07a54108ca2b896974ccc7ae02d59f345441604c.md) |<span style='color: red'>(+32 [+1.9%])</span> 1,694 |  12,000,265 | <span style='color: red'>(+4 [+1.1%])</span> 370 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/keccak-07a54108ca2b896974ccc7ae02d59f345441604c.md) |<span style='color: green'>(-188 [-1.9%])</span> 9,509 |  18,655,329 | <span style='color: green'>(-35 [-2.2%])</span> 1,525 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/sha2_bench-07a54108ca2b896974ccc7ae02d59f345441604c.md) |<span style='color: green'>(-129 [-2.4%])</span> 5,289 |  14,793,960 | <span style='color: green'>(-8 [-1.3%])</span> 586 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/regex-07a54108ca2b896974ccc7ae02d59f345441604c.md) |<span style='color: green'>(-1 [-0.1%])</span> 700 |  4,137,067 | <span style='color: red'>(+2 [+0.9%])</span> 219 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/ecrecover-07a54108ca2b896974ccc7ae02d59f345441604c.md) |<span style='color: green'>(-14 [-3.2%])</span> 426 |  123,583 | <span style='color: red'>(+3 [+1.6%])</span> 193 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/pairing-07a54108ca2b896974ccc7ae02d59f345441604c.md) |<span style='color: green'>(-9 [-1.6%])</span> 568 |  1,745,757 | <span style='color: red'>(+1 [+0.5%])</span> 193 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3217/kitchen_sink-07a54108ca2b896974ccc7ae02d59f345441604c.md) |<span style='color: green'>(-27 [-1.2%])</span> 2,287 |  2,579,903 |  498 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/07a54108ca2b896974ccc7ae02d59f345441604c

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/50005993601)
