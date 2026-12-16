| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3214/fibonacci-0e2642ccb4c50ff154fbc9b571c002c60d8b4406.md) |<span style='color: red'>(+18 [+1.1%])</span> 1,680 |  12,000,265 | <span style='color: red'>(+8 [+2.2%])</span> 374 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3214/keccak-0e2642ccb4c50ff154fbc9b571c002c60d8b4406.md) |<span style='color: green'>(-68 [-0.7%])</span> 9,599 |  18,655,329 | <span style='color: green'>(-14 [-0.9%])</span> 1,538 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3214/sha2_bench-0e2642ccb4c50ff154fbc9b571c002c60d8b4406.md) |<span style='color: red'>(+14 [+0.3%])</span> 5,340 |  14,793,960 | <span style='color: red'>(+4 [+0.7%])</span> 592 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3214/regex-0e2642ccb4c50ff154fbc9b571c002c60d8b4406.md) |<span style='color: red'>(+16 [+2.3%])</span> 707 |  4,137,067 | <span style='color: red'>(+1 [+0.5%])</span> 218 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3214/ecrecover-0e2642ccb4c50ff154fbc9b571c002c60d8b4406.md) |<span style='color: red'>(+2 [+0.5%])</span> 426 |  123,583 |  189 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3214/pairing-0e2642ccb4c50ff154fbc9b571c002c60d8b4406.md) |<span style='color: red'>(+2 [+0.3%])</span> 595 |  1,745,757 | <span style='color: green'>(-1 [-0.5%])</span> 195 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3214/kitchen_sink-0e2642ccb4c50ff154fbc9b571c002c60d8b4406.md) |<span style='color: red'>(+5 [+0.2%])</span> 2,317 |  2,579,903 | <span style='color: green'>(-2 [-0.4%])</span> 495 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/0e2642ccb4c50ff154fbc9b571c002c60d8b4406

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/49752812821)
