| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3215/fibonacci-1889f3b13e738844615848e06d2d0381afeab53e.md) |<span style='color: red'>(+42 [+2.5%])</span> 1,704 |  12,000,265 | <span style='color: red'>(+7 [+1.9%])</span> 373 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3215/keccak-1889f3b13e738844615848e06d2d0381afeab53e.md) |<span style='color: green'>(-78 [-0.8%])</span> 9,589 |  18,655,329 | <span style='color: green'>(-6 [-0.4%])</span> 1,546 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3215/sha2_bench-1889f3b13e738844615848e06d2d0381afeab53e.md) |<span style='color: red'>(+16 [+0.3%])</span> 5,342 |  14,793,960 | <span style='color: red'>(+6 [+1.0%])</span> 594 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3215/regex-1889f3b13e738844615848e06d2d0381afeab53e.md) |<span style='color: green'>(-3 [-0.4%])</span> 688 |  4,137,067 | <span style='color: red'>(+1 [+0.5%])</span> 218 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3215/ecrecover-1889f3b13e738844615848e06d2d0381afeab53e.md) |<span style='color: red'>(+17 [+4.0%])</span> 441 |  123,583 |  189 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3215/pairing-1889f3b13e738844615848e06d2d0381afeab53e.md) |<span style='color: green'>(-11 [-1.9%])</span> 582 |  1,745,757 | <span style='color: green'>(-3 [-1.5%])</span> 193 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3215/kitchen_sink-1889f3b13e738844615848e06d2d0381afeab53e.md) |<span style='color: green'>(-33 [-1.4%])</span> 2,279 |  2,579,903 | <span style='color: green'>(-7 [-1.4%])</span> 490 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/1889f3b13e738844615848e06d2d0381afeab53e

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/49789898470)
