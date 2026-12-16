| group | app.proof_time_ms | app.cycles | leaf.proof_time_ms |
| -- | -- | -- | -- |
| [fibonacci](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3216/fibonacci-971c3507e2b8eadce3e763cce81702a5abdb94fc.md) |<span style='color: green'>(-2 [-0.1%])</span> 1,660 |  12,000,265 | <span style='color: green'>(-1 [-0.3%])</span> 365 |
| [keccak](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3216/keccak-971c3507e2b8eadce3e763cce81702a5abdb94fc.md) |<span style='color: red'>(+26 [+0.3%])</span> 9,693 |  18,655,329 | <span style='color: red'>(+4 [+0.3%])</span> 1,556 |
| [sha2_bench](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3216/sha2_bench-971c3507e2b8eadce3e763cce81702a5abdb94fc.md) |<span style='color: red'>(+75 [+1.4%])</span> 5,401 |  14,793,960 | <span style='color: red'>(+1 [+0.2%])</span> 589 |
| [regex](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3216/regex-971c3507e2b8eadce3e763cce81702a5abdb94fc.md) |<span style='color: red'>(+4 [+0.6%])</span> 695 |  4,137,067 | <span style='color: green'>(-2 [-0.9%])</span> 215 |
| [ecrecover](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3216/ecrecover-971c3507e2b8eadce3e763cce81702a5abdb94fc.md) |<span style='color: red'>(+6 [+1.4%])</span> 430 |  123,583 | <span style='color: red'>(+1 [+0.5%])</span> 190 |
| [pairing](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3216/pairing-971c3507e2b8eadce3e763cce81702a5abdb94fc.md) |<span style='color: green'>(-4 [-0.7%])</span> 589 |  1,745,757 | <span style='color: red'>(+1 [+0.5%])</span> 197 |
| [kitchen_sink](https://github.com/openvm-org/openvm/blob/benchmark-results/benchmarks-pr/3216/kitchen_sink-971c3507e2b8eadce3e763cce81702a5abdb94fc.md) |<span style='color: green'>(-29 [-1.3%])</span> 2,283 |  2,579,903 | <span style='color: green'>(-2 [-0.4%])</span> 495 |

Note: cells_used metrics omitted because CUDA tracegen does not expose unpadded trace heights.


Commit: https://github.com/openvm-org/openvm/commit/971c3507e2b8eadce3e763cce81702a5abdb94fc

[Benchmark Workflow](https://github.com/openvm-org/openvm/actions/runs/49853968213)
