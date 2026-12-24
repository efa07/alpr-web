# CPU inference benchmarks

These runs used the same frozen set of local, unlabelled camera crops. Latency covers OCR on supplied crops. Verified plate accuracy is unavailable for this set.

| Engine | Crops | Mean (ms) | P95 (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| Historical XS baseline | 41 | 6.2 | 8.7 | 116.4 |
| fastplate | 41 | 52.2 | 59.5 | 124.9 |
| paddle | 41 | 102.8 | 115.1 | 428.9 |
| adaptive | 41 | 59.8 | 100.2 | 133.3 |
| paddle-adaptive | 41 | 117.3 | 207.7 | 436.3 |
| combined | 41 | 155.5 | 195.0 | 483.7 |
| combined-sr | 41 | 157.0 | 241.1 | 496.1 |

The 300-job concurrent simulation and the restoration comparison are recorded in `reports/stress.json` and `reports/restoration.json`. See [Ethiopian character training results](ethiopian-character-training-results.md) for the separate held-out evaluation of the two supplied archives.
