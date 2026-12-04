# Runtime and memory

CPU float32, PyTorch 2.13.0+cpu, Transformers 5.16.1 and NumPy 2.5.2.
Production document encoding used batch 64, eight Torch threads
and four BLAS threads. Query encoding uses one query per production
call. Cached document storage is 12,312 × 384 float32 values (18.0 MiB).

| Operation | Measured wall time |
| --- | ---: |
| Cold production catalog, encoder and document matrix | 292.44 s |
| Verified matrix reload and lexical catalog index | 4.12 s |
| Chemical resource load and projected query build | 0.24 s |
| Native 22-reaction May public dry run after loading the worker | 1.33 s |
| Exact tokenizer parity checks for 991 queries | 0.44 s |
| BM25 full rankings for 991 reactions | 21.11 s |
| Dense query encoding | 23.46 s |
| Dense dot product and ranking | 5.33 s |
| RRF complete ordering | 3.25 s |
| All 991 full-ranking pairs | 53.16 s |

The document vector build peaked at 1.18 GiB resident working set.
The replay peaked at 1.55 GiB, including full-catalog rank buffers.
The public response path supplies ten records, so benchmark
materialization and time are bigger than a single warm request.
Cold time depends on hardware and batch setup. Numerical drift is
documented separately.
[Raw timing](runtime.json) [Verified resources](resource_manifest.json)
