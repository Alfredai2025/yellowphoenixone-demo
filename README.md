# YellowPhoenixOne — Certified Search (live demo)

Streamlit Community Cloud demo of the YellowPhoenixOne engine: a single-core,
2-bit-per-dimension quantized graph-ANN walk with **pool-scoped exact answer
certificates** (exact f32 re-rank of every candidate pool).

- Engine binary is built from the pinned public release: github.com/Alfredai2025/yellow_phoenix @ 79b19a1 (Apache-2.0; no passphrase needed)
- Data: 200k glove-200 vectors (VIBE dataset, public), index built with the champion recipe (h2+SSG, manifest-pinned)
- Papers: doi.org/10.5281/zenodo.24963274 (YellowPhoenixOne map) · doi.org/10.5281/zenodo.24963283 (crown)
- VIBE submission: github.com/vector-index-bench/vibe/pull/25
