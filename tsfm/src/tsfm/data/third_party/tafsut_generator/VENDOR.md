# Vendored: Tafsut online synthetic generator

- Source: https://github.com/Tafsut-FM/tafsut-timeseries-generator
- Commit: `044ccca65c2aa1e65029beff9bebc740645ab83f` (2026-12-01)
- Path in upstream: `src/tafsut_generator/`
- License: MIT (`LICENSE` in this directory, copyright 2026 Tafsut-FM)
- Paper: Si-Salem et al., arXiv:2611.38847

Copied unmodified. Upstream pins numpy 2.3.5 / scipy 1.16.3; we run it on our environment
(numpy >= 2.5, scipy >= 1.18), checked by `tests/data/test_external_generators.py` and the generic
generator tests. Used through `tsfm.data.generators.tafsut.TafsutGenerator` only (the CLI,
producer and buffer modules are not imported).
