# Upstream HyperSL source placement

The project imports the official HyperSL model architecture from:

```text
vendor/hypersl/engine/classification.py
vendor/hypersl/engine/model.py
```

Upstream project:

- <https://github.com/kkweil/HyperSL>

Original paper:

> W. Kong, B. Liu, X. Bi, C. Yu, X. Li, and Y. Chen, “HyperSL: A Spectral Foundation Model for Hyperspectral Image Interpretation,” *IEEE Transactions on Geoscience and Remote Sensing*, vol. 63, pp. 1–19, 2025, doi:10.1109/TGRS.2025.3566205.

The upstream repository does not currently expose an explicit license in its top-level files. Consequently, the copied source is retained in the completed local research archive but excluded from public Git until redistribution permission is clarified. No license is assigned here to upstream HyperSL code.

For a fresh authorized checkout, preserve the package layout expected by `src/model.py`, including `__init__.py` files beneath `vendor/hypersl/` and `vendor/hypersl/engine/`. Confirm compatibility with the archived code before attempting expensive experiments.
