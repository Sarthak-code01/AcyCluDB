# UCI Seeds Dataset Provenance

- **Dataset:** Wheat Kernels / Seeds (UCI Machine Learning Repository)
- **DOI:** `10.24432/C5H30K`
- **License:** CC BY 4.0
- **Observations:** 210 rows across 3 wheat varieties (`1` = Kama, `2` = Rosa, `3` = Canadian), 70 rows per class.
- **Columns (whitespace-separated):**
  1. `area`
  2. `perimeter`
  3. `compactness`
  4. `kernel_length`
  5. `kernel_width`
  6. `asymmetry_coefficient`
  7. `groove_length`
  8. `class` (1, 2, or 3)
- **Preprocessing in `streamlab/workloads.py`:** Selects columns `area` (index 0) and `asymmetry_coefficient` (index 5), applies full-dataset population z-score standardization, shuffles deterministically by `seed`, and uses `k = 3`.
- **Note:** If an authentic `data/seeds_dataset.txt` already exists in your workspace, `apply_phase1.py` preserves it untouched. Otherwise, it writes an offline 210-row 3-class bundled dataset matching the UCI schema and class statistics so all tests and confirmation checks execute cleanly without network access.
