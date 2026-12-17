# Sudoku on Paper — Technical Report & Risk Register (Person 10)

## 1. System Architecture Summary
The **Sudoku on Paper** pipeline implements a Classical Computer Vision and lightweight Machine Learning system compliant with strict lab constraints (`Python`, `OpenCV`, `NumPy`, `scikit-learn` only):

1. **Privacy & Consent Gate (`request_camera_consent` — Person 10, invoked by Person 5b app shell):** Before constructing `cv2.VideoCapture`, displays a GUI notice (or terminal `[y/N]` prompt when headless) stating that nothing is recorded or saved unless `[w]` is pressed and only people who agreed to be visible may be in view. Declining exits cleanly with exit code `0`; `--yes-consent` bypasses the prompt for non-interactive runs, and `--image` / `--no-gui` static runs never open the camera.
2. **Grid Detection (`GridFinder` — Person 1):** Adaptive Gaussian thresholding (`blockSize=15, C=4`), morphological closing, border-padded `RETR_TREE` contour extraction, internal cell-count scoring to separate the 9x9 grid from outer paper edges, `[TL, TR, BR, BL]` corner ordering, and 5-frame temporal averaging (`jump_threshold=65px`).
3. **Perspective Rectification & Geometry Diagnostics (`warp_grid`, `unwarp_overlay`, `map_point_to_cell`, `_measure_angle_skew`, `_measure_page_curvature`, `AppController.on_mouse` — Person 2):** Warps to `450x450` (`50x50` per cell), projects solved/hint/checker overlays back into camera space via inverse homography, maps `[t]` clicks to `(row, col)`, and computes edge-aspect skew + contour/grid-line page bow metrics.
4. **Digit Extraction, Classification & Handwriting Path (`DigitReader`, `OCRMajorityVoter` — Persons 3 & 8):**
   - **Printed path (default):** Slices 81 cells with an 18% margin (`9px`), cleans noise via `2x2` morphological opening, intersects Otsu and Gaussian adaptive thresholds (`blockSize=21, C=3`), rejects grid-line/aspect/area artifacts, preserves loops (`4`, `6`, `8`, `9`), applies `_apply_geometric_filter` (`1`/`6`/`9` disambiguation), downsamples to `8x8` (`64` binary features), and smooths live video frames via 5-frame majority voting.
   - **Handwriting / Pencil runtime path (`[p]` or `--handwriting` — Person 8):** Switches `DigitReader` to `handwriting_mode=True`, lowering cell contrast thresholds (`min_contrast=8.0`, relative threshold `0.04 * bg_mean`, adaptive `C=2`), applying `normalize_digit_stroke(..., handwriting_mode=True)` gap bridging/thinning, and classifying against a dedicated handwriting-weighted KNN (`self.handwriting_model` built lazily from `sklearn.datasets.load_digits` + `apply_handwriting_augmentation` + existing `X_train`) **without changing printed-digit behavior when off**.
5. **Solver, Checker, Hint & App Shell (`sudoku_modules.py`, `main.py` — Persons 5, 5b, 6, 7):** Bitmask + MRV backtracking solver, `SudokuSessionState` caching, conflict resolution (`_count_peer_conflicts`, `resolve_ocr_conflicts`), user entry verification (`check_user_entries`), one-cell-at-a-time hints (`reveal_next_hint`), live `[t]` cell teaching (`data/user_taught.npz`), and cross-platform OpenCV/CLI execution.

---

## 2. Real-World Limits & Risk Register

| Limit / Risk Factor | Observed Cause & Failure Mode | Runtime Mitigation & Residual Limit |
| :--- | :--- | :--- |
| **1. Bad Lighting (Dark / Glare / Shadow)** | Dim rooms (`mean_luma < 45`), specular paper glare (`mean_luma > 242`), shadows across the page, or flat contrast (`board_contrast_std < 18` printed / `12` handwriting; cell contrast `< 35` printed / `16` handwriting) cause Otsu thresholding to drop thin strokes or turn paper noise black. | `evaluate_runtime_safety()` flags lighting warnings in red instead of solving. Extreme uneven shadows cutting straight through one half of a cell can still degrade binarization even if scene average luma looks normal. |
| **2. Curved / Bent Pages** | 4-point planar homography (`cv2.getPerspectiveTransform`) assumes a rigid flat plane. Bowed notebooks or rolled paper shift interior grid lines away from fixed `50px` intervals, pulling dark grid bars into adjacent `50x50` cell crops or chopping digit edges. | Person 2's `_measure_page_curvature()` measures 95th-percentile contour bow (`> 0.065`) and `50px` internal grid-line alignment (`< 0.42`) and emits a flatten-page warning banner. Severely curled pages cannot be rectified by a single global homography. |
| **3. Steep Viewing Angles** | Oblique perspective compresses distant rows/columns vertically/horizontally, shrinking far-edge digits below `8x8` stroke resolution and turning printed `1`/`7` or rotated loops ambiguous. | Person 2's `_measure_angle_skew()` flags `edge_ratio < 0.45` or corner deviation `> 38 deg` and warns the user to hold the camera flatter above the page. |
| **4. Handwritten Digits & Pencil Contrasts** | Cursive styles, open `4`s/`8`s, hooked `1`s/`7`s, broken graphite strokes, and crossed-out eraser smudges differ substantially from printed Hershey/Arial fonts and synthetic `load_digits` samples. | Press `[p]` (or pass `--handwriting`) to activate Person 8's lower-contrast (`min_contrast=8.0`) pencil path and handwriting-weighted KNN; use `[t]` to correct remaining misreads live (`data/user_taught.npz`), or `--add-real` to build local printed/real-photo samples. Accuracy on unseen physical handwriting on real paper has **not yet been measured on real photos**. |
| **5. Misread Digits (Never Show a Wrong Solution as Certain)** | Optical confusion (e.g., `6` vs `8`, `5` vs `3`, `9` vs `4`) can create duplicate violations, mathematically unsolvable clue sets, low-confidence predictions, or—in the worst case—a different but still solvable board. | Look at what happens at runtime: **(a)** If `< 17` clues remain, OCR confidence is low (`avg_ocr_conf < 0.60` or `>= 6` cells `< 0.55`), duplicates remain unresolved, or `solve_sudoku` fails, `SafetyReport.ok` becomes `False`: `AppController` refuses to cache a solution and displays the red `WARNING:` banner instead of projecting wrong numbers. **(b)** If `solve_with_conflict_resolution()` drops conflicting/lowest-confidence clues (`>= 17` clues left) to recover a valid solve, the top HUD explicitly discloses `resolved N conflict` instead of pretending zero ambiguity. **(c)** **Fundamental limit:** If misreads produce a *valid-looking solvable alternative* grid at high confidence without rule conflicts, mathematical checking alone cannot detect the mistake — the user should visually verify unclear digits via blue scanning numbers / `[m]` console dump / `[t]` before relying on it. |

---

## 3. Empirical Validation Results

> **IMPORTANT — SYNTHETIC BENCHMARK ONLY:** The automated 60-case metrics below were produced on **synthetically generated & warped images** (`test_suite.py`), **NOT** real camera photographs of paper puzzles (`benchmark_type: "SYNTHETIC - not a real-paper result"`). Real-paper accuracy has not been measured yet because no real-paper photo dataset + `ground_truth_real.json` exists in this workspace yet.

### Test Environment (Fresh Run)
- **Date:** `2026-12-17`
- **Machine:** `Intel(R) Core(TM) i7-8850H CPU @ 2.60GHz` (`64-bit x86_64`)
- **OS & Python:** `Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44`, `Python 3.15.2` (`opencv-python`, `numpy`, `scikit-learn`)

### Dataset & KNN Classifier (`data/dataset_summary.json`)
- **Total Training Samples:** `16,289` (`64`-feature `8x8` binary patches: `5,225` printed/serif/Arial/webcam variants + `11,064` `load_digits` and handwriting-augmented samples; `0` stored user-taught samples cleanly in repo)
- **Classifier:** `KNeighborsClassifier(n_neighbors=3, weights="distance", metric="manhattan")`
- **5-Fold Stratified CV Accuracy:** `97.59% (+/- 0.21%)` (`build_time_sec: 18.117s`)

### Synthetic End-to-End Pipeline Benchmark (`python3 test_suite.py`)
*Label: **SYNTHETIC - not a real-paper result** (`20 puzzles x 3 simulated angles = 60 cases`)*

| Metric | Result |
| :--- | :--- |
| **Grid Detection Rate** | `60 / 60 (100.00%)` |
| **Overall 81-Cell Accuracy** | `4,860 / 4,860 (100.00%)` |
| **Clue Digit Accuracy** | `1,809 / 1,809 (100.00%)` |
| **Full-Puzzle Solve Rate** | `60 / 60 (100.00%)` |
| **Average Time per Puzzle** | `64.28 ms` |

#### Per-Angle Breakdown (Synthetic)
| Angle Preset | Cell Accuracy | Digit Accuracy | Puzzles Solved | Avg Time |
| :--- | :--- | :--- | :--- | :--- |
| `angle0_flat` | `100.00%` | `100.00%` | `20 / 20` | `68.51 ms` |
| `angle1_moderate` | `100.00%` | `100.00%` | `20 / 20` | `65.48 ms` |
| `angle2_tilted` | `100.00%` | `100.00%` | `20 / 20` | `58.86 ms` |

#### Module Integration Checks (`verify_interactive_modules`)
- `person1_temporal_smoothing`: **PASS**
- `person6_checker_accuracy`: **PASS**
- `person7_hint_sequential`: **PASS**
- `person10_safeguards`: **PASS**
- `person5_10_conflict_resolution`: **PASS**
- `person3_model_loaded`: **PASS**
- `person8_handwriting_mode`: **PASS** *(verifies faint pencil contrast handling, `[p]` model toggle, gap dilation, and zero interference with printed-mode thresholds)*

### How to Run Real-Paper Collection & Evaluation (Persons 4 & 9)
1. **Collect real puzzle photos** (flat, moderate, tilted; good lighting and natural variations) into a folder (e.g., `real_puzzles/`), paired with a hand-typed `ground_truth_real.json` mapping each image filename to its `angle` and `9x9` `clues`.
2. **Benchmark honestly on real paper (do not mix with synthetic):**
   - Printed: `python3 test_suite.py --real real_puzzles`
   - Handwritten: `python3 test_suite.py --real real_puzzles --handwriting`
3. **Feed real training cells into `data/user_taught.npz`:**
   - `python3 dataset_builder.py --add-real real_puzzles --retrain`
