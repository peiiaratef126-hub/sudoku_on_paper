# Sudoku on Paper — One-Page Engineering Plan (Person 10)

## 1. Project Overview & Strict Lab Compliance
**Goal:** Detect a printed or handwritten 9x9 Sudoku puzzle on tilted paper from a live webcam or static image, straighten it via homography, classify all 81 cells using a classical OpenCV + scikit-learn pipeline, solve via MRV backtracking, and project AR overlays back onto the live sheet in real time.

**Allowed Stack Only:** Python 3, OpenCV (`cv2`), NumPy, and `scikit-learn` (`KNeighborsClassifier` + `load_digits` for handwritten bootstrap). Zero external OCR engines (no Tesseract/EasyOCR) and zero deep learning frameworks.

> **Benchmark Status Disclaimer (Updated 2026-12-17):** All automated accuracy metrics currently recorded in `test_puzzles/benchmark_results.json` come from `test_suite.py`'s **SYNTHETIC — not a real-paper result** benchmark on `Intel(R) Core(TM) i7-8850H CPU @ 2.60GHz` (`Linux-7.3.8-300.fc45.x86_64`, `Python 3.15.2`): **60/60 (100.00%)** solve rate across 20 generated puzzles x 3 angles at **64.28 ms** avg/puzzle, with **7/7** module checks passing. Real-paper evaluation requires collecting labeled photos and running `python3 test_suite.py --real <FOLDER>`.

---

## 2. Team Role Ownership & Code Mapping

| Role | Owner Title | Module / File | Core Responsibility |
| :--- | :--- | :--- | :--- |
| **Person 1** | Grid finder | `sudoku_modules.py` (`detect_grid_contour`, `GridFinder`) | Adaptive threshold + morphological close + `RETR_TREE` quad filtering + corner ordering + 5-frame temporal averaging (`jump_threshold=65px`). |
| **Person 2** | Page straightener | `sudoku_modules.py` (`warp_grid`, `unwarp_overlay`, `map_point_to_cell`, `_measure_angle_skew`, `_measure_page_curvature`), `main.py` (`on_mouse`) | Forward homography to `450x450`, inverse homography back onto the live frame, perspective click-to-cell mapping, and skew/bow geometry checks. |
| **Person 3** | Digit reader | `sudoku_modules.py` (`slice_cells`, `preprocess_cell_digit`, `DigitReader`, `OCRMajorityVoter`) | Slices `450x450` into 81 `50x50` cells (18% margin), cleans noise, rejects border/aspect/area artifacts, extracts `RETR_CCOMP` hole & ink descriptors, classifies `8x8` KNN patches with geometric `1`/`6`/`9` disambiguation, stabilizes reads via 5-frame voting, and refits KNN live in `[t]`. |
| **Person 4** | Dataset lead | `dataset_builder.py` (`generate_printed_dataset`, `build_and_train`, `add_real_photos_to_dataset`), `sudoku_modules.py` (`load_user_taught_samples`, `append_user_taught_sample`) | Synthesizes printed fonts (`OPENCV_FONT_FAMILIES`, serif `COMPLEX`/`TRIPLEX`, sans-serif Arial glyphs, webcam blur/contrast), supports `--add-real PATH` cell cutting from labeled real photos into `data/user_taught.npz`, and trains `KNeighborsClassifier(n_neighbors=3, weights="distance", metric="manhattan")`. |
| **Person 5** | Solver and screen | `sudoku_modules.py` (`solve_sudoku`, `solve_with_conflict_resolution`, `SudokuSessionState`, overlays), `main.py` (`AppController`) | MRV bitmask backtracking solver, session solution cache, scanning/solve/train overlays, and per-frame controller orchestration. |
| **Person 5b** | App shell *(Presenter: Person 7)* | `main.py` (`parse_args`, `open_image_dialog`, `render_startup_screen`, `select_startup_mode`, `run_interactive_loop`, `run_static_image`, `main`) | CLI flags (`--image`, `--handwriting`, `--yes-consent`, `--no-gui`), startup selector GUI, native file picker, and OpenCV/headless event loop. |
| **Person 6** | Checker | `sudoku_modules.py` (`_count_peer_conflicts`, `resolve_ocr_conflicts`, `find_rule_conflicts`, `check_user_entries`, `render_checker_overlay`) | Cleans conflicting duplicate OCR candidates and compares newly written user entries against the cached valid solution, highlighting errors in red. |
| **Person 7** | Hint mode | `sudoku_modules.py` (`reveal_next_hint`, `render_hint_overlay`) | Tracks revealed hints and surfaces one valid missing digit at a time (recommended to co-present **Person 5b - App shell**). |
| **Person 8** | Handwriting | `sudoku_modules.py` (`normalize_digit_stroke`, `apply_handwriting_augmentation`, `DigitReader._ensure_handwriting_model`), `dataset_builder.py` (`generate_handwriting_dataset`) | Integrates `load_digits` + pen thickness/slant/rotation/wave augmentations, `[p]` / `--handwriting` pencil-tuned extraction (`min_contrast=8.0`), and a dedicated handwriting-weighted KNN path leaving printed mode unchanged. |
| **Person 9** | Test lead | `test_suite.py` (`generate_test_dataset`, `verify_interactive_modules`, `run_benchmark`, `run_real_benchmark`) | Generates 60 synthetic perspective tests (`SYNTHETIC - not a real-paper result`), runs 7 module integration checks, and provides `--real PATH` (`ground_truth_real.json`) per-angle accuracy/solve/latency reporting. |
| **Person 10** | Report and risks | `sudoku_modules.py` (`SafetyReport`, `evaluate_runtime_safety`, `draw_safety_banner`), `main.py` (`request_camera_consent`), `docs/` | Displays pre-webcam privacy/consent prompt (`--yes-consent` bypass), inspects lighting/skew/curvature/OCR confidence/unsolvable boards, blocks false solution certainty with warnings, and documents risks/limits. |

---

## 3. Data Flow & Caching Architecture

```
[Webcam Privacy Consent (Person 10)] -> Camera / Image Frame
    -> [Person 1] GridFinder (5-frame avg) -> [Person 2] warp_grid (450x450)
          |
          +-> Solution Cached & Mode in {s, h} (and same [p] mode)?
                |-- YES: Skip OCR & Backtracking -> Render cached overlay -> [Person 2] unwarp_overlay
                +-- NO : [Person 3 + 8] slice_cells + Otsu/Adaptive + 8x8 KNN (+ [p] pencil/handwriting path)
                              |
                              v
                         [Person 10 + 2 + 6] evaluate_runtime_safety (lighting, angle, curvature, <17 clues, duplicates, conf)
                              |-- Warnings / Unsolvable -> Red WARNING banner (do NOT cache wrong solution as certain)
                              +-- Safe / Clean          -> [Person 5] solve_sudoku (MRV) -> Cache clues + solution
```

---

## 4. Real-Data & CLI Tools Quick Reference
- **Live / Image App:** `python3 main.py` (`--image PATH`, `--handwriting`, `--yes-consent`, `--mode s|c|h|t|m`, `--no-gui`)
- **Synthetic Benchmark + 7 Checks:** `python3 test_suite.py` *(explicitly labeled `SYNTHETIC - not a real-paper result`)*
- **Real-Photo Benchmark:** `python3 test_suite.py --real <FOLDER>` *(reads `<FOLDER>/ground_truth_real.json`)*
- **Append Real Labeled Cells:** `python3 dataset_builder.py --add-real <FOLDER>` *(cuts cells into `data/user_taught.npz`; pass `--retrain` to update `models/knn_sudoku.pkl`)*

---

## 5. Interactive Controls Quick Reference
- `[s]` **Solve Mode**: Projects all missing digits in green onto the tilted paper.
- `[c]` **Checker Mode**: Highlights incorrect user-written digits in red.
- `[h]` **Hint Mode**: Reveals one valid missing digit per press.
- `[p]` **Handwriting / Pencil Mode**: Toggles Person 8's lower-contrast (`min_contrast=8.0`) handwriting KNN path live without altering printed-digit weights.
- `[t]` **Train/Correct Mode**: Click any cell on the paper and press `1–9` to update KNN live (`data/user_taught.npz`).
- `[m]` **Minimal Working Version**: Prints the 81 read cells formatted neatly as a 9x9 ASCII grid in the console.
- `[o]` **Open Image**: Opens a native file dialog (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`).
- `[v]` **Live Webcam**: Switches to webcam (triggers Person 10 consent notice before capture if not yet granted).
- `[w]` **Save Solved Image**: Saves the current rendered frame to `solved_output.png`.
- `[r]` **Reset**: Clears corner buffer, OCR buffer, cached clues/solution, and hints.
- `[q]` **Quit**: Releases camera and closes windows.
