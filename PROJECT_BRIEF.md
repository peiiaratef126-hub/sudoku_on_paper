# Project Briefing: Sudoku on Paper

## 1. Overview
**Sudoku on Paper** is a local desktop and CLI Computer Vision application built as a *Computational Perception Capstone Project*. It detects a 9x9 Sudoku puzzle on paper from a live webcam feed or an uploaded/static image, corrects perspective tilt via homography, reads printed and handwritten digits using classical image processing and a lightweight K-Nearest Neighbors (`KNeighborsClassifier`) model, solves the puzzle via Minimum Remaining Values (MRV) backtracking, and projects augmented-reality (AR) overlays back onto the tilted paper in real time.

- **Target Users:** Students, puzzle solvers, and CV lab reviewers/evaluators demonstrating real-time classical computer vision without deep learning or external OCR engines (no Tesseract or EasyOCR).
- **Problem Solved:** Real-time paper puzzle perception under camera tilt, frame jitter, uneven lighting, grid-border bleed, and minor single-frame/single-cell OCR errors (`1` vs `6`, `6` vs `9`, `5` vs `8`), plus interactive checking (`[c]`), step-by-step hints (`[h]`), and persistent on-device model correction (`[t]`).

---

## 2. Tech Stack
- **Language:** Python `3.15.2` (verified on Linux; no compiled extensions in repo).
- **Core Libraries (`requirements.txt`):**
  - `opencv-python` (`5.1.0.95` / `cv2.__version__ == "5.1.0"`) — video capture, contour detection, perspective warps, morphological ops, Otsu/adaptive thresholding, and HighGUI windows/overlays.
  - `numpy` (`2.5.5`) — vectorized image/feature manipulation, voting, curvature checks, and `.npy`/`.npz` persistence.
  - `scikit-learn` (`1.10.0`) — `KNeighborsClassifier`, `load_digits` (handwriting bootstrap), `StratifiedKFold`, and `cross_val_score`.
- **Standard Library Modules Used:** `argparse`, `collections.deque`, `dataclasses`, `json`, `os`, `pickle`, `subprocess`, `sys`, `time`, `typing`, plus optional `tkinter.filedialog` (with Linux `zenity` subprocess and terminal `input()` fallbacks).
- **Database / External Storage:** None. All datasets, models, and ground truth are stored locally as flat files (`data/`, `models/`, `test_puzzles/`).
- **Build / Deploy Tooling:** None (direct `pip install -r requirements.txt` and `python <script>.py` execution). No `.git` repository exists in the project directory.

---

## 3. Project Structure

```text
sudoku_on_paper/
├── PROJECT_BRIEF.md               # This project briefing
├── requirements.txt               # Python dependencies (opencv-python, numpy, scikit-learn)
├── main.py                        # Entrypoint: CLI, startup mode selector, live/static unified GUI loop (849 lines)
├── sudoku_modules.py              # Core CV, OCR, MRV solver, checker, hints, and runtime safety modules (1,649 lines)
├── dataset_builder.py             # Synthetic printed/Arial/serif/webcam + load_digits dataset builder & KNN trainer (506 lines)
├── test_suite.py                  # Automated 20-puzzle x 3-angle (60-case) generator & end-to-end benchmark (599 lines)
├── data/
│   ├── X.npy                      # Training feature matrix: shape (16289, 64), float32 binary {0.0, 1.0}
│   ├── y.npy                      # Training labels: shape (16289,), int32 in 1..9
│   ├── dataset_summary.json       # Build metadata, class counts, 5-fold CV accuracy, build time
│   └── user_taught.npz            # Created on demand when user saves [t] corrections (X, y arrays)
├── models/
│   └── knn_sudoku.pkl             # Pickled trained KNeighborsClassifier + X/y/k/feature_size/user_taught_count
├── test_puzzles/
│   ├── puzzle_01_angle0_flat.png ... puzzle_20_angle2_tilted.png   # 60 generated benchmark images
│   ├── ground_truth.json          # Clues and solutions for all 60 test cases
│   └── benchmark_results.json     # Latest automated test_suite.py metrics & module check statuses
└── docs/
    ├── ONE_PAGE_PLAN.md           # Role ownership table, data flow diagram, key shortcut reference (58 lines)
    └── REPORT_AND_RISKS.md        # Architecture summary, failure mode risk register, empirical metrics (62 lines)
```

---

## 4. Architecture
The codebase is partitioned into explicit ownership blocks matching **10 capstone team roles** (`# PERSON 1` through `# PERSON 10`), connected in a sequential frame-processing and caching pipeline:

```text
Input Frame (Webcam [v] / Uploaded Image [o] / CLI --image)
  │
  ▼
[Person 1] GridFinder (detect_grid_contour + 5-frame corner moving average)
  │  └─ RETR_TREE + internal cell-count scoring rejects outer A4 paper margin
  ▼
[Person 2] warp_grid (450x450 homography, 50x50 cells)
  │
  ├── Fast Path (cached_solution != None & mode in {'s', 'h'}):
  │     Skip OCR & solver ─▶ Render cached overlay ─▶ [Person 2] unwarp_overlay
  │
  └── OCR Path (scanning OR mode in {'c', 't', 'm'}):
        [Person 3 + 8] slice_cells (18% / 9px margin -> 32x32)
          -> 2x2 MORPH_OPEN on inverted gray -> Otsu & adaptiveThreshold (21, 3)
          -> border/aspect/area artifact rejection -> contour-mask hole preservation
          -> square pad -> 8x8 binary patch (64 features)
          -> batched KNeighborsClassifier(k=3, weights='distance', metric='manhattan')
          -> geometric post-filter (_apply_geometric_filter: 1/6/9 via aspect_ratio, RETR_CCOMP holes, top/bottom ink)
          -> [Live mode] OCRMajorityVoter (5-frame rolling per-cell mode, waits >=3 frames)
          ▼
        [Person 10] evaluate_runtime_safety (brightness, contrast, angle skew, curvature, clue count, conflicts)
          ├─ Needs resolution & >=17 clues ─▶ [Person 5] solve_with_conflict_resolution (Stage 1 dups, Stage 2 <=6 drops)
          ├─ Warnings remain ─▶ draw_safety_banner (width-scaled HUD, no fake solution cached)
          └─ Safe ─▶ [Person 5] solve_sudoku (MRV bitmask backtracking) ─▶ cache clues & solution
```

### Design Patterns in Use
- **Stateful Pipeline Controller (`AppController` in `main.py`):** Coordinates source switching (`camera` vs `image`), frame processing, mouse callbacks, keyboard commands, and `SudokuSessionState` caching.
- **Temporal Stabilization (`deque(maxlen=5)`):** Used twice—`GridFinder` smooths 4 polygon corners (resetting on displacement `> 65.0` px or `> 2` missed frames), and `OCRMajorityVoter` computes per-cell mode across 5 OCR frames with a `0.01` latest-frame tie-breaker.
- **Batch Inference + Solution Caching:** All non-empty cells in a grid are stacked into a single `(N, 64)` batch for `predict_proba` / `kneighbors`; once solved, `cached_solution` locks so `[s]` and `[h]` run solely perspective warps at high FPS until `[r]` reset or `[o]`/`[v]` source switch.

---

## 5. Entry Points and Core Flows

### Primary Entry Points
- **`main.py` (`main()`):** Main user application supporting live webcam, startup mode launcher, static `--image`, minimal `--mode m`/`--minimal`, and headless `--no-gui`.
- **`dataset_builder.py` (`build_and_train()`):** Offline dataset generation and KNN training script; must be run before `main.py` or `test_suite.py` if `models/knn_sudoku.pkl` does not exist.
- **`test_suite.py` (`run_benchmark()`):** Generates the 60-case synthetic test set and runs end-to-end accuracy, latency, and module integration checks.

### Core Flows
1. **Startup & Source Selection (`main.py`):**
   - If `--image` is provided, `run_static_image()` calls `controller.load_image_file()` (with automatic `24px` light-gray border fallback if a tightly cropped grid fails contour detection), then either prints and exits (`--no-gui`) or opens `run_interactive_loop()`.
   - If `--image` is omitted, `select_startup_mode()` runs `_can_open_cv_gui()` in a child subprocess. If HighGUI works, it opens the clickable `"Sudoku on Paper - Select Mode"` window (`[1]` Webcam / `[2]` Upload Image / `[q]` Quit); if X11/Qt display is unavailable, it falls back to `select_startup_mode_terminal()`.
2. **Live Scan, Majority Voting & Conflict-Resilient Solving (`AppController.process_frame`):**
   - `GridFinder.find()` locates and smooths the 4 grid corners; `warp_grid()` rectifies to `450x450`.
   - `DigitReader.read_grid()` classifies all 81 cells; in live camera mode, `OCRMajorityVoter` collects at least `3` frames (rolling up to `5`) while `render_scanning_overlay()` draws blue/orange live OCR digits in cell top-left corners.
   - `evaluate_runtime_safety()` checks lighting, skew, curvature, and solvability; if minor OCR duplicates or non-duplicate errors occur (`clue_count >= 17`), `solve_with_conflict_resolution()` drops conflicting/lowest-confidence clues (Stage 1 duplicates, Stage 2 up to 6 drops) and caches the MRV solution.
3. **Interactive Modes (`AppController.handle_key`):**
   - `[s]` Solve Mode: `render_solution_overlay()` draws missing digits in green only on cells where `clue_grid[r, c] == 0`, inverse-warped onto the paper via `unwarp_overlay()`.
   - `[c]` Checker Mode: Re-reads live paper every frame, compares user-written digits against `cached_solution` (or rule duplicates if unsolved) via `check_user_entries()`, highlighting wrong cells in red and valid ones in green.
   - `[h]` Hint Mode: Calls `reveal_next_hint()` to append one unrevealed missing cell (MRV priority) per keypress.
   - `[t]` Train/Correct Mode: Mouse click maps frame coordinates via `map_point_to_cell()` into `(row, col)`; pressing keys `1–9` invokes `DigitReader.teach_cell()`, persisting the 64-D sample to `data/user_taught.npz`, replicating 3x in memory, refitting KNN, saving `models/knn_sudoku.pkl`, and invalidating the board cache.
   - `[o]` / `[v]` / `[w]`: Opens a native file dialog (`tkinter` → `zenity` → terminal `input()`), switches back to live webcam (releasing/re-opening `cv2.VideoCapture`), or saves `last_display` to `solved_output.png`.
4. **Offline Dataset Build & Training (`dataset_builder.py`):**
   - Renders printed digits (`OPENCV_FONT_FAMILIES` + italics, `SERIF_FONT_FAMILIES` `COMPLEX`/`TRIPLEX` at `34x34`, `render_sans_serif_arial_digit`, `render_typographic_variant`, plus `_simulate_webcam_cell` blurred/low-contrast variants).
   - Appends `sklearn.datasets.load_digits` (`1..9` re-normalized via `preprocess_cell_digit`) and `apply_handwriting_augmentation` variants, merges any `data/user_taught.npz` samples (replicated 3x), evaluates 5-fold stratified CV, and saves `data/X.npy`, `data/y.npy`, `data/dataset_summary.json`, and `models/knn_sudoku.pkl`.

---

## 6. Data Models / Schema

### In-Memory Dataclasses (`sudoku_modules.py`)
- **`SudokuSessionState`**:
  - `mode: str = "s"` (`'s'`, `'c'`, `'h'`, `'t'`, `'m'`)
  - `cached_clues: Optional[np.ndarray]` (`(9, 9)` `int32` array, `0` = empty)
  - `cached_solution: Optional[np.ndarray]` (`(9, 9)` `int32` array)
  - `revealed_hints: List[Tuple[int, int]]`
  - `selected_cell: Optional[Tuple[int, int]]`
  - `status_note: str`
- **`SafetyReport`**:
  - `ok: bool`
  - `warnings: List[str]`
  - `metrics: Dict[str, float]` (`brightness`, `grid_area_ratio`, `board_contrast_std`, `edge_ratio`, `max_angle_dev_deg`, `curvature_score`, `clue_count`, `avg_ocr_conf`, `low_conf_cells`, `dropped_conflict_cells`, `resolved_clue_count`)
  - `resolved_grid: Optional[np.ndarray]`
  - `dropped_cells: List[Tuple[int, int]]`

### On-Disk File Schemas
- **`data/X.npy` & `data/y.npy`**: `X` shape `(16289, 64)` `float32` binary `{0.0, 1.0}`; `y` shape `(16289,)` `int32` values `1..9`.
- **`data/user_taught.npz`** (created upon persistent `[t]` correction): NPZ archive with `X` (`float32`, `(N, 64)`) and `y` (`int32`, `(N,)`).
- **`models/knn_sudoku.pkl`**: Python `pickle` dict with keys `['model', 'X', 'y', 'k', 'feature_size', 'user_taught_count']`. Current model: `KNeighborsClassifier(metric='manhattan', n_neighbors=3, weights='distance')`, `k=3`, `feature_size=64`, `user_taught_count=0`.
- **`data/dataset_summary.json`**: JSON summary (`total_samples`, `printed_samples`, `handwriting_and_augmented_samples`, `user_taught_samples`, `feature_dim`, `n_neighbors`, `cv_5fold_accuracy_mean`, `cv_5fold_accuracy_std`, `class_counts`, `build_time_sec`).
- **`test_puzzles/ground_truth.json`**: JSON list of 60 entries (`puzzle_id`, `angle`, `image_path`, `clues` 9x9 list, `solution` 9x9 list).
- **`test_puzzles/benchmark_results.json`**: JSON summary (`total_cases`, `grid_detected`, `cell_accuracy_pct`, `digit_accuracy_pct`, `solve_rate_pct`, `puzzles_solved`, `avg_time_ms`, `per_angle`, `module_checks`, `failures`).

---

## 7. APIs and Integrations
- **Web / Network APIs & External Services:** None. Runs 100% offline locally after `pip` package installation.
- **Hardware / Desktop OS Integrations:**
  - **Camera:** `cv2.VideoCapture(args.camera)` (default index `0`; host has `/dev/video0` and `/dev/video1`).
  - **Native File Dialog:** `tkinter.filedialog.askopenfilename` (primary), `/usr/bin/zenity --file-selection` subprocess (Linux fallback when `python3-tkinter` is missing), and terminal `input()` fallback.
  - **Environment Variables Checked:** `DISPLAY` and `WAYLAND_DISPLAY` (checked in `_can_open_cv_gui()` on POSIX before spawning OpenCV's Qt probe). No API keys, tokens, or secrets exist.

---

## 8. Conventions
- **Mandatory 10-Role Banner Comments:** Every code section across `sudoku_modules.py`, `dataset_builder.py`, `main.py`, and `test_suite.py` is separated by exact 5-line comment banners assigning ownership to the 10 roles (`PERSON 1: Grid finder` through `PERSON 10: Report and risks`) with a single-line `# Responsibility:` description.
- **Strict Stack Compliance:** Only Python stdlib, `cv2`, `numpy`, and `scikit-learn` (`KNeighborsClassifier`, `load_digits`, `StratifiedKFold`, `cross_val_score`). Do not introduce Tesseract, EasyOCR, Pillow, or deep learning dependencies.
- **Naming & Formatting:** `snake_case` functions/variables, `PascalCase` classes, `UPPER_CASE` module constants (`WARP_SIZE = 450`, `CELL_SIZE = 50`, `FEATURE_DIM = 64`), Python type annotations, and docstrings on functions/classes.
- **Error Handling & Safeguards:** No bare crashes on missing camera/display/files—returns structured `SafetyReport` warnings, falls back to terminal menus/headless output when GUI displays fail, and blocks caching of unsolvable or `< 17`-clue reads.
- **Testing Approach:** Synthetic end-to-end suite (`test_suite.py`) generating 20 unique-solution puzzles × 3 angles plus 6 unit-level module integration checks (`verify_interactive_modules`), alongside CLI `--no-gui` smoke tests.

---

## 9. How to Run
Run all commands from inside the project directory (`cd /home/pierreatef/sudoku_on_paper`), since default paths (`models/knn_sudoku.pkl`, `data/`, `test_puzzles/`) are relative to the working directory:

```bash
cd /home/pierreatef/sudoku_on_paper

# 1. Install dependencies
pip install -r requirements.txt

# 2. Build dataset and train/save KNN model (required once, or to rebuild)
python dataset_builder.py

# 3. Run automated 60-case benchmark + 6 module integration checks
python test_suite.py

# 4. Launch app with startup mode selector ([1] Webcam / [2] Upload Image)
python main.py

# 5. Launch directly on a static image (interactive GUI)
python main.py --image test_puzzles/puzzle_01_angle2_tilted.png

# 6. Headless static solve or minimal 9x9 console print
python main.py --image test_puzzles/puzzle_01_angle0_flat.png --mode s --no-gui
python main.py --image test_puzzles/puzzle_01_angle0_flat.png --minimal --no-gui

# Optional CLI flags: --camera <idx>  --model <path>  --mode {s,c,h,t,m}
```

---

## 10. Current State
- **What Works (Verified):**
  - `dataset_builder.py` built `16,289` balanced samples (`5,225` printed + `11,064` handwritten/augmented); 5-fold stratified CV accuracy: `97.59% (+/- 0.21%)`.
  - `test_suite.py` (`test_puzzles/benchmark_results.json`): `60/60` grid detection (`100.0%`), `4,860/4,860` cell accuracy (`100.0%`), `1,809/1,809` clue digit accuracy (`100.0%`), `60/60` puzzles solved (`100.0%`), `99.46 ms` average per puzzle, and all 6 module checks (`person1_temporal_smoothing`, `person6_checker_accuracy`, `person7_hint_sequential`, `person10_safeguards`, `person5_10_conflict_resolution`, `person3_model_loaded`) passing.
  - All interactive modes (`[s]`, `[c]`, `[h]`, `[t]`, `[m]`, `[o]`, `[v]`, `[w]`, `[r]`, `[q]`), startup mode selector, `user_taught.npz` persistence, two-stage conflict resolution, and `1` vs `6` / `6` vs `9` geometric post-filtering verified.
- **Incomplete / Limitations / Technical Debt:**
  - **Real-world physical handwriting & curved pages:** Benchmark accuracy is measured on synthetic renders of OpenCV fonts; unseen real-world webcam lighting, severe glare, curved pages, or idiosyncratic handwriting have not been benchmarked quantitatively on physical camera captures (`unclear` real-world solve rate without user `[t]` corrections).
  - **Documentation metric drift:** `docs/REPORT_AND_RISKS.md` still lists `84.10 ms` average latency from the prior run, whereas the latest `test_puzzles/benchmark_results.json` records `99.457 ms` (`99.46 ms`) after adding `top_ink`/`bottom_ink` checks.
  - **Hardcoded output filename on `[w]`:** `save_solved_image("solved_output.png")` overwrites `solved_output.png` in the current working directory.
  - **Unused FreeType stub in `dataset_builder.py`:** Lines 251–257 check `hasattr(cv2, "freetype")` and bind `_ = ft2` without using it to rasterize system `.ttf` fonts.
  - **Missing `python3-tkinter` on host:** On the current Fedora Python 3.15 environment, `import tkinter` raises `ModuleNotFoundError` unless `python3-tkinter` is installed via RPM, so `[o]` uses the `zenity` or terminal fallback.

---

## 11. Key Architectural Decisions
- **Pure Classical CV + `KNeighborsClassifier` (No Deep Learning / Tesseract):** Enforced by project lab rules; batching all non-empty cells into a single `predict_proba` / `kneighbors` call keeps KNN latency fast enough for real-time loops.
- **Nested Quad Filtering (`detect_grid_contour`):** Uses `cv2.RETR_TREE` and `_count_internal_cells()` to discard enclosing outer quads (`0.25 <= area_b / area_a <= 0.92`) so an A4 sheet edge on a dark desk is never warped instead of the 9x9 grid inside it.
- **`18%` Cell Crop Margin + `2x2` Opening + `Otsu & Adaptive` + No Erosion:** Trimming `9 px` per side (`32x32` crop) prevents thick 3x3 borders from leaking in; `2x2` `MORPH_OPEN` on inverted grayscale plus `bitwise_and(otsu_bin, adaptive_bin)` (`blockSize=21, C=3`) eliminates shadow false positives on empty cells; `cv2.erode` was intentionally removed from `preprocess_cell_digit` because eroding thin `6` loops turned them into `1`-like vertical strokes.
- **Tight 5% Square-Pad + `0.54` Binarization + Hole-Preserving Masking:** Using `bitwise_and(binary, contour_mask)` keeps holes inside `4`, `6`, `8`, `9` intact; a tight `5%` square margin with `0.54 * max` thresholding keeps `8x8` loops open.
- **Deterministic Geometric Post-Filter (`_apply_geometric_filter`):** Augments 8x8 KNN with `aspect_ratio`, `RETR_CCOMP` (`has_hole`, `hole_cy`, `hole_count`), and symmetric `top_ink` / `bottom_ink` ratios to resolve `1` vs `6`/`8`/`9` and `6` vs `9` confusion without changing `8x8` feature dimensionality.
- **Subprocess Display Probe (`_can_open_cv_gui`):** Prevents C++ Qt `SIGABRT` core dumps from killing the main process when `cv2.namedWindow` runs without an active X11 `DISPLAY`.

---

## 12. Gotchas
1. **Qt `xcb` Crash on Wayland Without `DISPLAY`:** The PyPI `opencv-python` `5.1.0.95` wheel bundles Qt with only the `xcb` platform plugin. On Linux/Wayland sessions where `DISPLAY` is unset, calling `cv2.namedWindow` directly aborts C++ Qt (`SIGABRT`, uncatchable by `try/except`). Always go through `_can_open_cv_gui()` before creating windows.
2. **Relative Working Directory Paths:** Default paths (`models/knn_sudoku.pkl`, `data/user_taught.npz`, `test_puzzles/`) are relative. Always run scripts from inside `sudoku_on_paper/`.
3. **`test_suite.py` Regenerates `test_puzzles/`:** Running `python test_suite.py` regenerates all 60 PNGs and overwrites `ground_truth.json` and `benchmark_results.json`.
4. **Live Camera Solution Lock (`[r]` Reset Required):** In `[s]` and `[h]` modes, once `cached_solution` locks (after `>= 3` `OCRMajorityVoter` frames), OCR and backtracking are skipped on subsequent frames for FPS performance. Swapping to a new physical puzzle requires pressing `[r]` (or `[o]`/`[v]`).
5. **`teach_cell` 3x Replication & Persistent Merging:** Every `[t]` user correction writes 1 sample to `data/user_taught.npz` and appends 3 copies to in-memory `X_train`/`y_train`; `user_taught_count` stored in `models/knn_sudoku.pkl` prevents duplicate re-appending when `DigitReader.load()` runs across restarts.
6. **`render_solution_overlay` Alias:** Originally named `render_solve_overlay`; both names now point to `render_solution_overlay` in `sudoku_modules.py` to keep backward compatibility.
7. **Preprocess `min_contrast` Thresholds Differ Slightly:** Runtime `DigitReader` uses default `min_contrast=16.0`, `dataset_builder.py` passes `16.0` for printed and `15.0` for handwritten/augmented samples, and `teach_cell` passes `15.0`.
