# Architecture — Sudoku on Paper

## Overview

**Sudoku on Paper** is a real-time classical computer vision and machine learning application built with Python, OpenCV (`cv2`), NumPy, and `scikit-learn` (`KNeighborsClassifier` and `load_digits`). It detects a 9x9 Sudoku grid from a live webcam feed or static image, rectifies perspective tilt via homography, classifies digits using an 8x8 binary patch KNN model with geometric post-filtering, solves the puzzle via Minimum Remaining Values (MRV) bitmask backtracking, and projects interactive augmented-reality (AR) overlays back onto the page.

For detailed team role mappings, viva notes, the risk register, and benchmark metrics, see the project documentation in `docs/`:

- [docs/ONE_PAGE_PLAN.md](docs/ONE_PAGE_PLAN.md) — Role ownership map, quick-reference CLI/controls, and data flow summary
- [docs/REPORT_AND_RISKS.md](docs/REPORT_AND_RISKS.md) — Risk register, failure modes, webcam privacy/consent, and empirical validation results

---

## Core Components

### 1. Application Shell & Controller (`main.py`)
- **CLI & Startup Launcher (`parse_args`, `_can_open_cv_gui`, `select_startup_mode`, `select_startup_mode_terminal`, `open_image_dialog`):** Parses `--image`, `--camera`, `--mode`, `--minimal`, `--no-gui`, `--handwriting`, `--yes-consent`, and `--model`. Probes OpenCV GUI availability in a subprocess before opening windows, falling back to terminal prompts or headless output when no display is available.
- **Privacy Gate (`request_camera_consent`):** Displays a GUI or terminal consent notice before constructing `cv2.VideoCapture` (bypassable with `--yes-consent`).
- **Frame & Mode Orchestrator (`AppController`, `run_interactive_loop`, `run_static_image`):** Manages switching between live webcam (`[v]`) and static images (`[o]`), maps keyboard shortcuts (including Arabic layout mapping via `key_to_char`), handles mouse click selection (`on_mouse`), and coordinates `SudokuSessionState`.

### 2. Computer Vision, OCR, Solver & Safety (`sudoku_modules.py`)
- **Grid Localization (`detect_grid_contour`, `GridFinder`):** Uses adaptive Gaussian thresholding, morphological closing, and padded `RETR_TREE` contour detection with internal cell-count scoring to ignore outer paper borders. `GridFinder` smooths the 4 ordered corners over a 5-frame buffer while the page is held still.
- **Perspective Geometry (`warp_grid`, `unwarp_overlay`, `map_point_to_cell`, `_measure_angle_skew`, `_measure_page_curvature`):** Warps the detected quadrilateral to a `450x450` square (`50x50` per cell), warps overlays back to camera coordinates via inverse homography, maps `[t]` click coordinates into `(row, col)`, and computes skew and page-bow metrics.
- **Digit Extraction & Classification (`slice_cells`, `preprocess_cell_digit`, `DigitReader`, `OCRMajorityVoter`):** Crops each cell with an 18% margin, denoises via `2x2` morphological opening and `Otsu & adaptive` thresholding, rejects border-line artifacts, preserves holes via `RETR_CCOMP`, and extracts a centered `8x8` (`64`-feature) binary patch. `DigitReader` batches non-empty cells into `KNeighborsClassifier(n_neighbors=3, weights="distance", metric="manhattan")`, disambiguates `1`/`5`/`6`/`8`/`9` in `_apply_geometric_filter`, supports live `[t]` retraining (`teach_cell`, persisted via `load_user_taught_samples` / `append_user_taught_sample`), and stabilizes live reads across 5 frames via `OCRMajorityVoter`.
- **Handwriting Path (`normalize_digit_stroke`, `apply_handwriting_augmentation`, `DigitReader._ensure_handwriting_model`):** Activated via `[p]` or `--handwriting`; lowers contrast thresholds (`min_contrast=8.0`), normalizes thin/broken strokes, and lazily builds a separate handwriting-weighted KNN (`k >= 5`) using `load_digits` and synthetic stroke/slant/wave augmentations without altering the printed-digit model.
- **Solver, Checker, Hints & Safety (`solve_sudoku`, `solve_with_conflict_resolution`, `check_user_entries`, `reveal_next_hint`, `evaluate_runtime_safety`, `draw_safety_banner`):** Validates uniqueness, resolves low-confidence OCR conflicts when `>= 17` clues remain, solves via MRV bitmask backtracking, caches `SudokuSessionState`, renders mode overlays (`render_solution_overlay`, `render_checker_overlay`, `render_hint_overlay`, `render_train_overlay`, `render_scanning_overlay`), and surfaces runtime warnings via `SafetyReport`.

### 3. Dataset Builder & Offline Training (`dataset_builder.py`)
- Generates printed font samples (`OPENCV_FONT_FAMILIES`, `SERIF_FONT_FAMILIES`, sans-serif/typographic variants, and blurred/low-contrast webcam simulations) plus handwriting augmentations from `load_digits`.
- Supports ingesting labeled real puzzle photos into `data/user_taught.npz` via `--add-real` (`add_real_photos_to_dataset`), runs 5-fold stratified cross-validation, and writes `data/X.npy`, `data/y.npy`, `data/dataset_summary.json`, and `models/knn_sudoku.pkl`.

### 4. Benchmark & Integration Suite (`test_suite.py`)
- Generates 20 unique-solution synthetic puzzles at 3 perspective angles (`60` test cases in `test_puzzles/`), runs 7 module integration checks (`verify_interactive_modules`), and supports real-photo evaluation via `--real` (`run_real_benchmark`).

---

## Data Flow

```mermaid
flowchart TD
    Input["Camera Feed or Image File (main.py)"] --> Consent{"Webcam Source?"}
    Consent -- Yes --> Gate["request_camera_consent (Person 10)"]
    Gate --> GF
    Consent -- No --> GF["GridFinder.find (5-frame still avg)"]

    GF -- "Corners (4x2)" --> Warp["warp_grid -> 450x450 + M_fwd / M_inv"]
    GF -- "Not found" --> Safety

    Warp --> CacheCheck{"Cached Solution & Solve/Hint Mode?"}
    CacheCheck -- "Yes (Fast Path)" --> Overlay
    CacheCheck -- "No (or periodic refresh / c, t, m)" --> OCR["slice_cells -> preprocess_cell_digit -> DigitReader.read_grid"]

    OCR --> Voter["OCRMajorityVoter (5-frame mode in live video)"]
    Voter --> Safety["evaluate_runtime_safety (lighting, skew, curvature, confidence)"]

    Safety -- "Warnings / Unsolvable" --> Banner
    Safety -- "Valid / Conflict-Resolved" --> Solve["solve_sudoku (MRV Bitmask Backtracking) -> SudokuSessionState"]
    Solve --> Overlay

    Overlay["Mode Overlay: Solve (s), Checker (c), Hint (h), Train (t), Scan"] --> Unwarp["unwarp_overlay (M_inv -> original frame)"]
    Unwarp --> Banner["draw_safety_banner + FPS HUD"]

    TrainKey["Train Mode Click + Key 1-9"] --> Teach["DigitReader.teach_cell -> data/user_taught.npz & models/knn_sudoku.pkl"]
    Builder["dataset_builder.py"] --> Model["data/X.npy, data/y.npy -> models/knn_sudoku.pkl"]
    Model -. "Loaded at startup" .-> OCR
```

---

## Folder Structure

```text
sudoku_on_paper/
├── main.py                  # CLI entrypoint, startup UI, webcam consent, AppController event loop
├── sudoku_modules.py        # GridFinder, perspective warps, DigitReader, MRV solver, checker, hints, safety
├── dataset_builder.py       # Synthetic + load_digits + real-photo dataset builder and KNN trainer
├── test_suite.py            # 60-case synthetic benchmark, 7 module checks, and --real evaluator
├── requirements.txt         # Runtime Python dependencies (opencv-python, numpy, scikit-learn)
├── README.md                # Usage guide, shortcuts, and quick start
├── ARCHITECTURE.md          # System architecture, components, data flow, and folder layout
├── PROJECT_BRIEF.md         # Detailed project briefing and implementation notes
├── ROLES.md                 # Capstone 10-role ownership breakdown and viva guide
├── docs/
│   ├── ONE_PAGE_PLAN.md     # Role ownership table and control summary
│   └── REPORT_AND_RISKS.md  # Technical report, risk register, and benchmark metrics
├── data/
│   ├── X.npy                # Training feature matrix (8x8 flattened binary patches)
│   ├── y.npy                # Training digit labels (1..9)
│   ├── dataset_summary.json # Training sample counts and 5-fold CV accuracy
│   └── user_taught.npz      # Persistent user-corrected / real-photo cell samples
├── models/
│   └── knn_sudoku.pkl       # Pickled KNeighborsClassifier and training arrays
└── test_puzzles/
    ├── puzzle_*.png         # 60 synthetic benchmark puzzle images (20 puzzles x 3 angles)
    ├── ground_truth.json    # Ground-truth clues and solutions for synthetic puzzles
    └── benchmark_results.json # Latest synthetic benchmark and module check results
```
