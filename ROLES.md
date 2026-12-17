# Sudoku on Paper — Team Role Ownership & Viva Guide

This document maps every file, class, function, and module section in the **Sudoku on Paper** codebase to the 10 fixed capstone team roles. All code comments and section banners follow this ownership map without changing runtime behavior.

---

## Role Ownership Table

| Person number | Role | Owner name | Files | Functions/classes | Approximate line ranges | Line count |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Grid finder | [NAME] | `sudoku_modules.py` | `order_corners`, `_quad_edge_lengths`, `_is_valid_quad`, `_count_internal_cells`, `detect_grid_contour`, `GridFinder` (`__init__`, `reset`, `find`) | `sudoku_modules.py`: `L26-L224` | ~199 lines |
| 2 | Page straightener | [NAME] | `sudoku_modules.py`, `main.py` | `warp_grid`, `unwarp_overlay`, `map_point_to_cell`, `_measure_angle_skew`, `_measure_page_curvature`, `AppController.on_mouse` (perspective click mapping) | `sudoku_modules.py`: `L225-L283`, `L1534-L1616`; `main.py`: `L480-L490` | ~153 lines |
| 3 | Digit reader | [NAME] | `sudoku_modules.py` | `slice_cells`, `_is_border_line_artifact`, `_extract_hole_descriptors`, `preprocess_cell_digit`, `DigitReader` (`__init__`, `load`, `set_handwriting_mode`, `save`, `_apply_geometric_filter`, `predict_cell`, `read_grid`, `teach_cell`), `OCRMajorityVoter` (`__init__`, `reset`, `ready`, `update`) | `sudoku_modules.py`: `L377-L594`, `L639-L1004` *(excl. `_ensure_handwriting_model` L697-L747)* | ~533 lines |
| 4 | Dataset lead | [NAME] | `sudoku_modules.py`, `dataset_builder.py` | `load_user_taught_samples`, `append_user_taught_sample`, `OPENCV_FONT_FAMILIES`, `SERIF_FONT_FAMILIES`, `render_printed_opencv_digit`, `render_typographic_variant`, `render_sans_serif_arial_digit`, `_simulate_webcam_cell`, `generate_printed_dataset`, `build_and_train`, `_parse_clues_matrix`, `_resolve_ground_truth_file`, `add_real_photos_to_dataset`, `parse_args`, `main`, `__main__` | `sudoku_modules.py`: `L595-L638`; `dataset_builder.py`: `L37-L369`, `L423-L693` | ~648 lines |
| 5 | Solver and screen | [NAME] | `sudoku_modules.py`, `main.py` | `is_valid_board`, `solve_with_conflict_resolution`, `solve_sudoku` (`backtrack`), `draw_centered_digit`, `render_solution_overlay`, `render_train_overlay`, `render_scanning_overlay`, `format_grid_ascii`, `SudokuSessionState` (`reset`), `AppController` (`__init__`, `reset_pipeline_state`, `load_image_file`, `save_solved_image`, `process_frame`, `handle_key`) | `sudoku_modules.py`: `L1005-L1028`, `L1083-L1362`; `main.py`: `L399-L479`, `L491-L767` | ~662 lines |
| 5b | App shell *(proposed presenter: Person 7)* | [NAME] | `main.py` | `parse_args`, `_can_open_cv_gui`, `open_image_dialog`, `render_startup_screen`, `select_startup_mode_terminal`, `select_startup_mode`, `run_interactive_loop`, `run_static_image`, `main`, `__main__` | `main.py`: `L44-L398`, `L920-L1069` | ~505 lines |
| 6 | Checker | [NAME] | `sudoku_modules.py` | `_count_peer_conflicts`, `resolve_ocr_conflicts`, `find_rule_conflicts`, `check_user_entries`, `render_checker_overlay` | `sudoku_modules.py`: `L1029-L1082`, `L1363-L1457` | ~149 lines |
| 7 | Hint mode | [NAME] | `sudoku_modules.py` | `reveal_next_hint`, `render_hint_overlay` *(recommended to also present PERSON 5b - App shell)* | `sudoku_modules.py`: `L1458-L1516` | ~59 lines (+505 if 5b) |
| 8 | Handwriting | [NAME] | `sudoku_modules.py`, `dataset_builder.py` | `normalize_digit_stroke`, `apply_handwriting_augmentation`, `DigitReader._ensure_handwriting_model` (`[p]`/`--handwriting` path), `generate_handwriting_dataset` | `sudoku_modules.py`: `L284-L376`, `L697-L747`; `dataset_builder.py`: `L370-L422` | ~197 lines |
| 9 | Test lead | [NAME] | `test_suite.py` | `BASE_SOLUTION`, `_generate_random_solution`, `_count_solutions_capped`, `generate_unique_puzzle`, `render_paper_puzzle`, `place_paper_at_angle`, `generate_test_dataset`, `verify_interactive_modules`, `run_benchmark`, `_parse_real_grid`, `run_real_benchmark`, `parse_args`, `__main__` | `test_suite.py`: `L36-L899` | ~864 lines |
| 10 | Report and risks | [NAME] | `sudoku_modules.py`, `main.py`, `docs/ONE_PAGE_PLAN.md`, `docs/REPORT_AND_RISKS.md` | `SafetyReport`, `evaluate_runtime_safety`, `_fit_text_scale`, `draw_safety_banner`, `request_camera_consent` (`--yes-consent`); project docs | `sudoku_modules.py`: `L1517-L1533`, `L1617-L1826`; `main.py`: `L768-L919`; `docs/*` | ~379 code lines + docs |

### Demo Rebalancing Proposal: Who Should Present `PERSON 5b - App shell`?
- **Recommendation:** Assign **Person 7 (Hint mode)** to present **Person 5b - App shell** (`parse_args`, `open_image_dialog`, `render_startup_screen`, `select_startup_mode`, `run_interactive_loop`).
- **Reasoning:** After moving `_measure_angle_skew`, `_measure_page_curvature`, and `AppController.on_mouse` perspective mapping to Person 2 (bringing Person 2 from ~59 lines to ~153 lines), **Person 7** owns only `reveal_next_hint` and `render_hint_overlay` (~59 lines)—by far the smallest footprint in the codebase—whereas **Person 6** already owns ~149 lines of Checker + conflict logic. Co-presenting **Person 5b** aligns directly with Hint mode's entry trigger (handling `[h]` keystrokes, status bar counters, and window lifecycle inside `main.py`) and balances Person 5's presentation load cleanly (~662 lines of core solver/controller/overlays vs ~564 lines for Person 7 + 5b).

> **Shared module glue outside `# PERSON` section banners:**
> - `sudoku_modules.py` `L1-L25`: module docstring, standard imports, and shared geometry/artifact constants (`WARP_SIZE = 450`, `CELL_SIZE = 50`, `FEATURE_DIM = 64`, `USER_TAUGHT_PATH`).
> - `main.py` `L1-L43`: module docstring, imports, and `sudoku_modules` imports.
> - `dataset_builder.py` `L1-L36`: module docstring, imports, and `sudoku_modules` imports.
> - `test_suite.py` `L1-L35`: module docstring and imports across `sudoku_modules.py`.

---

## How the Roles Connect (Pipeline & Data Flow)

```mermaid
flowchart LR
    P4["PERSON 4: Dataset lead\n(dataset_builder.py -> models/knn_sudoku.pkl)"] --> P3
    P8["PERSON 8: Handwriting\n(augmentations + normalize_digit_stroke)"] --> P4
    P8 --> P3

    Cam["Camera / Image Frame (BGR)"] --> P1["PERSON 1: Grid finder\n(corners 4x2, raw_contour)"]
    P1 --> P2["PERSON 2: Page straightener\n(warp_grid -> 450x450, M_inv, skew/curvature)"]
    P2 --> P3["PERSON 3: Digit reader\n(9x9 grid, confidences, cell_infos)"]

    P3 --> P6["PERSON 6: Checker\n(resolve_ocr_conflicts, check_user_entries)"]
    P3 --> P5["PERSON 5: Solver & Screen\n(solve_sudoku, session cache, UI)"]
    P6 --> P5
    P5 --> P7["PERSON 7: Hint mode\n(reveal_next_hint -> 450x450 green digit)"]

    P2 --> P10["PERSON 10: Report & risks\n(evaluate_runtime_safety -> SafetyReport)"]
    P3 --> P10
    P6 --> P10

    P5 --> P2Back["PERSON 2: unwarp_overlay\n(450x450 overlay -> camera frame)"]
    P6 --> P2Back
    P7 --> P2Back
    P2Back --> P10Banner["PERSON 10 + P5: draw_safety_banner\n(final annotated display frame)"]

    P9["PERSON 9: Test lead\n(test_suite.py exercises P1,P2,P3,P5,P6,P7,P10)"]
```

### Step-by-Step Handoffs

1. **Offline training (`PERSON 4` + `PERSON 8` -> `PERSON 3`):**
   - **Person 4** synthesizes printed digits and loads persisted user corrections (`load_user_taught_samples`), while **Person 8** adds `scikit-learn` handwritten samples and synthetic handwriting distortions (`apply_handwriting_augmentation`). Both pass raw cell patches through **Person 3**'s `preprocess_cell_digit` and save `data/X.npy`, `data/y.npy`, `data/dataset_summary.json`, and `models/knn_sudoku.pkl`.
2. **Grid localization (`Frame` -> `PERSON 1` -> `PERSON 2`):**
   - **Person 1** (`GridFinder.find`) takes a camera/image BGR frame and outputs stabilized `(4, 2)` grid corners (`[top-left, top-right, bottom-right, bottom-left]`), the raw OpenCV contour, and area/cell-count metrics.
3. **Rectification & geometry checks (`PERSON 2` -> `PERSON 3`, `PERSON 10`):**
   - **Person 2** (`warp_grid`) uses Person 1's 4 corners to warp the puzzle into a flat `450x450` grayscale image and returns the inverse perspective matrix `M_inv` (`3x3`), also computing `_measure_angle_skew` and `_measure_page_curvature` for downstream safety gating. For interactive click-to-teach (`[t]` mode), `AppController.on_mouse` calls `map_point_to_cell` to map screen `(x, y)` clicks back to warped `(row, col)`.
4. **Cell extraction & recognition (`PERSON 2` -> `PERSON 3` (+ `PERSON 8`) -> `PERSON 5`, `PERSON 6`):**
   - **Person 3** slices the `450x450` image into 81 `50x50` cells, strips outer borders, cleans noise, invokes **Person 8**'s `normalize_digit_stroke` inside `preprocess_cell_digit`, classifies non-empty digits with KNN + geometric post-filtering (`_apply_geometric_filter`), stabilizes live readings with `OCRMajorityVoter`, and outputs a `9x9` integer grid plus per-cell confidences and diagnostics. When a user presses `[t]` and `1-9`, Person 3 updates the live KNN index and **Person 4** persists the sample to `data/user_taught.npz`.
5. **Conflict cleanup, solving & interaction (`PERSON 3` -> `PERSON 6`, `PERSON 5`, `PERSON 7`):**
   - Before solving, **Person 6**'s `resolve_ocr_conflicts` and `find_rule_conflicts` identify duplicate rule violations so low-confidence misreads can be dropped cleanly.
   - **Person 5** solves the valid clue grid via `solve_sudoku` (or `solve_with_conflict_resolution`), caches `SudokuSessionState` (`cached_clues`, `cached_solution`), and renders overlays according to the active mode:
     - `[s]` **Person 5** (`render_solution_overlay`) draws missing solved digits onto a blank `450x450` overlay canvas.
     - `[c]` **Person 6** (`check_user_entries` + `render_checker_overlay`) compares current `9x9` OCR reads against `cached_clues` and `cached_solution`, highlighting newly written wrong digits in red.
     - `[h]` **Person 7** (`reveal_next_hint` + `render_hint_overlay`) selects one unrevealed, currently empty cell against `cached_solution` and draws a single hint digit.
6. **Inverse projection & safety HUD (`PERSON 5`/`PERSON 6`/`PERSON 7` -> `PERSON 2` -> `PERSON 10`):**
   - **Person 2**'s `unwarp_overlay` projects the `450x450` digit overlay back onto the tilted/original BGR frame using `M_inv`.
   - **Person 10**'s `evaluate_runtime_safety` inspects raw frame brightness, Person 1's corners/contour, Person 2's warped image contrast, Person 3's OCR confidences, and Person 5/6's solvability/conflicts to produce a `SafetyReport`; `draw_safety_banner` renders those warnings together with Person 5's mode/FPS HUD bar.
7. **Verification (`PERSON 9` -> all runtime modules):**
   - **Person 9** (`test_suite.py`) generates 20 unique puzzles rendered at 3 perspective angles (`60` test images), verifies interactive behavior for Persons 1, 3, 5, 6, 7, and 10 (`verify_interactive_modules`), and benchmarks end-to-end cell accuracy, full-puzzle solve rate, and runtime per image (`run_benchmark`).

---

## What You Must Be Able to Explain (Viva / Examiner Questions)

### PERSON 1 — Grid finder
1. Why does `detect_grid_contour` use `cv2.adaptiveThreshold` and `cv2.RETR_TREE` instead of `cv2.RETR_EXTERNAL` when an outer paper border is present?
2. How does `order_corners` unambiguously assign `[top-left, top-right, bottom-right, bottom-left]` using `x + y` sums and `y - x` differences, and what happens if a quadrilateral is too skewed (`_is_valid_quad`)?
3. How does `GridFinder` smooth corner jitter across frames using its `deque(maxlen=5)`, and when does it deliberately flush the buffer (`jump_threshold`)?
4. How does `_count_internal_cells` help distinguish the actual `9x9` Sudoku grid from a random rectangular card or the outer sheet boundary?

### PERSON 2 — Page straightener
1. How do `warp_grid` and `unwarp_overlay` map between the tilted camera view and the `450x450` canonical grid (`450 / 9 = 50` per cell) using `cv2.getPerspectiveTransform` and `cv2.warpPerspective`?
2. How do `_measure_angle_skew` and `_measure_page_curvature` quantify perspective foreshortening and paper bow (`50px` grid-line alignment)?
3. How does `unwarp_overlay` composite only the rendered green/red/amber digits back onto the live camera frame without blacking out the underlying paper?
4. How do `AppController.on_mouse` and `map_point_to_cell` invert a user click `(px, py)` on the tilted camera view back into a `(row, col)` cell index for `[t]` training mode?

### PERSON 3 — Digit reader
1. Why does `slice_cells` crop an 18% margin around each `50x50` cell before thresholding, and how does `_is_border_line_artifact` reject grid lines that still bleed inward?
2. Walk through `preprocess_cell_digit`: how do contrast gating (`min_contrast`), morphological opening, Otsu binarization, square aspect-preserving padding, and `8x8` resizing convert a grayscale cell into a 64-feature vector?
3. Why is the geometric post-filter (`_apply_geometric_filter` and `_extract_hole_descriptors`) needed on top of KNN to distinguish `1` vs `6` and `6` vs `9`?
4. How does `OCRMajorityVoter` stabilize live webcam OCR across consecutive frames, and how does `teach_cell` perform online KNN updates without losing user corrections across restarts?

### PERSON 4 — Dataset lead
1. What font families and synthetic distortions are combined in `dataset_builder.py` (`OPENCV_FONT_FAMILIES`, `SERIF_FONT_FAMILIES`, `render_typographic_variant`, `render_sans_serif_arial_digit`, `_simulate_webcam_cell`) and why are blur + low-contrast webcam samples included?
2. Why was `KNeighborsClassifier(n_neighbors=3, weights="distance", metric="manhattan")` chosen, and what does `StratifiedKFold(n_splits=5)` measure during `build_and_train`?
3. What exact artifacts does `build_and_train` write to `data/` and `models/`, and why are samples from `data/user_taught.npz` repeated (`np.repeat(..., 3)`) when retraining?
4. Why is there a `cv2.freetype` check in `generate_printed_dataset` that does nothing, and how would you swap in real TTF system fonts if `opencv-contrib` were installed?

### PERSON 5 & PERSON 5b — Solver and screen / App shell
1. How do `solve_sudoku` and its bitmasks (`row_mask`, `col_mask`, `box_mask`) with Minimum Remaining Values (MRV) pruning solve puzzles in milliseconds compared to naive cell-by-cell backtracking?
2. How does `SudokuSessionState` avoid re-running OCR solving every video frame, and what resets or invalidates the cache (`[r]`, `[o]`, `[v]`, low-confidence fallback in `solve_with_conflict_resolution`)?
3. Walk through `AppController.process_frame`: in what order do grid detection, warping, OCR voting, safety evaluation, solving, mode-specific overlay rendering, and inverse perspective projection execute?
4. *(PERSON 5b - App shell)* How does `main.py` handle cross-platform UI startup and file loading (`render_startup_screen`, `tkinter` / `zenity` / terminal fallback in `open_image_dialog`, `--image` + `--no-gui` CLI execution, and `run_interactive_loop`)?

### PERSON 6 — Checker
1. How do `find_rule_conflicts` and `_count_peer_conflicts` detect illegal Sudoku row, column, and `3x3` box duplicates in a `9x9` OCR grid?
2. Why does `resolve_ocr_conflicts` clear the lower-confidence duplicate rather than immediately aborting when noisy webcam frames cause a false collision?
3. In `check_user_entries`, why must you track **three** conditions (`clue_grid[r, c] == 0`, `live_val != 0`, and `live_val != solved_grid[r, c]`) before flagging a cell red?
4. What assumptions does Checker mode make if a user edits a printed clue versus writing in a previously empty cell?

### PERSON 7 — Hint mode
1. How does `reveal_next_hint` choose which missing cell to reveal, and why does it accept `revealed_hints` as a mutable ordered list rather than always returning the first cell `(0, 0)`?
2. What prevents `reveal_next_hint` from re-revealing a cell that the user has already solved on paper or that was already hinted earlier in the session?
3. How does `render_hint_overlay` visually distinguish hinted digits (`[h]`) from full-board solved digits (`[s]`)?
4. What happens in `AppController.handle_key` when the user presses `[h]` repeatedly until no empty cells remain?

### PERSON 8 — Handwriting
1. Why is `normalize_digit_stroke` called on binary digit patches inside `preprocess_cell_digit` (for ink ratios above 0.45), and what distortion does `cv2.erode` prevent when thick pen/webcam strokes resize to `8x8`?
2. What four image transformations does `apply_handwriting_augmentation` apply to simulate handwritten variability (pen thickness, slant shear, rotation, and sinusoidal wave distortion)?
3. How does `generate_handwriting_dataset` merge `sklearn.datasets.load_digits` (`digits 1..9`) with augmented synthetic images while ignoring `0`?
4. What happens when `[p]` / `--handwriting` switches `DigitReader` at runtime (`min_contrast=8.0`, `normalize_digit_stroke(..., handwriting_mode=True)`, `_ensure_handwriting_model`), and why must printed defaults stay isolated from this path?

### PERSON 9 — Test lead
1. How does `generate_unique_puzzle` (`_generate_random_solution` + `_count_solutions_capped`) guarantee every synthetic test puzzle has one and only one valid solution?
2. What three perspective regimes and environmental perturbations (`angle0_flat`, `angle1_moderate`, `angle2_tilted`, lighting gradients, noise) does `place_paper_at_angle` create across the `20 x 3 = 60` test images?
3. What do cell accuracy, full-puzzle solve rate, and average milliseconds per puzzle measure in `run_benchmark`, and why could cell accuracy be >95% while solve rate is lower?
4. Which 7 module integration checks run in `verify_interactive_modules` (including `person8_handwriting_mode`), and how does `test_suite.py --real PATH` evaluate real camera photos against `ground_truth_real.json`?

### PERSON 10 — Report and risks
1. How does `evaluate_runtime_safety` combine lighting/glare checks, weak cell contrast, OCR confidence scores, and Person 2's skew/curvature metrics (`_measure_angle_skew`, `_measure_page_curvature`) before allowing cached solutions?
2. Why is detecting an unsolvable board or low OCR confidence and displaying a warning banner preferable to forcing a partial or wrong overlay?
3. What is covered in `docs/ONE_PAGE_PLAN.md` and `docs/REPORT_AND_RISKS.md`, and where do runtime limitations (e.g., severe page curl, glares, extreme oblique angles, multi-digit artifacts) require manual user correction?
4. What privacy and user-consent principles apply before opening a live webcam (`cv2.VideoCapture`), and how does `request_camera_consent` (with `--yes-consent` / decline clean exit) enforce them in `main.py`?

---

## Assumptions

The following ownership boundaries were ambiguous in the original codebase and were assigned as documented below without modifying code or moving functions:

1. **`parse_args()` moved from Person 10 to Person 5b (App shell):** It was previously under a Person 10 banner in `main.py`, but its only job is configuring CLI launch flags (`--image`, `--camera`, `--mode`, `--minimal`, `--no-gui`, `--yes-consent`, `--handwriting`, `--model`) for the application launcher. (Runtime camera/GUI warnings and consent logic remain owned by Person 10 via `SafetyReport` and `request_camera_consent`.)
2. **`load_user_taught_samples()` and `append_user_taught_sample()` assigned to Person 4:** They previously sat inside Person 3's block in `sudoku_modules.py`, but they load and persist labeled training samples in `data/user_taught.npz` consumed by both `dataset_builder.py` and `DigitReader.load()`. Online KNN model update (`DigitReader.teach_cell`) remains under Person 3 with clear cross-reference comments.
3. **`_count_peer_conflicts()` and `resolve_ocr_conflicts()` assigned to Person 6:** They previously sat inside Person 5's block in `sudoku_modules.py`, but they implement Sudoku rule conflict detection and duplicate resolution (aligned with Person 6's `find_rule_conflicts` and the assignment note that conflict checks can belong under Checker).
4. **`solve_with_conflict_resolution()` kept under Person 5 (mixed with Person 6):** Stage 1 invokes Person 6's duplicate cleanup, while Stage 2 iteratively drops low-confidence clues and invokes Person 5's `solve_sudoku`. A mixed-role comment documents both stages in place.
5. **Cross-role orchestration methods stay under Person 5 with inline mixed-role attribution:** `AppController.process_frame`, `AppController.handle_key`, and `draw_safety_banner` invoke multiple roles (Persons 1, 2, 3, 5, 6, 7, 10) inside single functions. Following the rule not to rewrite or split functions, Person 5 owns the UI orchestration wrapper (`draw_safety_banner` co-attributed in `sudoku_modules.py` under Person 10 for its warning banner role and documented as mixed with Person 5's status HUD).
6. **`build_and_train()` assigned to Person 4 with Person 8 cross-reference:** Dataset packaging, KNN hyperparameter fitting, cross-validation, and disk persistence belong to Person 4, while calling Person 8's `generate_handwriting_dataset` for handwritten samples.
7. **Person 8 vs Person 3 boundary:** Morphological/slant/wave augmentation during dataset build (`apply_handwriting_augmentation`, `generate_handwriting_dataset`), runtime stroke normalization (`normalize_digit_stroke`), and `[p]` / `--handwriting` handwriting-weighted KNN (`DigitReader._ensure_handwriting_model`) belong to Person 8, while cell slicing, default printed thresholding, artifact filtering, geometric rules, and KNN inference belong to Person 3 (with printed defaults unchanged when `[p]` is off).
8. **Person 10 webcam consent & real-paper evaluation:** `request_camera_consent` (`--yes-consent` / GUI dialog / terminal `y/n`) is implemented before `cv2.VideoCapture` in `main.py`, and `docs/REPORT_AND_RISKS.md` + `docs/ONE_PAGE_PLAN.md` record synthetic benchmark results while noting that real-paper photos must still be collected to measure real-paper accuracy via `test_suite.py --real`.
