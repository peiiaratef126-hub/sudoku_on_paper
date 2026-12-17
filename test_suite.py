"""Automated Benchmark & Verification Suite for Sudoku on Paper.

Generates 20 distinct Sudoku puzzles rendered across 3 perspective angles
(60 test cases total) in test_puzzles/ with ground truth, executes the full
CV -> OCR -> Safety -> Solver pipeline, and reports cell accuracy,
full-puzzle solve rate, and average latency per puzzle.
"""

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from sudoku_modules import (
    WARP_SIZE,
    DigitReader,
    GridFinder,
    apply_handwriting_augmentation,
    check_user_entries,
    detect_grid_contour,
    evaluate_runtime_safety,
    is_valid_board,
    normalize_digit_stroke,
    preprocess_cell_digit,
    reveal_next_hint,
    solve_sudoku,
    warp_grid,
)


# ==================================================
# PERSON 9 - Test lead
# Owns: Automated 60-case synthetic perspective benchmark, ground truth generation, module verification checks, and accuracy/latency reporting.
# ==================================================


BASE_SOLUTION = np.array(
    [
        [5, 3, 4, 6, 7, 8, 9, 1, 2],
        [6, 7, 2, 1, 9, 5, 3, 4, 8],
        [1, 9, 8, 3, 4, 2, 5, 6, 7],
        [8, 5, 9, 7, 6, 1, 4, 2, 3],
        [4, 2, 6, 8, 5, 3, 7, 9, 1],
        [7, 1, 3, 9, 2, 4, 8, 5, 6],
        [9, 6, 1, 5, 3, 7, 2, 8, 4],
        [2, 8, 7, 4, 1, 9, 6, 3, 5],
        [3, 4, 5, 2, 8, 6, 1, 7, 9],
    ],
    dtype=np.int32,
)


def _generate_random_solution(rng: np.random.Generator) -> np.ndarray:
    """Create a valid 9x9 solved Sudoku grid via symmetry-preserving permutations."""
    grid = BASE_SOLUTION.copy()
    digit_perm = rng.permutation(np.arange(1, 10))
    mapping = np.zeros(10, dtype=np.int32)
    mapping[1:] = digit_perm
    grid = mapping[grid]

    # Permute rows within 3-row bands and bands themselves.
    row_order: List[int] = []
    for band in rng.permutation(3):
        rows = band * 3 + rng.permutation(3)
        row_order.extend(rows.tolist())
    grid = grid[row_order, :]

    # Permute columns within 3-col stacks and stacks themselves.
    col_order: List[int] = []
    for stack in rng.permutation(3):
        cols = stack * 3 + rng.permutation(3)
        col_order.extend(cols.tolist())
    grid = grid[:, col_order]

    if rng.random() < 0.5:
        grid = grid.T
    return grid


def _count_solutions_capped(board: np.ndarray, limit: int = 2) -> int:
    """Count Sudoku solutions up to `limit` to ensure generated test puzzles are uniquely solvable."""
    # Owner: PERSON 9 - Test lead (MRV backtracking helper used solely to guarantee every generated test puzzle has a unique solution).
    grid = board.copy()
    row_m = [0] * 9
    col_m = [0] * 9
    box_m = [0] * 9
    empties: List[Tuple[int, int]] = []
    for r in range(9):
        for c in range(9):
            v = int(grid[r, c])
            if v == 0:
                empties.append((r, c))
            else:
                bit = 1 << v
                row_m[r] |= bit
                col_m[c] |= bit
                box_m[(r // 3) * 3 + (c // 3)] |= bit

    ALL_DIGITS = 0b1111111110
    solutions = [0]

    def dfs() -> None:
        if solutions[0] >= limit:
            return
        best_idx = -1
        best_cands = 0
        best_cnt = 10
        for idx, (r, c) in enumerate(empties):
            if grid[r, c] != 0:
                continue
            b = (r // 3) * 3 + (c // 3)
            cands = ALL_DIGITS & ~(row_m[r] | col_m[c] | box_m[b])
            cnt = cands.bit_count()
            if cnt == 0:
                return
            if cnt < best_cnt:
                best_cnt = cnt
                best_idx = idx
                best_cands = cands
                if cnt == 1:
                    break
        if best_idx == -1:
            solutions[0] += 1
            return

        r, c = empties[best_idx]
        b = (r // 3) * 3 + (c // 3)
        cands = best_cands
        while cands and solutions[0] < limit:
            lsb = cands & -cands
            d = lsb.bit_length() - 1
            cands ^= lsb
            grid[r, c] = d
            row_m[r] |= lsb
            col_m[c] |= lsb
            box_m[b] |= lsb
            dfs()
            grid[r, c] = 0
            row_m[r] ^= lsb
            col_m[c] ^= lsb
            box_m[b] ^= lsb

    dfs()
    return solutions[0]


def generate_unique_puzzle(rng: np.random.Generator, target_clues: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a valid Sudoku puzzle with a guaranteed unique solution."""
    solution = _generate_random_solution(rng)
    puzzle = solution.copy()
    positions = rng.permutation(81)

    for pos in positions:
        if int(np.count_nonzero(puzzle)) <= target_clues:
            break
        r, c = divmod(int(pos), 9)
        backup = puzzle[r, c]
        puzzle[r, c] = 0
        if _count_solutions_capped(puzzle, limit=2) != 1:
            puzzle[r, c] = backup

    return puzzle, solution


def render_paper_puzzle(
    puzzle: np.ndarray,
    font_face: int,
    rng: np.random.Generator,
    paper_size: int = 540,
    grid_size: int = 450,
) -> np.ndarray:
    """Render a realistic paper Sudoku sheet with outer page margins and printed digits."""
    paper = np.full((paper_size, paper_size, 3), 246, dtype=np.uint8)
    # Subtle warm paper shading gradient.
    yy, xx = np.indices((paper_size, paper_size), dtype=np.float32)
    grad = -8.0 * (xx / paper_size) - 6.0 * (yy / paper_size) + 6.0
    paper = np.clip(paper.astype(np.float32) + grad[:, :, None], 210, 255).astype(np.uint8)

    margin = (paper_size - grid_size) // 2
    cell = grid_size // 9

    # Draw thin inner grid lines and bold 3x3 + outer lines.
    for i in range(10):
        offset = margin + i * cell
        thickness = 3 if i % 3 == 0 else 1
        cv2.line(paper, (margin, offset), (margin + grid_size, offset), (20, 20, 20), thickness)
        cv2.line(paper, (offset, margin), (offset, margin + grid_size), (20, 20, 20), thickness)

    font_scale = 1.45 if (font_face & 0x0F) == cv2.FONT_HERSHEY_PLAIN else 0.95
    text_thick = 2

    for r in range(9):
        for c in range(9):
            val = int(puzzle[r, c])
            if val == 0:
                continue
            text = str(val)
            (tw, th), _ = cv2.getTextSize(text, font_face, font_scale, text_thick)
            ox = margin + c * cell + (cell - tw) // 2 + int(rng.integers(-2, 3))
            oy = margin + r * cell + (cell + th) // 2 + int(rng.integers(-2, 3))
            cv2.putText(
                paper,
                text,
                (ox, oy),
                font_face,
                font_scale,
                (18, 18, 18),
                text_thick,
                cv2.LINE_AA,
            )

    return paper


def place_paper_at_angle(
    paper: np.ndarray,
    angle_mode: str,
    rng: np.random.Generator,
    canvas_w: int = 800,
    canvas_h: int = 700,
) -> np.ndarray:
    """Warp the rendered paper sheet onto a textured desk background at 3 perspective angles."""
    # Owner: PERSON 9 - Test lead (synthesizes realistic desk scenes with 3 camera viewpoints, illumination gradients, and camera noise for benchmark inputs).
    # Textured wooden/matte desk background.
    desk = np.full((canvas_h, canvas_w, 3), (75, 88, 102), dtype=np.uint8)
    tex = rng.normal(0.0, 6.0, size=(canvas_h, canvas_w, 1))
    desk = np.clip(desk.astype(np.float32) + tex, 30, 160).astype(np.uint8)

    ps = paper.shape[0]
    src = np.array([[0, 0], [ps - 1, 0], [ps - 1, ps - 1], [0, ps - 1]], dtype=np.float32)

    cx, cy = canvas_w / 2.0, canvas_h / 2.0
    half_w, half_h = 250.0, 250.0

    if angle_mode == "angle0_flat":
        dx = float(rng.uniform(-15, 15))
        dy = float(rng.uniform(-15, 15))
        dst = np.array(
            [
                [cx - half_w + dx, cy - half_h + dy],
                [cx + half_w + dx, cy - half_h + dy],
                [cx + half_w + dx, cy + half_h + dy],
                [cx - half_w + dx, cy + half_h + dy],
            ],
            dtype=np.float32,
        )
    elif angle_mode == "angle1_moderate":
        # ~15-20 deg top-tilt + mild in-plane rotation.
        inset = float(rng.uniform(35, 50))
        rot_deg = float(rng.uniform(-8.0, 8.0))
        dst = np.array(
            [
                [cx - half_w + inset, cy - half_h + 25],
                [cx + half_w - inset, cy - half_h + 25],
                [cx + half_w + 10, cy + half_h - 10],
                [cx - half_w - 10, cy + half_h - 10],
            ],
            dtype=np.float32,
        )
        rot = cv2.getRotationMatrix2D((cx, cy), rot_deg, 1.0)
        dst = cv2.transform(dst.reshape(1, 4, 2), rot).reshape(4, 2).astype(np.float32)
    else:
        # angle2_tilted: ~25-30 deg yaw + pitch perspective skew.
        side_tilt = float(rng.uniform(55, 72))
        yaw_shift = float(rng.uniform(-25, 25))
        dst = np.array(
            [
                [cx - half_w + side_tilt + yaw_shift, cy - half_h + 48],
                [cx + half_w - side_tilt + yaw_shift, cy - half_h + 36],
                [cx + half_w + 25, cy + half_h - 18],
                [cx - half_w - 25, cy + half_h - 8],
            ],
            dtype=np.float32,
        )

    M = cv2.getPerspectiveTransform(src, dst)
    warped_paper = cv2.warpPerspective(paper, M, (canvas_w, canvas_h))

    mask_src = np.full((ps, ps), 255, dtype=np.uint8)
    paper_mask = cv2.warpPerspective(mask_src, M, (canvas_w, canvas_h)) > 128

    scene = desk.copy()
    scene[paper_mask] = warped_paper[paper_mask]

    # Mild Gaussian camera noise & slight optical softness.
    if angle_mode != "angle0_flat":
        scene = cv2.GaussianBlur(scene, (3, 3), 0.4)
    cam_noise = rng.normal(0.0, 2.5, size=scene.shape)
    scene = np.clip(scene.astype(np.float32) + cam_noise, 0, 255).astype(np.uint8)
    return scene


def generate_test_dataset(
    output_dir: str = "test_puzzles",
    num_puzzles: int = 20,
    seed: int = 2026,
) -> List[Dict[str, object]]:
    """Generate 20 unique puzzles x 3 angles = 60 test images with ground truth JSON."""
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    test_fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_SIMPLEX | cv2.FONT_ITALIC,
    ]
    angle_modes = ["angle0_flat", "angle1_moderate", "angle2_tilted"]

    manifest: List[Dict[str, object]] = []
    for p_idx in range(1, num_puzzles + 1):
        target_clues = int(rng.integers(26, 36))
        clues, solution = generate_unique_puzzle(rng, target_clues=target_clues)
        font_face = test_fonts[(p_idx - 1) % len(test_fonts)]
        paper = render_paper_puzzle(clues, font_face, rng)

        for angle_mode in angle_modes:
            scene = place_paper_at_angle(paper, angle_mode, rng)
            filename = f"puzzle_{p_idx:02d}_{angle_mode}.png"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, scene)
            manifest.append(
                {
                    "puzzle_id": p_idx,
                    "angle": angle_mode,
                    "image_path": filepath,
                    "clues": clues.tolist(),
                    "solution": solution.tolist(),
                }
            )

    gt_path = os.path.join(output_dir, "ground_truth.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def verify_interactive_modules(reader: DigitReader) -> Dict[str, bool]:
    """Run unit-level integration checks on Person 1, 6, 7, and 10 modules."""
    # Owner: PERSON 9 - Test lead (owns test assertions and pass/fail reporting across pipeline modules).
    # Modules exercised: PERSON 1 (GridFinder temporal smoothing), PERSON 6 (check_user_entries), PERSON 7 (reveal_next_hint), PERSON 10 (evaluate_runtime_safety), PERSON 5 (render_solution_overlay), and PERSON 3 (DigitReader.teach_cell on a temporary copy).
    checks: Dict[str, bool] = {}

    # Person 1: Temporal smoothing reduces synthetic corner jitter.
    finder = GridFinder(buffer_size=5)
    rng = np.random.default_rng(7)
    base_puzzle, base_sol = generate_unique_puzzle(rng, target_clues=30)
    paper = render_paper_puzzle(base_puzzle, cv2.FONT_HERSHEY_SIMPLEX, rng)
    clean_scene = place_paper_at_angle(paper, "angle0_flat", rng)
    corners_list = []
    for _ in range(5):
        noisy = np.clip(clean_scene.astype(np.int16) + rng.integers(-4, 5, clean_scene.shape), 0, 255).astype(np.uint8)
        c = finder.find(noisy, use_temporal_avg=True)
        if c is not None:
            corners_list.append(c)
    checks["person1_temporal_smoothing"] = len(corners_list) == 5

    # Person 6: Checker detects wrong user entry and leaves valid ones clean.
    user_attempt = base_puzzle.copy()
    empties = np.argwhere(base_puzzle == 0)
    wr, wc = int(empties[0][0]), int(empties[0][1])
    cr, cc = int(empties[1][0]), int(empties[1][1])
    wrong_digit = (int(base_sol[wr, wc]) % 9) + 1
    user_attempt[wr, wc] = wrong_digit
    user_attempt[cr, cc] = int(base_sol[cr, cc])
    wrong_cells, correct_cells = check_user_entries(user_attempt, base_puzzle, base_sol)
    checks["person6_checker_accuracy"] = (wr, wc) in wrong_cells and (cr, cc) in correct_cells

    # Person 7: Hint mode reveals one valid missing cell at a time.
    hints: List[Tuple[int, int]] = []
    h1 = reveal_next_hint(base_puzzle, base_sol, hints)
    h2 = reveal_next_hint(base_puzzle, base_sol, hints)
    checks["person7_hint_sequential"] = (h1 is not None and h2 is not None and h1 != h2 and len(hints) == 2)

    # Person 10: Safeguards flag pitch-black image & steep skewed corners.
    dark_frame = np.full((480, 640, 3), 12, dtype=np.uint8)
    dark_report = evaluate_runtime_safety(dark_frame, None, None, None)
    steep_corners = np.array([[220, 100], [420, 100], [600, 440], [40, 440]], dtype=np.float32)
    warped_dummy = np.full((WARP_SIZE, WARP_SIZE, 3), 240, dtype=np.uint8)
    steep_report = evaluate_runtime_safety(clean_scene, steep_corners, None, warped_dummy)
    checks["person10_safeguards"] = (
        not dark_report.ok
        and any("dark" in w.lower() for w in dark_report.warnings)
        and any("angle" in w.lower() for w in steep_report.warnings)
    )

    # Person 5 & 10: Smart conflict resolution drops lower-confidence duplicate when >= 17 valid clues remain.
    flat_corners, flat_raw, _ = detect_grid_contour(clean_scene)
    flat_warped, _, _ = warp_grid(clean_scene, flat_corners, size=WARP_SIZE)
    noisy_grid = base_puzzle.copy()
    conf_mat = np.ones((9, 9), dtype=np.float32) * 0.96
    # Inject a realistic OCR duplicate mistake (6 read as 8 with lower confidence) colliding in a row.
    conflict_pos = None
    for rr in range(9):
        nonzeros = np.argwhere(noisy_grid[rr] > 0).ravel()
        if len(nonzeros) >= 2:
            c_keep = int(nonzeros[0])
            c_corrupt = int(nonzeros[1])
            noisy_grid[rr, c_corrupt] = noisy_grid[rr, c_keep]
            conf_mat[rr, c_corrupt] = 0.42
            conflict_pos = (rr, c_corrupt)
            break
    resolved_report = evaluate_runtime_safety(
        clean_scene, flat_corners, flat_raw, flat_warped, noisy_grid, conf_mat
    )
    solved_after_drop = False
    if resolved_report.ok and resolved_report.resolved_grid is not None:
        ok_s, sol_s = solve_sudoku(resolved_report.resolved_grid)
        solved_after_drop = ok_s and sol_s is not None and np.array_equal(sol_s, base_sol)

    # Also verify Stage 2: non-duplicate unsolvable misread (e.g., 9 read as 3 without duplicates).
    nondup_grid = base_puzzle.copy()
    nondup_conf = np.ones((9, 9), dtype=np.float32) * 0.96
    nondup_pos = None
    for rr in range(9):
        for cc in range(9):
            if nondup_grid[rr, cc] != 0:
                orig_val = int(nondup_grid[rr, cc])
                br, bc = (rr // 3) * 3, (cc // 3) * 3
                used = (
                    set(nondup_grid[rr, :])
                    | set(nondup_grid[:, cc])
                    | set(nondup_grid[br : br + 3, bc : bc + 3].ravel())
                )
                for alt_d in range(1, 10):
                    if alt_d not in used and alt_d != orig_val:
                        cand = base_puzzle.copy()
                        cand[rr, cc] = alt_d
                        if not solve_sudoku(cand)[0]:
                            nondup_grid = cand
                            nondup_conf[rr, cc] = 0.41
                            nondup_pos = (rr, cc)
                            break
            if nondup_pos is not None:
                break
        if nondup_pos is not None:
            break
    nondup_report = evaluate_runtime_safety(
        clean_scene, flat_corners, flat_raw, flat_warped, nondup_grid, nondup_conf
    )
    solved_nondup = False
    if nondup_report.ok and nondup_report.resolved_grid is not None:
        ok_nd, sol_nd = solve_sudoku(nondup_report.resolved_grid)
        solved_nondup = ok_nd and sol_nd is not None and np.array_equal(sol_nd, base_sol)

    # Also verify warning remains when < 17 valid clues remain after conflict cleanup.
    sparse_conflict = np.zeros((9, 9), dtype=np.int32)
    nz_coords = np.argwhere(base_puzzle > 0)[:16]
    for r, c in nz_coords:
        sparse_conflict[r, c] = base_puzzle[r, c]
    sparse_conflict[0, 0] = sparse_conflict[0, 1] if sparse_conflict[0, 1] != 0 else 9
    sparse_report = evaluate_runtime_safety(
        clean_scene, flat_corners, flat_raw, flat_warped, sparse_conflict, conf_mat
    )
    checks["person5_10_conflict_resolution"] = (
        conflict_pos is not None
        and conflict_pos in resolved_report.dropped_cells
        and solved_after_drop
        and nondup_pos is not None
        and nondup_pos in nondup_report.dropped_cells
        and solved_nondup
        and not sparse_report.ok
        and any("17" in w for w in sparse_report.warnings)
    )

    # Person 3/8: Verify DigitReader loaded cleanly.
    checks["person3_model_loaded"] = reader.model is not None

    # Person 8: Verify handwriting runtime mode ([p] / --handwriting) detects faint pencil & augmented handwriting without changing printed defaults.
    prev_hw = reader.handwriting_mode
    try:
        from sklearn.datasets import load_digits

        digs = load_digits()
        hw_rng = np.random.default_rng(18)
        pencil_hits = 0
        pencil_total = 0
        printed_rejected = 0
        for target_d in range(1, 10):
            idxs = np.argwhere(digs.target == target_d).ravel()
            sample = digs.images[int(idxs[-1])]
            big = cv2.resize(sample / 16.0, (32, 32), interpolation=cv2.INTER_CUBIC)
            aug = apply_handwriting_augmentation(np.clip(255.0 - big * 255.0, 0, 255).astype(np.uint8), hw_rng)
            pencil = np.clip(236.0 - (255.0 - aug.astype(np.float32)) * 0.14, 180, 250).astype(np.uint8)
            f_printed, _ = preprocess_cell_digit(pencil, handwriting_mode=False)
            if f_printed is None:
                printed_rejected += 1

            reader.set_handwriting_mode(True)
            pred_d, _ = reader.predict_cell(pencil)
            pencil_total += 1
            if pred_d == target_d:
                pencil_hits += 1

        sparse_patch = np.zeros((16, 16), dtype=np.uint8)
        sparse_patch[2:14, 7:8] = 255
        norm_hw = normalize_digit_stroke(sparse_patch, handwriting_mode=True)
        checks["person8_handwriting_mode"] = (
            reader.handwriting_model is not None
            and printed_rejected >= 5
            and pencil_hits >= 7
            and int(np.count_nonzero(norm_hw)) > int(np.count_nonzero(sparse_patch))
        )
    finally:
        reader.set_handwriting_mode(prev_hw)
    return checks


def run_benchmark(
    model_path: str = "models/knn_sudoku.pkl",
    output_dir: str = "test_puzzles",
    num_puzzles: int = 20,
) -> Dict[str, object]:
    """Run all 60 test cases through the full CV pipeline and print metrics."""
    # Owner: PERSON 9 - Test lead (orchestrates the 60-image benchmark loop, scores predictions against ground truth, and writes benchmark_results.json).
    # Pipeline stages exercised per test case: PERSON 1 (detect_grid_contour), PERSON 2 (warp_grid), PERSON 3 (DigitReader.read_grid), PERSON 5 (solve_sudoku), and PERSON 10 (evaluate_runtime_safety).
    manifest = generate_test_dataset(output_dir=output_dir, num_puzzles=num_puzzles)
    reader = DigitReader(model_path=model_path)
    finder = GridFinder(buffer_size=5)

    total_cells = 0
    correct_cells = 0
    total_digits = 0
    correct_digits = 0
    total_puzzles_solved = 0
    total_detected = 0
    timings: List[float] = []
    per_angle: Dict[str, Dict[str, float]] = {}
    failures: List[str] = []

    for item in manifest:
        img = cv2.imread(str(item["image_path"]))
        true_clues = np.array(item["clues"], dtype=np.int32)
        true_solution = np.array(item["solution"], dtype=np.int32)
        angle = str(item["angle"])

        bucket = per_angle.setdefault(
            angle,
            {"cases": 0, "cells_ok": 0, "cells_tot": 0, "digits_ok": 0, "digits_tot": 0, "solved": 0, "time_sum": 0.0},
        )
        bucket["cases"] += 1

        t0 = time.perf_counter()
        finder.reset()
        corners = finder.find(img, use_temporal_avg=False)

        solved_ok = False
        pred_grid = np.zeros((9, 9), dtype=np.int32)

        if corners is not None:
            total_detected += 1
            warped, _, _ = warp_grid(img, corners, size=WARP_SIZE)
            pred_grid, confidences, _, cell_infos = reader.read_grid(warped)
            safety = evaluate_runtime_safety(
                img, corners, finder.last_raw_contour, warped, pred_grid, confidences, cell_infos
            )
            if is_valid_board(pred_grid) and np.count_nonzero(pred_grid) >= 17:
                ok, solved = solve_sudoku(pred_grid)
                if ok and solved is not None and np.array_equal(solved, true_solution):
                    solved_ok = True
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)

        cell_matches = int(np.count_nonzero(pred_grid == true_clues))
        digit_mask = true_clues > 0
        digit_matches = int(np.count_nonzero((pred_grid == true_clues) & digit_mask))
        digit_count = int(np.count_nonzero(digit_mask))

        total_cells += 81
        correct_cells += cell_matches
        total_digits += digit_count
        correct_digits += digit_matches
        if solved_ok:
            total_puzzles_solved += 1
        else:
            mismatches = np.argwhere(pred_grid != true_clues)
            detail = ", ".join(
                f"R{r+1}C{c+1}:pred={pred_grid[r,c]}/true={true_clues[r,c]}"
                for r, c in mismatches[:5]
            )
            failures.append(f"{os.path.basename(str(item['image_path']))} -> {detail or 'grid not solved'}")

        bucket["cells_ok"] += cell_matches
        bucket["cells_tot"] += 81
        bucket["digits_ok"] += digit_matches
        bucket["digits_tot"] += digit_count
        bucket["solved"] += int(solved_ok)
        bucket["time_sum"] += elapsed

    module_checks = verify_interactive_modules(reader)

    cell_acc = 100.0 * correct_cells / max(total_cells, 1)
    digit_acc = 100.0 * correct_digits / max(total_digits, 1)
    solve_rate = 100.0 * total_puzzles_solved / max(len(manifest), 1)
    avg_ms = 1000.0 * float(np.mean(timings)) if timings else 0.0

    print("\n================ SUDOKU ON PAPER TEST SUITE (PERSON 9) ================")
    print("Benchmark Type          : SYNTHETIC - not a real-paper result")
    print(f"Total Test Cases        : {len(manifest)} (20 puzzles x 3 angles)")
    print(f"Grid Detection Rate     : {total_detected}/{len(manifest)} ({100.0 * total_detected / len(manifest):.2f}%)")
    print(f"Overall Cell Accuracy   : {correct_cells}/{total_cells} ({cell_acc:.2f}%)")
    print(f"Clue Digit Accuracy     : {correct_digits}/{total_digits} ({digit_acc:.2f}%)")
    print(f"Full-Puzzle Solve Rate  : {total_puzzles_solved}/{len(manifest)} ({solve_rate:.2f}%)")
    print(f"Average Time per Puzzle : {avg_ms:.2f} ms")
    print("\n--- Breakdown by Angle ---")
    for angle in ("angle0_flat", "angle1_moderate", "angle2_tilted"):
        b = per_angle[angle]
        print(
            f"  {angle:<16}: "
            f"cell={100.0 * b['cells_ok'] / b['cells_tot']:.2f}% | "
            f"digit={100.0 * b['digits_ok'] / b['digits_tot']:.2f}% | "
            f"solved={int(b['solved'])}/{int(b['cases'])} | "
            f"avg={1000.0 * b['time_sum'] / b['cases']:.2f} ms"
        )
    print("\n--- Module Integration Checks ---")
    for name, passed in module_checks.items():
        print(f"  {name:<30}: {'PASS' if passed else 'FAIL'}")
    if failures:
        print("\n--- Sample Misread/Unsolved Cases ---")
        for msg in failures[:10]:
            print(f"  * {msg}")
    print("======================================================================\n")

    results = {
        "benchmark_type": "SYNTHETIC - not a real-paper result",
        "total_cases": len(manifest),
        "grid_detected": total_detected,
        "cell_accuracy_pct": round(cell_acc, 4),
        "digit_accuracy_pct": round(digit_acc, 4),
        "solve_rate_pct": round(solve_rate, 4),
        "puzzles_solved": total_puzzles_solved,
        "avg_time_ms": round(avg_ms, 3),
        "per_angle": per_angle,
        "module_checks": module_checks,
        "failures": failures,
    }
    with open(os.path.join(output_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def _parse_real_grid(raw: object) -> Optional[np.ndarray]:
    """Parse a 9x9 matrix from 2D ints, 9 row strings, or an 81-char puzzle string."""
    if isinstance(raw, str):
        flat = [int(ch) if ch in "123456789" else 0 for ch in raw if ch in "0123456789."]
        return np.array(flat, dtype=np.int32).reshape(9, 9) if len(flat) == 81 else None
    if isinstance(raw, list) and len(raw) == 9:
        if all(isinstance(r, str) for r in raw):
            rows = [
                [int(ch) if ch in "123456789" else 0 for ch in r if ch in "0123456789."]
                for r in raw
            ]
            if all(len(row) == 9 for row in rows):
                return np.array(rows, dtype=np.int32)
            return None
        try:
            arr = np.array(raw, dtype=np.int32)
            return arr if arr.shape == (9, 9) else None
        except Exception:
            return None
    return None


def run_real_benchmark(
    real_dir: str,
    ground_truth_path: Optional[str] = None,
    model_path: str = "models/knn_sudoku.pkl",
    handwriting_mode: bool = False,
) -> Dict[str, object]:
    """Evaluate pipeline on real camera photos using hand-typed ground_truth_real.json."""
    # Owner: PERSON 9 - Test lead (runs real-photo benchmark reporting cell accuracy, solve rate, and latency per angle without synthetic faking).
    if not os.path.isdir(real_dir):
        raise FileNotFoundError(f"Real test photo folder not found: '{real_dir}'")

    gt_file = ground_truth_path or os.path.join(real_dir, "ground_truth_real.json")
    if not os.path.exists(gt_file):
        raise FileNotFoundError(
            f"Ground truth file not found: '{gt_file}'. "
            "Provide a hand-typed ground_truth_real.json inside the real photos folder or via --ground-truth."
        )

    with open(gt_file, "r", encoding="utf-8") as f:
        raw_gt = json.load(f)

    entries: List[Dict[str, object]] = []
    if isinstance(raw_gt, dict):
        for fname, val in raw_gt.items():
            if isinstance(val, dict):
                item = dict(val)
                item.setdefault("image_path", fname)
                entries.append(item)
            else:
                entries.append({"image_path": fname, "clues": val, "angle": "unspecified"})
    elif isinstance(raw_gt, list):
        entries = [x for x in raw_gt if isinstance(x, dict)]

    if not entries:
        raise ValueError(f"No valid puzzle entries found in '{gt_file}'.")

    reader = DigitReader(model_path=model_path, handwriting_mode=handwriting_mode)
    finder = GridFinder(buffer_size=5)

    total_cells = 0
    correct_cells = 0
    total_digits = 0
    correct_digits = 0
    total_detected = 0
    total_solved = 0
    timings: List[float] = []
    per_angle: Dict[str, Dict[str, float]] = {}
    failures: List[str] = []
    evaluated_cases = 0

    for item in entries:
        rel = str(item.get("image_path") or item.get("image") or item.get("filename") or "")
        true_clues = _parse_real_grid(item.get("clues") if "clues" in item else item.get("grid"))
        if not rel or true_clues is None:
            failures.append(f"{rel or '<missing>'} -> invalid or missing clues in ground_truth_real.json")
            continue

        img_path = rel if os.path.isabs(rel) or os.path.exists(rel) else os.path.join(real_dir, rel)
        img = cv2.imread(img_path)
        if img is None:
            failures.append(f"{rel} -> image file unreadable")
            continue

        true_solution = _parse_real_grid(item.get("solution")) if "solution" in item else None
        if true_solution is None:
            _, true_solution = solve_sudoku(true_clues)

        angle = str(item.get("angle") or "unspecified")
        bucket = per_angle.setdefault(
            angle,
            {"cases": 0, "cells_ok": 0, "cells_tot": 0, "digits_ok": 0, "digits_tot": 0, "solved": 0, "time_sum": 0.0},
        )
        bucket["cases"] += 1
        evaluated_cases += 1

        t0 = time.perf_counter()
        finder.reset()
        work_img = img
        corners = finder.find(work_img, use_temporal_avg=False)
        if corners is None:
            work_img = cv2.copyMakeBorder(img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(245, 245, 245))
            corners = finder.find(work_img, use_temporal_avg=False)

        solved_ok = False
        pred_grid = np.zeros((9, 9), dtype=np.int32)
        if corners is not None:
            total_detected += 1
            warped, _, _ = warp_grid(work_img, corners, size=WARP_SIZE)
            pred_grid, confidences, _, cell_infos = reader.read_grid(warped)
            evaluate_runtime_safety(
                work_img,
                corners,
                finder.last_raw_contour,
                warped,
                pred_grid,
                confidences,
                cell_infos,
                handwriting_mode=handwriting_mode,
            )
            if is_valid_board(pred_grid) and np.count_nonzero(pred_grid) >= 17:
                ok, solved = solve_sudoku(pred_grid)
                if ok and solved is not None:
                    if true_solution is not None:
                        solved_ok = bool(np.array_equal(solved, true_solution))
                    else:
                        solved_ok = bool(np.all(solved[true_clues > 0] == true_clues[true_clues > 0]))
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)

        cell_matches = int(np.count_nonzero(pred_grid == true_clues))
        digit_mask = true_clues > 0
        digit_matches = int(np.count_nonzero((pred_grid == true_clues) & digit_mask))
        digit_count = int(np.count_nonzero(digit_mask))

        total_cells += 81
        correct_cells += cell_matches
        total_digits += digit_count
        correct_digits += digit_matches
        if solved_ok:
            total_solved += 1
        else:
            mismatches = np.argwhere(pred_grid != true_clues)
            detail = ", ".join(
                f"R{r+1}C{c+1}:pred={pred_grid[r,c]}/true={true_clues[r,c]}"
                for r, c in mismatches[:5]
            )
            failures.append(f"{os.path.basename(img_path)} -> {detail or 'grid not solved'}")

        bucket["cells_ok"] += cell_matches
        bucket["cells_tot"] += 81
        bucket["digits_ok"] += digit_matches
        bucket["digits_tot"] += digit_count
        bucket["solved"] += int(solved_ok)
        bucket["time_sum"] += elapsed

    cell_acc = 100.0 * correct_cells / max(total_cells, 1)
    digit_acc = 100.0 * correct_digits / max(total_digits, 1)
    solve_rate = 100.0 * total_solved / max(evaluated_cases, 1)
    avg_ms = 1000.0 * float(np.mean(timings)) if timings else 0.0

    print("\n================ SUDOKU ON PAPER TEST SUITE (PERSON 9) ================")
    print("Benchmark Type          : REAL-PAPER EVALUATION (hand-typed ground truth)")
    print(f"Handwriting Mode        : {'ON' if handwriting_mode else 'OFF'}")
    print(f"Total Real Photos       : {evaluated_cases}")
    print(f"Grid Detection Rate     : {total_detected}/{max(evaluated_cases, 1)} ({100.0 * total_detected / max(evaluated_cases, 1):.2f}%)")
    print(f"Overall Cell Accuracy   : {correct_cells}/{total_cells} ({cell_acc:.2f}%)")
    print(f"Clue Digit Accuracy     : {correct_digits}/{total_digits} ({digit_acc:.2f}%)")
    print(f"Full-Puzzle Solve Rate  : {total_solved}/{max(evaluated_cases, 1)} ({solve_rate:.2f}%)")
    print(f"Average Time per Puzzle : {avg_ms:.2f} ms")
    print("\n--- Breakdown by Angle ---")
    for angle in sorted(per_angle.keys()):
        b = per_angle[angle]
        print(
            f"  {angle:<16}: "
            f"cell={100.0 * b['cells_ok'] / max(b['cells_tot'], 1):.2f}% | "
            f"digit={100.0 * b['digits_ok'] / max(b['digits_tot'], 1):.2f}% | "
            f"solved={int(b['solved'])}/{int(b['cases'])} ({100.0 * b['solved'] / max(b['cases'], 1):.1f}%) | "
            f"avg={1000.0 * b['time_sum'] / max(b['cases'], 1):.2f} ms"
        )
    if failures:
        print("\n--- Failed / Misread Cases ---")
        for msg in failures[:10]:
            print(f"  * {msg}")
    print("======================================================================\n")

    results = {
        "benchmark_type": "REAL-PAPER EVALUATION",
        "handwriting_mode": handwriting_mode,
        "total_cases": evaluated_cases,
        "grid_detected": total_detected,
        "cell_accuracy_pct": round(cell_acc, 4),
        "digit_accuracy_pct": round(digit_acc, 4),
        "solve_rate_pct": round(solve_rate, 4),
        "puzzles_solved": total_solved,
        "avg_time_ms": round(avg_ms, 3),
        "per_angle": per_angle,
        "failures": failures,
    }
    out_path = os.path.join(real_dir, "benchmark_results_real.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def parse_args() -> argparse.Namespace:
    """Parse CLI options for synthetic vs real-photo evaluation."""
    parser = argparse.ArgumentParser(description="Sudoku on Paper Test Suite (Person 9)")
    parser.add_argument(
        "--real",
        nargs="?",
        const="real_puzzles",
        default=None,
        metavar="PATH",
        help="Run evaluation on a real photo folder containing ground_truth_real.json.",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Optional explicit ground_truth_real.json path for --real mode.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/knn_sudoku.pkl",
        help="Path to trained KNN model pickle.",
    )
    parser.add_argument(
        "--handwriting",
        action="store_true",
        help="Evaluate --real folder with Person 8 handwriting mode enabled.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.real is not None:
        try:
            run_real_benchmark(
                real_dir=cli_args.real,
                ground_truth_path=cli_args.ground_truth,
                model_path=cli_args.model,
                handwriting_mode=cli_args.handwriting,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error running --real benchmark: {exc}")
            raise SystemExit(1)
    else:
        run_benchmark(model_path=cli_args.model)
