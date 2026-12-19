"""Core Computer Vision, OCR, Sudoku Solver, and Safeguard Modules.

Strict Lab Compliance: Uses only Python standard library, OpenCV (cv2),
NumPy, and scikit-learn (KNeighborsClassifier).
"""

from collections import deque
from dataclasses import dataclass, field
import os
import pickle
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier


# Shared geometry and model path constants used across Persons 2, 3, 4, 5, 6, 7, and 10.
WARP_SIZE = 450
CELL_SIZE = WARP_SIZE // 9  # 50x50 pixels per cell
FEATURE_DIM = 64  # 8x8 flattened binary patch
USER_TAUGHT_PATH = os.path.join("data", "user_taught.npz")


# ==================================================
# PERSON 1 - Grid finder
# Owns: Finds the 9x9 grid contour, filters outer paper borders, and stabilizes 4 corners across 5 frames.
# ==================================================


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 polygon vertices as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()

    ordered[0] = pts[np.argmin(s)]   # Top-left
    ordered[2] = pts[np.argmax(s)]   # Bottom-right
    ordered[1] = pts[np.argmin(d)]   # Top-right
    ordered[3] = pts[np.argmax(d)]   # Bottom-left

    # Fallback to centroid-angle ordering if diagonal ties collapse two points.
    if len({tuple(p) for p in ordered}) < 4:
        center = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        sorted_pts = pts[np.argsort(angles)]
        tl_idx = int(np.argmin(sorted_pts.sum(axis=1)))
        ordered = np.roll(sorted_pts, -tl_idx, axis=0)

    return ordered


def _quad_edge_lengths(corners: np.ndarray) -> np.ndarray:
    """Compute the 4 side lengths [top, right, bottom, left] of an ordered quad."""
    rolled = np.roll(corners, -1, axis=0)
    return np.linalg.norm(rolled - corners, axis=1)


def _is_valid_quad(corners: np.ndarray, min_area: float) -> bool:
    """Validate geometry of a candidate 4-corner grid contour."""
    area = float(cv2.contourArea(corners))
    if area < min_area:
        return False
    edges = _quad_edge_lengths(corners)
    if np.min(edges) < 20.0:
        return False
    if float(np.min(edges)) / float(np.max(edges)) < 0.25:
        return False
    return True


def _count_internal_cells(
    thresh_padded: np.ndarray,
    contour: np.ndarray,
    pad: int,
) -> int:
    """Estimate how many cell-like contours fall inside a candidate quad."""
    x, y, w, h = cv2.boundingRect(contour)
    roi = thresh_padded[y : y + h, x : x + w]
    if roi.size == 0:
        return 0
    sub_cnts, _ = cv2.findContours(roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = float(w * h)
    min_cell = roi_area * 0.0025
    max_cell = roi_area * 0.03
    return sum(1 for c in sub_cnts if min_cell <= cv2.contourArea(c) <= max_cell)


def detect_grid_contour(
    frame: np.ndarray,
    min_area_ratio: float = 0.05,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, float]]:
    """Detect the Sudoku grid quadrilateral contour and return (corners, raw_contour, metrics)."""
    # Owned by PERSON 1 (Grid finder): adaptive threshold, RETR_TREE nested-quad filtering to ignore outer sheet borders, and corner ordering.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        4,
    )
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Pad with black border so flat grids touching image boundaries still close cleanly.
    pad = 10
    padded = cv2.copyMakeBorder(thresh, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours(padded, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    frame_area = float(gray.shape[0] * gray.shape[1])
    min_area = frame_area * min_area_ratio

    candidates: List[Tuple[float, int, np.ndarray, np.ndarray]] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:25]:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            break
        peri = cv2.arcLength(cnt, True)
        for eps in (0.02, 0.03, 0.04):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                shifted = approx.reshape(4, 2).astype(np.float32) - float(pad)
                shifted[:, 0] = np.clip(shifted[:, 0], 0.0, float(gray.shape[1] - 1))
                shifted[:, 1] = np.clip(shifted[:, 1], 0.0, float(gray.shape[0] - 1))
                ordered = order_corners(shifted)
                if _is_valid_quad(ordered, min_area):
                    raw_shifted = cnt.reshape(-1, 2).astype(np.float32) - float(pad)
                    cell_hits = _count_internal_cells(padded, cnt, pad)
                    candidates.append((area, cell_hits, ordered, raw_shifted))
                break

    if not candidates:
        return None, None, {"frame_brightness": float(np.mean(gray))}

    # Prefer a quad that clearly contains Sudoku cell structure over an outer sheet border.
    grid_like = [c for c in candidates if c[1] >= 18]
    if grid_like:
        # Discard outer enclosing sheet/margin quads when an inner grid quad (>= 25% area
        # and <= 92% area) also contains cell structure inside them.
        inner_filtered = []
        for cand in grid_like:
            area_a, _, corners_a, _ = cand
            encloses_grid = False
            for other in grid_like:
                area_b, cells_b, corners_b, _ = other
                if cells_b < 18:
                    continue
                ratio = area_b / max(area_a, 1.0)
                if 0.25 <= ratio <= 0.92:
                    center_b = tuple(float(v) for v in corners_b.mean(axis=0))
                    if cv2.pointPolygonTest(corners_a, center_b, False) >= 0:
                        encloses_grid = True
                        break
            if not encloses_grid:
                inner_filtered.append(cand)
        pool = inner_filtered if inner_filtered else grid_like
        best = max(pool, key=lambda item: (min(item[1], 81), item[0]))
    else:
        best = max(candidates, key=lambda item: item[0])

    best_area, best_cells, best_corners, best_raw = best
    metrics = {
        "frame_brightness": float(np.mean(gray)),
        "grid_area_ratio": float(best_area / max(frame_area, 1.0)),
        "internal_cell_hits": float(best_cells),
    }
    return best_corners, best_raw, metrics


class GridFinder:
    """Finds the Sudoku grid and stabilizes its 4 corners via a 5-frame moving average."""

    def __init__(
        self,
        buffer_size: int = 5,
        jump_threshold: float = 65.0,
        still_ratio: float = 0.008,
    ) -> None:
        self.buffer_size = buffer_size
        self.jump_threshold = jump_threshold
        self.still_ratio = still_ratio
        self.corner_buffer: deque = deque(maxlen=buffer_size)
        self.missed_frames = 0
        self.last_raw_contour: Optional[np.ndarray] = None
        self.last_metrics: Dict[str, float] = {}

    def reset(self) -> None:
        """Clear temporal corner averaging history."""
        self.corner_buffer.clear()
        self.missed_frames = 0
        self.last_raw_contour = None
        self.last_metrics = {}

    def find(
        self,
        frame: np.ndarray,
        use_temporal_avg: bool = True,
    ) -> Optional[np.ndarray]:
        """Detect and return smoothed 4x2 grid corners, or None if not found."""
        corners, raw_contour, metrics = detect_grid_contour(frame)
        self.last_metrics = metrics
        self.last_raw_contour = raw_contour

        if corners is None:
            self.missed_frames += 1
            if use_temporal_avg and self.missed_frames <= 2 and len(self.corner_buffer) > 0:
                return np.mean(self.corner_buffer, axis=0).astype(np.float32)
            self.corner_buffer.clear()
            return None

        self.missed_frames = 0
        if not use_temporal_avg:
            return corners

        if len(self.corner_buffer) > 0:
            prev_mean = np.mean(self.corner_buffer, axis=0)
            displacement = float(np.mean(np.linalg.norm(corners - prev_mean, axis=1)))
            # Only average while the page is held still: when it moves, the mean lags behind
            # the real grid and cells get cut across grid lines (empty cells read as 1, digits lost).
            grid_side = float(np.mean(_quad_edge_lengths(corners)))
            if displacement > self.jump_threshold or displacement > self.still_ratio * grid_side:
                self.corner_buffer.clear()

        self.corner_buffer.append(corners)
        return np.mean(self.corner_buffer, axis=0).astype(np.float32)


# ==================================================
# PERSON 2 - Page straightener
# Owns: Computes forward 450x450 perspective warp, inverse overlay unwarp, and click coordinate mapping.
# ==================================================


def warp_grid(
    frame: np.ndarray,
    corners: np.ndarray,
    size: int = WARP_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp the tilted Sudoku quadrilateral to a flat size x size square image."""
    src = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix_fwd = cv2.getPerspectiveTransform(src, dst)
    matrix_inv = cv2.getPerspectiveTransform(dst, src)
    warped = cv2.warpPerspective(frame, matrix_fwd, (size, size))
    return warped, matrix_fwd, matrix_inv


def unwarp_overlay(
    frame: np.ndarray,
    overlay_canvas: np.ndarray,
    matrix_inv: np.ndarray,
    alpha: float = 0.9,
) -> np.ndarray:
    """Project a 450x450 overlay canvas back into the original camera perspective."""
    h, w = frame.shape[:2]
    warped_back = cv2.warpPerspective(overlay_canvas, matrix_inv, (w, h))
    mask = np.any(warped_back > 12, axis=2)
    if not np.any(mask):
        return frame

    output = frame.copy()
    blended = cv2.addWeighted(frame, 1.0 - alpha, warped_back, alpha, 0.0)
    output[mask] = blended[mask]
    return output


def map_point_to_cell(
    point_xy: Tuple[int, int],
    matrix_fwd: np.ndarray,
    size: int = WARP_SIZE,
) -> Optional[Tuple[int, int]]:
    """Map a click coordinate in the camera frame into a (row, col) grid cell."""
    pt = np.array([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(pt, matrix_fwd)[0, 0]
    wx, wy = float(transformed[0]), float(transformed[1])
    if 0.0 <= wx < float(size) and 0.0 <= wy < float(size):
        cell_size = size // 9
        col = min(8, max(0, int(wx // cell_size)))
        row = min(8, max(0, int(wy // cell_size)))
        return (row, col)
    return None


# ==================================================
# PERSON 8 - Handwriting
# Owns: Normalizes thin pen strokes and applies morphological/slant/rotation/elastic handwriting augmentations.
# ==================================================


def normalize_digit_stroke(binary_patch: np.ndarray, handwriting_mode: bool = False) -> np.ndarray:
    """Apply gentle distortion-tolerant morphological cleanup to binary digit strokes."""
    if binary_patch.size == 0:
        return binary_patch

    fg_ratio = float(np.count_nonzero(binary_patch)) / float(binary_patch.size)
    cleaned = binary_patch.copy()

    # Bridge tiny 1px pen gaps only on ultra-thin broken hairline strokes.
    gap_threshold = 0.14 if handwriting_mode else 0.09
    if fg_ratio < gap_threshold and min(cleaned.shape) >= 8:
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.dilate(cleaned, kernel, iterations=1)
    elif handwriting_mode and fg_ratio > 0.48 and min(cleaned.shape) >= 8:
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.erode(cleaned, kernel, iterations=1)
    return cleaned


def apply_handwriting_augmentation(
    digit_img: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply morphological thinning/thickening, slant, rotation, and mild distortion."""
    # Owned by PERSON 8 (Handwriting): synthesizes realistic pen-thickness, slant, rotation, and wavy stroke distortions for training.
    h, w = digit_img.shape[:2]
    aug = digit_img.copy()

    # Safe morphological thickening/thinning on inverted foreground (white digit on black).
    inv = 255 - aug
    fg_ratio = float(np.count_nonzero(inv > 127)) / float(max(inv.size, 1))
    morph_choice = int(rng.integers(0, 3))
    if morph_choice == 1 and fg_ratio < 0.24:
        inv = cv2.dilate(inv, np.ones((2, 2), np.uint8), iterations=1)
    elif morph_choice == 2 and fg_ratio > 0.26:
        inv = cv2.erode(inv, np.ones((2, 2), np.uint8), iterations=1)

    # Slant (shear) + rotation + slight anisotropic scale jitter around center.
    angle = float(rng.uniform(-10.0, 10.0))
    shear = float(rng.uniform(-0.16, 0.16))
    scale_x = float(rng.uniform(0.90, 1.10))
    scale_y = float(rng.uniform(0.92, 1.08))

    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    shear_mat = np.array(
        [[scale_x, shear, -shear * h / 2.0 + (1.0 - scale_x) * w / 2.0], [0.0, scale_y, (1.0 - scale_y) * h / 2.0]],
        dtype=np.float32,
    )
    rot_3 = np.vstack([rot_mat, [0.0, 0.0, 1.0]])
    shear_3 = np.vstack([shear_mat, [0.0, 0.0, 1.0]])
    combined = (shear_3 @ rot_3)[:2, :]

    warped_inv = cv2.warpAffine(
        inv,
        combined,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Subtle elastic waviness to mimic natural hand jitter.
    if rng.random() < 0.55:
        yy, xx = np.indices((h, w), dtype=np.float32)
        amp = float(rng.uniform(0.4, 1.0))
        freq = float(rng.uniform(0.12, 0.22))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        map_x = xx + amp * np.sin(yy * freq + phase)
        map_y = yy + amp * 0.5 * np.cos(xx * freq + phase)
        warped_inv = cv2.remap(
            warped_inv,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    out = 255 - warped_inv
    if rng.random() < 0.4:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.45:
        noise = rng.normal(0.0, float(rng.uniform(1.5, 5.0)), size=out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return out


# ==================================================
# PERSON 3 - Digit reader
# Owns: Cuts 81 border-trimmed cells, removes lines/noise, extracts 8x8 features and shape descriptors, and performs KNN + multi-frame OCR voting.
# ==================================================


def slice_cells(warped_grid: np.ndarray, margin: Optional[int] = None) -> List[np.ndarray]:
    """Slice a 450x450 warped grid into 81 border-trimmed (default 18% margin) grayscale cell patches."""
    crop_margin = int(CELL_SIZE * 0.18) if margin is None else int(margin)
    gray = (
        cv2.cvtColor(warped_grid, cv2.COLOR_BGR2GRAY)
        if warped_grid.ndim == 3
        else warped_grid.copy()
    )
    if gray.shape[:2] != (WARP_SIZE, WARP_SIZE):
        gray = cv2.resize(gray, (WARP_SIZE, WARP_SIZE), interpolation=cv2.INTER_AREA)

    cells: List[np.ndarray] = []
    for r in range(9):
        for c in range(9):
            y1 = r * CELL_SIZE + crop_margin
            y2 = (r + 1) * CELL_SIZE - crop_margin
            x1 = c * CELL_SIZE + crop_margin
            x2 = (c + 1) * CELL_SIZE - crop_margin
            cells.append(gray[y1:y2, x1:x2])
    return cells


def _is_border_line_artifact(
    x: int,
    y: int,
    w: int,
    h: int,
    area: float,
    crop_w: int,
    crop_h: int,
) -> bool:
    """Reject contours touching edges as border fragments, extreme aspect ratios, or tiny noise."""
    cell_area = float(max(crop_w * crop_h, 1))
    cx = (x + w / 2.0) / float(max(crop_w, 1))
    cy = (y + h / 2.0) / float(max(crop_h, 1))

    aspect_wh = float(w) / float(max(h, 1))
    aspect_hw = float(h) / float(max(w, 1))
    is_thin_centered_1 = (0.28 <= cx <= 0.72) and (h >= 0.35 * crop_h) and (aspect_hw <= 10.0)

    if aspect_wh > 2.5:
        return True
    if aspect_hw > 4.5 and not is_thin_centered_1:
        return True

    min_area = (0.014 * cell_area) if is_thin_centered_1 else (0.03 * cell_area)
    if area < min_area:
        return True

    # Reject contours touching the cropped boundary that hug the outer border or span a corner/edge.
    touches_left = x <= 0
    touches_right = (x + w) >= crop_w
    touches_top = y <= 0
    touches_bottom = (y + h) >= crop_h

    if (touches_left or touches_right) and (touches_top or touches_bottom):
        return True
    if touches_left and cx < 0.24:
        return True
    if touches_right and cx > 0.76:
        return True
    if touches_top and cy < 0.22:
        return True
    if touches_bottom and cy > 0.78:
        return True
    if (touches_left or touches_right) and w <= max(4, int(0.18 * crop_w)) and h >= int(0.65 * crop_h):
        return True
    if (touches_top or touches_bottom) and h <= max(4, int(0.18 * crop_h)) and w >= int(0.65 * crop_w):
        return True

    return False


def _extract_hole_descriptors(tight_patch: np.ndarray) -> Tuple[bool, float, int]:
    """Inspect tight binary digit patch with RETR_CCOMP for enclosed holes and vertical hole center."""
    h, w = tight_patch.shape[:2]
    if h < 4 or w < 3:
        return False, 0.0, 0

    padded = cv2.copyMakeBorder(tight_patch, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return False, 0.0, 0

    holes: List[Tuple[float, float]] = []
    hier = hierarchy[0]
    for idx, cnt in enumerate(contours):
        parent = int(hier[idx][3])
        if parent == -1:
            continue
        area = float(cv2.contourArea(cnt))
        hx, hy, hw, hh = cv2.boundingRect(cnt)
        # Filter 1px checkerboard pinholes while keeping tight real digit loops.
        if area >= 1.5 or (hw >= 2 and hh >= 2):
            center_y = (float(hy - 1) + float(hh) / 2.0)
            score = max(area, float(hw * hh))
            holes.append((score, center_y))

    if not holes:
        return False, 0.0, 0

    primary_score, primary_cy = max(holes, key=lambda item: item[0])
    # Ignore compression pinholes that are tiny next to the main loop (keeps both loops of an 8).
    hole_count = sum(1 for score, _ in holes if score >= 0.15 * primary_score)
    return True, float(np.clip(primary_cy, 0.0, float(h))), hole_count


def preprocess_cell_digit(
    cell_gray: np.ndarray,
    min_contrast: float = 16.0,
    handwriting_mode: bool = False,
) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    """Clean webcam noise via morphological opening + adaptive/Otsu threshold, extract contour & hole descriptors, and resize to 8x8 binary vector."""
    # Owned by PERSON 3 (Digit reader): empty-cell contrast check, opening + Otsu/adaptive binarization, artifact rejection, square-pad 8x8 extraction, and hole/ink descriptors; calls PERSON 8's normalize_digit_stroke on the tight patch (and lowers contrast thresholds when PERSON 8 handwriting_mode=True).
    if cell_gray.ndim == 3:
        cell_gray = cv2.cvtColor(cell_gray, cv2.COLOR_BGR2GRAY)

    crop_h, crop_w = cell_gray.shape[:2]

    # Slight morphological opening on inverted foreground before Otsu removes 1px webcam speckles.
    inv = 255 - cell_gray
    inv_opened = cv2.morphologyEx(inv, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cleaned = 255 - inv_opened

    # Combine global Otsu threshold with Gaussian adaptive threshold to reject shadow gradients.
    _, otsu_bin = cv2.threshold(cleaned, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    adapt_c = 2 if handwriting_mode else 3
    adaptive_bin = cv2.adaptiveThreshold(
        cleaned,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        adapt_c,
    )
    binary = cv2.bitwise_and(otsu_bin, adaptive_bin)

    fg_pixels = cleaned[binary == 255]
    bg_pixels = cleaned[binary == 0]
    if fg_pixels.size == 0 or bg_pixels.size == 0:
        return None, {"contrast": 0.0, "empty": 1.0}

    fg_mean = float(np.mean(fg_pixels))
    bg_mean = float(np.mean(bg_pixels))
    contrast = bg_mean - fg_mean
    fg_fraction = float(fg_pixels.size) / float(cell_gray.size)

    eff_min_contrast = min(min_contrast, 8.0) if (handwriting_mode and min_contrast == 16.0) else min_contrast
    rel_ratio = 0.04 if handwriting_mode else 0.11
    if contrast < eff_min_contrast or (bg_mean > 140.0 and contrast < rel_ratio * bg_mean):
        return None, {"contrast": contrast, "empty": 1.0}
    if fg_fraction > 0.65:
        return None, {"contrast": contrast, "empty": 1.0}

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_h_frac = 0.20 if handwriting_mode else 0.24
    min_h_px = 7 if handwriting_mode else 8
    valid_contours = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        x, y, w, h = cv2.boundingRect(cnt)
        if h < max(min_h_px, int(min_h_frac * crop_h)) or w < 2:
            continue
        if _is_border_line_artifact(x, y, w, h, area, crop_w, crop_h):
            continue
        valid_contours.append((area, (x, y, w, h), cnt))

    if not valid_contours:
        return None, {"contrast": contrast, "empty": 1.0}

    best_area, (x, y, w, h), best_cnt = max(valid_contours, key=lambda item: item[0])

    # Mask using outer contour polygon AND Otsu binary so holes inside 4, 6, 8, 9 stay intact.
    contour_mask = np.zeros_like(binary)
    cv2.drawContours(contour_mask, [best_cnt], -1, 255, thickness=-1)
    clean_binary = cv2.bitwise_and(binary, contour_mask)
    tight_patch = clean_binary[y : y + h, x : x + w]
    tight_patch = normalize_digit_stroke(tight_patch, handwriting_mode=handwriting_mode)

    # Pad and center tight bounding box into a square canvas preserving aspect ratio.
    # Keep margin minimal (~5%) so the digit fills the 8x8 patch cleanly without blurring loops.
    max_dim = max(w, h)
    pad = max(1, int(round(0.05 * max_dim)))
    canvas_side = max_dim + 2 * pad
    square_canvas = np.zeros((canvas_side, canvas_side), dtype=np.uint8)
    offset_y = (canvas_side - h) // 2
    offset_x = (canvas_side - w) // 2
    square_canvas[offset_y : offset_y + h, offset_x : offset_x + w] = tight_patch

    aspect_ratio = float(w) / float(max(h, 1))
    has_hole, hole_cy, hole_count = _extract_hole_descriptors(tight_patch)
    top_ink = float(np.count_nonzero(tight_patch[: h // 2, :]))
    bottom_ink = float(np.count_nonzero(tight_patch[(h + 1) // 2 :, :]))
    # Upper-middle band split left/right: a 6 is open on the right there, an 8 is closed on both sides.
    upper_band = tight_patch[int(0.2 * h) : int(0.45 * h), :]
    upper_right = upper_band[:, int(0.55 * w) :]
    upper_left = upper_band[:, : int(0.45 * w)]
    upper_right_ink = float(np.count_nonzero(upper_right)) / float(max(upper_right.size, 1))
    upper_left_ink = float(np.count_nonzero(upper_left)) / float(max(upper_left.size, 1))

    # Downsample to 8x8 and binarize to a 64-feature binary patch.
    patch_8x8 = cv2.resize(square_canvas, (8, 8), interpolation=cv2.INTER_AREA)
    thresh_bin = max(36.0, 0.54 * float(np.max(patch_8x8)))
    binary_8x8 = (patch_8x8 >= thresh_bin).astype(np.float32).reshape(FEATURE_DIM)

    info = {
        "contrast": contrast,
        "empty": 0.0,
        "contour_area": best_area,
        "aspect_ratio": aspect_ratio,
        "has_hole": 1.0 if has_hole else 0.0,
        "hole_cy": hole_cy,
        "digit_h": float(h),
        "hole_count": float(hole_count),
        "top_ink": top_ink,
        "bottom_ink": bottom_ink,
        "upper_right_ink": upper_right_ink,
        "upper_left_ink": upper_left_ink,
    }
    return binary_8x8, info


# ==================================================
# PERSON 4 - Dataset lead
# Owns: Loads and appends persistent [t] user-labeled digit samples in data/user_taught.npz for KNN retraining.
# ==================================================


def load_user_taught_samples(
    path: str = USER_TAUGHT_PATH,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load persisted [t] user-corrected digit patches and labels from data/user_taught.npz."""
    if not path or not os.path.exists(path):
        return np.empty((0, FEATURE_DIM), dtype=np.float32), np.empty((0,), dtype=np.int32)
    try:
        with np.load(path) as data:
            if "X" not in data or "y" not in data or data["y"].size == 0:
                return np.empty((0, FEATURE_DIM), dtype=np.float32), np.empty((0,), dtype=np.int32)
            X_u = np.asarray(data["X"], dtype=np.float32).reshape(-1, FEATURE_DIM)
            y_u = np.asarray(data["y"], dtype=np.int32).ravel()
            n = min(len(X_u), len(y_u))
            return X_u[:n], y_u[:n]
    except Exception:
        return np.empty((0, FEATURE_DIM), dtype=np.float32), np.empty((0,), dtype=np.int32)


def append_user_taught_sample(
    feat: np.ndarray,
    label: int,
    path: str = USER_TAUGHT_PATH,
) -> Tuple[np.ndarray, np.ndarray]:
    """Append one user-corrected (64-D patch, digit) pair to data/user_taught.npz."""
    X_u, y_u = load_user_taught_samples(path)
    new_x = np.asarray(feat, dtype=np.float32).reshape(1, FEATURE_DIM)
    new_y = np.array([int(label)], dtype=np.int32)
    if len(y_u) > 0:
        X_u = np.vstack([X_u, new_x])
        y_u = np.concatenate([y_u, new_y])
    else:
        X_u = new_x
        y_u = new_y
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, X=X_u, y=y_u)
    return X_u, y_u


# ==================================================
# PERSON 3 - Digit reader
# Owns: Runs KNN 8x8 digit classification with geometric 1/6/9 post-filtering, live [t] refitting, and 5-frame majority voting.
# ==================================================


class DigitReader:
    """KNN-based 8x8 binary patch digit reader with persistent live training support."""

    def __init__(
        self,
        model_path: str = "models/knn_sudoku.pkl",
        user_taught_path: str = USER_TAUGHT_PATH,
        handwriting_mode: bool = False,
    ) -> None:
        self.model_path = model_path
        self.user_taught_path = user_taught_path
        self.model: Optional[KNeighborsClassifier] = None
        self.handwriting_model: Optional[KNeighborsClassifier] = None
        self._X_hw_train: Optional[np.ndarray] = None
        self._y_hw_train: Optional[np.ndarray] = None
        self.handwriting_mode: bool = bool(handwriting_mode)
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.n_neighbors: int = 3
        self.user_taught_count: int = 0
        if os.path.exists(model_path):
            self.load(model_path)
        if self.handwriting_mode and self.model is not None:
            self._ensure_handwriting_model()

    def load(self, model_path: Optional[str] = None) -> None:
        """Load trained KNN classifier and merge any persisted user_taught.npz samples."""
        path = model_path or self.model_path
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.model = payload["model"]
        self.handwriting_model = None
        self._X_hw_train = None
        self._y_hw_train = None
        self.X_train = payload["X"].astype(np.float32)
        self.y_train = payload["y"].astype(np.int32)
        self.n_neighbors = int(payload.get("k", 3))
        self.user_taught_count = int(payload.get("user_taught_count", 0))

        X_u, y_u = load_user_taught_samples(self.user_taught_path)
        if len(y_u) > self.user_taught_count:
            extra_x = np.repeat(X_u[self.user_taught_count :], 3, axis=0)
            extra_y = np.repeat(y_u[self.user_taught_count :], 3)
            self.X_train = np.vstack([self.X_train, extra_x])
            self.y_train = np.concatenate([self.y_train, extra_y])
            self.user_taught_count = int(len(y_u))
            self.model = KNeighborsClassifier(
                n_neighbors=self.n_neighbors,
                weights="distance",
                metric="manhattan",
            )
            self.model.fit(self.X_train, self.y_train)

    def _ensure_handwriting_model(self) -> None:
        """Build handwriting-tuned KNN model using Person 8 dataset/augmentations and existing KNN data."""
        # Owned by PERSON 8 (Handwriting): builds dedicated handwriting-weighted KNN without altering printed self.model.
        if self.handwriting_model is not None or self.X_train is None or self.y_train is None:
            return
        from sklearn.datasets import load_digits

        rng = np.random.default_rng(8)
        digs = load_digits()
        hw_feats: List[np.ndarray] = []
        hw_labels: List[int] = []
        per_digit_imgs: Dict[int, List[np.ndarray]] = {d: [] for d in range(1, 10)}

        for img, lbl in zip(digs.images, digs.target):
            d = int(lbl)
            if not (1 <= d <= 9):
                continue
            inv = np.clip((16.0 - img) * (255.0 / 16.0), 0, 255).astype(np.uint8)
            big = cv2.resize(inv, (32, 32), interpolation=cv2.INTER_CUBIC)
            feat, _ = preprocess_cell_digit(big, min_contrast=8.0, handwriting_mode=True)
            if feat is not None:
                hw_feats.append(feat)
                hw_labels.append(d)
            if len(per_digit_imgs[d]) < 30:
                per_digit_imgs[d].append(big)

        for d in range(1, 10):
            for big in per_digit_imgs[d]:
                aug = apply_handwriting_augmentation(big, rng)
                feat, _ = preprocess_cell_digit(aug, min_contrast=8.0, handwriting_mode=True)
                if feat is not None:
                    hw_feats.append(feat)
                    hw_labels.append(d)

        if hw_feats:
            X_extra = np.repeat(np.vstack(hw_feats), 2, axis=0)
            y_extra = np.repeat(np.array(hw_labels, dtype=np.int32), 2)
            self._X_hw_train = np.vstack([self.X_train, X_extra])
            self._y_hw_train = np.concatenate([self.y_train, y_extra])
        else:
            self._X_hw_train = self.X_train.copy()
            self._y_hw_train = self.y_train.copy()

        hw_k = max(5, self.n_neighbors)
        hw_knn = KNeighborsClassifier(
            n_neighbors=hw_k,
            weights="distance",
            metric="manhattan",
        )
        hw_knn.fit(self._X_hw_train, self._y_hw_train)
        self.handwriting_model = hw_knn

    def set_handwriting_mode(self, enabled: bool) -> None:
        """Toggle Person 8 handwriting-tuned path on/off without altering printed-digit weights."""
        self.handwriting_mode = bool(enabled)
        if self.handwriting_mode and self.model is not None:
            self._ensure_handwriting_model()

    def save(self, model_path: Optional[str] = None) -> None:
        """Persist current KNN model and training arrays to disk."""
        if self.model is None or self.X_train is None or self.y_train is None:
            return
        path = model_path or self.model_path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "model": self.model,
            "X": self.X_train,
            "y": self.y_train,
            "k": self.n_neighbors,
            "feature_size": FEATURE_DIM,
            "user_taught_count": self.user_taught_count,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @staticmethod
    def _apply_geometric_filter(
        pred: int,
        conf: float,
        info: Dict[str, float],
        handwriting_mode: bool = False,
    ) -> Tuple[int, float]:
        """Disambiguate 1 vs 6/8/9, 5/8 vs 6 and 6 vs 9 using aspect ratio, RETR_CCOMP hole position, and top/bottom ink distribution."""
        aspect_ratio = float(info.get("aspect_ratio", 0.0))
        has_hole = float(info.get("has_hole", 0.0)) >= 0.5
        hole_cy = float(info.get("hole_cy", 0.0))
        digit_h = float(info.get("digit_h", 1.0))
        hole_count = int(info.get("hole_count", 0.0))
        top_ink = float(info.get("top_ink", 0.0))
        bottom_ink = float(info.get("bottom_ink", 0.0))

        # 1 vs 6/8/9 disambiguation (stricter ratio threshold in handwriting mode to respect slanted curves)
        one_max_ar = 0.36 if handwriting_mode else 0.46
        if pred in (6, 8, 9) and aspect_ratio < one_max_ar and not has_hole:
            return 1, max(conf, 0.78)
        if pred == 1 and aspect_ratio >= 0.52 and has_hole and hole_cy > 0.48 * digit_h:
            return 6, max(conf, 0.78)

        # 5 vs 6: a printed 5 never has a closed loop, but the 6 loop often closes up in the 8x8 patch
        if pred in (1, 5) and has_hole and hole_count == 1 and hole_cy > 0.55 * digit_h:
            return 6, max(conf, 0.78)
        # 8 vs 6: thin fonts lose the 6 hook gap in the 8x8 patch; an 8 keeps its upper-right stroke
        upper_right_ink = float(info.get("upper_right_ink", 0.0))
        upper_left_ink = float(info.get("upper_left_ink", 0.0))
        if (
            pred == 8
            and has_hole
            and hole_count == 1
            and hole_cy > 0.55 * digit_h
            and upper_left_ink > 0.0
            and upper_right_ink < 0.65 * upper_left_ink
        ):
            return 6, max(conf, 0.78)

        # 6 vs 9 (and single-hole 8) disambiguation via top-vs-bottom ink balance and hole vertical center
        if (
            (pred == 9 or (pred == 8 and hole_count == 1))
            and has_hole
            and bottom_ink > top_ink * 1.18
            and hole_cy > 0.52 * digit_h
        ):
            return 6, max(conf, 0.78)
        if (
            pred == 6
            and has_hole
            and top_ink > bottom_ink * 1.18
            and hole_cy < 0.48 * digit_h
        ):
            return 9, max(conf, 0.78)

        return pred, conf

    def predict_cell(self, cell_gray: np.ndarray) -> Tuple[int, float]:
        """Classify a single grayscale cell patch with KNN + geometric post-filtering."""
        if self.handwriting_mode and self.handwriting_model is None and self.model is not None:
            self._ensure_handwriting_model()
        active_model = (
            self.handwriting_model
            if (self.handwriting_mode and self.handwriting_model is not None)
            else self.model
        )
        if active_model is None:
            raise RuntimeError(
                f"KNN model not loaded ({self.model_path}). Run dataset_builder.py first."
            )
        min_c = 8.0 if self.handwriting_mode else 16.0
        feat, info = preprocess_cell_digit(
            cell_gray,
            min_contrast=min_c,
            handwriting_mode=self.handwriting_mode,
        )
        if feat is None:
            return 0, 1.0

        batch = feat.reshape(1, FEATURE_DIM)
        probs = active_model.predict_proba(batch)[0]
        best_col = int(np.argmax(probs))
        raw_pred = int(active_model.classes_[best_col])
        best_prob = float(probs[best_col])
        dists, _ = active_model.kneighbors(batch, n_neighbors=1)
        dist = float(dists[0, 0])
        dist_factor = float(np.clip(1.0 - max(0.0, dist - 2.0) / 8.0, 0.25, 1.0))
        raw_conf = best_prob * dist_factor
        return self._apply_geometric_filter(
            raw_pred, raw_conf, info, handwriting_mode=self.handwriting_mode
        )

    def read_grid(
        self,
        warped_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, List[Optional[np.ndarray]], List[Dict[str, float]]]:
        """Extract 81 cells, classify digits in one batch with geometric post-filter, and return (grid, confidences, patches, infos)."""
        # Owned by PERSON 3 (Digit reader): slices 81 cells, batches non-empty 64-D features into KNN, penalizes distance outliers, and applies geometric 1/6/9 rules (dispatches to PERSON 8 handwriting KNN + lower pencil threshold when handwriting_mode=True).
        if self.handwriting_mode and self.handwriting_model is None and self.model is not None:
            self._ensure_handwriting_model()
        active_model = (
            self.handwriting_model
            if (self.handwriting_mode and self.handwriting_model is not None)
            else self.model
        )
        if active_model is None:
            raise RuntimeError(
                f"KNN model not loaded ({self.model_path}). Run dataset_builder.py first."
            )

        cells = slice_cells(warped_grid)
        grid = np.zeros((9, 9), dtype=np.int32)
        confidences = np.ones((9, 9), dtype=np.float32)
        patches: List[Optional[np.ndarray]] = [None] * 81
        infos: List[Dict[str, float]] = []

        valid_indices: List[int] = []
        valid_features: List[np.ndarray] = []
        min_c = 8.0 if self.handwriting_mode else 16.0

        for idx, cell in enumerate(cells):
            feat, info = preprocess_cell_digit(
                cell,
                min_contrast=min_c,
                handwriting_mode=self.handwriting_mode,
            )
            infos.append(info)
            patches[idx] = feat
            if feat is not None:
                valid_indices.append(idx)
                valid_features.append(feat)

        if valid_features:
            batch = np.vstack(valid_features)
            probs = active_model.predict_proba(batch)
            best_col = np.argmax(probs, axis=1)
            preds = active_model.classes_[best_col]
            best_probs = probs[np.arange(len(valid_indices)), best_col]

            # Penalize confidence if nearest neighbor Hamming distance is unusually high.
            dists, _ = active_model.kneighbors(batch, n_neighbors=1)
            nn_dists = dists[:, 0]

            for pos, pred, prob, dist in zip(valid_indices, preds, best_probs, nn_dists):
                r, c = divmod(pos, 9)
                dist_factor = float(np.clip(1.0 - max(0.0, dist - 2.0) / 8.0, 0.25, 1.0))
                final_pred, final_conf = self._apply_geometric_filter(
                    int(pred),
                    float(prob) * dist_factor,
                    infos[pos],
                    handwriting_mode=self.handwriting_mode,
                )
                grid[r, c] = final_pred
                confidences[r, c] = final_conf

        return grid, confidences, patches, infos

    def teach_cell(
        self,
        warped_grid: np.ndarray,
        row: int,
        col: int,
        true_digit: int,
        persist: bool = True,
    ) -> bool:
        """Add or reinforce a cell sample with user label (1-9) and refit KNN live."""
        # Owned by PERSON 3 (Digit reader) for live cell feature extraction & refit; persists labeled samples to PERSON 4's data/user_taught.npz and models/knn_sudoku.pkl.
        if not (1 <= true_digit <= 9) or self.model is None:
            return False
        cells = slice_cells(warped_grid)
        teach_min_c = 8.0 if self.handwriting_mode else 15.0
        feat, _ = preprocess_cell_digit(
            cells[row * 9 + col],
            min_contrast=teach_min_c,
            handwriting_mode=self.handwriting_mode,
        )
        if feat is None:
            return False

        # Replicate live user correction n_neighbors times so uniform KNN voting adopts it immediately.
        reps = max(3, self.n_neighbors)
        new_X = np.repeat(feat.reshape(1, FEATURE_DIM), reps, axis=0)
        new_y = np.full(reps, int(true_digit), dtype=np.int32)
        if self.X_train is not None and self.y_train is not None:
            self.X_train = np.vstack([self.X_train, new_X])
            self.y_train = np.concatenate([self.y_train, new_y])
        else:
            self.X_train = new_X
            self.y_train = new_y

        self.model = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            weights="distance",
            metric="manhattan",
        )
        self.model.fit(self.X_train, self.y_train)
        if self.handwriting_model is not None and self._X_hw_train is not None and self._y_hw_train is not None:
            self._X_hw_train = np.vstack([self._X_hw_train, new_X])
            self._y_hw_train = np.concatenate([self._y_hw_train, new_y])
            self.handwriting_model = KNeighborsClassifier(
                n_neighbors=max(5, self.n_neighbors),
                weights="distance",
                metric="manhattan",
            )
            self.handwriting_model.fit(self._X_hw_train, self._y_hw_train)
        if persist:
            _, y_u = append_user_taught_sample(feat, true_digit, path=self.user_taught_path)
            self.user_taught_count = int(len(y_u))
            self.save()
        return True


class OCRMajorityVoter:
    """Maintains a rolling 5-frame window of 9x9 OCR grids and computes per-cell mode."""

    def __init__(self, window_size: int = 5) -> None:
        self.window_size = window_size
        self.buffer: deque = deque(maxlen=window_size)

    def reset(self) -> None:
        """Clear accumulated OCR frame votes."""
        self.buffer.clear()

    def ready(self, min_frames: int = 3) -> bool:
        """Return True once at least min_frames have been collected for voting."""
        return len(self.buffer) >= min_frames

    def update(self, grid: np.ndarray, use_voting: bool = True) -> np.ndarray:
        """Append a 9x9 OCR grid and return the per-cell majority vote (0..9)."""
        latest = np.asarray(grid, dtype=np.int32).copy()
        if not use_voting:
            self.buffer.clear()
            self.buffer.append(latest)
            return latest

        self.buffer.append(latest)
        stack = np.stack(self.buffer, axis=0)
        # Small 0.01 latest-frame bias breaks exact vote ties cleanly in favor of freshest frame.
        votes = np.stack(
            [
                (stack == d).sum(axis=0).astype(np.float32) + 0.01 * (latest == d)
                for d in range(10)
            ],
            axis=0,
        )
        return np.argmax(votes, axis=0).astype(np.int32)


# ==================================================
# PERSON 5 - Solver and screen
# Owns: Validates Sudoku rules, solves via MRV backtracking, caches session state, and renders solved/scanning/console screen outputs.
# ==================================================


def is_valid_board(grid: np.ndarray) -> bool:
    """Return True if all non-zero digits satisfy row, column, and 3x3 box uniqueness."""
    for i in range(9):
        row = grid[i, grid[i, :] > 0]
        if row.size != np.unique(row).size:
            return False
        col = grid[grid[:, i] > 0, i]
        if col.size != np.unique(col).size:
            return False
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            box = grid[br : br + 3, bc : bc + 3]
            vals = box[box > 0]
            if vals.size != np.unique(vals).size:
                return False
    return True


# ==================================================
# PERSON 6 - Checker
# Owns: Counts peer rule duplicates and strips lowest-confidence conflicting OCR entries when >= 17 valid clues remain.
# ==================================================


def _count_peer_conflicts(grid: np.ndarray, row: int, col: int) -> int:
    """Count how many peers in the same row, column, or 3x3 box hold the same digit."""
    val = int(grid[row, col])
    if val == 0:
        return 0
    count = int(np.count_nonzero(grid[row, :] == val)) - 1
    count += int(np.count_nonzero(grid[:, col] == val)) - 1
    br, bc = (row // 3) * 3, (col // 3) * 3
    box_matches = int(np.count_nonzero(grid[br : br + 3, bc : bc + 3] == val)) - 1
    return count + max(0, box_matches)


def resolve_ocr_conflicts(
    grid: np.ndarray,
    confidences: Optional[np.ndarray] = None,
    min_clues: int = 17,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Iteratively drop lowest-confidence duplicate cells until valid or below min_clues."""
    cleaned = np.asarray(grid, dtype=np.int32).copy()
    conf = (
        np.ones((9, 9), dtype=np.float32)
        if confidences is None
        else np.asarray(confidences, dtype=np.float32)
    )
    dropped_cells: List[Tuple[int, int]] = []

    while not is_valid_board(cleaned):
        conflicts = find_rule_conflicts(cleaned)
        if not conflicts:
            break
        # Drop the lowest-confidence conflicting cell; break ties by highest peer conflict count.
        drop_r, drop_c = min(
            conflicts,
            key=lambda rc: (
                float(conf[rc[0], rc[1]]),
                -_count_peer_conflicts(cleaned, rc[0], rc[1]),
                rc[0],
                rc[1],
            ),
        )
        cleaned[drop_r, drop_c] = 0
        dropped_cells.append((drop_r, drop_c))
        if int(np.count_nonzero(cleaned)) < min_clues:
            break

    return cleaned, dropped_cells


# ==================================================
# PERSON 5 - Solver and screen
# Owns: Combines conflict cleanup with iterative clue fallback, runs MRV backtracking, caches board state, and renders screen overlays.
# ==================================================


def solve_with_conflict_resolution(
    grid: np.ndarray,
    confidences: Optional[np.ndarray] = None,
    min_clues: int = 17,
    max_unsolvable_drops: int = 6,
) -> Tuple[bool, Optional[np.ndarray], np.ndarray, List[Tuple[int, int]]]:
    """Resolve duplicate conflicts first, then iteratively drop lowest-confidence clues if still unsolvable."""
    # Mixed role function: Stage 1 (resolve_ocr_conflicts / find_rule_conflicts) delegates duplicate cleanup to PERSON 6; Stage 2 (lowest-confidence iterative drops + solve_sudoku) belongs to PERSON 5.
    original = np.asarray(grid, dtype=np.int32).copy()
    conf = (
        np.ones((9, 9), dtype=np.float32)
        if confidences is None
        else np.asarray(confidences, dtype=np.float32)
    )

    # Stage 1: Resolve direct duplicate conflicts in rows, columns, and 3x3 boxes.
    cleaned, dropped = resolve_ocr_conflicts(original, confidences=conf, min_clues=min_clues)

    if is_valid_board(cleaned) and int(np.count_nonzero(cleaned)) >= min_clues:
        solved, solution = solve_sudoku(cleaned)
        if solved and solution is not None:
            return True, solution, cleaned, dropped

    # Check conflicting peers if a single duplicate pair had near-equal confidence.
    if len(dropped) == 1:
        dr, dc = dropped[0]
        val = int(original[dr, dc])
        peers = [
            (r, c)
            for (r, c) in find_rule_conflicts(original)
            if (r, c) != (dr, dc) and int(original[r, c]) == val
        ]
        peers.sort(key=lambda rc: float(conf[rc[0], rc[1]]))
        for pr, pc in peers:
            alt = original.copy()
            alt[pr, pc] = 0
            if is_valid_board(alt) and int(np.count_nonzero(alt)) >= min_clues:
                solved, solution = solve_sudoku(alt)
                if solved and solution is not None:
                    return True, solution, alt, [(pr, pc)]

    # Stage 2: Board has no direct duplicates (or duplicates cleared) yet remains unsolvable
    # due to a low-confidence non-duplicate misread (e.g., 9 read as 3). Drop up to
    # max_unsolvable_drops lowest-confidence clues down to min_clues until solvable.
    if is_valid_board(cleaned):
        working = cleaned.copy()
        working_dropped = list(dropped)
        for _ in range(max_unsolvable_drops):
            if int(np.count_nonzero(working)) <= min_clues:
                break
            remaining = [
                (int(r), int(c))
                for r, c in np.argwhere(working > 0)
            ]
            if not remaining:
                break
            drop_r, drop_c = min(remaining, key=lambda rc: (float(conf[rc[0], rc[1]]), rc[0], rc[1]))
            working[drop_r, drop_c] = 0
            working_dropped.append((drop_r, drop_c))
            solved, solution = solve_sudoku(working)
            if solved and solution is not None:
                return True, solution, working, working_dropped

    return False, None, cleaned, dropped


def solve_sudoku(grid: np.ndarray, max_steps: int = 250000) -> Tuple[bool, Optional[np.ndarray]]:
    """Solve a 9x9 Sudoku puzzle using MRV-accelerated backtracking."""
    # Owned by PERSON 5 (Solver and screen): bitmask + Minimum Remaining Values backtracking solver.
    board = np.asarray(grid, dtype=np.int32).copy()
    if board.shape != (9, 9) or not is_valid_board(board):
        return False, None

    row_mask = [0] * 9
    col_mask = [0] * 9
    box_mask = [0] * 9
    empties: List[Tuple[int, int]] = []

    for r in range(9):
        for c in range(9):
            val = int(board[r, c])
            if val == 0:
                empties.append((r, c))
            else:
                bit = 1 << val
                row_mask[r] |= bit
                col_mask[c] |= bit
                box_mask[(r // 3) * 3 + (c // 3)] |= bit

    ALL_DIGITS = 0b1111111110  # Bits 1..9
    steps = [0]

    def backtrack() -> bool:
        steps[0] += 1
        if steps[0] > max_steps:
            return False

        best_pos = -1
        best_cands = 0
        best_count = 10

        for idx, (r, c) in enumerate(empties):
            if board[r, c] != 0:
                continue
            b = (r // 3) * 3 + (c // 3)
            used = row_mask[r] | col_mask[c] | box_mask[b]
            cands = ALL_DIGITS & ~used
            cnt = cands.bit_count()
            if cnt == 0:
                return False
            if cnt < best_count:
                best_count = cnt
                best_pos = idx
                best_cands = cands
                if cnt == 1:
                    break

        if best_pos == -1:
            return True

        r, c = empties[best_pos]
        b = (r // 3) * 3 + (c // 3)
        cands = best_cands
        while cands:
            lsb = cands & -cands
            digit = lsb.bit_length() - 1
            cands ^= lsb

            board[r, c] = digit
            row_mask[r] |= lsb
            col_mask[c] |= lsb
            box_mask[b] |= lsb

            if backtrack():
                return True

            board[r, c] = 0
            row_mask[r] ^= lsb
            col_mask[c] ^= lsb
            box_mask[b] ^= lsb

        return False

    solved = backtrack()
    return (True, board) if solved else (False, None)


def draw_centered_digit(
    canvas: np.ndarray,
    row: int,
    col: int,
    digit: int,
    color: Tuple[int, int, int],
    font_scale: float = 1.15,
    thickness: int = 2,
) -> None:
    """Draw a centered digit inside cell (row, col) on a 450x450 canvas."""
    text = str(digit)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    cx = col * CELL_SIZE + (CELL_SIZE - tw) // 2
    cy = row * CELL_SIZE + (CELL_SIZE + th) // 2
    cv2.putText(canvas, text, (cx, cy), font, font_scale, color, thickness, cv2.LINE_AA)


def render_solution_overlay(
    overlay: np.ndarray,
    clue_grid: np.ndarray,
    cached_solution: np.ndarray,
) -> None:
    """Draw missing solved digits in green onto the 450x450 overlay, never overwriting valid clues."""
    for r in range(9):
        for c in range(9):
            if clue_grid[r, c] != 0:
                continue
            val = int(cached_solution[r, c])
            if 1 <= val <= 9:
                draw_centered_digit(overlay, r, c, val, (0, 255, 0))


render_solve_overlay = render_solution_overlay


def render_train_overlay(
    overlay: np.ndarray,
    live_grid: np.ndarray,
    selected_cell: Optional[Tuple[int, int]],
) -> None:
    """Draw recognized digits and highlight the selected cell for live KNN training."""
    # Owned by PERSON 5 (Solver and screen): renders PERSON 3's recognized digits and selection box on screen during [t] Train mode.
    for r in range(9):
        for c in range(9):
            val = int(live_grid[r, c])
            if val != 0:
                cv2.putText(
                    overlay,
                    str(val),
                    (c * CELL_SIZE + 5, r * CELL_SIZE + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 220, 40),
                    2,
                    cv2.LINE_AA,
                )
    if selected_cell is not None:
        sr, sc = selected_cell
        x1, y1 = sc * CELL_SIZE + 2, sr * CELL_SIZE + 2
        x2, y2 = (sc + 1) * CELL_SIZE - 2, (sr + 1) * CELL_SIZE - 2
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 3)


def render_scanning_overlay(
    overlay: np.ndarray,
    live_grid: np.ndarray,
    confidences: Optional[np.ndarray] = None,
) -> None:
    """Draw currently read OCR digits in blue/orange in top-left of each cell while scanning."""
    for r in range(9):
        for c in range(9):
            val = int(live_grid[r, c])
            if val == 0:
                continue
            conf = 1.0 if confidences is None else float(confidences[r, c])
            # Blue for confident reads, orange for lower-confidence reads.
            color = (255, 140, 20) if conf >= 0.65 else (0, 150, 255)
            cv2.putText(
                overlay,
                str(val),
                (c * CELL_SIZE + 4, r * CELL_SIZE + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
                cv2.LINE_AA,
            )


def format_grid_ascii(grid: np.ndarray) -> str:
    """Format a 9x9 Sudoku array cleanly with 3x3 subgrid borders for console output."""
    lines = ["+-------+-------+-------+"]
    for r in range(9):
        row_tokens = []
        for c in range(9):
            val = int(grid[r, c])
            row_tokens.append(str(val) if val != 0 else ".")
            if c in (2, 5):
                row_tokens.append("|")
        lines.append("| " + " ".join(row_tokens) + " |")
        if r in (2, 5, 8):
            lines.append("+-------+-------+-------+")
    return "\n".join(lines)


@dataclass
class SudokuSessionState:
    """Holds cached puzzle solution, active interaction mode, hints, and UI state."""

    mode: str = "s"  # 's': Solve, 'c': Checker, 'h': Hint, 't': Train, 'm': Minimal
    handwriting_mode: bool = False
    cached_clues: Optional[np.ndarray] = None
    cached_solution: Optional[np.ndarray] = None
    revealed_hints: List[Tuple[int, int]] = field(default_factory=list)
    selected_cell: Optional[Tuple[int, int]] = None
    status_note: str = "Ready - point camera at a Sudoku puzzle"

    def reset(self) -> None:
        """Reset cached puzzle, solution, revealed hints, and selected training cell."""
        self.cached_clues = None
        self.cached_solution = None
        self.revealed_hints.clear()
        self.selected_cell = None
        self.status_note = "Board cache reset - ready for new puzzle"


# ==================================================
# PERSON 6 - Checker
# Owns: Detects row/col/box rule conflicts, checks user-written digits against cached solutions, and draws red/green error overlays.
# ==================================================


def find_rule_conflicts(grid: np.ndarray) -> List[Tuple[int, int]]:
    """Detect cells that violate row, column, or 3x3 box uniqueness directly."""
    conflicts = set()
    for i in range(9):
        seen_r: Dict[int, List[int]] = {}
        seen_c: Dict[int, List[int]] = {}
        for j in range(9):
            vr = int(grid[i, j])
            if vr != 0:
                seen_r.setdefault(vr, []).append(j)
            vc = int(grid[j, i])
            if vc != 0:
                seen_c.setdefault(vc, []).append(j)
        for cols in seen_r.values():
            if len(cols) > 1:
                for c in cols:
                    conflicts.add((i, c))
        for rows in seen_c.values():
            if len(rows) > 1:
                for r in rows:
                    conflicts.add((r, i))

    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            seen_b: Dict[int, List[Tuple[int, int]]] = {}
            for r in range(br, br + 3):
                for c in range(bc, bc + 3):
                    vb = int(grid[r, c])
                    if vb != 0:
                        seen_b.setdefault(vb, []).append((r, c))
            for coords in seen_b.values():
                if len(coords) > 1:
                    conflicts.update(coords)

    return sorted(conflicts)


def check_user_entries(
    live_grid: np.ndarray,
    cached_clues: Optional[np.ndarray],
    cached_solution: Optional[np.ndarray],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Return (wrong_cells, correct_cells) by checking live digits against solution or rules."""
    if cached_solution is None or cached_clues is None:
        return find_rule_conflicts(live_grid), []

    wrong_cells: List[Tuple[int, int]] = []
    correct_cells: List[Tuple[int, int]] = []
    for r in range(9):
        for c in range(9):
            if cached_clues[r, c] == 0 and live_grid[r, c] != 0:
                if int(live_grid[r, c]) == int(cached_solution[r, c]):
                    correct_cells.append((r, c))
                else:
                    wrong_cells.append((r, c))
    return wrong_cells, correct_cells


def render_checker_overlay(
    overlay: np.ndarray,
    wrong_cells: List[Tuple[int, int]],
    correct_cells: List[Tuple[int, int]],
    cached_solution: Optional[np.ndarray] = None,
) -> None:
    """Highlight incorrect user entries in red and confirmed entries in green."""
    for r, c in correct_cells:
        x1, y1 = c * CELL_SIZE + 3, r * CELL_SIZE + 3
        x2, y2 = (c + 1) * CELL_SIZE - 3, (r + 1) * CELL_SIZE - 3
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 210, 0), 2)

    for r, c in wrong_cells:
        x1, y1 = c * CELL_SIZE + 2, r * CELL_SIZE + 2
        x2, y2 = (c + 1) * CELL_SIZE - 2, (r + 1) * CELL_SIZE - 2
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 4)
        cv2.line(overlay, (x1 + 4, y1 + 4), (x1 + 14, y1 + 14), (0, 0, 255), 2)
        cv2.line(overlay, (x1 + 14, y1 + 4), (x1 + 4, y1 + 14), (0, 0, 255), 2)
        if cached_solution is not None:
            cv2.putText(
                overlay,
                str(int(cached_solution[r, c])),
                (x2 - 16, y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 140, 255),
                1,
                cv2.LINE_AA,
            )


# ==================================================
# PERSON 7 - Hint mode
# Owns: Picks one valid unrevealed missing cell via MRV priority and renders hint digits on the overlay.
# ==================================================


def reveal_next_hint(
    cached_clues: np.ndarray,
    cached_solution: np.ndarray,
    revealed_hints: List[Tuple[int, int]],
    live_grid: Optional[np.ndarray] = None,
) -> Optional[Tuple[int, int]]:
    """Select and append one unrevealed missing cell using MRV priority."""
    revealed_set = set(revealed_hints)
    working = cached_clues.copy()
    if live_grid is not None:
        for r in range(9):
            for c in range(9):
                if working[r, c] == 0 and live_grid[r, c] == cached_solution[r, c]:
                    working[r, c] = live_grid[r, c]
    for r, c in revealed_hints:
        working[r, c] = cached_solution[r, c]

    candidates: List[Tuple[int, Tuple[int, int]]] = []
    for r in range(9):
        for c in range(9):
            if cached_clues[r, c] == 0 and (r, c) not in revealed_set:
                if live_grid is not None and live_grid[r, c] == cached_solution[r, c]:
                    continue
                used = set(working[r, :]) | set(working[:, c])
                br, bc = (r // 3) * 3, (c // 3) * 3
                used |= set(working[br : br + 3, bc : bc + 3].ravel())
                num_cands = len([d for d in range(1, 10) if d not in used])
                candidates.append((num_cands, (r, c)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen = candidates[0][1]
    revealed_hints.append(chosen)
    return chosen


def render_hint_overlay(
    overlay: np.ndarray,
    cached_solution: np.ndarray,
    revealed_hints: List[Tuple[int, int]],
) -> None:
    """Render revealed hint digits onto the 450x450 overlay, highlighting the newest one."""
    for idx, (r, c) in enumerate(revealed_hints):
        is_latest = idx == len(revealed_hints) - 1
        color = (0, 255, 180) if is_latest else (0, 200, 0)
        draw_centered_digit(overlay, r, c, int(cached_solution[r, c]), color)
        if is_latest:
            x1, y1 = c * CELL_SIZE + 3, r * CELL_SIZE + 3
            x2, y2 = (c + 1) * CELL_SIZE - 3, (r + 1) * CELL_SIZE - 3
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 0), 2)


# ==================================================
# PERSON 10 - Report and risks
# Owns: Defines the SafetyReport data structure carrying runtime risk warnings and quality metrics.
# ==================================================


@dataclass
class SafetyReport:
    """Diagnostic status returned by runtime quality and confidence checks."""

    ok: bool
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    resolved_grid: Optional[np.ndarray] = None
    dropped_cells: List[Tuple[int, int]] = field(default_factory=list)


# ==================================================
# PERSON 2 - Page straightener
# Owns: Perspective geometry distortion checks (_measure_angle_skew, _measure_page_curvature) from detected quad and warped grid.
# ==================================================


def _measure_angle_skew(corners: np.ndarray) -> Tuple[float, float]:
    """Compute edge aspect ratio and worst deviation from 90-degree corners."""
    edges = _quad_edge_lengths(corners)
    edge_ratio = float(np.min(edges)) / float(max(np.max(edges), 1.0))

    max_angle_dev = 0.0
    for i in range(4):
        p_prev = corners[(i - 1) % 4]
        p_curr = corners[i]
        p_next = corners[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            return 0.0, 90.0
        cos_a = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(cos_a)))
        max_angle_dev = max(max_angle_dev, abs(90.0 - angle_deg))
    return edge_ratio, max_angle_dev


def _measure_page_curvature(
    raw_contour: Optional[np.ndarray],
    corners: np.ndarray,
    warped_grid: np.ndarray,
) -> float:
    """Estimate page curvature via vectorized contour edge bow and grid-line alignment."""
    # Owned by PERSON 2 (Page straightener): checks contour bow against PERSON 1's edges and 50px interior grid-line alignment.
    contour_bow = 0.0
    if raw_contour is not None and len(raw_contour) >= 4:
        edges = _quad_edge_lengths(corners)
        min_edge = float(max(np.min(edges), 1.0))
        pts = raw_contour
        if len(pts) > 256:
            idx = np.linspace(0, len(pts) - 1, 256, dtype=np.int32)
            pts = pts[idx]
        a = corners
        b = np.roll(corners, -1, axis=0)
        ab = b - a  # (4, 2)
        ab_len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-6)  # (4,)
        # Broadcast (N, 1, 2) against (1, 4, 2).
        ap = pts[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        dists = np.linalg.norm(pts[:, None, :] - proj, axis=2)
        min_dists = np.min(dists, axis=1)
        contour_bow = float(np.percentile(min_dists, 95)) / min_edge

    # Also verify interior grid lines align near expected 50px multiples in warped image.
    gray = (
        cv2.cvtColor(warped_grid, cv2.COLOR_BGR2GRAY)
        if warped_grid.ndim == 3
        else warped_grid
    )
    thresh = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (3, 3), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        4,
    )
    line_scores = []
    for k in range(1, 9):
        pos = k * CELL_SIZE
        h_band = np.max(thresh[max(0, pos - 4) : min(WARP_SIZE, pos + 5), :], axis=0)
        v_band = np.max(thresh[:, max(0, pos - 4) : min(WARP_SIZE, pos + 5)], axis=1)
        line_scores.append(float(np.mean(h_band > 0)))
        line_scores.append(float(np.mean(v_band > 0)))
    grid_alignment = float(np.mean(line_scores)) if line_scores else 1.0

    # High curvature means high contour bow OR poor inner line alignment.
    if grid_alignment < 0.42:
        return max(contour_bow, 0.08 + (0.42 - grid_alignment) * 0.25)
    return contour_bow


# ==================================================
# PERSON 10 - Report and risks
# Owns: Evaluates runtime lighting, OCR confidence, and safety warning banners using Person 2 perspective checks and Person 5/6 board validation.
# ==================================================


def evaluate_runtime_safety(
    frame: np.ndarray,
    corners: Optional[np.ndarray],
    raw_contour: Optional[np.ndarray],
    warped_grid: Optional[np.ndarray],
    read_grid: Optional[np.ndarray] = None,
    confidences: Optional[np.ndarray] = None,
    cell_infos: Optional[List[Dict[str, float]]] = None,
    handwriting_mode: bool = False,
) -> SafetyReport:
    """Inspect lighting, viewing angle, page flatness, and OCR reliability."""
    # Mixed role function: owned by PERSON 10 (Report and risks) for lighting/angle/curvature/OCR confidence checks; delegates conflict & solvability verification (lines below) to PERSON 6/PERSON 5 before emitting safety warnings.
    warnings: List[str] = []
    metrics: Dict[str, float] = {}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    mean_luma = float(np.mean(gray))
    metrics["brightness"] = mean_luma
    if mean_luma < 45.0:
        warnings.append("Bad lighting: scene too dark")
    elif mean_luma > 242.0:
        warnings.append("Bad lighting: overexposed/glare")

    if corners is None or warped_grid is None:
        warnings.append("Grid not detected - align full 9x9 border in view")
        return SafetyReport(ok=False, warnings=warnings, metrics=metrics)

    # Check warped lighting contrast / shadow glare across the board.
    w_gray = (
        cv2.cvtColor(warped_grid, cv2.COLOR_BGR2GRAY)
        if warped_grid.ndim == 3
        else warped_grid
    )
    luma_std = float(np.std(w_gray))
    metrics["board_contrast_std"] = luma_std
    min_board_std = 12.0 if handwriting_mode else 18.0
    if luma_std < min_board_std:
        warnings.append("Bad lighting: very low board contrast")

    edge_ratio, max_angle_dev = _measure_angle_skew(corners)
    metrics["edge_ratio"] = edge_ratio
    metrics["max_angle_dev_deg"] = max_angle_dev
    if edge_ratio < 0.45 or max_angle_dev > 38.0:
        warnings.append("Steep camera angle - hold camera flatter above page")

    curvature_score = _measure_page_curvature(raw_contour, corners, warped_grid)
    metrics["curvature_score"] = curvature_score
    if curvature_score > 0.065:
        warnings.append("Curved/bent page detected - flatten paper for accurate OCR")

    resolved_grid: Optional[np.ndarray] = None
    dropped_cells: List[Tuple[int, int]] = []

    if read_grid is not None and confidences is not None:
        clue_mask = read_grid > 0
        clue_count = int(np.count_nonzero(clue_mask))
        metrics["clue_count"] = float(clue_count)

        if clue_count > 0:
            avg_conf = float(np.mean(confidences[clue_mask]))
            low_conf_count = int(np.count_nonzero(confidences[clue_mask] < 0.55))
            metrics["avg_ocr_conf"] = avg_conf
            metrics["low_conf_cells"] = float(low_conf_count)
            if avg_conf < 0.60 or low_conf_count >= 6:
                warnings.append("Low OCR confidence - improve focus or lighting")
        else:
            metrics["avg_ocr_conf"] = 0.0

        if cell_infos:
            non_empty_contrasts = [
                info["contrast"] for info in cell_infos if info.get("empty", 1.0) == 0.0
            ]
            min_cell_c = 16.0 if handwriting_mode else 35.0
            if non_empty_contrasts and float(np.mean(non_empty_contrasts)) < min_cell_c:
                warnings.append("Weak ink/lighting contrast inside cells")

        has_conflict = not is_valid_board(read_grid)
        if clue_count < 17:
            warnings.append(f"Too few digits read ({clue_count} < 17) - cannot solve reliably")
        else:
            needs_resolution = has_conflict or not solve_sudoku(read_grid)[0]
            if needs_resolution:
                solved_ok, _, cleaned, dropped = solve_with_conflict_resolution(
                    read_grid,
                    confidences=confidences,
                    min_clues=17,
                    max_unsolvable_drops=6,
                )
                valid_clues = int(np.count_nonzero(cleaned))
                metrics["dropped_conflict_cells"] = float(len(dropped))
                metrics["resolved_clue_count"] = float(valid_clues)
                if solved_ok and valid_clues >= 17:
                    resolved_grid = cleaned
                    dropped_cells = dropped
                elif valid_clues < 17:
                    warnings.append(
                        f"Too few valid clues after conflict cleanup ({valid_clues} < 17) - cannot solve reliably"
                    )
                else:
                    warnings.append("Conflicting or unsolvable OCR digits detected")

    return SafetyReport(
        ok=len(warnings) == 0,
        warnings=warnings,
        metrics=metrics,
        resolved_grid=resolved_grid,
        dropped_cells=dropped_cells,
    )


def _fit_text_scale(
    text: str,
    base_scale: float,
    thickness: int,
    max_width: int,
    min_scale: float = 0.30,
) -> float:
    """Scale font size down smoothly only if text exceeds available horizontal space."""
    scale = base_scale
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    if tw > max_width and tw > 0:
        scale = max(min_scale, scale * float(max_width) / float(tw))
    return scale


def draw_safety_banner(
    frame: np.ndarray,
    report: SafetyReport,
    session: SudokuSessionState,
) -> np.ndarray:
    """Draw width-scaled status HUD, Person 10 warning alerts, and bottom controls on the display frame."""
    # Mixed role function: top mode/status bar and bottom shortcut bar render PERSON 5's screen HUD; middle red WARNING block renders PERSON 10's runtime safety messages.
    out = frame.copy()
    h, w = out.shape[:2]
    ui_scale = max(0.75, float(w) / 720.0)
    pad_x = max(8, int(round(10 * ui_scale)))
    max_text_w = max(120, w - 2 * pad_x)

    mode_names = {
        "s": "SOLVE",
        "c": "CHECKER",
        "h": "HINT",
        "t": "TRAIN/CORRECT",
        "m": "MINIMAL PRINT",
    }
    mode_label = mode_names.get(session.mode, session.mode.upper())
    if session.handwriting_mode:
        mode_label = f"{mode_label} [HW]"
    solved_tag = "CACHED" if session.cached_solution is not None else "SCANNING"

    top_h = max(32, int(round(36 * ui_scale)))
    top_thick = max(1, int(round(1.3 * ui_scale)))
    header = f"Mode: {mode_label} | Board: {solved_tag} | {session.status_note}"
    top_scale = _fit_text_scale(header, 0.54 * ui_scale, top_thick, max_text_w)

    cv2.rectangle(out, (0, 0), (w, top_h), (25, 25, 25), -1)
    cv2.putText(
        out,
        header,
        (pad_x, int(round(top_h * 0.68))),
        cv2.FONT_HERSHEY_SIMPLEX,
        top_scale,
        (240, 240, 240),
        top_thick,
        cv2.LINE_AA,
    )

    if report.warnings:
        warn_row_h = max(22, int(round(25 * ui_scale)))
        warn_pad = max(8, int(round(10 * ui_scale)))
        warn_top = top_h + 2
        warn_bot = warn_top + warn_pad + warn_row_h * min(len(report.warnings), 3)
        warn_thick = max(1, int(round(1.25 * ui_scale)))
        cv2.rectangle(out, (0, warn_top), (w, warn_bot), (20, 20, 140), -1)
        for i, msg in enumerate(report.warnings[:3]):
            line = f"WARNING: {msg}"
            w_scale = _fit_text_scale(line, 0.50 * ui_scale, warn_thick, max_text_w)
            y_pos = warn_top + int(round((i + 0.80) * warn_row_h))
            cv2.putText(
                out,
                line,
                (pad_x, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                w_scale,
                (120, 230, 255),
                warn_thick,
                cv2.LINE_AA,
            )

    bot_h = max(26, int(round(30 * ui_scale)))
    bot_thick = max(1, int(round(1.1 * ui_scale)))
    footer = "[s]Solve [c]Check [h]Hint [t]Train [p]Handwrite [m]Print [o]Img [v]Cam [w]Save [r]Reset [q]Quit"
    bot_scale = _fit_text_scale(footer, 0.43 * ui_scale, bot_thick, max_text_w)
    cv2.rectangle(out, (0, h - bot_h), (w, h), (25, 25, 25), -1)
    cv2.putText(
        out,
        footer,
        (pad_x, h - max(7, int(round(bot_h * 0.30)))),
        cv2.FONT_HERSHEY_SIMPLEX,
        bot_scale,
        (200, 230, 200),
        bot_thick,
        cv2.LINE_AA,
    )
    return out
