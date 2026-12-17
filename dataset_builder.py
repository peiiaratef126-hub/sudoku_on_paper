"""Dataset Builder and KNN Trainer for Sudoku on Paper.

Generates labeled 8x8 (64-feature) binary digit patches for digits 1..9 across
OpenCV printed fonts, typographic variants, real handwritten digits from
scikit-learn's load_digits, and Person 8's morphological/slant/distortion
augmentations, then trains and saves the KNeighborsClassifier model.
"""

import argparse
import json
import os
import pickle
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from sudoku_modules import (
    FEATURE_DIM,
    USER_TAUGHT_PATH,
    WARP_SIZE,
    append_user_taught_sample,
    apply_handwriting_augmentation,
    detect_grid_contour,
    load_user_taught_samples,
    preprocess_cell_digit,
    slice_cells,
    warp_grid,
)


# ==================================================
# PERSON 4 - Dataset lead
# Owns: Labeled synthetic printed-digit generation across OpenCV font families, scales, serif/sans-serif styles, and camera-like contrast degradation.
# ==================================================

OPENCV_FONT_FAMILIES = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_PLAIN,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
]

SERIF_FONT_FAMILIES = [
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_COMPLEX | cv2.FONT_ITALIC,
    cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC,
]


def render_printed_opencv_digit(
    digit: int,
    font_face: int,
    font_scale: float,
    thickness: int,
    cell_size: int = 44,
    bg_level: int = 245,
    ink_level: int = 20,
    dx: int = 0,
    dy: int = 0,
) -> np.ndarray:
    """Render a printed digit onto a simulated cell patch using an OpenCV font."""
    img = np.full((cell_size, cell_size), bg_level, dtype=np.uint8)
    text = str(digit)
    (tw, th), baseline = cv2.getTextSize(text, font_face, font_scale, thickness)
    org_x = (cell_size - tw) // 2 + dx
    org_y = (cell_size + th) // 2 + dy
    cv2.putText(img, text, (org_x, org_y), font_face, font_scale, int(ink_level), thickness, cv2.LINE_AA)
    return img


def render_typographic_variant(
    digit: int,
    variant: int,
    rng: np.random.Generator,
    cell_size: int = 44,
) -> np.ndarray:
    """Render additional printed/clean geometric font variants (e.g., plain 1, open 4, crossed 7)."""
    # Owner: PERSON 4 - Dataset lead (draws alternate printed digit glyph shapes to expand font diversity beyond built-in OpenCV fonts).
    img = np.full((cell_size, cell_size), int(rng.integers(230, 255)), dtype=np.uint8)
    ink = int(rng.integers(10, 45))
    thick = int(rng.integers(2, 4))
    cx, cy = cell_size // 2, cell_size // 2
    jx = lambda: int(rng.integers(-2, 3))
    jy = lambda: int(rng.integers(-2, 3))

    def pts(coords: List[Tuple[int, int]]) -> np.ndarray:
        return np.array([(x + jx(), y + jy()) for x, y in coords], dtype=np.int32)

    if digit == 1:
        if variant % 3 == 0:
            # Straight vertical bar '1' (common in Arial/Helvetica/handwriting).
            cv2.line(img, (cx + jx(), 8 + jy()), (cx + jx(), 35 + jy()), ink, thick, cv2.LINE_AA)
        elif variant % 3 == 1:
            # Hooked top + flat base serif '1'.
            cv2.polylines(img, [pts([(16, 14), (22, 8), (22, 35)])], False, ink, thick, cv2.LINE_AA)
            cv2.line(img, (15 + jx(), 35 + jy()), (29 + jx(), 35 + jy()), ink, thick, cv2.LINE_AA)
        else:
            # Top flag '1' without base bar.
            cv2.polylines(img, [pts([(15, 14), (23, 8), (23, 35)])], False, ink, thick, cv2.LINE_AA)
    elif digit == 2:
        cv2.ellipse(img, (cx + jx(), 15 + jy()), (8, 7), 0, 185, 365, ink, thick, cv2.LINE_AA)
        cv2.polylines(img, [pts([(30, 16), (14, 34), (31, 34)])], False, ink, thick, cv2.LINE_AA)
    elif digit == 3:
        cv2.ellipse(img, (cx + jx(), 15 + jy()), (7, 6), 0, 200, 450, ink, thick, cv2.LINE_AA)
        cv2.ellipse(img, (cx + jx(), 28 + jy()), (8, 7), 0, 270, 520, ink, thick, cv2.LINE_AA)
    elif digit == 4:
        if variant % 2 == 0:
            # Open-top '4' (handwritten & modern sans-serif).
            cv2.polylines(img, [pts([(14, 9), (14, 24), (31, 24)])], False, ink, thick, cv2.LINE_AA)
            cv2.line(img, (27 + jx(), 9 + jy()), (27 + jx(), 36 + jy()), ink, thick, cv2.LINE_AA)
        else:
            # Closed triangle '4' (printed).
            cv2.polylines(img, [pts([(27, 36), (27, 9), (12, 25), (32, 25)])], False, ink, thick, cv2.LINE_AA)
    elif digit == 5:
        cv2.polylines(img, [pts([(29, 9), (15, 9), (14, 21)])], False, ink, thick, cv2.LINE_AA)
        cv2.ellipse(img, (cx + jx(), 28 + jy()), (8, 7), 0, 230, 495, ink, thick, cv2.LINE_AA)
    elif digit == 6:
        cv2.ellipse(img, (24 + jx(), 21 + jy()), (10, 14), 0, 130, 290, ink, thick, cv2.LINE_AA)
        cv2.circle(img, (22 + jx(), 28 + jy()), 7, ink, thick, cv2.LINE_AA)
    elif digit == 7:
        cv2.polylines(img, [pts([(13, 9), (30, 9), (19, 36)])], False, ink, thick, cv2.LINE_AA)
        if variant % 2 == 1:
            cv2.line(img, (16 + jx(), 22 + jy()), (28 + jx(), 22 + jy()), ink, max(1, thick - 1), cv2.LINE_AA)
    elif digit == 8:
        cv2.circle(img, (cx + jx(), 15 + jy()), 6, ink, thick, cv2.LINE_AA)
        cv2.circle(img, (cx + jx(), 28 + jy()), 7, ink, thick, cv2.LINE_AA)
    elif digit == 9:
        cv2.circle(img, (21 + jx(), 16 + jy()), 7, ink, thick, cv2.LINE_AA)
        if variant % 2 == 0:
            cv2.line(img, (28 + jx(), 16 + jy()), (26 + jx(), 35 + jy()), ink, thick, cv2.LINE_AA)
        else:
            cv2.ellipse(img, (21 + jx(), 25 + jy()), (8, 11), 0, -25, 135, ink, thick, cv2.LINE_AA)

    return img


def render_sans_serif_arial_digit(
    digit: int,
    scale: float,
    thickness: int,
    rng: np.random.Generator,
    cell_size: int = 44,
    dx: int = 0,
    dy: int = 0,
) -> np.ndarray:
    """Render clean Arial/Helvetica-proportioned sans-serif digits with thin uniform strokes and open loops."""
    # Owner: PERSON 4 - Dataset lead (draws vector geometric glyphs for 1-9 to match modern Arial/Helvetica typography without OpenCV font artifacts).
    bg = int(rng.integers(232, 255))
    ink = int(rng.integers(8, 40))
    img = np.full((cell_size, cell_size), bg, dtype=np.uint8)
    cx = cell_size / 2.0 + dx
    cy = cell_size / 2.0 + dy

    def p(rx: float, ry: float) -> Tuple[int, int]:
        return (int(round(cx + rx * scale)), int(round(cy + ry * scale)))

    def ax(rx: float, ry: float) -> Tuple[int, int]:
        return (max(2, int(round(rx * scale))), max(2, int(round(ry * scale))))

    if digit == 1:
        cv2.line(img, p(1, -13), p(1, 13), ink, thickness, cv2.LINE_AA)
        if rng.random() < 0.75:
            cv2.line(img, p(-5, -8), p(1, -13), ink, thickness, cv2.LINE_AA)
    elif digit == 2:
        cv2.ellipse(img, p(0, -6), ax(7, 6), 0, 185, 365, ink, thickness, cv2.LINE_AA)
        cv2.line(img, p(7, -5), p(-7, 13), ink, thickness, cv2.LINE_AA)
        cv2.line(img, p(-7, 13), p(8, 13), ink, thickness, cv2.LINE_AA)
    elif digit == 3:
        cv2.ellipse(img, p(0, -6), ax(7, 6), 0, 200, 445, ink, thickness, cv2.LINE_AA)
        cv2.ellipse(img, p(0, 6), ax(7.5, 6.5), 0, 275, 515, ink, thickness, cv2.LINE_AA)
    elif digit == 4:
        cv2.polylines(
            img,
            [np.array([p(4, 13), p(4, -13), p(-8, 4), p(8, 4)], dtype=np.int32)],
            False,
            ink,
            thickness,
            cv2.LINE_AA,
        )
    elif digit == 5:
        # Clean Arial 5: flat top bar, short vertical stem, wide open lower C-loop.
        cv2.polylines(
            img,
            [np.array([p(7, -13), p(-6, -13), p(-7, -2)], dtype=np.int32)],
            False,
            ink,
            thickness,
            cv2.LINE_AA,
        )
        cv2.ellipse(img, p(0, 5), ax(7.5, 7.5), 0, 235, 500, ink, thickness, cv2.LINE_AA)
    elif digit == 6:
        # Clean Arial 6: sweeping open upper-right curve and clear circular lower hole.
        cv2.ellipse(img, p(2, -1), ax(9, 12), 0, 135, 290, ink, thickness, cv2.LINE_AA)
        cv2.circle(img, p(0, 6), max(3, int(round(6.5 * scale))), ink, thickness, cv2.LINE_AA)
    elif digit == 7:
        cv2.polylines(
            img,
            [np.array([p(-7, -13), p(8, -13), p(-2, 13)], dtype=np.int32)],
            False,
            ink,
            thickness,
            cv2.LINE_AA,
        )
    elif digit == 8:
        # Clean Arial 8: stacked ellipses with crisp waist so top & bottom loops stay separated.
        cv2.ellipse(img, p(0, -6.5), ax(6.0, 5.8), 0, 0, 360, ink, thickness, cv2.LINE_AA)
        cv2.ellipse(img, p(0, 6.5), ax(7.0, 6.5), 0, 0, 360, ink, thickness, cv2.LINE_AA)
    elif digit == 9:
        # Clean Arial 9: clear circular upper loop with open bottom-left tail.
        cv2.circle(img, p(0, -6), max(3, int(round(6.5 * scale))), ink, thickness, cv2.LINE_AA)
        cv2.ellipse(img, p(-1, 2), ax(8.0, 11.0), 0, -15, 130, ink, thickness, cv2.LINE_AA)

    return img


def _simulate_webcam_cell(
    cell_img: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a Gaussian-blurred, lower-contrast, softly lit webcam-like digit sample."""
    h, w = cell_img.shape[:2]
    # Compress dynamic range to lower-contrast dim paper and softer ink.
    low_bg = float(rng.uniform(140.0, 200.0))
    low_ink = float(rng.uniform(55.0, min(110.0, low_bg - 48.0)))
    norm = cell_img.astype(np.float32) / 255.0
    webcam = low_ink + norm * (low_bg - low_ink)

    # Mild illumination gradient across cell.
    grad_x = np.linspace(-10.0, 10.0, w, dtype=np.float32)[None, :]
    grad_y = np.linspace(-8.0, 8.0, h, dtype=np.float32)[:, None]
    if rng.random() < 0.5:
        grad_x = -grad_x
    webcam = np.clip(webcam + grad_x + grad_y, 0.0, 255.0).astype(np.uint8)

    # Gaussian blur to mimic webcam optics and perspective resampling softness.
    ksize = (3, 3) if rng.random() < 0.8 else (5, 5)
    sigma = float(rng.uniform(0.5, 1.15))
    webcam = cv2.GaussianBlur(webcam, ksize, sigma)

    noise = rng.normal(0.0, float(rng.uniform(2.5, 6.0)), size=webcam.shape)
    return np.clip(webcam.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)


def generate_printed_dataset(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[int], List[np.ndarray], List[int]]:
    """Generate printed digit images (including Gaussian-blurred and low-contrast webcam variants) and extract 64-feature binary patches."""
    # Owner: PERSON 4 - Dataset lead (generates printed digit samples across fonts, scales, shifts, blurs, and background variations, then extracts 8x8 features using PERSON 3's preprocess_cell_digit).
    # Note: The optional cv2.freetype system-font probe below is an unused no-op stub (falls back to OPENCV_FONT_FAMILIES / SERIF_FONT_FAMILIES / render_sans_serif_arial_digit).
    raw_images: List[np.ndarray] = []
    raw_labels: List[int] = []
    X_printed: List[np.ndarray] = []
    y_printed: List[int] = []

    font_variants = []
    for f in OPENCV_FONT_FAMILIES:
        font_variants.append(f)
        font_variants.append(f | cv2.FONT_ITALIC)

    # Optionally render installed Linux system TTF fonts if OpenCV freetype is compiled in.
    ft2 = None
    if hasattr(cv2, "freetype"):
        try:
            ft2 = cv2.freetype.createFreeType2()
        except Exception:
            ft2 = None
    _ = ft2

    for digit in range(1, 10):
        for font_face in font_variants:
            base_scales = (1.35, 1.65) if (font_face & 0x0F) == cv2.FONT_HERSHEY_PLAIN else (0.78, 0.95, 1.15)
            for scale in base_scales:
                for thickness in (1, 2, 3):
                    for dx, dy in ((0, 0), (-1, 0), (1, 1)):
                        bg = int(rng.integers(228, 255))
                        ink = int(rng.integers(5, 45))
                        patch_img = render_printed_opencv_digit(
                            digit, font_face, scale, thickness, 44, bg, ink, dx, dy
                        )
                        if rng.random() < 0.45:
                            noise = rng.normal(0.0, 4.0, size=patch_img.shape)
                            patch_img = np.clip(patch_img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                        raw_images.append(patch_img)
                        raw_labels.append(digit)
                        feat, _ = preprocess_cell_digit(patch_img, min_contrast=16.0)
                        if feat is not None:
                            X_printed.append(feat)
                            y_printed.append(digit)

                        # Add Gaussian-blurred & lower-contrast webcam-like sample for centered renderings.
                        if (dx, dy) == (0, 0):
                            webcam_img = _simulate_webcam_cell(patch_img, rng)
                            w_feat, _ = preprocess_cell_digit(webcam_img, min_contrast=16.0)
                            if w_feat is not None:
                                X_printed.append(w_feat)
                                y_printed.append(digit)

        # Add explicit serif font samples (FONT_HERSHEY_COMPLEX & TRIPLEX at thin 34x34 crop scales,
        # capturing wide serif bases on 1 and tall narrow 6s) plus webcam-blurred counterparts.
        for serif_face in SERIF_FONT_FAMILIES:
            for scale in (0.72, 0.85, 1.0):
                for thickness in (1, 2):
                    bg = int(rng.integers(230, 255))
                    ink = int(rng.integers(8, 40))
                    serif_img = render_printed_opencv_digit(
                        digit, serif_face, scale, thickness, 34, bg, ink, 0, 0
                    )
                    raw_images.append(serif_img)
                    raw_labels.append(digit)
                    s_feat, _ = preprocess_cell_digit(serif_img, min_contrast=16.0)
                    if s_feat is not None:
                        X_printed.append(s_feat)
                        y_printed.append(digit)
                    serif_cam = _simulate_webcam_cell(serif_img, rng)
                    sc_feat, _ = preprocess_cell_digit(serif_cam, min_contrast=16.0)
                    if sc_feat is not None:
                        X_printed.append(sc_feat)
                        y_printed.append(digit)

        # Add clean Arial/Helvetica sans-serif printed samples (thin uniform strokes, open 5/6/8/9 loops).
        for scale in (0.85, 1.0, 1.12):
            for thickness in (1, 2):
                for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                    arial_img = render_sans_serif_arial_digit(
                        digit, scale, thickness, rng, cell_size=44, dx=dx, dy=dy
                    )
                    raw_images.append(arial_img)
                    raw_labels.append(digit)
                    a_feat, _ = preprocess_cell_digit(arial_img, min_contrast=16.0)
                    if a_feat is not None:
                        X_printed.append(a_feat)
                        y_printed.append(digit)

                    if (dx, dy) == (0, 0):
                        arial_cam = _simulate_webcam_cell(arial_img, rng)
                        ac_feat, _ = preprocess_cell_digit(arial_cam, min_contrast=16.0)
                        if ac_feat is not None:
                            X_printed.append(ac_feat)
                            y_printed.append(digit)

        # Add clean typographic variants (e.g., open 4, bar 1, crossed 7) plus webcam-blurred counterparts.
        for variant in range(24):
            patch_img = render_typographic_variant(digit, variant, rng, cell_size=44)
            raw_images.append(patch_img)
            raw_labels.append(digit)
            feat, _ = preprocess_cell_digit(patch_img, min_contrast=16.0)
            if feat is not None:
                X_printed.append(feat)
                y_printed.append(digit)

            webcam_var = _simulate_webcam_cell(patch_img, rng)
            w_feat, _ = preprocess_cell_digit(webcam_var, min_contrast=16.0)
            if w_feat is not None:
                X_printed.append(w_feat)
                y_printed.append(digit)

    return X_printed, y_printed, raw_images, raw_labels


# ==================================================
# PERSON 8 - Handwriting
# Owns: Handwritten digit dataset generation combining scikit-learn handwritten samples with morphological/slant/distortion augmentations.
# ==================================================


def generate_handwriting_dataset(
    base_images: List[np.ndarray],
    base_labels: List[int],
    rng: np.random.Generator,
    augment_per_base: int = 2,
) -> Tuple[List[np.ndarray], List[int]]:
    """Combine scikit-learn real handwritten digits with morphological/slant/distortion augmentations."""
    # Owner: PERSON 8 - Handwriting (generates augmented handwritten training samples via apply_handwriting_augmentation and scikit-learn's load_digits, extracting 64-feature patches through PERSON 3's preprocess_cell_digit).
    X_hand: List[np.ndarray] = []
    y_hand: List[int] = []

    # 1. Real handwritten digits from scikit-learn's load_digits (digits 1..9), re-normalized
    # through the exact runtime Otsu + largest-contour + square-pad + 8x8 pipeline.
    digits_ds = load_digits()
    for img_8x8, label in zip(digits_ds.images, digits_ds.target):
        if label < 1 or label > 9:
            continue
        padded = np.pad(img_8x8.astype(np.float32), 2, mode="constant", constant_values=0.0)
        upscaled = cv2.resize(padded, (44, 44), interpolation=cv2.INTER_CUBIC)
        scaled = np.clip((upscaled / 16.0) * 235.0, 0.0, 240.0)
        cell_gray = np.clip(248.0 - scaled, 0.0, 255.0).astype(np.uint8)

        feat, _ = preprocess_cell_digit(cell_gray, min_contrast=15.0)
        if feat is not None:
            X_hand.append(feat)
            y_hand.append(int(label))

        # Augmented handwritten variation of real digit.
        aug_cell = apply_handwriting_augmentation(cell_gray, rng)
        aug_feat, _ = preprocess_cell_digit(aug_cell, min_contrast=15.0)
        if aug_feat is not None:
            X_hand.append(aug_feat)
            y_hand.append(int(label))

    # 2. Morphological thinning/thickening, slant, rotation, and elastic distortion
    # applied to printed & vector-drawn digit prototypes.
    for img, label in zip(base_images, base_labels):
        for _ in range(augment_per_base):
            aug_img = apply_handwriting_augmentation(img, rng)
            feat, _ = preprocess_cell_digit(aug_img, min_contrast=15.0)
            if feat is not None:
                X_hand.append(feat)
                y_hand.append(int(label))

    return X_hand, y_hand


# ==================================================
# PERSON 4 - Dataset lead
# Owns: Dataset persistence in data/, KNN training and cross-validation, and saving the trained model to models/knn_sudoku.pkl.
# ==================================================


def build_and_train(
    data_dir: str = "data",
    model_path: str = "models/knn_sudoku.pkl",
    user_taught_path: str = USER_TAUGHT_PATH,
    n_neighbors: int = 3,
    seed: int = 42,
) -> Dict[str, object]:
    """Build combined printed + handwritten + persisted user-taught dataset, validate KNN, and save artifacts."""
    # Owner: PERSON 4 - Dataset lead (trains, evaluates, and saves models/knn_sudoku.pkl plus data/X.npy, data/y.npy, and data/dataset_summary.json).
    # Mixed roles combined in dataset assembly: calls PERSON 4's generate_printed_dataset and load_user_taught_samples together with PERSON 8's generate_handwriting_dataset.
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    X_printed, y_printed, raw_images, raw_labels = generate_printed_dataset(rng)
    X_hand, y_hand = generate_handwriting_dataset(raw_images, raw_labels, rng, augment_per_base=2)

    X_parts = [np.array(X_printed, dtype=np.float32), np.array(X_hand, dtype=np.float32)]
    y_parts = [np.array(y_printed, dtype=np.int32), np.array(y_hand, dtype=np.int32)]

    X_user, y_user = load_user_taught_samples(user_taught_path)
    if len(y_user) > 0:
        X_parts.append(np.repeat(X_user, 3, axis=0))
        y_parts.append(np.repeat(y_user, 3))

    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)

    # Shuffle dataset deterministically.
    perm = rng.permutation(len(y_all))
    X_all = X_all[perm]
    y_all = y_all[perm]

    knn = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights="distance",
        metric="manhattan",
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(knn, X_all, y_all, cv=cv, scoring="accuracy")

    knn.fit(X_all, y_all)

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)

    np.save(os.path.join(data_dir, "X.npy"), X_all)
    np.save(os.path.join(data_dir, "y.npy"), y_all)

    payload = {
        "model": knn,
        "X": X_all,
        "y": y_all,
        "k": n_neighbors,
        "feature_size": FEATURE_DIM,
        "user_taught_count": int(len(y_user)),
    }
    with open(model_path, "wb") as f:
        pickle.dump(payload, f)

    class_counts = {str(d): int(np.count_nonzero(y_all == d)) for d in range(1, 10)}
    summary = {
        "total_samples": int(len(y_all)),
        "printed_samples": int(len(y_printed)),
        "handwriting_and_augmented_samples": int(len(y_hand)),
        "user_taught_samples": int(len(y_user)),
        "feature_dim": FEATURE_DIM,
        "n_neighbors": n_neighbors,
        "cv_5fold_accuracy_mean": float(np.mean(cv_scores)),
        "cv_5fold_accuracy_std": float(np.std(cv_scores)),
        "class_counts": class_counts,
        "build_time_sec": round(time.perf_counter() - t0, 3),
    }
    with open(os.path.join(data_dir, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def _parse_clues_matrix(raw_clues: object) -> Optional[np.ndarray]:
    """Parse a 9x9 ground-truth grid from 2D int lists, 9 row strings, or an 81-char string."""
    if isinstance(raw_clues, str):
        flat = [int(ch) if ch in "123456789" else 0 for ch in raw_clues if ch in "0123456789."]
        if len(flat) == 81:
            return np.array(flat, dtype=np.int32).reshape(9, 9)
        return None
    if isinstance(raw_clues, list) and len(raw_clues) == 9:
        if all(isinstance(row, str) for row in raw_clues):
            rows = [
                [int(ch) if ch in "123456789" else 0 for ch in row if ch in "0123456789."]
                for row in raw_clues
            ]
            if all(len(r) == 9 for r in rows):
                return np.array(rows, dtype=np.int32)
            return None
        try:
            arr = np.array(raw_clues, dtype=np.int32)
            if arr.shape == (9, 9):
                return arr
        except Exception:
            return None
    return None


def _resolve_ground_truth_file(real_dir: str, gt_override: Optional[str] = None) -> Optional[str]:
    """Find ground truth JSON file in `real_dir` unless explicitly given."""
    if gt_override:
        return gt_override if os.path.exists(gt_override) else None
    for candidate in ("ground_truth_real.json", "ground_truth.json", "labels.json"):
        path = os.path.join(real_dir, candidate)
        if os.path.exists(path):
            return path
    return None


def add_real_photos_to_dataset(
    real_dir: str,
    ground_truth_path: Optional[str] = None,
    user_taught_path: str = USER_TAUGHT_PATH,
) -> Dict[str, int]:
    """Cut labeled cells from real puzzle photos (PERSON 1+2+3) and append to user_taught.npz (PERSON 4)."""
    # Owner: PERSON 4 - Dataset lead (ingests real labeled paper photos without fabricating samples; invokes PERSON 1 detect_grid_contour, PERSON 2 warp_grid, PERSON 3 slice_cells/preprocess_cell_digit, and PERSON 4 append_user_taught_sample).
    if not os.path.isdir(real_dir):
        raise FileNotFoundError(f"Real photo folder not found: '{real_dir}'")

    gt_file = _resolve_ground_truth_file(real_dir, ground_truth_path)
    if gt_file is None:
        raise FileNotFoundError(
            f"No ground-truth JSON found in '{real_dir}'. "
            "Expected ground_truth_real.json (or pass --ground-truth PATH)."
        )

    with open(gt_file, "r", encoding="utf-8") as f:
        raw_gt = json.load(f)

    entries: List[Dict[str, object]] = []
    if isinstance(raw_gt, dict):
        for rel_path, grid_val in raw_gt.items():
            entries.append({"image_path": rel_path, "clues": grid_val})
    elif isinstance(raw_gt, list):
        for item in raw_gt:
            if isinstance(item, dict):
                entries.append(item)

    photos_processed = 0
    photos_skipped = 0
    cells_added = 0

    for item in entries:
        rel = str(item.get("image_path") or item.get("image") or item.get("filename") or "")
        clues = _parse_clues_matrix(item.get("clues") if "clues" in item else item.get("grid"))
        if not rel or clues is None:
            photos_skipped += 1
            continue

        img_path = rel if os.path.isabs(rel) or os.path.exists(rel) else os.path.join(real_dir, rel)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: skipping unreadable image '{img_path}'")
            photos_skipped += 1
            continue

        corners, _, _ = detect_grid_contour(img)
        work_img = img
        if corners is None:
            bordered = cv2.copyMakeBorder(img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(245, 245, 245))
            corners, _, _ = detect_grid_contour(bordered)
            work_img = bordered
        if corners is None:
            print(f"Warning: no 9x9 Sudoku grid detected in '{img_path}' - skipped")
            photos_skipped += 1
            continue

        warped, _, _ = warp_grid(work_img, corners, size=WARP_SIZE)
        cells = slice_cells(warped)
        photos_processed += 1

        for idx, cell in enumerate(cells):
            r, c = divmod(idx, 9)
            label = int(clues[r, c])
            if not (1 <= label <= 9):
                continue
            feat, _ = preprocess_cell_digit(cell)
            if feat is None:
                continue
            append_user_taught_sample(feat, label, path=user_taught_path)
            cells_added += 1

    _, total_user_labels = load_user_taught_samples(user_taught_path)
    return {
        "photos_processed": photos_processed,
        "photos_skipped": photos_skipped,
        "cells_added": cells_added,
        "total_user_taught": int(len(total_user_labels)),
    }


def parse_args() -> argparse.Namespace:
    """Parse dataset builder options for default build or adding real labeled photos."""
    parser = argparse.ArgumentParser(description="Sudoku on Paper Dataset Builder (Person 4 & 8)")
    parser.add_argument(
        "--add-real",
        type=str,
        default=None,
        help="Folder containing real Sudoku photos and ground_truth_real.json to append into user_taught.npz.",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Optional explicit ground-truth JSON path when using --add-real.",
    )
    parser.add_argument(
        "--user-taught",
        type=str,
        default=USER_TAUGHT_PATH,
        help=f"Destination .npz path for real/user-taught patches (default: {USER_TAUGHT_PATH}).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Rebuild dataset & retrain models/knn_sudoku.pkl after --add-real.",
    )
    return parser.parse_args()


def main() -> int:
    """Run real-photo sample ingestion or default synthetic+handwriting model training."""
    args = parse_args()
    if args.add_real:
        try:
            stats = add_real_photos_to_dataset(
                real_dir=args.add_real,
                ground_truth_path=args.ground_truth,
                user_taught_path=args.user_taught,
            )
        except FileNotFoundError as exc:
            print(f"Error: {exc}")
            return 1

        print("=== Real Puzzle Cells Added (Person 4) ===")
        print(f"Photos processed : {stats['photos_processed']}")
        print(f"Photos skipped   : {stats['photos_skipped']}")
        print(f"Cells appended   : {stats['cells_added']}")
        print(f"Saved store      : {args.user_taught} (total stored: {stats['total_user_taught']})")
        if not args.retrain:
            print("Run `python dataset_builder.py` (or pass --retrain) to fold new samples into knn_sudoku.pkl.")
            return 0

    info = build_and_train(user_taught_path=args.user_taught)
    print("=== Sudoku Dataset & KNN Model Built ===")
    print(f"Total samples   : {info['total_samples']} (64-D binary patches)")
    print(f"Printed samples : {info['printed_samples']}")
    print(f"Hand/Aug samples: {info['handwriting_and_augmented_samples']}")
    print(f"User-taught     : {info['user_taught_samples']} (from {args.user_taught})")
    print(
        f"5-Fold CV Acc   : {info['cv_5fold_accuracy_mean'] * 100:.2f}% "
        f"(+/- {info['cv_5fold_accuracy_std'] * 100:.2f}%)"
    )
    print(f"Class counts    : {info['class_counts']}")
    print(f"Build time      : {info['build_time_sec']}s")
    print("Saved X.npy, y.npy in data/ and knn_sudoku.pkl in models/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
