"""Streamlit Web Interface for Sudoku on Paper.

Provides image upload, browser camera snapshot, and built-in sample puzzles
using the core CV/OCR/solver modules in sudoku_modules.py without modifying
main.py, sudoku_modules.py, or desktop requirements.txt.

All visitor state and [t] Train/Correct updates are kept strictly in browser
session memory; data/user_taught.npz is never read or written.
"""

import hashlib
import inspect
import os
import pickle
import warnings
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import streamlit as st

from sudoku_modules import (
    WARP_SIZE,
    DigitReader,
    GridFinder,
    SafetyReport,
    SudokuSessionState,
    check_user_entries,
    draw_safety_banner,
    evaluate_runtime_safety,
    format_grid_ascii,
    render_checker_overlay,
    render_hint_overlay,
    render_scanning_overlay,
    render_solution_overlay,
    render_train_overlay,
    reveal_next_hint,
    solve_sudoku,
    unwarp_overlay,
    warp_grid,
)

WEB_MODEL_PATH = os.path.join("models", "knn_sudoku_web.pkl")
BASE_X_PATH = os.path.join("data", "X.npy")
BASE_Y_PATH = os.path.join("data", "y.npy")
SAMPLE_PUZZLES = [
    ("Puzzle 01 — Flat (angle 0)", os.path.join("test_puzzles", "puzzle_01_angle0_flat.png")),
    ("Puzzle 01 — Moderate Tilt (angle 1)", os.path.join("test_puzzles", "puzzle_01_angle1_moderate.png")),
    ("Puzzle 01 — Steep Tilt (angle 2)", os.path.join("test_puzzles", "puzzle_01_angle2_tilted.png")),
]
MODE_OPTIONS = {
    "s": "Solve (s)",
    "c": "Checker (c)",
    "h": "Hint (h)",
    "t": "Train / Correct (t)",
    "m": "Minimal Print (m)",
}


def _stretch_kwargs(widget_fn: Any) -> Dict[str, Any]:
    """Use width='stretch' on newer Streamlit and use_container_width=True on older versions."""
    params = inspect.signature(widget_fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


@st.cache_resource(show_spinner="Loading digit recognition model...")
def load_clean_base_payload() -> Dict[str, Any]:
    """Load the clean web KNN model (without user_taught.npz), with array-refit fallback across versions."""
    try:
        from sklearn.exceptions import InconsistentVersionWarning
    except ImportError:
        InconsistentVersionWarning = Warning

    if os.path.exists(WEB_MODEL_PATH):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                with open(WEB_MODEL_PATH, "rb") as f:
                    payload = pickle.load(f)
            if (
                isinstance(payload, dict)
                and payload.get("model") is not None
                and payload.get("X") is not None
                and payload.get("y") is not None
                and int(payload.get("user_taught_count", 0)) == 0
            ):
                return {
                    "model": payload["model"],
                    "X": np.asarray(payload["X"], dtype=np.float32),
                    "y": np.asarray(payload["y"], dtype=np.int32),
                    "k": int(payload.get("k", 3)),
                    "source": "pickle",
                }
        except Exception:
            pass

    if not (os.path.exists(BASE_X_PATH) and os.path.exists(BASE_Y_PATH)):
        raise FileNotFoundError(
            f"Neither '{WEB_MODEL_PATH}' nor '{BASE_X_PATH}'/'{BASE_Y_PATH}' was found."
        )

    X_base = np.load(BASE_X_PATH).astype(np.float32)
    y_base = np.load(BASE_Y_PATH).astype(np.int32)
    knn = KNeighborsClassifier(n_neighbors=3, weights="distance", metric="manhattan")
    knn.fit(X_base, y_base)
    return {
        "model": knn,
        "X": X_base,
        "y": y_base,
        "k": 3,
        "source": "npy_refit",
    }


@st.cache_resource(show_spinner=False)
def load_clean_handwriting_state() -> Tuple[KNeighborsClassifier, np.ndarray, np.ndarray]:
    """Build and cache the clean handwriting-mode KNN arrays once across sessions."""
    reader = create_session_digit_reader(handwriting_mode=True)
    assert reader.handwriting_model is not None
    assert reader._X_hw_train is not None
    assert reader._y_hw_train is not None
    return reader.handwriting_model, reader._X_hw_train, reader._y_hw_train


def create_session_digit_reader(
    handwriting_mode: bool = False,
    use_cached_hw: bool = False,
) -> DigitReader:
    """Instantiate a visitor-isolated DigitReader that never reads or writes user_taught.npz."""
    base = load_clean_base_payload()
    reader = DigitReader(model_path="", user_taught_path="", handwriting_mode=False)
    reader.model_path = WEB_MODEL_PATH
    reader.model = base["model"]
    reader.X_train = base["X"]
    reader.y_train = base["y"]
    reader.n_neighbors = base["k"]
    reader.user_taught_count = 0

    if handwriting_mode:
        if use_cached_hw:
            hw_model, X_hw, y_hw = load_clean_handwriting_state()
            reader.handwriting_model = hw_model
            reader._X_hw_train = X_hw
            reader._y_hw_train = y_hw
            reader.handwriting_mode = True
        else:
            reader.set_handwriting_mode(True)
    return reader


def ensure_session_state() -> None:
    """Initialize per-visitor Streamlit session state cleanly."""
    if "digit_reader" not in st.session_state:
        st.session_state.digit_reader = create_session_digit_reader(handwriting_mode=False)
    if "sudoku_session" not in st.session_state:
        st.session_state.sudoku_session = SudokuSessionState(mode="s", handwriting_mode=False)
    if "taught_history" not in st.session_state:
        st.session_state.taught_history = []
    if "last_image_hash" not in st.session_state:
        st.session_state.last_image_hash = None
    if "last_warped" not in st.session_state:
        st.session_state.last_warped = None
    if "last_read_grid" not in st.session_state:
        st.session_state.last_read_grid = None
    if "web_mode_radio" not in st.session_state:
        st.session_state.web_mode_radio = "s"


def reset_board_cache() -> None:
    """Clear cached puzzle solution, hints, and selected cell for this visitor."""
    st.session_state.sudoku_session.reset()
    st.session_state.last_warped = None
    st.session_state.last_read_grid = None


def reset_session_corrections() -> None:
    """Discard in-memory [t] corrections for this visitor and restore clean base model."""
    hw_enabled = bool(st.session_state.sudoku_session.handwriting_mode)
    st.session_state.digit_reader = create_session_digit_reader(
        handwriting_mode=hw_enabled,
        use_cached_hw=hw_enabled,
    )
    st.session_state.taught_history = []
    reset_board_cache()


def decode_image_bytes(img_bytes: bytes) -> Optional[np.ndarray]:
    """Decode raw uploaded/captured image bytes into an OpenCV BGR array."""
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def detect_grid_with_pad_fallback(
    img: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Find Sudoku grid corners, retrying with a 24px light border for tightly cropped images."""
    finder = GridFinder(buffer_size=5)
    corners = finder.find(img, use_temporal_avg=False)
    if corners is not None:
        return img, corners, finder.last_raw_contour

    padded = cv2.copyMakeBorder(img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(245, 245, 245))
    finder.reset()
    corners = finder.find(padded, use_temporal_avg=False)
    if corners is not None:
        return padded, corners, finder.last_raw_contour
    return img, None, None


def process_web_frame(
    img_bgr: np.ndarray,
    digit_reader: DigitReader,
    session: SudokuSessionState,
    selected_train_cell: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Run grid detection, OCR, safety checks, solving, and mode overlay on a single frame."""
    work_img, corners, raw_contour = detect_grid_with_pad_fallback(img_bgr)
    if corners is None:
        report = evaluate_runtime_safety(work_img, None, None, None)
        display = draw_safety_banner(work_img, report, session)
        return {
            "display": display,
            "report": report,
            "warped": None,
            "read_grid": None,
            "wrong_cells": [],
            "correct_cells": [],
        }

    warped, _, matrix_inv = warp_grid(work_img, corners, size=WARP_SIZE)
    read_grid, confidences, _, cell_infos = digit_reader.read_grid(warped)
    report = evaluate_runtime_safety(
        frame=work_img,
        corners=corners,
        raw_contour=raw_contour,
        warped_grid=warped,
        read_grid=read_grid,
        confidences=confidences,
        cell_infos=cell_infos,
        handwriting_mode=session.handwriting_mode,
    )

    if session.cached_solution is None and session.mode != "m" and report.ok:
        clues_to_solve = report.resolved_grid if report.resolved_grid is not None else read_grid
        solved, solution = solve_sudoku(clues_to_solve)
        if solved and solution is not None:
            session.cached_clues = clues_to_solve.copy()
            session.cached_solution = solution
            if report.dropped_cells:
                session.status_note = (
                    f"Solved ({int(np.count_nonzero(clues_to_solve))} clues, "
                    f"resolved {len(report.dropped_cells)} conflict)"
                )
            else:
                session.status_note = f"Solved ({int(np.count_nonzero(clues_to_solve))} clues cached)"
        else:
            report.ok = False
            report.warnings.append("Unsolvable Sudoku read - verify digits or use Train/Correct")

    overlay = np.zeros((WARP_SIZE, WARP_SIZE, 3), dtype=np.uint8)
    wrong_cells: List[Tuple[int, int]] = []
    correct_cells: List[Tuple[int, int]] = []

    if session.mode == "s":
        if session.cached_solution is not None and session.cached_clues is not None:
            render_solution_overlay(overlay, session.cached_clues, session.cached_solution)
        else:
            render_scanning_overlay(overlay, read_grid, confidences)
    elif session.mode == "c":
        wrong_cells, correct_cells = check_user_entries(
            read_grid, session.cached_clues, session.cached_solution
        )
        render_checker_overlay(overlay, wrong_cells, correct_cells, session.cached_solution)
        session.status_note = f"Checker: {len(wrong_cells)} wrong, {len(correct_cells)} right"
        if session.cached_solution is None:
            render_scanning_overlay(overlay, read_grid, confidences)
    elif session.mode == "h":
        if session.cached_solution is not None and session.cached_clues is not None:
            if not session.revealed_hints:
                reveal_next_hint(
                    session.cached_clues,
                    session.cached_solution,
                    session.revealed_hints,
                    read_grid,
                )
            render_hint_overlay(overlay, session.cached_solution, session.revealed_hints)
            session.status_note = f"Hints revealed: {len(session.revealed_hints)}"
        else:
            render_scanning_overlay(overlay, read_grid, confidences)
    elif session.mode == "t":
        session.selected_cell = selected_train_cell
        render_train_overlay(overlay, read_grid, session.selected_cell)
    elif session.mode == "m":
        render_train_overlay(overlay, read_grid, None)
        session.status_note = "Printed 81 cells"

    display = unwarp_overlay(work_img, overlay, matrix_inv, alpha=0.92)
    cv2.polylines(display, [corners.astype(np.int32)], True, (0, 255, 120), 2, cv2.LINE_AA)
    display = draw_safety_banner(display, report, session)

    return {
        "display": display,
        "report": report,
        "warped": warped,
        "read_grid": read_grid,
        "wrong_cells": wrong_cells,
        "correct_cells": correct_cells,
    }


def main() -> None:
    """Render the Streamlit Sudoku on Paper application."""
    st.set_page_config(page_title="Sudoku on Paper", layout="wide")
    ensure_session_state()

    session: SudokuSessionState = st.session_state.sudoku_session
    reader: DigitReader = st.session_state.digit_reader

    st.title("Sudoku on Paper")
    st.caption(
        "Classical Computer Vision & KNN Sudoku Solver (OpenCV, NumPy, scikit-learn). "
        "Upload a puzzle photo or capture a camera snapshot."
    )

    with st.sidebar:
        st.header("Input & Mode")
        source_choice = st.radio(
            "Input source",
            ["Upload Image", "Camera Snapshot", "Sample Puzzle"],
            index=0,
        )

        selected_mode = st.radio(
            "Mode",
            list(MODE_OPTIONS.keys()),
            format_func=lambda k: MODE_OPTIONS[k],
            key="web_mode_radio",
        )
        if selected_mode != session.mode:
            session.mode = selected_mode
            if selected_mode == "s":
                session.status_note = "Solve mode active"
            elif selected_mode == "t":
                session.status_note = "Train mode: select cell and digit"
            elif selected_mode == "h":
                session.status_note = "Hint mode active"

        hw_toggle = st.checkbox(
            "Handwriting / Pencil Mode [p]",
            value=session.handwriting_mode,
            help="Uses lower ink contrast thresholds and handwriting-weighted KNN for pencil/handwritten digits.",
        )
        if hw_toggle != session.handwriting_mode:
            if hw_toggle and reader.handwriting_model is None and not st.session_state.taught_history:
                hw_model, X_hw, y_hw = load_clean_handwriting_state()
                reader.handwriting_model = hw_model
                reader._X_hw_train = X_hw
                reader._y_hw_train = y_hw
            reader.set_handwriting_mode(hw_toggle)
            session.handwriting_mode = hw_toggle
            reset_board_cache()
            session.status_note = (
                "Handwriting/pencil mode ON" if hw_toggle else "Handwriting mode OFF (printed)"
            )

        keep_cache_checker = False
        if session.mode == "c" and session.cached_solution is not None:
            keep_cache_checker = st.checkbox(
                "Keep cached solution when uploading a filled-in photo",
                value=True,
                help="Solve the blank puzzle first, then switch to Checker mode and upload/snap your filled-in sheet.",
            )

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if st.button("Reset Board [r]", **_stretch_kwargs(st.button)):
                reset_board_cache()
                st.rerun()
        with col_r2:
            if st.button("Reset Teaching", **_stretch_kwargs(st.button)):
                reset_session_corrections()
                st.rerun()

        st.divider()
        st.info(
            "Privacy: No camera frames or images are stored on disk. "
            "Digit corrections taught in Train mode apply only to your current browser session."
        )
        if st.session_state.taught_history:
            st.caption(
                f"Session corrections in memory: {len(st.session_state.taught_history)} "
                f"(last: R{st.session_state.taught_history[-1][0]}C{st.session_state.taught_history[-1][1]}="
                f"{st.session_state.taught_history[-1][2]})"
            )

    img_bytes: Optional[bytes] = None
    if source_choice == "Upload Image":
        uploaded = st.file_uploader(
            "Choose a Sudoku puzzle image",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
        )
        if uploaded is not None:
            img_bytes = uploaded.getvalue()
    elif source_choice == "Camera Snapshot":
        snap = st.camera_input("Capture a photo of your Sudoku puzzle")
        if snap is not None:
            img_bytes = snap.getvalue()
    else:
        available_samples = [(label, path) for label, path in SAMPLE_PUZZLES if os.path.exists(path)]
        if available_samples:
            chosen_label = st.selectbox(
                "Choose a sample puzzle",
                [label for label, _ in available_samples],
            )
            chosen_path = dict(available_samples)[chosen_label]
            with open(chosen_path, "rb") as f:
                img_bytes = f.read()
        else:
            st.warning("No sample puzzle images found in test_puzzles/.")

    if img_bytes is None:
        st.info("Select or upload a Sudoku image above to run the solver.")
        return

    img_hash = hashlib.sha256(img_bytes).hexdigest()
    if img_hash != st.session_state.last_image_hash:
        st.session_state.last_image_hash = img_hash
        if not (session.mode == "c" and keep_cache_checker and session.cached_solution is not None):
            reset_board_cache()

    img_bgr = decode_image_bytes(img_bytes)
    if img_bgr is None:
        st.error("Could not decode the provided image file.")
        return

    selected_train_cell: Optional[Tuple[int, int]] = None
    if session.mode == "t":
        with st.expander("Train / Correct a Misread Digit (Session Memory Only)", expanded=True):
            tc1, tc2, tc3, tc4 = st.columns([1, 1, 1, 1.4])
            with tc1:
                t_row = int(st.number_input("Row (1–9)", min_value=1, max_value=9, value=1, step=1))
            with tc2:
                t_col = int(st.number_input("Col (1–9)", min_value=1, max_value=9, value=1, step=1))
            with tc3:
                t_digit = int(st.number_input("Correct Digit", min_value=1, max_value=9, value=1, step=1))
            with tc4:
                st.write("")
                st.write("")
                teach_clicked = st.button("Teach Cell (Session Only)", **_stretch_kwargs(st.button))
            selected_train_cell = (t_row - 1, t_col - 1)

            if teach_clicked:
                if st.session_state.last_warped is not None:
                    ok = reader.teach_cell(
                        st.session_state.last_warped,
                        t_row - 1,
                        t_col - 1,
                        t_digit,
                        persist=False,
                    )
                    if ok:
                        st.session_state.taught_history.append((t_row, t_col, t_digit))
                        session.cached_clues = None
                        session.cached_solution = None
                        session.revealed_hints.clear()
                        session.status_note = f"Session-trained R{t_row}C{t_col} = {t_digit}"
                        st.success(f"Updated session model for R{t_row}C{t_col} = {t_digit} (in memory only).")
                    else:
                        st.warning(f"Cell R{t_row}C{t_col} appears empty—select a cell containing a digit.")
                else:
                    st.warning("Wait for the grid to be detected before teaching a cell.")

    if session.mode == "h" and session.cached_solution is not None and session.cached_clues is not None:
        if st.button("Reveal Next Hint [h]"):
            chosen = reveal_next_hint(
                session.cached_clues,
                session.cached_solution,
                session.revealed_hints,
                st.session_state.last_read_grid,
            )
            if chosen is not None:
                val = int(session.cached_solution[chosen])
                session.status_note = f"Hint #{len(session.revealed_hints)}: R{chosen[0] + 1}C{chosen[1] + 1} = {val}"
            else:
                session.status_note = "No remaining hints to reveal"

    result = process_web_frame(
        img_bgr=img_bgr,
        digit_reader=reader,
        session=session,
        selected_train_cell=selected_train_cell,
    )
    st.session_state.last_warped = result["warped"]
    st.session_state.last_read_grid = result["read_grid"]

    report: SafetyReport = result["report"]
    display_bgr: np.ndarray = result["display"]
    display_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)

    left_col, right_col = st.columns([1.45, 1.0])
    with left_col:
        st.image(display_rgb, caption="Processed Sudoku View", **_stretch_kwargs(st.image))
        ok_enc, png_buf = cv2.imencode(".png", display_bgr)
        if ok_enc:
            st.download_button(
                label="Download Output Image [w]",
                data=png_buf.tobytes(),
                file_name="solved_output.png",
                mime="image/png",
            )

    with right_col:
        st.subheader("Status & Output")
        if report.warnings:
            for warn in report.warnings:
                st.warning(warn)
        elif session.cached_solution is not None:
            st.success(session.status_note)
        else:
            st.info(session.status_note)

        if result["read_grid"] is not None:
            st.markdown("**Detected 9x9 Grid**")
            st.code(format_grid_ascii(result["read_grid"]), language="text")
        if session.cached_solution is not None and session.mode in ("s", "c", "h"):
            st.markdown("**Solved 9x9 Grid**")
            st.code(format_grid_ascii(session.cached_solution), language="text")
        if session.mode == "c" and result["read_grid"] is not None:
            st.caption(
                f"Correct user entries: {len(result['correct_cells'])} | "
                f"Wrong entries: {len(result['wrong_cells'])}"
            )


if __name__ == "__main__":
    main()
