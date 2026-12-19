"""Interactive Sudoku on Paper Application (Live Camera & Static Image Modes).

Supports live webcam capture (with pre-capture camera consent prompt /
--yes-consent), static image fallback (--image), interactive native file
picker upload ([o]), seamless switching back to live webcam ([v]), saving
solved output ([w]), real-time 5-frame corner/OCR stabilization, cached MRV
backtracking solution, and interactive modes [s], [c], [h], [t], [p], [m],
[r], [q] (plus --handwriting CLI mode).
"""

import argparse
import os
import subprocess
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from sudoku_modules import (
    WARP_SIZE,
    DigitReader,
    GridFinder,
    OCRMajorityVoter,
    SafetyReport,
    SudokuSessionState,
    check_user_entries,
    draw_safety_banner,
    evaluate_runtime_safety,
    format_grid_ascii,
    map_point_to_cell,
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


# ==================================================
# PERSON 5b - App shell
# Owns: CLI flags, OpenCV GUI display probe, native image dialog, startup launcher UI, and interactive window/CLI loop.
# ==================================================


# Arabic (101) keyboard layout -> same physical Latin key. On Windows, OpenCV's waitKey
# returns the Arabic letter as a cp1256 byte, so shortcuts break when the Arabic layout is active.
_ARABIC_LAYOUT_KEYS = {
    "ض": "q", "ص": "w", "ث": "e", "ق": "r", "ف": "t", "غ": "y", "ع": "u", "ه": "i",
    "خ": "o", "ح": "p", "ش": "a", "س": "s", "ي": "d", "ب": "f", "ل": "g", "ا": "h",
    "ت": "j", "ن": "k", "م": "l", "ئ": "z", "ء": "x", "ؤ": "c", "ر": "v", "ى": "n", "ة": "m",
}
_ARABIC_KEY_BYTES = {
    ar.encode("cp1256")[0]: latin for ar, latin in _ARABIC_LAYOUT_KEYS.items()
}


def _pressed_latin_key() -> Optional[str]:
    """Windows only: read the physical letter key currently held down (layout independent)."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        user32 = ctypes.windll.user32
        for letter in "qwertyuiopasdfghjklzxcvbnm":
            if user32.GetAsyncKeyState(ord(letter.upper())) & 0x8000:
                return letter
    except Exception:
        return None
    return None


def key_to_char(key: int) -> str:
    """Return the lowercase shortcut char for a waitKey code (works with Arabic keyboard layout too)."""
    code = key & 0xFF
    if code in _ARABIC_KEY_BYTES:
        return _ARABIC_KEY_BYTES[code]
    ch = chr(code).lower()
    # Non-Latin layouts that the window cannot encode arrive as '?' or a high byte.
    if code >= 128 or (ch == "?" and key >= 0):
        return _pressed_latin_key() or ch
    return ch


def parse_args() -> argparse.Namespace:
    """Parse CLI options for live camera or static image execution."""
    parser = argparse.ArgumentParser(description="Sudoku on Paper - Real-time CV Solver")
    parser.add_argument("--image", type=str, default=None, help="Path to a static puzzle image.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0).")
    parser.add_argument(
        "--model",
        type=str,
        default="models/knn_sudoku.pkl",
        help="Path to trained KNN model pickle.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="s",
        choices=["s", "c", "h", "t", "m"],
        help="Initial mode: s=Solve, c=Checker, h=Hint, t=Train, m=Minimal print.",
    )
    parser.add_argument(
        "--minimal",
        action="store_true",
        help="Shortcut for --mode m (reads puzzle and prints 9x9 grid in console).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run static image processing headlessly and exit after printing results.",
    )
    parser.add_argument(
        "--yes-consent",
        action="store_true",
        help="Acknowledge webcam privacy/consent notice non-interactively.",
    )
    parser.add_argument(
        "--handwriting",
        action="store_true",
        help="Enable Person 8 handwriting/pencil runtime mode (toggle with [p]).",
    )
    return parser.parse_args()


def _can_open_cv_gui() -> bool:
    """Safely probe in a subprocess whether OpenCV HighGUI/Qt can open a display without aborting."""
    if os.name == "posix" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import cv2; cv2.namedWindow('_gui_probe', cv2.WINDOW_AUTOSIZE); cv2.destroyAllWindows()",
            ],
            capture_output=True,
            timeout=4,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def open_image_dialog(allow_terminal_fallback: bool = True) -> str:
    """Open a native file picker (tkinter or Linux zenity) with optional terminal path prompt fallback."""
    # Owner: PERSON 5b - App shell (UI helper for loading a user-selected puzzle image without restarting the app).
    dialog_shown = False

    # 1. Try built-in tkinter file dialog first (cross-platform when python3-tkinter is installed).
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        try:
            dialog_shown = True
            selected = filedialog.askopenfilename(
                parent=root,
                title="Select Sudoku Image",
                filetypes=[
                    ("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp"),
                    ("PNG", "*.png"),
                    ("JPEG", "*.jpg *.jpeg"),
                    ("BMP", "*.bmp"),
                    ("WebP", "*.webp"),
                    ("All Files", "*.*"),
                ],
            )
        finally:
            try:
                root.update_idletasks()
            except Exception:
                pass
            root.destroy()
        if selected:
            return selected
    except Exception:
        pass

    # 2. Subprocess fallback using zenity on Linux/Wayland when tkinter is unavailable.
    if not dialog_shown:
        try:
            proc = subprocess.run(
                [
                    "zenity",
                    "--file-selection",
                    "--title=Select Sudoku Image",
                    "--file-filter=Image Files | *.png *.jpg *.jpeg *.bmp *.webp",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            dialog_shown = proc.returncode in (0, 1)
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass

    # 3. Terminal prompt fallback if neither GUI file dialog could be opened.
    if not dialog_shown and allow_terminal_fallback:
        try:
            typed = input("Enter path to Sudoku image (or press Enter to cancel): ").strip()
            return typed.strip("'\"")
        except EOFError:
            return ""

    return ""


def render_startup_screen(
    hover_idx: Optional[int] = None,
    notice: str = "",
) -> np.ndarray:
    """Render the clickable OpenCV startup mode selector screen."""
    # Owner: PERSON 5b - App shell (owns the interactive UI layout, button hit-testing graphics, and startup prompts).
    w, h = 680, 440
    canvas = np.full((h, w, 3), (30, 34, 42), dtype=np.uint8)

    # Header
    cv2.rectangle(canvas, (0, 0), (w, 86), (22, 25, 32), -1)
    cv2.putText(
        canvas,
        "SUDOKU ON PAPER",
        (36, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Select Input Mode  |  Press [1], [2], or Click a Button",
        (38, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 200, 220),
        1,
        cv2.LINE_AA,
    )

    btn1_rect = (60, 120, 620, 225)
    btn2_rect = (60, 250, 620, 355)

    # Button 1: Live Webcam Mode
    b1_fill = (52, 98, 68) if hover_idx == 1 else (38, 72, 50)
    b1_border = (110, 255, 150) if hover_idx == 1 else (70, 200, 110)
    cv2.rectangle(canvas, btn1_rect[:2], btn1_rect[2:], b1_fill, -1)
    cv2.rectangle(canvas, btn1_rect[:2], btn1_rect[2:], b1_border, 2)
    cv2.putText(
        canvas,
        "1. Live Webcam Mode",
        (90, 166),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (240, 255, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Real-time corner smoothing, 5-frame OCR voting & AR solve",
        (92, 198),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (190, 235, 200),
        1,
        cv2.LINE_AA,
    )

    # Button 2: Upload / Open Image File
    b2_fill = (68, 86, 122) if hover_idx == 2 else (44, 62, 92)
    b2_border = (255, 205, 95) if hover_idx == 2 else (210, 165, 65)
    cv2.rectangle(canvas, btn2_rect[:2], btn2_rect[2:], b2_fill, -1)
    cv2.rectangle(canvas, btn2_rect[:2], btn2_rect[2:], b2_border, 2)
    cv2.putText(
        canvas,
        "2. Upload / Open Image File",
        (90, 296),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (240, 248, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Pick .png / .jpg / .jpeg / .bmp / .webp (or type path in terminal)",
        (92, 328),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (205, 225, 245),
        1,
        cv2.LINE_AA,
    )

    if notice:
        cv2.putText(
            canvas,
            notice[:78],
            (60, 390),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (120, 210, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.rectangle(canvas, (0, h - 32), (w, h), (22, 25, 32), -1)
    cv2.putText(
        canvas,
        "[1] Webcam   [2] Upload Image   [q / Esc] Quit",
        (150, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (195, 215, 195),
        1,
        cv2.LINE_AA,
    )
    return canvas


def select_startup_mode_terminal() -> Tuple[str, Optional[str]]:
    """Terminal fallback launcher menu when GUI display is unavailable."""
    print("\n=== Sudoku on Paper - Select Mode ===")
    print("  [1] Live Webcam Mode")
    print("  [2] Upload / Open Image File")
    print("  [q] Quit")
    while True:
        try:
            choice = input("Choose mode [1/2/q]: ").strip().lower()
        except EOFError:
            return "quit", None
        if choice in ("q", "quit", "exit"):
            return "quit", None
        if choice == "1":
            return "camera", None
        if choice == "2":
            path = open_image_dialog(allow_terminal_fallback=True)
            if path:
                return "image", path
            print("No file selected. Choose [1], [2], or [q].")


def select_startup_mode() -> Tuple[str, Optional[str]]:
    """Show graphical startup selector window (with terminal fallback) and return (mode, image_path)."""
    # Owner: PERSON 5b - App shell (handles the startup GUI mouse/keyboard loop to choose live webcam or static image upload).
    if not _can_open_cv_gui():
        return select_startup_mode_terminal()

    win_name = "Sudoku on Paper - Select Mode"
    btn1_rect = (60, 120, 620, 225)
    btn2_rect = (60, 250, 620, 355)
    state = {"hover": None, "action": None}

    def _in_rect(x: int, y: int, rect: Tuple[int, int, int, int]) -> bool:
        return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]

    def _on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        _ = flags, param
        if event == cv2.EVENT_MOUSEMOVE:
            if _in_rect(x, y, btn1_rect):
                state["hover"] = 1
            elif _in_rect(x, y, btn2_rect):
                state["hover"] = 2
            else:
                state["hover"] = None
        elif event == cv2.EVENT_LBUTTONDOWN:
            if _in_rect(x, y, btn1_rect):
                state["action"] = "camera"
            elif _in_rect(x, y, btn2_rect):
                state["action"] = "image"

    try:
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win_name, _on_mouse)
    except Exception:
        return select_startup_mode_terminal()

    notice = ""
    while True:
        state["action"] = None
        try:
            while state["action"] is None:
                screen = render_startup_screen(hover_idx=state["hover"], notice=notice)
                cv2.imshow(win_name, screen)
                key = cv2.waitKey(30)
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    cv2.destroyAllWindows()
                    return "quit", None
                if key >= 0:
                    ch = key_to_char(key)
                    if ch == "1":
                        state["action"] = "camera"
                    elif ch in ("2", "o"):
                        state["action"] = "image"
                    elif ch == "q" or key == 27:
                        cv2.destroyWindow(win_name)
                        cv2.waitKey(1)
                        return "quit", None
        except Exception:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
            return select_startup_mode_terminal()

        if state["action"] == "camera":
            cv2.destroyWindow(win_name)
            cv2.waitKey(1)
            return "camera", None

        if state["action"] == "image":
            # Hide launcher briefly while native dialog opens so dialog never sits behind it.
            cv2.destroyWindow(win_name)
            cv2.waitKey(1)
            selected = open_image_dialog(allow_terminal_fallback=True)
            if selected:
                return "image", selected
            # User cancelled file selection: re-show launcher cleanly.
            notice = "File selection cancelled - pick an image or choose Webcam."
            cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(win_name, _on_mouse)


# ==================================================
# PERSON 5 - Solver and screen
# Owns: AppController state and pipeline orchestration for solving/rendering (delegates perspective-coordinate mapping to Person 2).
# ==================================================


class AppController:
    """Orchestrates live/static frame processing, image upload switching, and interactive modes."""

    def __init__(
        self,
        model_path: str,
        initial_mode: str = "s",
        handwriting_mode: bool = False,
    ) -> None:
        self.grid_finder = GridFinder(buffer_size=5)
        self.digit_reader = DigitReader(model_path=model_path, handwriting_mode=handwriting_mode)
        self.ocr_voter = OCRMajorityVoter(window_size=5)
        self.session = SudokuSessionState(mode=initial_mode, handwriting_mode=handwriting_mode)
        self.last_matrix_fwd: Optional[np.ndarray] = None
        self.last_warped: Optional[np.ndarray] = None
        self.last_live_grid: Optional[np.ndarray] = None
        self.last_corners: Optional[np.ndarray] = None
        self.last_display: Optional[np.ndarray] = None
        self.last_printed_minimal: bool = False
        self.frames_since_ocr: int = 0
        self.fps_smoothed: float = 0.0
        self.source_mode: str = "camera"  # 'camera' or 'image'
        self.static_image: Optional[np.ndarray] = None
        self.static_image_path: Optional[str] = None

    def reset_pipeline_state(self) -> None:
        """Clear session cache, corner smoothing, and OCR majority voting history."""
        self.session.reset()
        self.grid_finder.reset()
        self.ocr_voter.reset()
        self.last_live_grid = None
        self.last_corners = None
        self.last_warped = None
        self.last_matrix_fwd = None
        self.last_printed_minimal = False
        self.frames_since_ocr = 0

    def load_image_file(self, image_path: str, reset_to_solve: bool = True) -> bool:
        """Reset cache, load a Sudoku image from disk, and immediately run full solve pipeline."""
        img = cv2.imread(image_path)
        if img is None:
            self.session.status_note = f"Failed to load image: {os.path.basename(image_path)}"
            return False

        self.reset_pipeline_state()
        if reset_to_solve:
            self.session.mode = "s"
        self.source_mode = "image"
        self.static_image_path = image_path

        # Detect grid; if image is a tightly cropped flat 9x9 grid, pad margin so outer border closes.
        display, _ = self.process_frame(img, is_static=True)
        if self.last_warped is None:
            bordered = cv2.copyMakeBorder(img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(245, 245, 245))
            self.reset_pipeline_state()
            if reset_to_solve:
                self.session.mode = "s"
            display, _ = self.process_frame(bordered, is_static=True)
            self.static_image = bordered
        else:
            self.static_image = img

        self.last_display = display
        return True

    def save_solved_image(self, output_path: str = "solved_output.png") -> bool:
        """Save the currently rendered solved/annotated OpenCV frame to disk."""
        if self.last_display is None:
            self.session.status_note = "Nothing to save yet"
            return False
        ok = cv2.imwrite(output_path, self.last_display)
        if ok:
            self.session.status_note = f"Saved {output_path}"
            print(f"Saved solved output image to '{output_path}'.")
        else:
            self.session.status_note = f"Failed to save {output_path}"
        return bool(ok)

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        """Map left-clicks onto the tilted grid so user can select cells in [t] Train mode."""
        # Owner: PERSON 2 - Page straightener (perspective-coordinate mapping via map_point_to_cell using last_matrix_fwd; updates PERSON 5 session selection).
        _ = flags, param
        if event != cv2.EVENT_LBUTTONDOWN or self.last_matrix_fwd is None:
            return
        cell = map_point_to_cell((x, y), self.last_matrix_fwd, size=WARP_SIZE)
        if cell is not None:
            self.session.selected_cell = cell
            self.session.mode = "t"
            self.session.status_note = f"Selected cell ({cell[0] + 1}, {cell[1] + 1}) - press 1-9 to train"

    def process_frame(self, frame: np.ndarray, is_static: bool = False) -> Tuple[np.ndarray, SafetyReport]:
        """Run one CV/OCR/solver/overlay iteration on a BGR frame."""
        # Owner: PERSON 5 - Solver and screen (orchestrates the end-to-end frame pipeline and renders solved/scanning/HUD output).
        # Mixed roles invoked per frame: grid detection via PERSON 1 (GridFinder); forward warp, perspective coordinate state, & inverse unwarp via PERSON 2 (warp_grid, unwarp_overlay, on_mouse -> map_point_to_cell); 81-cell OCR & multi-frame voting via PERSON 3 (read_grid, OCRMajorityVoter); safety evaluation & warning banner via PERSON 10 (evaluate_runtime_safety, draw_safety_banner) using PERSON 2 angle/curvature checks; solving & scan/solve/train overlays via PERSON 5; wrong-entry checking via PERSON 6 (check_user_entries, render_checker_overlay); one-cell hint reveal via PERSON 7 (reveal_next_hint, render_hint_overlay).
        t0 = time.perf_counter()

        # PERSON 1: Grid finder
        corners = self.grid_finder.find(frame, use_temporal_avg=not is_static)
        raw_contour = self.grid_finder.last_raw_contour

        if corners is None:
            self.last_matrix_fwd = None
            self.last_warped = None
            if self.grid_finder.missed_frames > 2:
                self.ocr_voter.reset()
                self.last_corners = None
            report = evaluate_runtime_safety(frame, None, None, None)
            display = draw_safety_banner(frame, report, self.session)
            self.last_display = display
            return display, report

        # Reset OCR rolling buffer if grid jumped substantially to a new position.
        if self.last_corners is not None and not is_static:
            corner_shift = float(np.mean(np.linalg.norm(corners - self.last_corners, axis=1)))
            if corner_shift > self.grid_finder.jump_threshold:
                self.ocr_voter.reset()
        self.last_corners = corners.copy()

        # PERSON 2: Page straightener
        warped, matrix_fwd, matrix_inv = warp_grid(frame, corners, size=WARP_SIZE)
        self.last_matrix_fwd = matrix_fwd
        self.last_warped = warped

        # Decide whether OCR is needed on this frame:
        # Always run OCR if solution is not yet cached, or in Checker/Train/Minimal modes.
        # In Solve mode keep a light OCR pass (every 5th frame) so a better read can refresh the cache.
        self.frames_since_ocr += 1
        need_ocr = (
            self.session.cached_solution is None
            or self.session.mode in ("c", "t")
            or (self.session.mode == "m" and not self.last_printed_minimal)
            or (self.session.mode == "s" and not is_static and self.frames_since_ocr >= 5)
        )
        if need_ocr:
            self.frames_since_ocr = 0

        read_grid = self.last_live_grid
        confidences = None
        cell_infos = None

        if need_ocr:
            # PERSON 3: Digit reader + 5-frame majority voting
            raw_grid, confidences, _, cell_infos = self.digit_reader.read_grid(warped)
            read_grid = self.ocr_voter.update(raw_grid, use_voting=not is_static)
            self.last_live_grid = read_grid

        # PERSON 10: Report and risks
        report = evaluate_runtime_safety(
            frame=frame,
            corners=corners,
            raw_contour=raw_contour,
            warped_grid=warped,
            read_grid=read_grid if need_ocr else None,
            confidences=confidences if need_ocr else None,
            cell_infos=cell_infos if need_ocr else None,
            handwriting_mode=self.session.handwriting_mode,
        )

        # Solve & cache once when board passes safeguards and majority vote has stabilized.
        voter_ready = is_static or self.ocr_voter.ready(min_frames=3)
        if self.session.cached_solution is None and read_grid is not None and self.session.mode != "m":
            if not voter_ready:
                self.session.status_note = f"Stabilizing OCR ({len(self.ocr_voter.buffer)}/3 frames)..."
            elif report.ok:
                clues_to_solve = (
                    report.resolved_grid if report.resolved_grid is not None else read_grid
                )
                solved, solution = solve_sudoku(clues_to_solve)
                if solved and solution is not None:
                    self.session.cached_clues = clues_to_solve.copy()
                    self.session.cached_solution = solution
                    if report.dropped_cells:
                        self.session.status_note = (
                            f"Solved ({int(np.count_nonzero(clues_to_solve))} clues, "
                            f"resolved {len(report.dropped_cells)} conflict)"
                        )
                    else:
                        self.session.status_note = (
                            f"Solved ({int(np.count_nonzero(clues_to_solve))} clues cached)"
                        )
                else:
                    report.ok = False
                    report.warnings.append("Unsolvable Sudoku read - verify digits or use [t] Train")
        elif (
            self.session.mode == "s"
            and need_ocr
            and voter_ready
            and report.ok
            and read_grid is not None
            and self.session.cached_clues is not None
        ):
            # Re-solve when a stable read sees more clues than the cached board
            # (e.g. part of the grid was out of view when the first solution was cached).
            clues_to_solve = report.resolved_grid if report.resolved_grid is not None else read_grid
            new_count = int(np.count_nonzero(clues_to_solve))
            if new_count > int(np.count_nonzero(self.session.cached_clues)):
                solved, solution = solve_sudoku(clues_to_solve)
                if solved and solution is not None:
                    self.session.cached_clues = clues_to_solve.copy()
                    self.session.cached_solution = solution
                    self.session.status_note = f"Re-solved ({new_count} clues cached)"

        # Render active mode overlay on 450x450 canvas.
        overlay = np.zeros((WARP_SIZE, WARP_SIZE, 3), dtype=np.uint8)
        if self.session.mode == "s":
            # PERSON 5 - Solver and screen
            if self.session.cached_solution is not None and self.session.cached_clues is not None:
                render_solution_overlay(overlay, self.session.cached_clues, self.session.cached_solution)
            elif read_grid is not None:
                render_scanning_overlay(overlay, read_grid, confidences)
        elif self.session.mode == "c":
            # PERSON 6 - Checker
            if read_grid is not None:
                wrong_cells, correct_cells = check_user_entries(
                    read_grid, self.session.cached_clues, self.session.cached_solution
                )
                render_checker_overlay(
                    overlay, wrong_cells, correct_cells, self.session.cached_solution
                )
                self.session.status_note = f"Checker: {len(wrong_cells)} wrong, {len(correct_cells)} right"
            if self.session.cached_solution is None and read_grid is not None:
                render_scanning_overlay(overlay, read_grid, confidences)
        elif self.session.mode == "h":
            # PERSON 7 - Hint mode
            if self.session.cached_solution is not None and self.session.cached_clues is not None:
                if not self.session.revealed_hints:
                    reveal_next_hint(
                        self.session.cached_clues,
                        self.session.cached_solution,
                        self.session.revealed_hints,
                        read_grid,
                    )
                render_hint_overlay(overlay, self.session.cached_solution, self.session.revealed_hints)
                self.session.status_note = f"Hints revealed: {len(self.session.revealed_hints)}"
            elif read_grid is not None:
                render_scanning_overlay(overlay, read_grid, confidences)
        elif self.session.mode == "t":
            # PERSON 3/4 - Digit reader / Dataset lead
            if read_grid is not None:
                render_train_overlay(overlay, read_grid, self.session.selected_cell)
        elif self.session.mode == "m":
            # PERSON 5 - Solver and screen (minimal print)
            if read_grid is not None and not self.last_printed_minimal:
                print("\n=== Minimal Working Version: Detected 9x9 Grid ===")
                print(format_grid_ascii(read_grid))
                self.last_printed_minimal = True
                self.session.status_note = "Printed 81 cells to console"
            if read_grid is not None:
                render_train_overlay(overlay, read_grid, None)

        # Draw crisp outline around detected quadrilateral and unwarp overlay.
        display = unwarp_overlay(frame, overlay, matrix_inv, alpha=0.92)
        cv2.polylines(display, [corners.astype(np.int32)], True, (0, 255, 120), 2, cv2.LINE_AA)

        display = draw_safety_banner(display, report, self.session)

        elapsed = max(time.perf_counter() - t0, 1e-6)
        inst_fps = 1.0 / elapsed
        self.fps_smoothed = inst_fps if self.fps_smoothed == 0.0 else (0.85 * self.fps_smoothed + 0.15 * inst_fps)
        if not is_static:
            w = display.shape[1]
            ui_scale = max(0.75, float(w) / 720.0)
            top_h = max(32, int(round(36 * ui_scale)))
            warn_offset = (
                max(8, int(round(10 * ui_scale))) + max(22, int(round(25 * ui_scale))) * min(len(report.warnings), 3) + 4
                if report.warnings
                else 0
            )
            fps_text = f"FPS: {self.fps_smoothed:.1f}"
            fps_scale = 0.55 * ui_scale
            fps_thick = max(1, int(round(1.5 * ui_scale)))
            (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, fps_scale, fps_thick)
            cv2.putText(
                display,
                fps_text,
                (w - tw - max(10, int(round(12 * ui_scale))), top_h + warn_offset + th + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                fps_scale,
                (80, 255, 80),
                fps_thick,
                cv2.LINE_AA,
            )

        self.last_display = display
        return display, report

    def handle_key(self, key: int) -> bool:
        """Process interactive keyboard shortcuts; return False when user presses [q]."""
        # Owner: PERSON 5 - Solver and screen (owns core solver/overlay mode switching, [r] reset, [m] console dump, and [w] save).
        # Mixed roles dispatched by key: [c] activates PERSON 6 (Checker mode); [h] triggers PERSON 7 (Hint mode step); [p] toggles PERSON 8 (Handwriting/pencil runtime path); [t] and digit keys [1]-[9] trigger PERSON 3/4 online teaching (teach_cell -> user_taught.npz); [o]/[v] invoke PERSON 5b app shell source/dialog helpers; [s]/[r]/[m]/[w]/[q] belong to PERSON 5.
        if key < 0:
            return True
        ch = key_to_char(key)

        # PERSON 5 - Solver and screen
        if ch == "q" or key == 27:
            return False
        # PERSON 5b - App shell
        if ch == "o":
            selected = open_image_dialog()
            if selected:
                self.load_image_file(selected, reset_to_solve=True)
            else:
                self.session.status_note = "Open image cancelled"
            return True
        # PERSON 5b - App shell
        if ch == "v":
            self.reset_pipeline_state()
            self.source_mode = "camera"
            self.static_image = None
            self.static_image_path = None
            self.session.status_note = "Live webcam active"
            return True
        # PERSON 5 - Solver and screen
        if ch == "w":
            self.save_solved_image("solved_output.png")
            return True
        # PERSON 5 - Solver and screen
        if ch == "r":
            self.reset_pipeline_state()
            return True
        # PERSON 5 - Solver and screen
        if ch == "s":
            self.session.mode = "s"
            self.session.status_note = "Solve mode active"
            return True
        # PERSON 6 - Checker
        if ch == "c":
            self.session.mode = "c"
            self.session.status_note = "Checker mode active"
            return True
        # PERSON 7 - Hint mode
        if ch == "h":
            self.session.mode = "h"
            if self.session.cached_solution is not None and self.session.cached_clues is not None:
                chosen = reveal_next_hint(
                    self.session.cached_clues,
                    self.session.cached_solution,
                    self.session.revealed_hints,
                    self.last_live_grid,
                )
                if chosen is not None:
                    val = int(self.session.cached_solution[chosen])
                    self.session.status_note = (
                        f"Hint #{len(self.session.revealed_hints)}: R{chosen[0] + 1}C{chosen[1] + 1} = {val}"
                    )
                else:
                    self.session.status_note = "No remaining hints to reveal"
            else:
                self.session.status_note = "Hint mode queued - scanning puzzle..."
            return True
        # PERSON 3/4 - Digit reader / Dataset lead
        if ch == "t":
            self.session.mode = "t"
            self.session.status_note = "Train mode: click any cell and press 1-9"
            return True
        # PERSON 8 - Handwriting
        if ch == "p":
            enabled = not self.digit_reader.handwriting_mode
            self.digit_reader.set_handwriting_mode(enabled)
            self.session.handwriting_mode = enabled
            self.session.cached_clues = None
            self.session.cached_solution = None
            self.session.revealed_hints.clear()
            self.ocr_voter.reset()
            self.last_printed_minimal = False
            self.session.status_note = (
                "Handwriting/pencil mode ON (Person 8)"
                if enabled
                else "Handwriting mode OFF (printed)"
            )
            return True
        # PERSON 5 - Solver and screen
        if ch == "m":
            self.session.mode = "m"
            self.last_printed_minimal = False
            if self.last_warped is not None:
                grid, _, _, _ = self.digit_reader.read_grid(self.last_warped)
                self.last_live_grid = grid
                print("\n=== Minimal Working Version: Detected 9x9 Grid ===")
                print(format_grid_ascii(grid))
                self.last_printed_minimal = True
                self.session.status_note = "Printed 81 cells to console"
            return True

        # PERSON 3/4 - Digit reader / Dataset lead
        # Live KNN training when user presses keys 1-9 in Train/Correct mode.
        if self.session.mode == "t" and ch in "123456789":
            if self.session.selected_cell is not None and self.last_warped is not None:
                sr, sc = self.session.selected_cell
                digit = int(ch)
                ok = self.digit_reader.teach_cell(self.last_warped, sr, sc, digit, persist=True)
                if ok:
                    self.session.cached_clues = None
                    self.session.cached_solution = None
                    self.ocr_voter.reset()
                    self.session.status_note = f"Trained R{sr + 1}C{sc + 1} = {digit} (KNN updated)"
                else:
                    self.session.status_note = f"Cell R{sr + 1}C{sc + 1} looks empty - pick digit cell"
            else:
                self.session.status_note = "Click a cell on the grid first before pressing 1-9"

        return True


# ==================================================
# PERSON 10 - Report and risks
# Owns: Live webcam privacy and consent prompt shown before opening cv2.VideoCapture.
# ==================================================


def request_camera_consent(preapproved: bool = False) -> bool:
    """Display webcam privacy/consent notice (GUI dialog or terminal y/n) before capture."""
    if preapproved:
        return True

    msg_line1 = "No video recorded; nothing saved unless you press [w] or teach [t]."
    msg_line2 = "Only people who agreed to be visible may be in camera view."
    print("\n=== Camera Privacy & Consent (Person 10) ===")
    print(f"  * {msg_line1}")
    print(f"  * {msg_line2}")

    if not _can_open_cv_gui():
        while True:
            try:
                reply = input("Proceed and open webcam? [y/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return False
            if reply in ("y", "yes"):
                return True
            if reply in ("", "n", "no"):
                return False
            print("Please answer 'y' or 'n'.")

    win_name = "Webcam Privacy & Consent"
    w, h = 660, 290
    agree_rect = (70, 195, 315, 250)
    decline_rect = (345, 195, 590, 250)
    state = {"hover": None, "decision": None}

    def _in_rect(x: int, y: int, rect: Tuple[int, int, int, int]) -> bool:
        return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]

    def _on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        _ = flags, param
        if event == cv2.EVENT_MOUSEMOVE:
            if _in_rect(x, y, agree_rect):
                state["hover"] = "agree"
            elif _in_rect(x, y, decline_rect):
                state["hover"] = "decline"
            else:
                state["hover"] = None
        elif event == cv2.EVENT_LBUTTONDOWN:
            if _in_rect(x, y, agree_rect):
                state["decision"] = True
            elif _in_rect(x, y, decline_rect):
                state["decision"] = False

    def _render_dialog() -> np.ndarray:
        canvas = np.full((h, w, 3), (32, 35, 44), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (w, 56), (22, 24, 32), -1)
        cv2.putText(
            canvas,
            "CAMERA PRIVACY & CONSENT NOTICE",
            (28, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (240, 245, 250),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            msg_line1,
            (28, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (225, 240, 225),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            msg_line2,
            (28, 134),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (180, 225, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Press [Y] or Click Agree to open camera, or [N / Esc] to decline.",
            (28, 168),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (185, 195, 210),
            1,
            cv2.LINE_AA,
        )

        a_fill = (55, 115, 72) if state["hover"] == "agree" else (40, 86, 54)
        cv2.rectangle(canvas, agree_rect[:2], agree_rect[2:], a_fill, -1)
        cv2.rectangle(canvas, agree_rect[:2], agree_rect[2:], (100, 240, 140), 2)
        cv2.putText(
            canvas,
            "[Y] Agree & Open",
            (agree_rect[0] + 28, agree_rect[1] + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (240, 255, 240),
            2,
            cv2.LINE_AA,
        )

        d_fill = (50, 50, 115) if state["hover"] == "decline" else (38, 38, 86)
        cv2.rectangle(canvas, decline_rect[:2], decline_rect[2:], d_fill, -1)
        cv2.rectangle(canvas, decline_rect[:2], decline_rect[2:], (110, 120, 245), 2)
        cv2.putText(
            canvas,
            "[N] Decline & Exit",
            (decline_rect[0] + 24, decline_rect[1] + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (245, 240, 245),
            2,
            cv2.LINE_AA,
        )
        return canvas

    try:
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win_name, _on_mouse)
        while state["decision"] is None:
            cv2.imshow(win_name, _render_dialog())
            key = cv2.waitKey(30)
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                state["decision"] = False
                break
            if key >= 0:
                ch = key_to_char(key)
                if ch == "y" or key in (10, 13):
                    state["decision"] = True
                elif ch in ("n", "q") or key == 27:
                    state["decision"] = False
        cv2.destroyWindow(win_name)
        cv2.waitKey(1)
        return bool(state["decision"])
    except Exception:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        return request_camera_consent(preapproved=False) if not _can_open_cv_gui() else False


# ==================================================
# PERSON 5b - App shell
# Owns: Unified OpenCV/headless interactive window loop, camera capture loop, static image runner, and CLI main entrypoint.
# ==================================================


def run_interactive_loop(args: argparse.Namespace, controller: AppController) -> int:
    """Unified GUI loop supporting seamless switching between [v] live webcam and [o] image files."""
    # Owner: PERSON 5b - App shell (owns the OpenCV window event loop, webcam/image source switching, and keyboard/mouse polling).
    # Mixed roles: invokes PERSON 10's request_camera_consent before cv2.VideoCapture and reuses PERSON 10's SafetyReport / draw_safety_banner on camera errors.
    consent_granted = bool(getattr(args, "yes_consent", False))
    consent_declined = False

    if controller.source_mode == "camera" and not _can_open_cv_gui():
        print(
            "Error: OpenCV GUI display (X11/DISPLAY) is unavailable for live webcam window. "
            "Pass --image <path> --no-gui or choose [2] Upload Image."
        )
        return 1

    if not _can_open_cv_gui():
        if controller.source_mode == "image" and controller.static_image is not None:
            print("\nOpenCV GUI display unavailable - running static image headlessly.")
            if controller.last_live_grid is not None:
                print("\n=== Detected 9x9 Grid ===")
                print(format_grid_ascii(controller.last_live_grid))
            if controller.session.cached_solution is not None and controller.session.mode != "m":
                print("\n=== Solved 9x9 Grid ===")
                print(format_grid_ascii(controller.session.cached_solution))
            controller.save_solved_image("solved_output.png")
            return 0
        return 1

    def _open_cam() -> Optional[cv2.VideoCapture]:
        nonlocal consent_granted, consent_declined
        if not consent_granted:
            if not request_camera_consent(preapproved=False):
                consent_declined = True
                print("Webcam consent declined. Exiting cleanly without opening camera.")
                return None
            consent_granted = True
        c = cv2.VideoCapture(args.camera)
        if not c.isOpened():
            c.release()
            print(
                f"Warning: unable to open camera index {args.camera}. "
                "Press [o] in the window to open an image, or pass --image <path>."
            )
            controller.session.status_note = "Camera unavailable - press [o] to open image"
            return None
        return c

    cap: Optional[cv2.VideoCapture] = _open_cam() if controller.source_mode == "camera" else None
    if consent_declined:
        return 0

    win_name = "Sudoku on Paper"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, controller.on_mouse)

    try:
        while True:
            if controller.source_mode == "image" and controller.static_image is not None:
                if cap is not None:
                    cap.release()
                    cap = None
                display, _ = controller.process_frame(controller.static_image, is_static=True)
                wait_ms = 30
            else:
                if cap is not None and cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        display, _ = controller.process_frame(frame, is_static=False)
                    else:
                        blank = np.zeros((480, 720, 3), dtype=np.uint8)
                        rep = SafetyReport(ok=False, warnings=["Camera frame failed - press [o] to open image"])
                        display = draw_safety_banner(blank, rep, controller.session)
                else:
                    blank = np.zeros((480, 720, 3), dtype=np.uint8)
                    rep = SafetyReport(ok=False, warnings=["No camera detected - press [o] to open an image"])
                    display = draw_safety_banner(blank, rep, controller.session)
                wait_ms = 1

            cv2.imshow(win_name, display)
            key = cv2.waitKey(wait_ms)
            prev_source = controller.source_mode
            if not controller.handle_key(key):
                break
            if controller.source_mode == "camera" and prev_source != "camera":
                cap = _open_cam()
                if consent_declined:
                    break
            # Pump events briefly after modal file dialog or source switch so Wayland/GTK stays responsive.
            if prev_source != controller.source_mode or (key >= 0 and key_to_char(key) == "o"):
                cv2.waitKey(1)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    return 0


def run_static_image(args: argparse.Namespace, controller: AppController) -> int:
    """Process a static image headlessly (--no-gui) or launch the unified interactive GUI."""
    if not controller.load_image_file(args.image, reset_to_solve=(args.mode == "s" and not args.minimal)):
        print(f"Error: could not load image '{args.image}'.")
        return 1

    if args.no_gui:
        if controller.last_live_grid is not None and not controller.last_printed_minimal:
            print("\n=== Detected 9x9 Grid ===")
            print(format_grid_ascii(controller.last_live_grid))
        if controller.session.cached_solution is not None and controller.session.mode != "m":
            print("\n=== Solved 9x9 Grid ===")
            print(format_grid_ascii(controller.session.cached_solution))
        return 0

    return run_interactive_loop(args, controller)


def main() -> int:
    """Application entrypoint."""
    args = parse_args()
    initial_mode = "m" if args.minimal else args.mode

    if not os.path.exists(args.model):
        print(f"Error: trained KNN model not found at '{args.model}'.")
        print("Run `python dataset_builder.py` first to generate the dataset and model.")
        return 1

    controller = AppController(
        model_path=args.model,
        initial_mode=initial_mode,
        handwriting_mode=args.handwriting,
    )
    if args.image:
        return run_static_image(args, controller)

    selected_mode, selected_image = select_startup_mode()
    if selected_mode == "quit":
        return 0
    if selected_mode == "image" and selected_image:
        if not controller.load_image_file(selected_image, reset_to_solve=(initial_mode == "s")):
            print(f"Error: could not load image '{selected_image}'.")
            return 1
    return run_interactive_loop(args, controller)


if __name__ == "__main__":
    raise SystemExit(main())
