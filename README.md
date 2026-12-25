# Sudoku on Paper

**[▶ Play online](https://sudokuonpaper-h4tr66s9d2ghv3m56cmaei.streamlit.app)**

Real-time Sudoku solver for puzzles printed on paper (or shown on a screen). The program finds the grid through a webcam or in an image, corrects the perspective, reads the digits, solves the puzzle and draws the solution back on top of the paper.

Computational Perception — practical project. Built with classical computer vision only: Python, OpenCV, NumPy and scikit-learn (KNN). No deep learning and no external OCR engines.

## Features

- Live webcam mode and image mode
- Automatic grid detection and perspective correction for tilted pages
- Printed digit recognition, with an optional handwriting mode
- Solution drawn on the paper in real time
- Interactive modes: Solve, Check answers, Hints, Train (correct a digit), Print the read grid
- Safety checks for lighting, camera angle, page curvature and reading confidence
- Camera privacy notice before the webcam opens

## Requirements

- Python 3.10 or newer
- A webcam (optional; images work too)

Install the libraries:

```bash
pip install -r requirements.txt
```

## Quick Start

Run all commands from inside the `sudoku_on_paper` folder.

```bash
python main.py
```

A start screen lets you choose the webcam or an image file. Hold the puzzle steady in front of the camera for a couple of seconds until the solution appears.

Other ways to run it:

```bash
# Open an image directly
python main.py --image test_puzzles/puzzle_01_angle0_flat.png

# Solve an image and print the result in the terminal (no window)
python main.py --image test_puzzles/puzzle_01_angle0_flat.png --no-gui

# Print the grid that was read, without solving
python main.py --image test_puzzles/puzzle_01_angle0_flat.png --minimal --no-gui

# Use another camera / start in handwriting mode
python main.py --camera 1
python main.py --handwriting
```

| Option | Description |
| --- | --- |
| `--image PATH` | Open an image instead of the webcam |
| `--camera N` | Webcam index (default `0`) |
| `--mode {s,c,h,t,m}` | Start mode: Solve, Check, Hint, Train, Minimal print |
| `--minimal` | Same as `--mode m` |
| `--no-gui` | With `--image`: print results and exit |
| `--handwriting` | Start in handwriting mode |
| `--yes-consent` | Skip the camera privacy prompt |
| `--model PATH` | Use another trained model (default `models/knn_sudoku.pkl`) |

## Keyboard Shortcuts

Click on the program window first, then press:

| Key | Action |
| --- | --- |
| `s` | Solve mode — show the full solution |
| `c` | Check mode — mark the digits you wrote as right (green) or wrong (red) |
| `h` | Hint mode — reveal one correct digit each time |
| `t` | Train mode — click a cell, then press `1`–`9` to teach the correct digit |
| `p` | Toggle handwriting mode |
| `m` | Print the read grid in the terminal |
| `o` | Open an image file |
| `v` | Switch back to the webcam |
| `w` | Save the current screen to `solved_output.png` |
| `r` | Reset and read the puzzle again |
| `q` / `Esc` | Quit |

Shortcuts also work when the keyboard layout is set to Arabic.

## How It Works

Each camera frame goes through these steps:

1. **Grid detection** — adaptive threshold and contour hierarchy find the 9x9 grid and its four corners, ignoring the outer border of the paper. Corners are averaged over frames only while the page is held still.
2. **Perspective correction** — a homography warps the grid to a flat 450x450 image (81 cells of 50x50 px).
3. **Cell preprocessing** — each cell is cropped, cleaned (Otsu + adaptive threshold, morphology), checked for being empty, and the digit is resized to an 8x8 binary feature vector (64 values).
4. **Digit recognition** — a KNN classifier (k = 3, distance weights, Manhattan metric) reads the digits; geometric rules based on loops and ink distribution fix common confusions (1/5/6/8/9); a 5-frame majority vote stabilizes the live result.
5. **Safety checks** — lighting, contrast, angle, curvature, confidence and number of clues are checked before solving.
6. **Solving** — duplicate misreads are removed, then the puzzle is solved with bitmask backtracking and the MRV heuristic. The solution is cached and refreshed if a later reading contains more clues.
7. **Display** — the result is drawn on the flat grid and warped back onto the camera frame.

## The Ten Parts

| # | Part | Owns |
| --- | --- | --- |
| 1 | Grid finder | Finds the grid and its four corners |
| 2 | Page straightener | The perspective transform, there and back |
| 3 | Digit reader | Cuts 81 cells and reads each one |
| 4 | Dataset lead | Collects and labels printed digits |
| 5 | Solver and screen | Solves the puzzle and draws the answer on the page |
| 6 | Checker | Marks wrong digits while a person solves the puzzle |
| 7 | Hint mode | Shows one right digit at a time |
| 8 | Handwriting | Reads handwritten digits too |
| 9 | Test lead | Test puzzles, right answers, results |
| 10 | Report and risks | The report, limits, risks and consent |

In the code, each section is marked with a `PERSON N` comment that matches the part number above (`PERSON 5b`, the app shell, belongs to Solver and screen).

**Smallest working version:** a flat, straight photo of a puzzle; the program prints the 81 cells it read:

```bash
python main.py --image test_puzzles/puzzle_01_angle0_flat.png --minimal --no-gui
```

## Project Structure

```text
sudoku_on_paper/
├── main.py               # Application: start screen, camera/image loop, keys, frame pipeline (AppController)
├── sudoku_modules.py     # Grid detection, perspective, digit reading, solver, checker, hints, safety checks
├── dataset_builder.py    # Builds the training data and trains the KNN model
├── test_suite.py         # Synthetic benchmark (60 images) and module checks
├── requirements.txt
├── data/                 # Training data (X.npy, y.npy, dataset_summary.json, user_taught.npz)
├── models/               # Trained model (knn_sudoku.pkl)
├── test_puzzles/         # Test images, ground truth and benchmark results
└── docs/                 # Project documentation (Arabic and English) and reports
```

## Training and Testing

Rebuild the dataset and retrain the model (about 20 seconds):

```bash
python dataset_builder.py
```

The dataset has 16,289 samples (printed digits in many fonts with camera-like blur, plus handwritten and augmented digits). 5-fold cross-validation accuracy: 97.59%.

Run the tests:

```bash
python test_suite.py
```

This generates 20 puzzles with a unique solution at 3 camera angles (60 images) and runs the full pipeline:

| Metric | Result |
| --- | --- |
| Grid detection | 60 / 60 |
| Cell accuracy | 100% |
| Puzzles solved | 60 / 60 |
| Module checks | 7 / 7 passed |

These results are on synthetic images. To evaluate real photos, put them in a folder with a `ground_truth_real.json` file and run `python test_suite.py --real <folder>`.

Note: `test_suite.py` regenerates the images in `test_puzzles/` and overwrites its result files.

## Limitations

- The page is assumed to be flat; strongly curved pages cannot be fully corrected.
- Accuracy on real handwritten puzzles has not been measured yet.
- If several digits are misread into another valid puzzle, the solver cannot detect it. Check the reading with `m` and correct it with `t`.

## Documentation

- `docs/Project_Documentation_EN.docx` / `docs/Project_Documentation_AR.docx` — full project documentation
- `docs/REPORT_AND_RISKS.md` — technical report and risk register
