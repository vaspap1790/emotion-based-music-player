<img src="src/emotion_music_player/static/logo.svg" alt="" width="96">

# Moodify

Your emotion-based music player.

Recognises the emotion on a face and uses it to choose music. Coursework for the
*Artificial Intelligence* module (MSc Artificial Intelligence), Part 1.

## Start with one click

Download or clone the repository, then open its folder and start the file for your system:

| System | File | First time |
|---|---|---|
| Windows | double-click `start.bat` | If Windows shows a warning, choose *More info*, then *Run anyway*. |
| macOS | double-click `start.command` | If macOS blocks it, open *System Settings > Privacy & Security* and choose *Open Anyway*. |
| Linux | run `./start.sh`, or right-click it and choose *Run as a program* | |

The page opens in your browser. The first start downloads about 500 MB and can take several minutes;
later starts take seconds. Press *Stop* on the page to end the player and free its port. Closing
only the browser tab leaves it running.

The script needs no administrator rights. If [uv](https://docs.astral.sh/uv/) is not installed, it
downloads uv into the `.uv` folder of the project, and uv then installs Python 3.12 and the packages.

If the script does not work, or you prefer to do it yourself, follow the
[manual setup](#manual-setup---if-one-click-setup-is-not-for-you).

## Prerequisites

Nothing has to be installed by hand on most computers.

| Needed | Details |
|---|---|
| Operating system | Windows 10 or later, macOS 15 or later on Apple Silicon, or Linux with glibc 2.28 or later (all 64-bit). Intel Macs are not supported, because ONNX Runtime has no package for them. |
| uv and Python 3.12 | Installed automatically by the script. |
| Visual C++ Redistributable | Windows only, and usually already there. If the player reports a missing DLL, install it from [Microsoft](https://aka.ms/vs/17/release/vc_redist.x64.exe). |
| `curl` or `wget` | Linux only, to download uv. |
| Disk space | About 1.1 GB. |
| Internet | For the first start and the music, which comes from YouTube. |
| Web browser | Any modern one. A webcam is optional, since photos can also be uploaded. |

No graphics card, account or API key is needed.

## Manual setup - if one click setup is not for you

Run the commands in a terminal: PowerShell on Windows, Terminal on macOS and Linux.

**1. Get the code** and enter its folder. Without Git, choose *Code > Download ZIP* on GitHub,
extract it and open a terminal in the extracted folder.

```bash
git clone https://github.com/vaspap1790/emotion-based-music-player.git
cd emotion-based-music-player
```

**2. Install the packages**, in one of two ways.

*With uv (recommended: the exact versions the player was tested with).* Install
[uv](https://docs.astral.sh/uv/getting-started/installation/), then open a new terminal in the
project folder:

```bash
uv sync --frozen --no-default-groups
```

This creates the `.venv` folder and also downloads Python 3.12 if it is missing.

*With pip only.* Install [Python 3.12](https://www.python.org/downloads/) first. On macOS and Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install .
```

On Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install .
```

**3. Start the player** from the project folder. The first start downloads the two models (344 MB)
into `models` and checks them.

| Installed with | Command |
|---|---|
| uv | `uv run --frozen --no-default-groups emotion-player` |
| pip, macOS and Linux | `.venv/bin/emotion-player` |
| pip, Windows | `.venv\Scripts\emotion-player` |

**4. Open the page.** It opens by itself; otherwise open the address shown in the terminal, normally
<http://127.0.0.1:7860>.

**5. Stop it** with *Stop* on the page or Ctrl+C in the terminal. Next time, only step 3 is needed.

| Option | Meaning |
|---|---|
| `--port 7861` | Use this port. By default the player takes the first free one from 7860. |
| `--no-browser` | Do not open the browser. |
| `--models-dir <folder>` | Keep the models in another folder. |

### If something goes wrong

| Problem | What to do |
|---|---|
| `uv` is not found | Open a new terminal, so that it sees the new installation. |
| `start.sh` or `start.command`: *permission denied* | Run `chmod +x start.sh start.command`, or start it with `sh start.sh`. |
| *Could not start the page* | The port is in use. Leave out `--port`, or choose another number. |
| Windows reports a missing DLL | Install the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). |
| *Could not load the models* | Check the connection and start again, or download the models by hand as below. |
| The packages are broken | Delete the `.venv` folder and repeat step 2. |

To download the models by hand, save these two files in the `models` folder with exactly these names:

| File name | Download |
|---|---|
| `vit-face-expression.onnx` | [343 MB, Hugging Face](https://huggingface.co/trpakov/vit-face-expression/resolve/ef0bc6fc34241b6587e7e009e7711357be28c024/onnx/model.onnx) (saved as `model.onnx`: rename it) |
| `face_detection_yunet_2026may.onnx` | [0.2 MB, OpenCV Zoo](https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2026may.onnx) |

## Use

Upload a photo or take one with the webcam, allowing camera access if the browser asks. The page
shows a box, an emotion and a confidence for every face, and suggests matching music. It is
reachable only from your computer and photos are never uploaded elsewhere. Press *New* to start
again.

The seven meters show how strongly each emotion was read. The record sleeve takes the colour of the
main emotion. *Play the music* turns it into a YouTube player inside the page; YouTube is not
contacted before that. If a video is ever removed, *More like this on YouTube* finds similar music.

The *Session* tab follows one person over time. Press *Record*: the webcam is read once a second, and
every emotion gets its own track with its share of the readings. *Save readings* writes the numbers,
never the pictures, to the `sessions` folder. To draw the chart of the report from them:

```bash
uv run emotion-eval session sessions/<file>.csv   # writes to reports/emotion_distribution
```

The recognition function can also be used from Python (images are BGR, as read by OpenCV):

```python
from pathlib import Path

import cv2

from emotion_music_player.recognition import create_recognizer

recognizer = create_recognizer(Path("models"))
for face in recognizer.recognize(cv2.imread("examples/surprise.jpg")):
    print(face.label, face.confidence, face.box)
```

## Model selection benchmark

Compares three pre-trained emotion classifiers on the 3,589 FER2013 *PrivateTest* faces.

```bash
uv run emotion-bench run                      # download (about 408 MB), measure, draw charts
uv run emotion-bench plot                     # redraw the charts from the saved results
uv run emotion-bench clean --keep "ViT-Base"  # delete the test set and the rejected models
```

| Model | Accuracy | Macro-F1 | Time per face | Memory | File |
|---|---|---|---|---|---|
| FER+ VGG13 | 57.0% | 0.479 | 5.1 ms | 101 MB | 35 MB |
| EmotiEffNet-B0 | 54.7% | 0.511 | 7.4 ms | 52 MB | 16 MB |
| **ViT-Base** (selected) | **71.9%** | **0.712** | 91.5 ms | 385 MB | 343 MB |

Measured on an Apple M3 Pro CPU with 4 threads. Full results and charts are in
[`reports/model_selection`](reports/model_selection). ViT-Base was trained on FER2013, so part of
its lead may come from familiarity with the data.

## Model evaluation

Tests the finished player on harder faces, and on example photos named `<emotion>_<condition>.jpg`.

```bash
uv run emotion-eval run      # download (about 410 MB), predict, summarise, draw charts
uv run emotion-eval plot     # redo the summary and charts from the saved predictions
uv run emotion-eval photos   # annotate the photos in examples/evaluation
uv run emotion-eval clean    # delete the downloaded test data
```

| Data | What it tests |
|---|---|
| FER2013 *PrivateTest* with the [lists of Wang et al.](https://github.com/kaiwang960112/Challenge-condition-FER-dataset) | covered faces, turned heads, light |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (Open Database License) | intensity, age, one frame or five, and people's answers for the same clips |

The player reads 73% of uncovered, front-facing FER2013 faces correctly, but only 33% of the acted
CREMA-D clips, where people reach 59%. Sad and disgust are its weakest emotions.

Bright faces are read better than dark ones, by 5.5 points when both groups are weighted to the same
mix of emotions. Covered and turned faces show no clear difference.

Results, charts and every single prediction are in
[`reports/model_evaluation`](reports/model_evaluation).

## Layout

```
start.bat, start.command, start.sh   one-click start on Windows, macOS and Linux
src/emotion_music_player/
  emotions.py        the seven emotions used everywhere
  preprocessing.py   face crop -> network input
  detection.py       YuNet face detector
  classifier.py      ONNX emotion classifier
  models.py          the pinned models the player uses
  recognition.py     photo -> emotion, confidence and box of every face
  annotation.py      draws boxes and labels
  session.py         emotions of one person over time
  playlists.py       emotion -> playlist
  palette.py         one colour per emotion
  views.py           results as HTML: meters, record sleeve, table
  design.py          theme, with its files in static/
  handlers.py        what a photo, a webcam frame or a saved session leads to
  page.py            layout of the web page
  app.py             starts the page and waits for its stop button
  downloads.py       pinned, checksum-verified downloads
  benchmark/         model selection: candidates, metrics, runner, charts, CLI
  evaluation/        model evaluation: datasets, runner, summary, photos, charts, CLI
tests/               unit tests (no downloads needed)
examples/            sample photos and their sources
reports/             results and charts used in the report
```

Downloaded models and datasets go to `models/` and `data/`, which are not committed.

## Development

```bash
uv sync                 # also installs the test and benchmark tools
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

On GitHub, `.github/workflows/checks.yml` runs the same checks on Linux, Windows and macOS.

## Credits

- Web page: [Gradio](https://www.gradio.app), with its bundled Chakra Petch and IBM Plex Sans fonts.
- Face detection: [YuNet](https://github.com/opencv/opencv_zoo), OpenCV Zoo.
- Emotion recognition: [vit-face-expression](https://huggingface.co/trpakov/vit-face-expression).
- `examples/surprise.jpg`: photo of the author.
