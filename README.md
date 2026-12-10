# CUDA Tic-Tac-Toe: Parallel Candidate Move Scoring

Two small computer players compete at tic-tac-toe. On each turn, each player evaluates the nine possible moves together with PyTorch CUDA tensor operations. A host-side referee applies the chosen move, checks for a win or draw, and saves a JSON match record.

This project demonstrates batched GPU work and CPU/GPU coordination. Tic-tac-toe is too small to show a speed advantage; kernel launch and synchronization overhead can outweigh the calculations. The goal is to make the GPU work visible, not to claim faster gameplay.

## Source acknowledgment

This repository adapts code and project material, used with the original author's permission, from [sspanwar126-eng/cuda-tic-tac-toe-match](https://github.com/sspanwar126-eng/cuda-tic-tac-toe-match). See [CREDITS.md](CREDITS.md) for attribution and adaptation notes. The adapted project includes a command-line runner, setup documentation, and a correction to the candidate-block scoring logic.

## How the GPU work is organized

For each turn, `Player.choose` builds nine candidate board states, one per square. CUDA tensor operations check each candidate against the eight winning lines, mask occupied squares, and score immediate wins, blocks, and a fixed square preference. The referee on the CPU owns the official board and applies only the selected legal move. Both players use the device selected with `--device`.

The program uses PyTorch CUDA operations rather than a hand-written `.cu` kernel. The recorded demonstration and original match files are historical artifacts; they are not a fresh run of the adapted code.

## Requirements

- Python 3.10 or newer
- An NVIDIA GPU and compatible driver
- A CUDA-enabled PyTorch build compatible with the driver

Install PyTorch using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). The correct CUDA wheel depends on the machine and driver. `requirements.txt` lists the Python dependency, but installing generic PyTorch from PyPI may not provide CUDA support.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CUDA-enabled PyTorch build selected at pytorch.org/get-started/locally/
python -m pip install -r requirements.txt
python game.py --output artifacts/match.json --device cuda:0 --seed 0
```

On PowerShell, `run.ps1` checks CUDA availability, runs the match, and records console output in `artifacts/run.log`:

```powershell
.\run.ps1 -Device cuda:0 -Output artifacts/match.json -Seed 0
```

Use `python game.py --help` to list command-line options. A CUDA device is required; there is no CPU fallback.

## Repository contents

- `game.py` — CUDA tensor scoring, host referee, CLI, and JSON output
- `run.ps1` — CUDA environment check and launcher
- `requirements.txt` — Python dependency declaration
- `record.py` — optional Windows-only renderer for the narrated reference media; requires PowerShell SAPI
- `artifacts/` — historical run log and match record from the source project
- `gpu-tic-tac-toe.mp4` and `render/` — narrated reference demonstration and its generated media assets
- `PRESENTATION.md` — outline for recording a 5–10 minute presentation; it is not itself a recording
- `SUBMISSION.md` — short project description and submission checklist
- `CREDITS.md` — source acknowledgment and adaptation summary

## Limitations and next steps

The candidate batch has only nine rows, so GPU launch and synchronization overhead dominate. The heuristic spots immediate wins and blocks but does not search multiple turns or recognize forks. A next step is to compare it with a CPU reference over many generated positions and report correctness and throughput.

## License

The adapted code and written project material are distributed under the MIT License in `LICENSE`. PyTorch is a third-party dependency with its own license.
