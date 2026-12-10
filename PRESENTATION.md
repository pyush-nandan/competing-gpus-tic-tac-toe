# Capstone presentation outline (5–10 minutes)

This outline is adapted with permission from the source project listed in [CREDITS.md](CREDITS.md). It is a recording plan, not a completed presentation video.

## Suggested length: 6–7 minutes

1. **Motivation and goal (45 seconds).** Explain how evaluating independent candidate moves illustrates GPU parallelism. Clarify that the tiny tic-tac-toe workload is a learning demonstration, not a performance benchmark.
2. **Problem and referee (45 seconds).** Describe the two deterministic players, the 3×3 board, legal moves, and the CPU referee that owns and updates the board.
3. **GPU technique (90 seconds).** Walk through `Player.choose` in `game.py`: candidate tensor construction, the eight winning lines, win and block scoring, masking occupied squares, and selecting a move. Explain that the implementation uses PyTorch CUDA operations rather than a custom CUDA kernel.
4. **Run and evidence (90 seconds).** Show the CUDA device check, the command `python game.py --output artifacts/match.json --device cuda:0 --seed 0`, console output, and saved JSON. Identify the existing video and match files as historical source-project artifacts, not a new run of this adapted version.
5. **Results and lessons (60 seconds).** Show the final board and explain why launch and synchronization overhead dominate this tiny workload. Discuss how independent candidate calculations map to GPU tensors.
6. **Challenge and next step (45 seconds).** Discuss CUDA-enabled PyTorch setup, the immediate-threat heuristic's limitations, and a future comparison against a CPU reference over larger batches.

## Recording checklist

- Record a 5–10 minute presentation; this outline does not meet the requirement by itself.
- Show the source, run command, GPU identity, output, and saved match record.
- Explain the goal, GPU technique, challenges, result, and next step.
- Upload the recording to a public or reviewer-accessible location and add its URL to `SUBMISSION.md` and the course submission form.
