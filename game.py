"""Two CUDA tic-tac-toe players coordinated by a single host referee."""
import json
from pathlib import Path

import torch

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


class Player:
    def __init__(self, mark, device, preference):
        self.mark = mark
        self.device = device
        self.lines = torch.tensor(LINES, device=device)
        self.bonus = torch.tensor(preference, device=device)

    def choose(self, board):
        state = torch.tensor(board, device=self.device)
        # Each row is a possible move. Count completed lines for each trial.
        mine = state.repeat(9, 1)
        theirs = state.repeat(9, 1)
        mine.fill_diagonal_(self.mark)
        theirs.fill_diagonal_(-self.mark)
        win = (mine[:, self.lines] == self.mark).all(2).any(1)
        block = (theirs[:, self.lines] == -self.mark).all(2).any(1)
        score = 100 * win + 10 * block + self.bonus
        return int(score.masked_fill(state != 0, -1).argmax().item())


def play():
    count = torch.cuda.device_count()
    if not count:
        raise RuntimeError("A CUDA GPU is required")
    players = [Player(1, "cuda:0", [2, 1, 2, 1, 3, 1, 2, 1, 2]),
               Player(-1, f"cuda:{int(count > 1)}", [3, 1, 3, 1, 2, 1, 3, 1, 3])]
    board, moves = [0] * 9, []
    for turn in range(9):
        player = players[turn % 2]
        move = player.choose(board)
        if board[move]:
            raise RuntimeError("Illegal move")
        board[move] = player.mark
        moves.append({"square": move + 1, "board": board.copy()})
        print("Turn", turn + 1, player.device, "square", move + 1)
        cells = [{1: "X", -1: "O", 0: "."}[v] for v in board]
        print("\n".join(" ".join(cells[i:i + 3]) for i in (0, 3, 6)))
        if any(all(board[i] == player.mark for i in line) for line in LINES):
            result = ("X" if player.mark == 1 else "O") + " wins"
            break
    else:
        result = "Draw"
    print(result)
    Path(__file__).with_name("match.json").write_text(json.dumps({
        "devices": [p.device for p in players], "gpu": torch.cuda.get_device_name(0),
        "moves": moves, "result": result}, indent=2))


if __name__ == "__main__":
    play()
