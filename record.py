import json
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from imageio_ffmpeg import get_ffmpeg_exe

root = Path(__file__).resolve().parent
work = root / "render"
work.mkdir(exist_ok=True)
match = json.loads((root / "match.json").read_text())
scenes = [
    ("Two CUDA players", ["X prefers the center", "O prefers corners", "One referee owns the board"], "Two CUDA players compete at tic tac toe. X prefers the center and O prefers corners. Three marks in a line win. A full board without a line is a draw."),
    ("Passing the turn", ["Board: 9 integers", "X = +1     O = -1     Empty = 0", "Referee validates and applies one move"], "The host sends the current nine cells to the active player. On two GPUs, X uses device zero and O uses device one. This recorded match uses two competitors sharing one RTX forty sixty laptop GPU. Only the referee changes the board, so the players cannot overwrite each other's moves."),
    ("Choosing a square", ["mine = state.repeat(9, 1)", "mine.fill_diagonal_(self.mark)", "score = 100 * win + 10 * block + self.bonus", "mask occupied squares, then argmax"], "Each GPU player evaluates nine candidate boards together. In candidate row i, it places a mark in square i. It checks all eight winning lines. A second batch tries the opponent's mark to detect threats. A win earns one hundred points, a block ten, and the positional bonus at most three. Occupied squares are masked. Arg max returns the first highest scoring legal square."),
]
notes = [
    "X opens in the center, square five.",
    "O takes the first available corner, square one.",
    "X takes square three. The diagonal through the center now threatens square seven.",
    "O takes square seven to block. O now threatens the left column.",
    "X must take square four to block that column. X now threatens the middle row.",
    "O blocks at square six. Both players have answered an immediate threat.",
    "X takes the remaining corner, square nine.",
    "O takes square two. The first legal edge wins the tie.",
    "X takes the last square, eight. The referee finds no three in a row. The match ends in a draw."
]
for i, move in enumerate(match["moves"]):
    scenes.append((f"Turn {i+1}  /  {'XO'[i%2]} plays {move['square']}", move, notes[i]))
scenes.append(("What the match shows", ["Nine legal moves", "Final result: draw", "One-ply scoring can miss forks"], "The displayed board came from the recorded moves. This heuristic recognizes immediate wins and blocks but does not search for forks. Minimax would look ahead through later turns. For a board this small the purpose of CUDA is to demonstrate device coordination."))
font = lambda n: ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", n)
for i,(title,body,voice) in enumerate(scenes):
    img = Image.new("RGB",(1280,720),"#10232c")
    d = ImageDraw.Draw(img)
    d.text((64,45),"COMPETING GPUs   /   TIC-TAC-TOE", font=font(25),fill="#80dacf")
    d.text((64,100),title,font=font(52),fill="white")
    if isinstance(body, list):
        for j,line in enumerate(body):
            d.text((70,250+82*j),line,font=font(38),fill="#d4e5e7")
    else:
        for pos,val in enumerate(body["board"]):
            x,y=74+132*(pos%3),212+132*(pos//3)
            d.rounded_rectangle((x,y,x+122,y+122),10,fill="#284454",outline="#ffd078" if pos+1==body["square"] else "#47616b",width=4)
            d.text((x+61,y+59),{1:"X",-1:"O",0:str(pos+1)}[val],anchor="mm",font=font(68 if val else 25),fill={1:"#83ddd2",-1:"#ffd078",0:"#a8b8bb"}[val])
        import textwrap
        d.multiline_text((550,280),"\n".join(textwrap.wrap(voice,31)),font=font(35),fill="white",spacing=12)
    d.text((65,655),"CUDA match walkthrough   /   Reference demonstration",font=font(23),fill="#adbbbe")
    img.save(work/f"{i}.png")
    (work/f"{i}.txt").write_text(voice)
ps = """$v=New-Object -ComObject SAPI.SpVoice
Get-ChildItem render/*.txt | ForEach-Object {
$s=New-Object -ComObject SAPI.SpFileStream
$s.Open([IO.Path]::ChangeExtension($_.FullName,'wav'),3)
$v.AudioOutputStream=$s
[void]$v.Speak([IO.File]::ReadAllText($_.FullName))
$s.Close()
}"""
subprocess.run(["powershell","-NoProfile","-Command",ps],cwd=root,check=True)
ff = get_ffmpeg_exe()
for i in range(len(scenes)):
    with wave.open(str(work/f"{i}.wav")) as w:
        duration=w.getnframes()/w.getframerate()+0.4
    subprocess.run([ff,"-loglevel","error","-y","-loop","1","-framerate","10","-i",str(work/f"{i}.png"),"-i",str(work/f"{i}.wav"),"-af","apad","-t",str(duration),"-c:v","libx264","-tune","stillimage","-pix_fmt","yuv420p","-c:a","aac",str(work/f"{i}.mp4")],check=True)
(work/"list.txt").write_text("".join(f"file '{i}.mp4'\n" for i in range(len(scenes))))
subprocess.run([ff,"-loglevel","error","-y","-f","concat","-safe","0","-i",str(work/"list.txt"),"-c","copy","-movflags","+faststart",str(root/"gpu-tic-tac-toe.mp4")],check=True)
