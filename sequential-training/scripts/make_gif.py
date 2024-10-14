"""Compose labelled multi-panel frames from rendered sequences and encode a GIF with ffmpeg.

usage: python scripts/make_gif.py <out.gif> <panel_w> <cols> <fps> <colors> dir:label [dir:label ...]
"""
import sys, os, subprocess, shutil, tempfile
from PIL import Image, ImageDraw, ImageFont

out, pw, cols, fps, ncol = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
panels = [p.rsplit(":", 1) for p in sys.argv[6:]]
try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", max(11, pw // 22))
except OSError:                                   # non-Windows: fall back to Pillow's built-in font
    font = ImageFont.load_default(max(11, pw // 22))
GAP = 4
names = sorted(os.listdir(panels[0][0]))
tmp = tempfile.mkdtemp(prefix="gif_")
for fi, n in enumerate(names):
    tiles = []
    for d, label in panels:
        im = Image.open(os.path.join(d, n)).convert("RGB")
        ph = round(pw * im.height / im.width)
        im = im.resize((pw, ph), Image.LANCZOS)
        if label:
            dr = ImageDraw.Draw(im, "RGBA")
            tw = dr.textlength(label, font=font); th = font.size
            dr.rounded_rectangle((6, 6, 6 + tw + 12, 6 + th + 8), 5, fill=(0, 0, 0, 150))
            dr.text((12, 8), label, font=font, fill=(255, 255, 255, 255))
        tiles.append(im)
    ph = tiles[0].height
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * pw + (cols - 1) * GAP, rows * ph + (rows - 1) * GAP), (13, 17, 23))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (pw + GAP), (i // cols) * (ph + GAP)))
    sheet.save(os.path.join(tmp, f"{fi:03d}.png"))
flt = f"split[a][b];[a]palettegen=max_colors={ncol}:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", os.path.join(tmp, "%03d.png"),
                "-filter_complex", flt, "-loop", "0", out], check=True)
shutil.rmtree(tmp)
print(out, f"{os.path.getsize(out)/1e6:.2f} MB", sheet.size, len(names), "frames")
