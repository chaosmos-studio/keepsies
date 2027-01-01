"""Draw the specimen pictures from the built fonts."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "specimens"
PAPER, INK, MUTED, LINE = (255, 240, 220), (53, 32, 74), (125, 95, 114), (232, 210, 186)
NIGHT, CREAM = (38, 26, 58), (255, 236, 212)
CORAL, GOLD, TEAL, PLUM = (232, 84, 76), (244, 170, 48), (32, 150, 148), (122, 78, 190)
MARBLES = (CORAL, GOLD, TEAL, PLUM)


def font(name, size):
    return ImageFont.truetype(ROOT / "fonts" / "ttf" / f"Keepsies{name}-Regular.ttf", size, layout_engine=ImageFont.Layout.RAQM)


def fitted(name, text, size, width):
    while font(name, size).getlength(text) > width:
        size -= 1
    return font(name, size)


def marble(canvas, x, y, r, colour):
    """A glass marble: a swirl, a dark rim and one window of light."""
    size = 2 * r + 2
    v, u = (np.mgrid[0:size, 0:size] - r) / r
    d = np.hypot(u, v)
    turn = np.arctan2(v, u) + d * 2.4
    swirl = np.clip(np.sin(turn * 2) * 2.2, 0, 1) * np.clip(1.15 - d, 0, 1)
    base = np.array(colour, float)
    shade = base * (1.10 - 0.42 * d[..., None] ** 2.6)
    shade = shade + (np.array(CREAM) - shade) * (swirl * 0.72)[..., None]
    light = np.clip(1 - np.hypot(u + 0.36, v + 0.42) / 0.24, 0, 1) ** 0.6
    shade = shade + (255 - shade) * (light * 0.9)[..., None]
    alpha = np.clip((1 - d) * r, 0, 1) * 255
    ball = Image.fromarray(np.dstack([np.clip(shade, 0, 255), alpha]).astype(np.uint8), "RGBA")
    canvas.paste(ball, (round(x - r), round(y - r)), ball)


def centred(draw, y, text, face, colour, width):
    draw.text(((width - face.getlength(text)) / 2, y), text, font=face, fill=colour)


def wordmark():
    canvas = Image.new("RGB", (1400, 420), PAPER)
    draw = ImageDraw.Draw(canvas)
    centred(draw, 42, "Keepsies", fitted("Display", "Keepsies", 320, 1120), INK, canvas.width)
    for x, y, r, colour in ((92, 312, 44, CORAL), (1306, 318, 38, TEAL), (1240, 92, 26, GOLD), (62, 120, 22, PLUM)):
        marble(canvas, x, y, r, colour)
    canvas.save(OUTPUT / "wordmark.png", optimize=True)


def preview():
    canvas = Image.new("RGB", (1400, 1120), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((80, 48), "Keepsies Display", font=font("Text", 30), fill=MUTED)
    for y, line, colour in ((84, "Every marble", INK), (232, "finds its way", CORAL), (380, "home 2520", INK)):
        draw.text((76, y), line, font=font("Display", 150), fill=colour)
    for index, colour in enumerate(MARBLES):
        marble(canvas, 1020 + index * 82, 492, 34, colour)
    draw.line((80, 610, 1320, 610), fill=LINE, width=3)
    draw.text((80, 640), "Keepsies Text", font=font("Text", 30), fill=MUTED)
    lines = ("In keepsies, you keep every marble you win.", "Shoot from outside the ring, and mind your taw.", "The quick brown fox jumps over the lazy dog.")
    for index, line in enumerate(lines):
        draw.text((78, 690 + index * 84), line, font=font("Text", 56), fill=INK)
    draw.text((80, 980), "Small words stay open and easy to read on a phone. 3:07  ₹199  13 of 20 solved", font=font("Text", 31), fill=INK)
    draw.text((80, 1034), "ABCDEFGHIJKLMNOPQRSTUVWXYZ  abcdefghijklmnopqrstuvwxyz  0123456789", font=font("Text", 31), fill=MUTED)
    canvas.save(OUTPUT / "preview.png", optimize=True)


def phone(dark):
    paper, ink, title, quiet = (NIGHT, CREAM, GOLD, (176, 154, 190)) if dark else (PAPER, INK, CORAL, MUTED)
    canvas = Image.new("RGB", (780, 1688), paper)
    draw = ImageDraw.Draw(canvas)
    centred(draw, 130, "Keepsies", fitted("Display", "Keepsies", 180, 660), title, 780)
    centred(draw, 350, "Win a marble, keep a marble.", font("Text", 44), ink, 780)
    for index, colour in enumerate(MARBLES):
        marble(canvas, 228 + index * 108, 510, 42, colour)
    for index, word in enumerate(("Play", "Levels", "Settings")):
        top = 640 + index * 172
        draw.rounded_rectangle((70, top, 710, top + 136), radius=46, fill=CORAL if index == 0 else None, outline=None if index == 0 else quiet, width=4)
        centred(draw, top + 24, word, font("Display", 68), (255, 246, 232) if index == 0 else ink, 780)
    for index, line in enumerate(("A marble rolls until it hits", "something. Tilt with care.", "Café, niño, łódź, tiếng Việt")):
        draw.text((72, 1214 + index * 62), line, font=font("Text", 44), fill=ink)
    draw.text((72, 1450), "Il1 O0 · 9 / 2520 · 3:07 · ₹199", font=font("Text", 36), fill=quiet)
    draw.text((72, 1520), "Chapter 2, 13 of 20 solved", font=font("Text", 28), fill=quiet)
    canvas.save(OUTPUT / f"phone-{'night' if dark else 'paper'}.png", optimize=True)


def glyphs(name):
    rows = ("ABCDEFGHIJKLM", "NOPQRSTUVWXYZ", "abcdefghijklm", "nopqrstuvwxyz", "0123456789!?&", "$€£¥₹₩₫₱₺₿%#@",
            "ÀÉÎÕÜÅÆŒØÞĐŁẞ", "ąçěğķńőşțůýžß", "ẤẰỂỖỢỮỴắặệổựỹ", "½¾⅔±×÷≈≠≤≥∞√π", "←↑→↓↗↔★♥✓●◆▲■")
    canvas = Image.new("RGB", (1600, 1480), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((72, 26), f"Keepsies {name}", font=font("Display", 44), fill=CORAL)
    for row_index, row in enumerate(rows):
        for column, char in enumerate(row):
            left, top = 68 + column * 113, 104 + row_index * 122
            draw.rounded_rectangle((left, top, left + 103, top + 112), radius=18, outline=LINE, width=3)
            face = font(name, 66)
            draw.text((left + 52 - face.getlength(char) / 2, top + 14), char, font=face, fill=INK)
    canvas.save(OUTPUT / f"glyphs-{name.lower()}.png", optimize=True)


def languages():
    rows = (("English", "You win, you keep"), ("Français", "Où est ma bille préférée ?"), ("Deutsch", "Große Kugeln rollen weiß"),
            ("Español", "¿Jugamos a las canicas, niño?"), ("Polski", "Źdźbło, łódź, gęś i mąż"), ("Čeština", "Příliš žluťoučký kůň"),
            ("Magyar", "Árvíztűrő tükörfúrógép"), ("Türkçe", "Işığı gören çocuk güldü"), ("Română", "Știință și țară"),
            ("Íslenska", "Það er æði, bróðir"), ("Tiếng Việt", "Trẻ con chơi bắn bi giữa ngõ"))
    canvas = Image.new("RGB", (1400, 60 + len(rows) * 104), PAPER)
    draw = ImageDraw.Draw(canvas)
    for index, (language, line) in enumerate(rows):
        y = 34 + index * 104
        draw.text((72, y + 32), language, font=font("Text", 32), fill=MUTED)
        draw.text((300, y), line, font=fitted("Display", line, 68, 1030), fill=CORAL if index % 2 else INK)
    canvas.save(OUTPUT / "languages.png", optimize=True)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    wordmark()
    preview()
    phone(False)
    phone(True)
    glyphs("Display")
    glyphs("Text")
    languages()
