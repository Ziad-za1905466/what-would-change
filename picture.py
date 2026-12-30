"""Draws the picture in the README (what_would_change.svg)."""
import numpy as np
from digits import X_test, draw, encode, judge, network
from compare import pixels
from evolve import evolve

start = draw(encode(X_test[426]))[0]                 # a 4
target = np.argsort(network.predict_proba(start[None])[0])[-2]
panels = {"Start": start,
          "Pixels changed directly": evolve(start[None], pixels, start, target),
          "12 numbers changed": evolve(encode(start), draw, start, target)}

BOX, STEP, TOP = 24, 230, 44                         # size of one pixel, distance between panels, space for the titles
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 290" width="680" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle">',
       '<rect width="680" height="290" fill="#fff"/>']
for i, (title, picture) in enumerate(panels.items()):
    left, middle = 14 + i * STEP, 14 + i * STEP + 4 * BOX
    says, thinks = network.predict(picture[None])[0], judge.predict(picture[None])[0]
    colour = "#5f6b7a" if title == "Start" else "#1b7a4b" if says == thinks else "#b3372b"
    out.append(f'<text x="{middle}" y="28" font-size="16" font-weight="600" fill="#1f2933">{title}</text>')
    for n, value in enumerate(picture):
        if value > 0.01:
            grey = f"#{round(255 * (1 - value)):02x}" + f"{round(255 * (1 - value)):02x}" * 2
            out.append(f'<rect x="{left + n % 8 * BOX}" y="{TOP + n // 8 * BOX}" width="{BOX}" height="{BOX}" fill="{grey}"/>')
    out.append(f'<rect x="{left}" y="{TOP}" width="{8 * BOX}" height="{8 * BOX}" fill="none" stroke="#c9d1da"/>')
    out.append(f'<text x="{middle}" y="{TOP + 8 * BOX + 28}" font-size="15" fill="{colour}">network: {says} &#160; judge: {thinks}</text>')
with open("what_would_change.svg", "w") as f:
    f.write("\n".join(out + ["</svg>"]) + "\n")
