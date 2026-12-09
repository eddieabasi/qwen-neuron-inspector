"""Instantiate static font faces for the carousel (all SIL Open Font License).

Sources of the variable fonts:
  Playpen Sans      /usr/share/fonts/truetype/sand-box/google/Playpen Sans/PlaypenSans-VariableFont_wght.ttf
                    (same version 2.000 as github.com/google/fonts ofl/playpensans)
  Google Sans Flex  github.com/google/fonts ofl/googlesansflex/GoogleSansFlex[ROND,opsz,slnt,wdth,wght].ttf
                    (copied to ../font-sources/GSF-upstream.ttf; it is not in the local google font set)
  Inter / JetBrains Mono  local google font set (kept for reference / code)
"""
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

G = Path("/usr/share/fonts/truetype/sand-box/google")
OUT = Path(__file__).resolve().parent / "fonts"
OUT.mkdir(exist_ok=True)
jobs = [
    (G / "Inter/Inter-VariableFont_opsz,wght.ttf", "Inter", {"Regular": 400, "Medium": 500, "SemiBold": 600, "Bold": 700}, {"opsz": 14}),
    (G / "JetBrains Mono/JetBrainsMono-VariableFont_wght.ttf", "JetBrainsMono", {"Regular": 400, "Medium": 500, "Bold": 700}, {}),
    (G / "Playpen Sans/PlaypenSans-VariableFont_wght.ttf", "PlaypenSans", {"SemiBold": 600, "Bold": 700}, {}),
    (Path(__file__).resolve().parents[2] / "font-sources" / "GSF-upstream.ttf", "GoogleSansFlex",
     {"Regular": 400, "Medium": 500, "SemiBold": 600, "Bold": 700}, {"opsz": 18, "wdth": 100}),
]
for src, fam, weights, extra in jobs:
    for style, w in weights.items():
        inst = instantiateVariableFont(TTFont(src), {"wght": w, **extra}, updateFontNames=False)
        for rec in inst["name"].names:
            if rec.nameID in (1, 16): rec.string = fam
            elif rec.nameID in (2, 17): rec.string = style
            elif rec.nameID == 4: rec.string = f"{fam} {style}"
            elif rec.nameID == 6: rec.string = f"{fam}-{style}"
        inst.save(OUT / f"{fam}-{style}.ttf")
        print(OUT / f"{fam}-{style}.ttf")
