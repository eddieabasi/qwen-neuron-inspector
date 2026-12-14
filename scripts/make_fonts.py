"""Instantiate static font faces for the carousel (all SIL Open Font License).

Variable fonts are read from a local file when one is already on the machine,
and otherwise downloaded from github.com/google/fonts:

  https://raw.githubusercontent.com/google/fonts/main/ofl/<family>/<file>

Local paths this script still checks first:

  Inter              /usr/share/fonts/truetype/sand-box/google/Inter/Inter-VariableFont_opsz,wght.ttf
  JetBrains Mono     /usr/share/fonts/truetype/sand-box/google/JetBrains Mono/JetBrainsMono-VariableFont_wght.ttf
  Playpen Sans       /usr/share/fonts/truetype/sand-box/google/Playpen Sans/PlaypenSans-VariableFont_wght.ttf
  Google Sans Flex   <parent-of-repo>/font-sources/GSF-upstream.ttf

Instancing is unchanged: Inter at opsz 14; Google Sans Flex at opsz 18 and
wdth 100; weights Regular 400, Medium 500, SemiBold 600, Bold 700 (Playpen
Sans is SemiBold and Bold only; JetBrains Mono has no SemiBold).

Running this script overwrites the static faces in scripts/fonts/. The
committed .ttf files are the ones the carousel was built with.
"""
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

RAW = "https://raw.githubusercontent.com/google/fonts/main/ofl"
SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR / "fonts"
CACHE = SCRIPT_DIR / ".font-cache"
LOCAL_GOOGLE = Path("/usr/share/fonts/truetype/sand-box/google")
# Historical location used before the GitHub fallback: one directory above the repo.
GSF_LOCAL = Path(__file__).resolve().parents[2] / "font-sources" / "GSF-upstream.ttf"

OUT.mkdir(exist_ok=True)


def resolve_variable_font(local_candidates: list[Path], family: str, filename: str) -> Path:
    """Return a local variable font, downloading the OFL upstream if needed."""
    for candidate in local_candidates:
        if candidate.is_file():
            return candidate
    CACHE.mkdir(exist_ok=True)
    dest = CACHE / filename
    if not dest.is_file() or dest.stat().st_size == 0:
        url = f"{RAW}/{family}/{quote(filename)}"
        print(f"downloading {url}")
        urlretrieve(url, dest)
    return dest


jobs = [
    (
        resolve_variable_font(
            [LOCAL_GOOGLE / "Inter/Inter-VariableFont_opsz,wght.ttf"],
            "inter",
            "Inter[opsz,wght].ttf",
        ),
        "Inter",
        {"Regular": 400, "Medium": 500, "SemiBold": 600, "Bold": 700},
        {"opsz": 14},
    ),
    (
        resolve_variable_font(
            [LOCAL_GOOGLE / "JetBrains Mono/JetBrainsMono-VariableFont_wght.ttf"],
            "jetbrainsmono",
            "JetBrainsMono[wght].ttf",
        ),
        "JetBrainsMono",
        {"Regular": 400, "Medium": 500, "Bold": 700},
        {},
    ),
    (
        resolve_variable_font(
            [LOCAL_GOOGLE / "Playpen Sans/PlaypenSans-VariableFont_wght.ttf"],
            "playpensans",
            "PlaypenSans[wght].ttf",
        ),
        "PlaypenSans",
        {"SemiBold": 600, "Bold": 700},
        {},
    ),
    (
        resolve_variable_font(
            [GSF_LOCAL],
            "googlesansflex",
            "GoogleSansFlex[ROND,opsz,slnt,wdth,wght].ttf",
        ),
        "GoogleSansFlex",
        {"Regular": 400, "Medium": 500, "SemiBold": 600, "Bold": 700},
        {"opsz": 18, "wdth": 100},
    ),
]
for src, fam, weights, extra in jobs:
    for style, w in weights.items():
        inst = instantiateVariableFont(TTFont(src), {"wght": w, **extra}, updateFontNames=False)
        for rec in inst["name"].names:
            if rec.nameID in (1, 16):
                rec.string = fam
            elif rec.nameID in (2, 17):
                rec.string = style
            elif rec.nameID == 4:
                rec.string = f"{fam} {style}"
            elif rec.nameID == 6:
                rec.string = f"{fam}-{style}"
        inst.save(OUT / f"{fam}-{style}.ttf")
        print(OUT / f"{fam}-{style}.ttf")
