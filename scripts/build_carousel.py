"""Render the 6-page LinkedIn carousel PDF.

The committed artifact is ``qwen_neuron_linkedin_carousel.pdf`` in the repo
root. Regenerate it with::

    pip install reportlab
    python scripts/build_carousel.py

Pages are 1080 by 1350 points, the portrait size LinkedIn document posts
use as a swipeable carousel. Background ``#121212``, accent ``#f97316``.

``MEASURED`` is optional. When it is filled from a real forward pass, page 5
prints that checkpoint's next-token probability instead of leaving the
France prompt as an exercise only. Do not invent those numbers.
"""

from __future__ import annotations

import math
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, Color

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "qwen_neuron_linkedin_carousel.pdf"

W, H = 1080, 1350
MARGIN = 72
CONTENT_W = W - 2 * MARGIN
CONTENT_BOTTOM = 1244  # keep clear of the footer rule

BG = HexColor("#121212")
CARD = HexColor("#1c1c1c")
INSET = HexColor("#161616")
LINE = HexColor("#2a2a2a")
ORANGE = HexColor("#f97316")
WHITE = HexColor("#f5f5f5")
BODY = HexColor("#c8c8c8")
MUTED = HexColor("#a3a3a3")
DIM = HexColor("#737373")
INK = HexColor("#121212")

# Measured with this app's settings: prepend_bos=False, score = max hook_post
# over positions, Qwen/Qwen2.5-0.5B in float16. Not a feature label.
MEASURED: dict | None = {
    "top_token": " Paris",
    "top_probability": 0.3145,
    "lines": [
        "Next token  Paris   ·   31.45% probability",
        "Layer 20 neuron 93 peaks at 10.06 on “is”.",
        "Layer 14 neuron 3802 peaks at 3.16 on “France”.",
    ],
}


def _first_font(*paths: str) -> str:
    for path in paths:
        if Path(path).is_file():
            return path
    raise FileNotFoundError("None of these fonts exist: " + ", ".join(paths))


def register_fonts() -> None:
    faces = {
        "Inter": _first_font(
            "/usr/share/fonts/truetype/macos/Inter-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ),
        "Inter-Medium": _first_font(
            "/usr/share/fonts/truetype/macos/Inter-Medium.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ),
        "Inter-Semibold": _first_font(
            "/usr/share/fonts/truetype/macos/Inter-SemiBold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ),
        "Inter-Bold": _first_font(
            "/usr/share/fonts/truetype/macos/Inter-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ),
        "Mono": _first_font(
            "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ),
        "Mono-Medium": _first_font(
            "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        ),
    }
    for name, path in faces.items():
        pdfmetrics.registerFont(TTFont(name, path))


def wrap(text: str, font: str, size: float, width: float) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = current + " " + word
        if pdfmetrics.stringWidth(trial, font, size) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def draw_star(c: canvas.Canvas, cx: float, cy: float, radius: float) -> None:
    points: list[tuple[float, float]] = []
    for index in range(10):
        angle = -math.pi / 2 + index * math.pi / 5
        arm = radius if index % 2 == 0 else radius * 0.40
        points.append((cx + arm * math.cos(angle), cy + arm * math.sin(angle)))
    path = c.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    path.close()
    c.setFillColor(ORANGE)
    c.drawPath(path, fill=1, stroke=0)


class Page:
    """Top-down layout. ``y`` is the distance from the top of the page."""

    def __init__(self, pdf: canvas.Canvas, number: int, total: int = 6):
        self.c = pdf
        self.number = number
        self.total = total
        self.y = 112
        self._chrome()

    def _chrome(self) -> None:
        c = self.c
        c.setFillColor(BG)
        c.rect(0, 0, W, H, fill=1, stroke=0)
        star_cy = H - 48
        draw_star(c, 86, star_cy, 8)
        c.setFillColor(ORANGE)
        c.setFont("Inter-Semibold", 15)
        c.drawString(104, star_cy - 5, "Mech Interp")
        left = 104 + pdfmetrics.stringWidth("Mech Interp", "Inter-Semibold", 15)
        c.setFillColor(WHITE)
        c.setFont("Inter", 15)
        c.drawString(left, star_cy - 5, "   ·   Qwen Neuron Inspector")
        label = f"{self.number:02d}"
        c.setFillColor(ORANGE)
        c.setFont("Inter-Semibold", 15)
        label_w = pdfmetrics.stringWidth(label, "Inter-Semibold", 15)
        c.drawString(W - MARGIN - label_w, star_cy - 5, label)
        dim = f"  /  {self.total:02d}"
        c.setStrokeColor(LINE)
        c.setLineWidth(1)
        c.line(MARGIN, H - 84, W - MARGIN, H - 84)
        c.line(MARGIN, 78, W - MARGIN, 78)
        c.setFillColor(MUTED)
        c.setFont("Inter", 13)
        c.drawString(MARGIN, 46, "@realeddiebee   ·   eddieotudor.com")

    def gap(self, amount: float) -> None:
        self.y += amount

    def text(self, value: str, font: str, size: float, color: Color, x: float | None = None) -> None:
        self.c.setFillColor(color)
        self.c.setFont(font, size)
        self.c.drawString(MARGIN if x is None else x, H - self.y - size, value)
        self.y += size

    def tracked(self, value: str, font: str, size: float, color: Color, tracking: float) -> None:
        baseline = H - self.y - size
        text = self.c.beginText(MARGIN, baseline)
        text.setFont(font, size)
        text.setFillColor(color)
        text.setCharSpace(tracking)
        text.textOut(value)
        self.c.drawText(text)
        # Tc stays in the page's text state. Later drawString calls do not
        # reset it, and stringWidth ignores it, so wrapped lines overflow.
        reset = self.c.beginText(0, 0)
        reset.setCharSpace(0)
        reset.textOut("")
        self.c.drawText(reset)
        self.y += size

    def paragraph(
        self,
        value: str,
        font: str,
        size: float,
        color: Color,
        width: float | None = None,
        leading: float | None = None,
        x: float | None = None,
    ) -> None:
        width = CONTENT_W if width is None else width
        leading = size * 1.4 if leading is None else leading
        left = MARGIN if x is None else x
        for line in wrap(value, font, size, width):
            self.c.setFillColor(color)
            self.c.setFont(font, size)
            self.c.drawString(left, H - self.y - size, line)
            self.y += leading

    def rule(self, width: float = 96, thickness: float = 5) -> None:
        self.c.setFillColor(ORANGE)
        self.c.rect(MARGIN, H - self.y - thickness, width, thickness, fill=1, stroke=0)
        self.y += thickness

    def round_rect(
        self,
        top: float,
        height: float,
        fill: Color,
        radius: float = 16,
        left: float = MARGIN,
        width: float = CONTENT_W,
        stroke: Color | None = LINE,
    ) -> None:
        self.c.setFillColor(fill)
        if stroke is None:
            self.c.setStrokeColor(fill)
        else:
            self.c.setStrokeColor(stroke)
        self.c.setLineWidth(1)
        self.c.roundRect(left, H - top - height, width, height, radius, stroke=1, fill=1)

    def ensure_room(self, height: float) -> None:
        if self.y + height > CONTENT_BOTTOM:
            raise RuntimeError(
                f"Page {self.number} overflow: cursor {self.y:.0f} + {height:.0f} "
                f"exceeds {CONTENT_BOTTOM}"
            )

    def finish(self) -> None:
        if self.y > CONTENT_BOTTOM:
            raise RuntimeError(f"Page {self.number} overflowed to y={self.y:.0f}")


def _stat_card(page: Page, left: float, top: float, width: float, height: float, number: str, label: str) -> None:
    page.round_rect(top, height, CARD, left=left, width=width)
    c = page.c
    c.setFillColor(ORANGE)
    c.setFont("Inter-Bold", 36)
    c.drawString(left + 24, H - top - 62, number)
    c.setFillColor(MUTED)
    c.setFont("Inter-Medium", 14)
    c.drawString(left + 24, H - top - height + 32, label)


def page_cover(pdf: canvas.Canvas) -> None:
    page = Page(pdf, 1)
    page.gap(48)
    page.tracked("MECHANISTIC INTERPRETABILITY", "Inter-Semibold", 13, ORANGE, 1.8)
    page.gap(28)
    for line in ("Qwen", "Neuron", "Inspector"):
        page.text(line, "Inter-Bold", 84, WHITE)
        page.gap(6)
    page.gap(18)
    page.rule(112, 6)
    page.gap(28)
    page.paragraph(
        "Which MLP neurons fire when a 0.5B model predicts the next token. One prompt. One forward pass. A free CPU.",
        "Inter",
        22,
        BODY,
        width=780,
        leading=32,
    )
    page.gap(28)
    page.text("TransformerLens   ·   ARENA Chapter 1   ·   LearnMechInterp", "Inter", 14, DIM)
    stats_top = 900
    card_h = 168
    gap = 16
    card_w = (CONTENT_W - 2 * gap) / 3
    stats = (("24", "Layers"), ("4,864", "MLP neurons"), ("float16", "CPU load"))
    for index, (number, label) in enumerate(stats):
        _stat_card(page, MARGIN + index * (card_w + gap), stats_top, card_w, card_h, number, label)
    page.y = stats_top + card_h
    page.finish()


def _numbered_block(page: Page, index: str, title: str, body: str) -> None:
    page.ensure_room(168)
    top = page.y
    height = 156
    page.round_rect(top, height, CARD)
    c = page.c
    c.setFillColor(ORANGE)
    c.setFont("Inter-Bold", 22)
    c.drawString(MARGIN + 28, H - top - 42, index)
    c.setFillColor(WHITE)
    c.setFont("Inter-Semibold", 20)
    c.drawString(MARGIN + 92, H - top - 42, title)
    text_top = top + 64
    saved = page.y
    page.y = text_top
    page.paragraph(body, "Inter", 16, BODY, width=CONTENT_W - 150, leading=23, x=MARGIN + 92)
    page.y = saved + height + 14


def page_why(pdf: canvas.Canvas) -> None:
    page = Page(pdf, 2)
    page.gap(18)
    page.tracked("WHY", "Inter-Semibold", 13, ORANGE, 1.8)
    page.gap(16)
    page.text("The activation is the measurement.", "Inter-Bold", 36, WHITE)
    page.gap(14)
    page.paragraph(
        "Weights are a hypothesis. hook_post is the reading you can check on this prompt.",
        "Inter",
        18,
        MUTED,
        leading=26,
    )
    page.gap(22)
    _numbered_block(
        page,
        "01",
        "A coordinate, not a story",
        "A neuron here is one axis of the MLP. On a token it is quiet, or it spikes. You can plot a spike. You cannot plot a vague impression of the weights.",
    )
    _numbered_block(
        page,
        "02",
        "hook_post is that axis",
        "blocks.{layer}.mlp.hook_post is the vector after SwiGLU and before the down-projection. On Qwen2.5-0.5B it has shape [position, 4864].",
    )
    _numbered_block(
        page,
        "03",
        "Practice where it fits",
        "ARENA Chapter 1 teaches the hook. LearnMechInterp is where you go when one spike is not yet a feature. A 0.5B model is small enough to run while you learn the difference.",
    )
    page.ensure_room(132)
    top = page.y
    page.round_rect(top, 118, CARD)
    c = page.c
    c.setFillColor(ORANGE)
    c.roundRect(MARGIN + 10, H - top - 102, 4, 86, 2, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont("Inter-Semibold", 18)
    c.drawString(MARGIN + 28, H - top - 46, "Logits tell you what was said.")
    c.setFillColor(BODY)
    c.setFont("Inter", 16)
    c.drawString(MARGIN + 28, H - top - 78, "Neurons tell you which coordinates moved when it was said.")
    page.y = top + 118
    page.finish()


def _quad(page: Page, cards: list[tuple[str, str, str]]) -> None:
    gap = 16
    card_w = (CONTENT_W - gap) / 2
    card_h = 214
    top0 = page.y
    for index, (kicker, title, body) in enumerate(cards):
        column = index % 2
        row = index // 2
        left = MARGIN + column * (card_w + gap)
        top = top0 + row * (card_h + gap)
        page.round_rect(top, card_h, CARD, left=left, width=card_w)
        c = page.c
        c.setFillColor(ORANGE)
        c.setFont("Inter-Semibold", 13)
        c.drawString(left + 24, H - top - 36, kicker)
        c.setFillColor(WHITE)
        c.setFont("Inter-Semibold", 22)
        c.drawString(left + 24, H - top - 72, title)
        saved = page.y
        page.y = top + 92
        page.paragraph(body, "Inter", 15, BODY, width=card_w - 56, leading=22, x=left + 28)
        page.y = saved
    page.y = top0 + 2 * card_h + gap


def page_what(pdf: canvas.Canvas) -> None:
    page = Page(pdf, 3)
    page.gap(18)
    page.tracked("OUTPUTS", "Inter-Semibold", 13, ORANGE, 1.8)
    page.gap(16)
    page.text("Four things. One forward pass.", "Inter-Bold", 36, WHITE)
    page.gap(26)
    _quad(
        page,
        [
            (
                "01  ·  PREDICTION",
                "Next token",
                "Argmax at the last position, plus the top five tokens and their probabilities. The checkpoint is the base model, so this is a completion, not a chat reply.",
            ),
            (
                "02  ·  TABLE",
                "Top-k per layer",
                "Every layer. Neurons ranked by peak hook_post across the prompt. Each row names the token where that peak landed, and the mean so a one-token spike is visible.",
            ),
            (
                "03  ·  HEATMAP",
                "Top 20, one layer",
                "Rows are neurons. Columns are tokens, in order, with no BOS inserted. Orange is a positive activation. Blue is negative. The scale is centered at zero.",
            ),
            (
                "04  ·  SCOPE",
                "Only hook_post",
                "Attention patterns and residual streams stay out of the cache. That is what keeps the run inside a free CPU, and what keeps the plot about neurons.",
            ),
        ],
    )
    page.gap(22)
    page.paragraph(
        "Nothing on this page is a circuit diagram. It is the measurement ARENA Chapter 1 asks you to make before the diagram.",
        "Inter",
        16,
        MUTED,
        leading=24,
    )
    page.finish()


def _step_card(page: Page, index: str, title: str, lines: list[str], prose: str) -> None:
    prose_width = CONTENT_W - 80
    prose_lines = wrap(prose, "Inter", 14, prose_width)
    inset_h = 26 + 18 * len(lines)
    height = 54 + inset_h + 14 + 20 * max(1, len(prose_lines)) + 18
    page.ensure_room(height + 12)
    top = page.y
    page.round_rect(top, height, CARD)
    c = page.c
    c.setFillColor(ORANGE)
    c.setFont("Inter-Bold", 18)
    c.drawString(MARGIN + 24, H - top - 36, index)
    c.setFillColor(WHITE)
    c.setFont("Inter-Semibold", 18)
    c.drawString(MARGIN + 72, H - top - 36, title)
    inset_top = top + 54
    page.round_rect(inset_top, inset_h, INSET, radius=10, left=MARGIN + 24, width=CONTENT_W - 48, stroke=None)
    c.setFillColor(HexColor("#e7e5e4"))
    c.setFont("Mono", 13)
    for offset, line in enumerate(lines):
        c.drawString(MARGIN + 40, H - inset_top - 28 - offset * 18, line)
    saved = page.y
    page.y = inset_top + inset_h + 16
    page.paragraph(prose, "Inter", 14, MUTED, width=prose_width, leading=20, x=MARGIN + 36)
    page.y = saved + height + 12


def page_how(pdf: canvas.Canvas) -> None:
    page = Page(pdf, 4)
    page.gap(12)
    page.tracked("METHOD", "Inter-Semibold", 13, ORANGE, 1.8)
    page.gap(12)
    page.text("From prompt to plot.", "Inter-Bold", 36, WHITE)
    page.gap(16)
    _step_card(
        page,
        "01",
        "Boot",
        [
            'TransformerBridge.boot_transformers(',
            '    "Qwen/Qwen2.5-0.5B",',
            '    device="cpu",',
            '    dtype=torch.float16,',
            ")",
        ],
        "Float16 is the memory budget for a free CPU. If that CPU has no fp16 GEMM, the app upcasts and says so.",
    )
    _step_card(
        page,
        "02",
        "Cache",
        [
            "blocks.{layer}.mlp.hook_post",
            "alias  blocks.{layer}.mlp.out.hook_in",
        ],
        "Same tensor on Qwen's SwiGLU block: after the gated activation, before the down-projection. Other hooks are not stored.",
    )
    _step_card(
        page,
        "03",
        "Rank",
        [
            "score = max(hook_post, over positions)",
            "keep top k in every layer",
            "record the token at the argmax",
        ],
        "The mean is reported next to the peak so a coordinate that is high everywhere does not look like a spike.",
    )
    _step_card(
        page,
        "04",
        "Draw",
        [
            "seaborn.heatmap of the top 20",
            "rows = neurons    columns = tokens",
            "colormap centered at 0",
        ],
        "Orange is positive. Blue is negative. Read a row for one neuron. Read a column for one token.",
    )
    page.finish()


def _is_paris(token: str) -> bool:
    cleaned = token.replace("·", "").replace(" ", "").strip().lower()
    return cleaned == "paris"


def page_example(pdf: canvas.Canvas, measured: dict | None) -> None:
    page = Page(pdf, 5)
    page.gap(16)
    page.tracked("IN PRACTICE", "Inter-Semibold", 13, ORANGE, 1.8)
    page.gap(14)
    page.text("One prompt. Read it slowly.", "Inter-Bold", 36, WHITE)
    page.gap(18)

    hero_h = 292
    page.ensure_room(hero_h)
    top = page.y
    page.round_rect(top, hero_h, CARD)
    c = page.c
    c.setFillColor(ORANGE)
    c.setFont("Inter-Semibold", 12)
    c.drawString(MARGIN + 32, H - top - 36, "PROMPT")
    c.setFillColor(WHITE)
    c.setFont("Mono-Medium", 26)
    c.drawString(MARGIN + 32, H - top - 78, "The capital of France is")
    c.setStrokeColor(LINE)
    c.setLineWidth(1)
    c.line(MARGIN + 32, H - top - 108, W - MARGIN - 32, H - top - 108)

    top_token = None
    probability = None
    if measured:
        top_token = str(measured.get("top_token", ""))
        probability = measured.get("top_probability")
    showed_model = bool(top_token) and _is_paris(top_token)
    c.setFillColor(ORANGE)
    c.setFont("Inter-Semibold", 12)
    label = "MODEL COMPLETION" if showed_model else "COMPLETION TO CHECK"
    c.drawString(MARGIN + 32, H - top - 142, label)
    c.setFillColor(ORANGE)
    c.setFont("Inter-Bold", 64)
    c.drawString(MARGIN + 32, H - top - 214, "Paris")
    c.setFillColor(MUTED)
    c.setFont("Inter", 15)
    if showed_model and isinstance(probability, (int, float)):
        detail = f"Top token on this checkpoint  ·  {probability * 100:.2f}% probability"
    elif top_token:
        detail = f"This checkpoint's top token was {top_token.strip()!r}. Check the probability list before you rename a neuron."
    else:
        detail = "Confirm it in the probability list. If another token ranks first, believe the list."
    c.drawString(MARGIN + 32, H - top - 252, detail[:110])
    page.y = top + hero_h + 16

    rules = [
        ("01", "Believe the list", "The expected city is Paris. The argmax is whatever this forward pass returned."),
        ("02", "Compare layers", "Look at layer 2 and layer 22 in the table. You want coordinates that get sharper."),
        ("03", "Then the heatmap", "Find the France column. A row that is bright there and dark elsewhere is a candidate, not a name."),
    ]
    gap = 14
    card_w = (CONTENT_W - 2 * gap) / 3
    card_h = 168
    page.ensure_room(card_h)
    top = page.y
    for index, (num, title, body) in enumerate(rules):
        left = MARGIN + index * (card_w + gap)
        page.round_rect(top, card_h, CARD, left=left, width=card_w)
        c.setFillColor(ORANGE)
        c.setFont("Inter-Bold", 16)
        c.drawString(left + 20, H - top - 36, num)
        c.setFillColor(WHITE)
        c.setFont("Inter-Semibold", 16)
        c.drawString(left + 20, H - top - 66, title)
        saved = page.y
        page.y = top + 86
        page.paragraph(body, "Inter", 13, BODY, width=card_w - 44, leading=18, x=left + 22)
        page.y = saved
    page.y = top + card_h + 16

    lines = list(measured.get("lines") or []) if measured else []
    if lines:
        strip_h = 36 + 22 * len(lines)
        page.ensure_room(strip_h)
        strip_top = page.y
        page.round_rect(strip_top, strip_h, CARD)
        c.setFillColor(ORANGE)
        c.setFont("Inter-Semibold", 12)
        c.drawString(MARGIN + 24, H - strip_top - 26, "MEASURED ON QWEN2.5-0.5B")
        c.setFillColor(WHITE)
        c.setFont("Inter", 15)
        for offset, line in enumerate(lines):
            c.drawString(MARGIN + 24, H - strip_top - 52 - offset * 22, line)
        page.y = strip_top + strip_h
    page.finish()


def page_cta(pdf: canvas.Canvas) -> None:
    page = Page(pdf, 6)
    page.gap(16)
    page.tracked("RUN IT", "Inter-Semibold", 13, ORANGE, 1.8)
    page.gap(14)
    page.text("Same prompt. Your machine.", "Inter-Bold", 36, WHITE)
    page.gap(18)

    steps = [
        ("01", "Create a Hugging Face Space. SDK Gradio, hardware CPU basic. Push this repo. app.py is the entry point."),
        ("02", "Or locally: pip install -r requirements.txt, then python app.py, then open port 7860."),
        ("03", "Leave the prompt as “The capital of France is”. Top-k 10. Heatmap layer 20. Inspect."),
        ("04", "Read the prediction, then the table, then the heatmap. In that order."),
    ]
    text_width = CONTENT_W - 130
    for number, body in steps:
        lines = wrap(body, "Inter", 15, text_width)
        height = 22 + 22 * len(lines) + 18
        page.ensure_room(height + 12)
        top = page.y
        page.round_rect(top, height, CARD, radius=14)
        c = page.c
        c.setFillColor(ORANGE)
        c.setFont("Inter-Bold", 16)
        c.drawString(MARGIN + 22, H - top - 28 - (11 if len(lines) > 1 else 0), number)
        saved = page.y
        page.y = top + 18
        page.paragraph(body, "Inter", 15, BODY, width=text_width, leading=22, x=MARGIN + 72)
        page.y = saved + height + 12

    page.gap(6)
    gap = 16
    card_w = (CONTENT_W - gap) / 2
    card_h = 108
    page.ensure_room(card_h)
    top = page.y
    links = (
        ("ARENA CHAPTER 1", "learn.arena.education"),
        ("LEARNMECHINTERP", "learnmechinterp.com"),
    )
    c = page.c
    for index, (label, url) in enumerate(links):
        left = MARGIN + index * (card_w + gap)
        page.round_rect(top, card_h, CARD, left=left, width=card_w)
        c.setFillColor(ORANGE)
        c.setFont("Inter-Semibold", 12)
        c.drawString(left + 22, H - top - 40, label)
        c.setFillColor(WHITE)
        c.setFont("Inter-Semibold", 18)
        c.drawString(left + 22, H - top - 72, url)
    page.y = top + card_h + 18

    page.ensure_room(92)
    top = page.y
    page.round_rect(top, 84, ORANGE, radius=16, stroke=None)
    c.setFillColor(INK)
    c.setFont("Inter-Bold", 22)
    c.drawString(MARGIN + 28, H - top - 38, "eddieotudor.com")
    c.setFont("Inter-Medium", 14)
    c.drawString(MARGIN + 28, H - top - 64, "@realeddiebee    ·    github.com/eddieabasi/qwen-neuron-inspector")
    page.y = top + 84
    page.finish()


def build(path: Path = OUTPUT, measured: dict | None = None) -> Path:
    register_fonts()
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1)
    pdf.setTitle("Qwen Neuron Inspector")
    pdf.setAuthor("Eddie Otudor")
    pdf.setSubject("Mechanistic interpretability carousel for Qwen2.5-0.5B MLP neurons")
    page_cover(pdf)
    pdf.showPage()
    page_why(pdf)
    pdf.showPage()
    page_what(pdf)
    pdf.showPage()
    page_how(pdf)
    pdf.showPage()
    page_example(pdf, measured if measured is not None else MEASURED)
    pdf.showPage()
    page_cta(pdf)
    pdf.save()
    return path


def main() -> None:
    destination = build()
    print(destination)


if __name__ == "__main__":
    main()
