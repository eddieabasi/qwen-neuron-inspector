"""Qwen Neuron Inspector.

Public Gradio app for a single prompt on Qwen/Qwen2.5-0.5B. It caches MLP
neuron activations and shows three things: the next-token prediction, the
top-k neurons in every layer, and a token-by-token heatmap for one layer.

Load path, as used on a free CPU Space::

    TransformerBridge.boot_transformers(
        "Qwen/Qwen2.5-0.5B",
        device="cpu",
        dtype=torch.float16,
    )

The cached hook is ``blocks.{layer}.mlp.hook_post``. That is the MLP
activation after the nonlinearity and before the down-projection. On Qwen's
SwiGLU block, TransformerLens aliases it to ``blocks.{layer}.mlp.out.hook_in``.
Shape per layer: ``[position, d_mlp]`` with ``d_mlp = 4864``.

ARENA Chapter 1 (https://learn.arena.education) introduces ``run_with_cache``
and this hook name. LearnMechInterp (https://learnmechinterp.com) is the
companion curriculum for reading those activations before calling a
coordinate a feature. The ranking below is a measurement of one prompt.
It is not an ablation and it is not a feature label.

Importing this module does not download weights. Hugging Face Spaces runs
``app.py``; the checkpoint is fetched on the first inspection.
"""

from __future__ import annotations

import os

# Before TransformerLens or wandb is imported. A public Space should not
# phone home, and the tokenizer fork warning is noise on CPU.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import io
import logging
import threading
import time
import warnings
from typing import Any

import matplotlib

# Spaces and CI have no display. Set the backend before pyplot is imported.
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from transformer_lens.model_bridge import TransformerBridge

import gradio as gr

logger = logging.getLogger("qwen_neuron_inspector")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

# Qwen/Qwen2.5-0.5B public config. The loaded cfg wins if it disagrees.
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
EXPECTED_LAYERS = 24
EXPECTED_D_MLP = 4864
MAX_PROMPT_TOKENS = 64
HEATMAP_NEURONS = 20
TOP_K_PREDICTIONS = 5
MAX_TOP_K = 64

TABLE_COLUMNS = [
    "Layer",
    "Rank",
    "Neuron",
    "Peak activation",
    "Peak position",
    "Peak token",
    "Mean activation",
]

# Orange is positive hook_post. Blue is negative. Zero sits on the page background.
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "signed_orange",
    ["#38bdf8", "#262626", "#f97316"],
).with_extremes(bad="#121212")

_LOCK = threading.Lock()
_BRIDGE: Any = None
_LOAD_NOTE = ""

torch.set_num_threads(min(4, os.cpu_count() or 1))


def is_mlp_hook_post(name: str) -> bool:
    """Cache filter: MLP post-activations only.

    ARENA Chapter 1 caches named hook points and reads them per token.
    ``mlp.hook_post`` is the neuron vector. The ``mlp.out.hook_in`` suffix
    is the same HookPoint on a gated MLP (LearnMechInterp / TransformerLens
    alias table). Attention, residual, and norm hooks stay out of the cache
    so a free CPU does not store a full activation dump. Norm hooks on
    Qwen's RMSNorm also break the compiled graph when cached wholesale.
    """

    return name.endswith("mlp.hook_post") or name.endswith("mlp.out.hook_in")


def pretty_token(token: str, limit: int = 18) -> str:
    """Make a decoded token safe to drop into a table or axis label.

    Spaces become middle dots so a leading space is visible. Newlines and
    tabs are escaped. The result is clipped so a heatmap axis stays readable.
    """

    text = (
        token.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace("`", "'")
        .replace("|", "/")
        .replace(" ", "·")
    )
    if text == "":
        text = "∅"
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def clamp_tokens(tokens: torch.Tensor, limit: int = MAX_PROMPT_TOKENS) -> tuple[torch.Tensor, bool]:
    """Keep the forward pass inside a free-CPU time budget."""

    if tokens.ndim != 2:
        raise ValueError(f"Expected tokens of shape [batch, position], got {tuple(tokens.shape)}")
    if tokens.shape[-1] <= limit:
        return tokens, False
    return tokens[:, :limit].contiguous(), True


def cache_has(cache: Any, key: str) -> bool:
    store = getattr(cache, "cache_dict", None)
    if isinstance(store, dict):
        return key in store
    try:
        return key in cache
    except TypeError:
        return False


def layer_activation(cache: Any, layer: int) -> torch.Tensor:
    """Return ``[position, d_mlp]`` float32 activations for one layer.

    Prefers the ARENA name ``blocks.{layer}.mlp.hook_post``. Falls back to
    the canonical gated-MLP alias ``blocks.{layer}.mlp.out.hook_in``.
    """

    for key in (
        f"blocks.{layer}.mlp.hook_post",
        f"blocks.{layer}.mlp.out.hook_in",
    ):
        if not cache_has(cache, key):
            continue
        tensor = cache[key]
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.ndim == 3:
            if tensor.shape[0] != 1:
                raise RuntimeError(
                    f"{key} has batch {tensor.shape[0]}; this app inspects one prompt."
                )
            tensor = tensor[0]
        if tensor.ndim != 2:
            raise RuntimeError(
                f"{key} has shape {tuple(tensor.shape)}; expected [position, neuron]."
            )
        return torch.nan_to_num(tensor.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
    raise KeyError(layer)


def cached_layer_ids(cache: Any) -> list[int]:
    store = getattr(cache, "cache_dict", cache)
    layers: set[int] = set()
    for key in store:
        if not isinstance(key, str) or not is_mlp_hook_post(key):
            continue
        parts = key.split(".")
        if len(parts) >= 2 and parts[0] == "blocks" and parts[1].isdigit():
            layers.add(int(parts[1]))
    return sorted(layers)


def rank_neurons(
    layer_acts: list[torch.Tensor],
    str_tokens: list[str],
    top_k: int,
) -> pd.DataFrame:
    """Rank neurons by peak ``hook_post`` within each layer.

    ARENA Chapter 1 reads activations per position, so the score is the max
    across tokens and the row records the token at that position. Mean
    activation is there so a one-token spike can be told apart from a
    coordinate that is high everywhere. A large peak is not a feature name
    and it is not a causal claim. LearnMechInterp treats that distinction
    as the point of the exercise.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    rows: list[dict[str, Any]] = []
    for layer, activation in enumerate(layer_acts):
        if activation.ndim != 2:
            raise ValueError(f"Layer {layer} activation must be [position, neuron]")
        if activation.shape[0] != len(str_tokens):
            raise ValueError(
                f"Layer {layer} has {activation.shape[0]} positions for {len(str_tokens)} tokens"
            )
        peak_values, peak_positions = activation.max(dim=0)
        k = min(top_k, int(peak_values.numel()))
        values, neurons = torch.topk(peak_values, k=k)
        for rank, (neuron, value) in enumerate(zip(neurons.tolist(), values.tolist()), start=1):
            position = int(peak_positions[neuron])
            rows.append(
                {
                    "Layer": layer,
                    "Rank": rank,
                    "Neuron": int(neuron),
                    "Peak activation": round(float(value), 4),
                    "Peak position": position,
                    "Peak token": pretty_token(str_tokens[position], limit=32),
                    "Mean activation": round(float(activation[:, neuron].mean()), 4),
                }
            )
    frame = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    return frame


def heatmap_matrix(
    activation: torch.Tensor,
    n_neurons: int = HEATMAP_NEURONS,
) -> tuple[np.ndarray, list[int]]:
    """Top neurons by the same peak used in the table. Rows follow rank 1..n."""

    if activation.ndim != 2:
        raise ValueError("activation must have shape [position, neuron]")
    n_neurons = max(1, min(n_neurons, int(activation.shape[1])))
    peaks = activation.max(dim=0).values
    neurons = torch.topk(peaks, k=n_neurons).indices
    matrix = activation[:, neurons].T.numpy()
    return matrix, [int(index) for index in neurons.tolist()]


def render_heatmap(
    activation: torch.Tensor,
    str_tokens: list[str],
    layer: int,
    n_neurons: int = HEATMAP_NEURONS,
) -> Image.Image:
    """Seaborn heatmap of the top neurons against tokens.

    Columns are prompt tokens with ``prepend_bos`` left off, so column 0 is
    the first token of the text the user typed. Orange is a positive
    ``hook_post`` value. Blue is negative. The scale is centered at 0
    because SwiGLU outputs are signed.
    """

    matrix, neurons = heatmap_matrix(activation, n_neurons=n_neurons)
    n_rows, n_cols = matrix.shape
    span = float(np.max(np.abs(matrix))) if matrix.size else 1.0
    if not np.isfinite(span) or span < 1e-6:
        span = 1.0
    token_labels = [f"{index} {pretty_token(token, limit=14)}" for index, token in enumerate(str_tokens)]
    neuron_labels = [f"n{neuron}" for neuron in neurons]
    fig_w = min(16.0, max(7.2, 0.42 * n_cols + 2.6))
    fig_h = min(11.0, max(5.2, 0.34 * n_rows + 1.8))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="#121212")
    ax.set_facecolor("#121212")
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=HEATMAP_CMAP,
        center=0,
        vmin=-span,
        vmax=span,
        xticklabels=token_labels,
        yticklabels=neuron_labels,
        linewidths=0.4,
        linecolor="#121212",
        cbar_kws={"shrink": 0.75, "pad": 0.02},
    )
    ax.set_title(
        f"Layer {layer}  ·  top {n_rows} neurons by peak hook_post",
        color="#f5f5f5",
        loc="left",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("Token", color="#a3a3a3", fontsize=10)
    ax.set_ylabel("Neuron", color="#a3a3a3", fontsize=10)
    tick_size = 8 if n_cols <= 16 else 7 if n_cols <= 32 else 6
    ax.tick_params(colors="#d4d4d4", labelsize=tick_size, length=0)
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    colorbar = ax.collections[0].colorbar
    colorbar.ax.tick_params(colors="#d4d4d4", labelsize=8)
    colorbar.outline.set_edgecolor("#2a2a2a")
    colorbar.set_label("hook_post", color="#a3a3a3", fontsize=9)
    fig.text(
        0.01,
        0.005,
        "Orange is positive. Blue is negative. A bright cell is a measurement on this prompt, not a feature name.",
        color="#737373",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight", facecolor="#121212")
    finally:
        plt.close(fig)
    buffer.seek(0)
    image = Image.open(buffer)
    image.load()
    return image.convert("RGB")


def last_position_logits(logits: torch.Tensor) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"Expected a logits tensor, got {type(logits).__name__}")
    if logits.ndim == 3:
        vector = logits[0, -1]
    elif logits.ndim == 2:
        vector = logits[-1]
    else:
        raise ValueError(f"Unexpected logits shape {tuple(logits.shape)}")
    return torch.nan_to_num(vector.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)


def top_tokens_from_logits(
    logits: torch.Tensor,
    decode,
    k: int = TOP_K_PREDICTIONS,
) -> list[tuple[int, str, float]]:
    """Argmax distribution at the final position. ``decode`` maps an id to text."""

    vector = last_position_logits(logits)
    probabilities = torch.softmax(vector, dim=-1)
    count = min(k, int(probabilities.numel()))
    values, indices = torch.topk(probabilities, k=count)
    rows: list[tuple[int, str, float]] = []
    for token_id, probability in zip(indices.tolist(), values.tolist()):
        rows.append((int(token_id), str(decode(int(token_id))), float(probability)))
    return rows


def format_prediction(rows: list[tuple[int, str, float]]) -> str:
    if not rows:
        return "No prediction was produced."
    token_id, token, probability = rows[0]
    lines = [
        "### Next token",
        f"**`{pretty_token(token, limit=48)}`**",
        "",
        f"Probability **{probability * 100:.2f}%**  ·  id `{token_id}`",
        "",
        "Middle dots mark spaces. This is the argmax at the last position of a base-model completion, not a chat reply.",
        "",
        "| Rank | Token | Probability | Id |",
        "| --- | --- | ---: | ---: |",
    ]
    for rank, (index, text, prob) in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | `{pretty_token(text, limit=32)}` | {prob * 100:.2f}% | {index} |"
        )
    return "\n".join(lines)


def format_reading(table: pd.DataFrame, layer: int) -> str:
    if table.empty or layer not in set(table["Layer"].tolist()):
        return ""
    top = table[table["Layer"] == layer].iloc[0]
    return (
        f"Layer {int(top['Layer'])}, neuron `{int(top['Neuron'])}` "
        f"peaks at **{float(top['Peak activation']):.4f}** on "
        f"`{top['Peak token']}` (position {int(top['Peak position'])}). "
        f"Mean across the prompt: {float(top['Mean activation']):.4f}. "
        "Peak is the max `hook_post` on this prompt. It does not say the neuron is about that token."
    )


def _param_dtype(bridge: Any) -> str:
    model = getattr(bridge, "original_model", bridge)
    for parameter in model.parameters():
        return str(parameter.dtype).replace("torch.", "")
    return "unknown"


def _n_layers(bridge: Any) -> int:
    config = getattr(bridge, "cfg", None)
    value = getattr(config, "n_layers", None)
    if isinstance(value, int) and value > 0:
        return value
    blocks = getattr(bridge, "blocks", None)
    if blocks is not None:
        return len(blocks)
    return EXPECTED_LAYERS


def _d_mlp(bridge: Any) -> int | None:
    config = getattr(bridge, "cfg", None)
    value = getattr(config, "d_mlp", None)
    if isinstance(value, int) and value > 0:
        return value
    return None


def _set_eval(bridge: Any) -> None:
    if hasattr(bridge, "eval"):
        bridge.eval()
    model = getattr(bridge, "original_model", None)
    if model is not None and hasattr(model, "eval"):
        model.eval()


def _fp16_linear_works() -> bool:
    """CPU builds differ. Some have no float16 GEMM and must upcast to float32."""

    try:
        weight = torch.randn(32, 32, dtype=torch.float16)
        inputs = torch.randn(4, 32, dtype=torch.float16)
        output = torch.nn.functional.linear(inputs, weight)
        return bool(torch.isfinite(output).all().item())
    except Exception:
        return False


def _upcast_to_float32(bridge: Any) -> None:
    model = getattr(bridge, "original_model", bridge)
    model.float()
    config = getattr(bridge, "cfg", None)
    if config is not None and hasattr(config, "dtype"):
        config.dtype = torch.float32


def _is_half_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "half" in text or "float16" in text or "not implemented" in text


def _decode_token(bridge: Any, token_id: int) -> str:
    text = bridge.to_string(torch.tensor([int(token_id)]))
    if isinstance(text, list):
        return str(text[0]) if text else ""
    return str(text)


def _string_tokens(bridge: Any, tokens: torch.Tensor) -> list[str]:
    decoded = bridge.to_str_tokens(tokens[0], prepend_bos=False)
    if decoded and isinstance(decoded[0], list):
        decoded = decoded[0]
    return [str(token) for token in decoded]


def _forward(bridge: Any, tokens: torch.Tensor):
    """One forward pass. Only MLP post-activations are written into the cache."""

    with torch.inference_mode():
        logits, cache = bridge.run_with_cache(
            tokens,
            names_filter=is_mlp_hook_post,
            remove_batch_dim=False,
            output_attentions=False,
            output_hidden_states=False,
            use_cache=False,
        )
    return logits, cache


def _collect_activations(cache: Any, n_layers: int) -> list[torch.Tensor]:
    present = cached_layer_ids(cache)
    missing = [layer for layer in range(n_layers) if layer not in present]
    if missing:
        sample = [key for key in getattr(cache, "cache_dict", cache) if "mlp" in str(key)][:8]
        raise RuntimeError(
            "MLP hook_post was not cached for every layer. "
            f"Missing {missing[:6]}. MLP keys seen: {sample}."
        )
    return [layer_activation(cache, layer) for layer in range(n_layers)]


def ensure_loaded() -> tuple[Any, str]:
    """Boot the bridge once. Caller must hold ``_LOCK``."""

    global _BRIDGE, _LOAD_NOTE
    if _BRIDGE is not None:
        return _BRIDGE, _LOAD_NOTE
    logger.info("Loading %s in float16 on CPU", MODEL_NAME)
    bridge = TransformerBridge.boot_transformers(
        MODEL_NAME,
        device="cpu",
        dtype=torch.float16,
    )
    _set_eval(bridge)
    note = (
        f"Loaded `{MODEL_NAME}` with `TransformerBridge.boot_transformers` "
        f"on CPU. Parameter dtype: `{_param_dtype(bridge)}`."
    )
    if not _fp16_linear_works():
        logger.warning("This CPU cannot run a float16 linear op. Upcasting to float32.")
        _upcast_to_float32(bridge)
        note = (
            f"Weights were loaded in float16, then upcast to `{_param_dtype(bridge)}` "
            "because this CPU build has no float16 GEMM. "
            f"Model: `{MODEL_NAME}`."
        )
    _BRIDGE = bridge
    _LOAD_NOTE = note
    logger.info(note)
    return bridge, note


def run_inspection(
    prompt: str,
    top_k: int,
    layer: int,
) -> tuple[list[tuple[int, str, float]], pd.DataFrame, Image.Image, str]:
    """Load if needed, run one prompt, rank neurons, draw the heatmap."""

    global _LOAD_NOTE
    started = time.perf_counter()
    cold = _BRIDGE is None
    with _LOCK:
        bridge, load_note = ensure_loaded()
        # prepend_bos is explicit. run_with_cache does not forward that flag
        # when it tokenizes a string, so the tokens are built here.
        # ARENA Chapter 1 is picky about this: an unexpected BOS shifts every
        # position in the heatmap by one.
        tokens = bridge.to_tokens(prompt, prepend_bos=False)
        tokens, truncated = clamp_tokens(tokens, MAX_PROMPT_TOKENS)
        if tokens.shape[-1] < 1:
            raise gr.Error("The prompt produced no tokens.")
        str_tokens = _string_tokens(bridge, tokens)
        try:
            logits, cache = _forward(bridge, tokens)
        except RuntimeError as exc:
            if not _is_half_error(exc):
                raise
            logger.warning("Float16 forward failed (%s). Upcasting and retrying once.", exc)
            _upcast_to_float32(bridge)
            _LOAD_NOTE = (
                f"Float16 forward is not supported on this CPU ({exc}). "
                f"Retried in `{_param_dtype(bridge)}`."
            )
            load_note = _LOAD_NOTE
            logits, cache = _forward(bridge, tokens)
        n_layers = _n_layers(bridge)
        layer_acts = _collect_activations(cache, n_layers)
        d_mlp = _d_mlp(bridge)
        del cache

    if layer < 0 or layer >= len(layer_acts):
        layer = len(layer_acts) - 1
    predictions = top_tokens_from_logits(logits, lambda token_id: _decode_token(bridge, token_id))
    table = rank_neurons(layer_acts, str_tokens, top_k=top_k)
    image = render_heatmap(layer_acts[layer], str_tokens, layer=layer)
    elapsed = time.perf_counter() - started
    timing = f"Elapsed {elapsed:.1f}s" + (" including the first model load." if cold else ".")
    truncation = (
        f"Prompt truncated to {MAX_PROMPT_TOKENS} tokens so the free-CPU forward pass can finish."
        if truncated
        else f"{len(str_tokens)} tokens. `prepend_bos=False`, so the heatmap columns are the prompt."
    )
    width = d_mlp if d_mlp is not None else int(layer_acts[0].shape[1])
    notes = "\n\n".join(
        [
            load_note,
            (
                f"{n_layers} layers, MLP width {width}. "
                "Cached `blocks.{layer}.mlp.hook_post` only."
            ),
            truncation,
            timing,
            format_reading(table, layer),
        ]
    )
    logger.info(
        "inspected %s tokens, top token %r, %.2fs",
        len(str_tokens),
        predictions[0][1] if predictions else None,
        elapsed,
    )
    return predictions, table, image, notes


def inspect(prompt: str, top_k: float, layer: float, progress: gr.Progress = gr.Progress()):
    """Gradio callback. One prompt in, prediction, table, and heatmap out."""

    if prompt is None or not str(prompt).strip():
        raise gr.Error("Enter a prompt.")
    try:
        top_k_i = int(top_k)
        layer_i = int(layer)
    except (TypeError, ValueError) as exc:
        raise gr.Error("Top-k and layer must be integers.") from exc
    top_k_i = max(1, min(top_k_i, MAX_TOP_K))
    layer_i = max(0, layer_i)
    progress(0.05, desc="Loading Qwen2.5-0.5B")
    try:
        progress(0.3, desc="Forward pass, caching MLP hook_post")
        predictions, table, image, notes = run_inspection(str(prompt), top_k_i, layer_i)
        progress(0.92, desc="Ranking neurons")
        return format_prediction(predictions), table, image, notes
    except gr.Error:
        raise
    except Exception as exc:
        logger.exception("Inspection failed")
        return (
            f"**Inspection failed.** `{type(exc).__name__}: {exc}`",
            pd.DataFrame(columns=TABLE_COLUMNS),
            None,
            "The first run downloads about 1 GB. If the download was interrupted, run it again. A shorter prompt uses less CPU.",
        )


READING_GUIDE = """
**What `hook_post` is.** In Qwen2.5-0.5B each block has a SwiGLU MLP of width 4,864. `blocks.{layer}.mlp.hook_post` is that width after the gated activation and before the down-projection. A coordinate near zero did not write much into the residual stream at that token. A large positive coordinate did. That is the neuron reading ARENA Chapter 1 trains, and the measurement LearnMechInterp tells you to make before you name a feature.

**How the table is sorted.** Inside each layer, neurons are ranked by their maximum activation across tokens in this prompt. The token column is the position of that maximum. The mean is the average across the prompt. Compare those two before you tell a story: a neuron that is high everywhere is a different object from a neuron that spikes on one token.

**How to read the heatmap.** Rows are the top 20 neurons of the layer you picked, same ranking. Columns are the prompt tokens, in order, with no BOS inserted. Orange is positive. Blue is negative. Read across a row for one neuron. Read down a column for one token.

**What one prompt cannot tell you.** A bright cell on "France" is not "the France neuron" until it survives a second prompt. This app does not ablate, patch, or train a sparse autoencoder.
"""

APP_CSS = """
.gradio-container {
  background: #121212 !important;
  max-width: 1080px !important;
  margin-left: auto !important;
  margin-right: auto !important;
}
#qni-title h1 {
  letter-spacing: -0.035em;
  font-size: 2.5rem;
  margin-bottom: 0.2rem;
}
#qni-title p, #qni-title li {
  color: #a3a3a3;
  line-height: 1.55;
}
#qni-title a { color: #f97316; }
#qni-foot p { color: #737373; }
#qni-foot a { color: #f97316; }
"""

THEME = gr.themes.Base(
    primary_hue="orange",
    secondary_hue="orange",
    neutral_hue="zinc",
    font=gr.themes.GoogleFont("Inter"),
    font_mono=gr.themes.GoogleFont("JetBrains Mono"),
).set(
    body_background_fill="#121212",
    body_background_fill_dark="#121212",
    body_text_color="#f5f5f5",
    body_text_color_dark="#f5f5f5",
    body_text_color_subdued="#a3a3a3",
    body_text_color_subdued_dark="#a3a3a3",
    background_fill_primary="#121212",
    background_fill_primary_dark="#121212",
    background_fill_secondary="#1c1c1c",
    background_fill_secondary_dark="#1c1c1c",
    block_background_fill="#1c1c1c",
    block_background_fill_dark="#1c1c1c",
    block_border_color="#2a2a2a",
    block_border_color_dark="#2a2a2a",
    block_label_text_color="#f97316",
    block_label_text_color_dark="#f97316",
    block_title_text_color="#f5f5f5",
    block_title_text_color_dark="#f5f5f5",
    border_color_primary="#2a2a2a",
    border_color_primary_dark="#2a2a2a",
    border_color_accent="#f97316",
    border_color_accent_dark="#f97316",
    color_accent="#f97316",
    color_accent_soft="#7c2d12",
    color_accent_soft_dark="#7c2d12",
    link_text_color="#fdba74",
    link_text_color_dark="#fdba74",
    input_background_fill="#181818",
    input_background_fill_dark="#181818",
    input_border_color="#2a2a2a",
    input_border_color_dark="#2a2a2a",
    input_border_color_focus="#f97316",
    input_border_color_focus_dark="#f97316",
    slider_color="#f97316",
    slider_color_dark="#f97316",
    button_primary_background_fill="#f97316",
    button_primary_background_fill_dark="#f97316",
    button_primary_text_color="#121212",
    button_primary_text_color_dark="#121212",
    button_primary_border_color="#f97316",
    button_primary_border_color_dark="#f97316",
    button_secondary_background_fill="#1c1c1c",
    button_secondary_background_fill_dark="#1c1c1c",
    button_secondary_text_color="#f5f5f5",
    button_secondary_text_color_dark="#f5f5f5",
    table_even_background_fill="#161616",
    table_even_background_fill_dark="#161616",
    table_odd_background_fill="#1c1c1c",
    table_odd_background_fill_dark="#1c1c1c",
)


def build_demo() -> gr.Blocks:
    # Theme and CSS are stored for launch(). Passing them here keeps a
    # Spaces runner that calls demo.launch() without arguments on-brand.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The parameters have been moved from the Blocks constructor",
        )
        with gr.Blocks(title="Qwen Neuron Inspector", theme=THEME, css=APP_CSS) as demo:
            gr.Markdown(
                """
# Qwen Neuron Inspector

Which MLP neurons fire when `Qwen/Qwen2.5-0.5B` predicts the next token.
One forward pass, `blocks.{layer}.mlp.hook_post` only, float16 on CPU.
Practice material for [ARENA Chapter 1](https://learn.arena.education) and [LearnMechInterp](https://learnmechinterp.com).

The first click downloads the checkpoint (about 1 GB) and can take a few minutes on a free CPU.
                """,
                elem_id="qni-title",
            )
            with gr.Row():
                prompt = gr.Textbox(
                    label="Prompt",
                    value="The capital of France is",
                    lines=3,
                    max_lines=8,
                    placeholder="The capital of France is",
                )
                with gr.Column():
                    top_k = gr.Slider(
                        minimum=1,
                        maximum=30,
                        value=10,
                        step=1,
                        label="Top-k neurons per layer",
                        info="Ranked by the max hook_post across tokens in the prompt.",
                    )
                    layer = gr.Slider(
                        minimum=0,
                        maximum=EXPECTED_LAYERS - 1,
                        value=20,
                        step=1,
                        label="Heatmap layer",
                        info="The table always covers every layer. This picks the heatmap.",
                    )
                    run = gr.Button("Inspect neurons", variant="primary")
            gr.Examples(
                examples=[
                    ["The capital of France is", 10, 20],
                    ["The capital of Germany is", 10, 20],
                    ["Once upon a time", 8, 12],
                ],
                inputs=[prompt, top_k, layer],
                label="Examples fill the form. They do not run the model.",
            )
            with gr.Accordion("How to read a result", open=False):
                gr.Markdown(READING_GUIDE)
            with gr.Row():
                prediction = gr.Markdown(label="Next-token prediction")
                notes = gr.Markdown(label="Run notes")
            table = gr.Dataframe(
                label="Top-k neurons per layer",
                headers=TABLE_COLUMNS,
                datatype=["number", "number", "number", "number", "number", "str", "number"],
                interactive=False,
                wrap=True,
                max_height=460,
                show_search="filter",
                buttons=["fullscreen", "copy"],
                column_count=len(TABLE_COLUMNS),
            )
            heatmap = gr.Image(
                label="Token heatmap · top 20 neurons in the selected layer",
                type="pil",
                interactive=False,
                buttons=["download", "fullscreen"],
            )
            gr.Markdown(
                "Eddie Otudor · [@realeddiebee](https://eddieotudor.com) · [eddieotudor.com](https://eddieotudor.com) · "
                "[Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)",
                elem_id="qni-foot",
            )
            outputs = [prediction, table, heatmap, notes]
            run.click(
                fn=inspect,
                inputs=[prompt, top_k, layer],
                outputs=outputs,
                concurrency_limit=1,
            )
            prompt.submit(
                fn=inspect,
                inputs=[prompt, top_k, layer],
                outputs=outputs,
                concurrency_limit=1,
            )
    return demo


demo = build_demo()


def main() -> None:
    demo.launch(
        theme=THEME,
        css=APP_CSS,
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860"))),
        show_error=True,
    )


if __name__ == "__main__":
    main()
