---
title: Qwen Neuron Inspector
emoji: 🔍
colorFrom: black
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12"
pinned: false
short_description: Inspect Qwen2.5-0.5B MLP neurons
---

# Qwen Neuron Inspector

A small public app for one question: which MLP neurons fire when `Qwen/Qwen2.5-0.5B` predicts the next token?

It loads the model with TransformerLens `TransformerBridge.boot_transformers` in float16 on CPU, runs the prompt, and caches only `blocks.{layer}.mlp.hook_post`. You get the next-token distribution, the top-k neurons in every layer, and a token-by-token heatmap for the layer you pick.

The hook is the one [ARENA Chapter 1](https://learn.arena.education) teaches you to cache. [LearnMechInterp](https://learnmechinterp.com) is the companion curriculum for what to do after a single coordinate stops being a satisfying answer. This app is the exercise in between: read the activation before you name it.

## What a run returns

| Output | What it is |
| --- | --- |
| Next token | Argmax at the last position, plus the top five probabilities. This is the base model, so the result is a completion, not a chat reply. |
| Table | Every layer. Neurons ranked by their peak `hook_post` across the prompt, with the token at that peak and the mean across the prompt. |
| Heatmap | The top 20 neurons of the layer you select. Rows are neurons, columns are tokens. Orange is positive, blue is negative, and the scale is centered at 0. |

`prepend_bos` is off. Column 0 is the first token of the text you typed.

## The model

| | |
| --- | --- |
| Checkpoint | [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B) |
| Layers | 24 |
| Residual width | 896 |
| MLP width | 4,864 (SwiGLU) |
| Attention | Grouped-query, 14 query heads, 2 key/value heads |
| Hook | `blocks.{layer}.mlp.hook_post` |
| Alias on this MLP | `blocks.{layer}.mlp.out.hook_in` (same tensor) |
| Load | `device="cpu"`, `dtype=torch.float16` |

On Qwen the MLP is gated. `hook_post` is the vector after the gated activation and before the down-projection. That is the neuron basis. `hook_pre` is not.

## Rank

Inside each layer a neuron's score is the maximum `hook_post` value over positions in this prompt. The table records the token at that position. The mean is next to the peak so a one-token spike is distinguishable from a coordinate that is high everywhere.

A bright cell is a measurement. It is not an ablation, not a circuit, and not a feature name. The last layer of this model also carries large early-token outliers. They will show up at the top of that layer. Do not promote them into a story about the prompt.

Prompts longer than 64 tokens are truncated so a free CPU can finish.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860`. The first inspection downloads the checkpoint, about 1 GB. After that, a short prompt is a single forward pass.

```bash
python -m unittest discover -s tests -t .
```

The tests cover ranking, the hook filter, and the heatmap. They do not download the model.

## Deploy on a Hugging Face Space

1. Create a Space. SDK **Gradio**, hardware **CPU basic** (the free CPU tier, about 16 GB of RAM).
2. Push this repository, or upload `app.py`, `requirements.txt`, and this `README.md`. The YAML block above pins Gradio `6.33.0` and Python 3.12. `app_file` is `app.py`.
3. `requirements.txt` installs the CPU wheel of PyTorch, so the build does not pull the multi-gigabyte CUDA wheel.
4. Wait for the build. Open the app, leave the prompt as `The capital of France is`, set top-k to 10 and the heatmap layer to 20, and press **Inspect neurons**.

The carousel PDF and `linkedin_posts.md` are not required for the Space to boot.

## A measured check

On `Qwen/Qwen2.5-0.5B`, float16, `prepend_bos=False`, prompt `The capital of France is`:

- The top token was ` Paris`, probability 31.45%.
- In layer 20, neuron 93 had the highest peak, 10.06, on the token `is`.
- In layer 14, the top neuron was 3802, peak 3.16, on `France`.

Same prompt, two different coordinates. Re-run it in the app before you treat either index as stable across code changes. Ranking here is max-over-positions, not a causal effect.

## Regenerate the carousel

`qwen_neuron_linkedin_carousel.pdf` is the 6-page LinkedIn document (1080×1350). The script that draws it is `scripts/build_carousel.py`. It needs `reportlab`, which is not an app dependency.

```bash
pip install reportlab
python scripts/build_carousel.py
```

## Assumptions

- The public `Qwen/Qwen2.5-0.5B` checkpoint is enough. No Hugging Face token is required. Unauthenticated downloads are rate-limited.
- A free CPU Space has enough RAM for the 0.5B checkpoint in float16 (about 1 GB of weights, plus the runtime).
- If that CPU build cannot run a float16 matrix multiply, the app loads float16 as requested and then upcasts the module to float32 for the forward pass. The run notes say when that happened.
- Only one inspection runs at a time. Hook registration is not safe to overlap.
- "Most activated" means the maximum signed `hook_post` across tokens, not the largest absolute value and not the largest mean.

Eddie Otudor · [@realeddiebee](https://eddieotudor.com) · [eddieotudor.com](https://eddieotudor.com)
