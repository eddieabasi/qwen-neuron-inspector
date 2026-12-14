# LinkedIn posts — Qwen Neuron Inspector

Three paste-ready variations for Eddie Otudor (@realeddiebee). Practical register: one mechanism, the object you can run, then where to try it.

The numbers in variation C were measured on `Qwen/Qwen2.5-0.5B` in float16 with `prepend_bos=False`. Score = max `blocks.{layer}.mlp.hook_post` over positions. They are one prompt, not a feature name.

Suggested link once the Space is live: the Space URL.
Until then, the repo: https://github.com/eddieabasi/qwen-neuron-inspector
Site: https://eddieotudor.com
LinkedIn: https://www.linkedin.com/in/realeddiebee/

---

## Variation A — the tool

Most interpretability notes stop at a residual-stream plot. The measurement I actually want, while I am learning a model, is narrower. Which MLP neurons turned on, on which tokens, for this prompt.

I built a small inspector for Qwen2.5-0.5B.

It loads the checkpoint with TransformerLens `TransformerBridge.boot_transformers` in float16 on CPU. One forward pass. The cache filter keeps `blocks.{layer}.mlp.hook_post` and drops everything else. On this SwiGLU MLP that tensor is the activation after the gate and before the down-projection. Shape per layer: [position, 4864]. There are 24 layers.

The app then shows three things.

- The next-token distribution at the last position.
- The top-k neurons in every layer, scored by their peak activation, labeled with the token where that peak landed.
- A heatmap of the top 20 neurons in a layer you pick. Rows are neurons. Columns are tokens.

The checkpoint is the base model, not the instruct model, so the prompt is completed rather than answered. It fits a free CPU Space.

This is the hook ARENA Chapter 1 teaches you to cache, and the habit LearnMechInterp is built around: read the activation before you tell a story about the weights.

Code: https://github.com/eddieabasi/qwen-neuron-inspector
Notes: https://eddieotudor.com
LinkedIn: https://www.linkedin.com/in/realeddiebee/

The prompt I keep coming back to is "The capital of France is". Which layer do you open first?

#MachineLearning #MechanisticInterpretability

---

## Variation B — what hook_post is

`mlp.hook_post` is the neuron readout.

In Qwen2.5-0.5B each block has an MLP of width 4,864. After the SwiGLU gate, that width is one coordinate per neuron. TransformerLens exposes it as `blocks.{layer}.mlp.hook_post`. On this architecture the same tensor is also `blocks.{layer}.mlp.out.hook_in`.

A coordinate near zero on a token did not write much into the residual stream there. A large positive coordinate did. That is not yet a feature, and it is not yet a circuit. It is the measurement you need before either claim.

I put that measurement in a Gradio app.

Load `Qwen/Qwen2.5-0.5B` through `TransformerBridge.boot_transformers` on CPU, in float16. Cache only those hooks. Rank neurons by their max activation over the prompt. Draw the top 20 of one layer as a heatmap against the tokens.

24 layers. One forward pass. No fine-tune.

I am working through ARENA and LearnMechInterp, and I wanted the Chapter 1 hook to be something I could point at, not only something I could re-read.

Repo: https://github.com/eddieabasi/qwen-neuron-inspector

#MachineLearning #MechanisticInterpretability

---

## Variation C — one prompt, read slowly

Try this before you change any code.

Prompt: "The capital of France is"
Model: Qwen2.5-0.5B, base, float16, no BOS token prepended.

I ran it through the inspector. The top next token was "Paris", at 31.45%. The rest of the top five was not a list of other cities. Believe the list you get, not the city you expected. On this checkpoint they happened to agree.

Then the neurons, scored by peak `hook_post` on this prompt only.

- Layer 20, the layer the heatmap opens on: neuron 93 peaked at 10.06, on the token "is". Not on "France".
- Layer 14: the top neuron was 3802, peak 3.16, on "France".

Same sentence. Two coordinates. One of them sits on the token that has to produce the next word. The other sits on the place name. Neither result is a license to call either index "the Paris neuron". Run a second prompt that is not about France and see what survives.

Early layers on this model are full of broad spikes, including on "The". The last layer has large early-token outliers. They will dominate a naive sort. That is a reason to read the token column, not a reason to skip it.

The app is the exercise. ARENA Chapter 1 is the explanation of the hooks. LearnMechInterp is where you go once a single neuron stops being a satisfying answer.

https://github.com/eddieabasi/qwen-neuron-inspector
https://eddieotudor.com
https://www.linkedin.com/in/realeddiebee/

#MachineLearning #MechanisticInterpretability
