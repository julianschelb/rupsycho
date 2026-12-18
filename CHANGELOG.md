# CHANGELOG

Releases are generated from [Conventional Commits](https://www.conventionalcommits.org/) by
python-semantic-release. For the changes since the initial version of the package (including
bug fixes that change results, such as seeds that now take effect) see the
[migration guide](https://julianschelb.github.io/rupsycho/migration/).

<!-- version list -->

## v1.2.0 (2026-12-18)

### Features

- Support LangChain 1.x and openai 3. langchain-core, langchain-huggingface, langchain-openai,
  langchain-ollama and langchain-deepseek are allowed up to 1.x, langchain-google-genai up to 4.x
  (which talks to Gemini through the google-genai SDK), and the `configurator` extra accepts
  openai 3. pip now installs the current LangChain stack; LangChain 0.3 keeps working, and the
  lower bounds are unchanged. Answers, decisions and scores were the same as with 1.1.0 in our
  reference run (local Hugging Face models) and in a run of the OpenAI, DeepSeek and Ollama
  clients against a local server.
- Gemini models receive the experiment seed with langchain-google-genai 4.1 or newer, like the
  OpenAI and DeepSeek models (best effort on the provider's side). Older versions still cannot be
  seeded and warn once.
- With langchain-openai 1.x, failed OpenAI and DeepSeek calls raise LangChain's subclasses of the
  openai errors (`OpenAIAPIError` for server errors, `OpenAIRateLimitError`, `OpenAITimeoutError`,
  ...), so `summary.errors` names these classes. `except openai.InternalServerError` and the other
  openai exception classes still catch them.

### Build

- Update hypothesis, mkdocs-material, mkdocstrings, types-tqdm, pre-commit and ipykernel in the
  development extras.

### Documentation

- The model and reproducibility pages say which versions of langchain-google-genai seed Gemini.

## v1.1.0 (2026-12-18)

### Features

- Require Python 3.11 or newer. Python 3.10 reached its end of life in October 2026, and the
  current releases of transformers, PyTorch, pandas and LangChain need Python 3.11. pip keeps
  installing rupsycho 1.0.0 on Python 3.10.

### Bug Fixes

- Require transformers 5.23 and PyTorch 2.6 for the Hugging Face back-end. PyTorch 2.16 removed
  `torch.jit.script`, which transformers before 5.23 calls when it imports DeBERTa, DeBERTa-v2,
  GPT-BigCode, SEW-D, VITS and ZoeDepth, so a fresh install of 1.0.0 could not load these models.
- Keep missing post-processing results as `None` with pandas 3 (they became NaN or `<NA>`).
- `example_experiment_bfi()` runs again: it defaults to `HuggingFaceTB/SmolLM2-135M-Instruct` with
  the `text-generation` pipeline, because transformers 5 removed `text2text-generation`, and
  returns only the generated answer.

### Build

- Allow transformers 5, pandas 3, pypdf 7 and openai 2.
- Update ruff, mypy, pytest and the pre-commit hooks.

### Documentation

- Install the released package from PyPI.
- Transformers 5 loads checkpoints in their own precision (bfloat16 instead of float32), so sampled
  answers can differ from rupsycho 1.0 with transformers 4; scores and decisions in our reference
  run were the same. Pascal GPUs need `USE_HUB_KERNELS=0`.
