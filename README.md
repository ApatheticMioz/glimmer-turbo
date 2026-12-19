# glimmer-turbo

Muse Glimmer 1.5 30B on one 24 GB NVIDIA card, 1.6 to 1.9 times as fast as stock llama.cpp, with less VRAM and without
changing what the model says.

It is a patch for a pinned version of [llama.cpp](https://github.com/ggml-org/llama.cpp), an installer and a benchmark
you can run yourself. You get the normal llama.cpp server: web UI and OpenAI-compatible API.

## Benchmarks

RTX 3090, Core i7-13700K, CachyOS Linux, 2026-12-19. The card has a mild tune (custom voltage curve, 365 W limit, memory at
10,126 instead of 9,751 MHz) that was the same in every run, so a stock card will be a little slower in all columns. A desktop
and a browser were open during the public test. All columns use the same llama.cpp commit, the same
official INT4 model and drafter files, 262,144 tokens of context with a q8_0 cache, and the sampling Meta recommends
(temperature 1, top-p 0.95, top-k 64). Speeds are generated tokens per second, without prompt reading.

### Fixed public prompts (`bench/bench.py`)

| prompt | no drafter | stock | glimmer-turbo |
|---|---|---|---|
| write code | 46 | 101 | **174** |
| edit code | 46 | 129 | **246** |
| explain code | 45 | 118 | **213** |
| math | 47 | 152 | **225** |
| JSON | 47 | 124 | **197** |
| shell script | 47 | 96 | **140** |
| prose | 47 | 73 | **106** |
| advice | 47 | 71 | **111** |
| long context (about 90,000 characters of C++) | 41 | 148 | **305** |
| **all tokens / all time** | **46** | **105** | **170** |
| median answer | 47 | 115 | 198 |
| tokens per step | 1 | 3.37 | 4.37 |
| milliseconds per step | 21.8 | 32.1 | 25.7 |
| prompt reading (tokens per second) | 1433 | 1267 | 1373 |
| server VRAM (MiB) | 16,940 | 19,150 | 17,912 |

"Stock" uses the drafter with the best setting we found for it (probabilistic drafts of 7 tokens). 3 answers per prompt, up
to 700 tokens each; the column without a drafter has 1 answer of up to 500. Raw numbers are in `bench/results/`.

### Coding agent replay

24 real turns of one coding agent session, 7,000 to 37,000 tokens of context, 524,288 tokens of cache, top-k 20, with a
small LoRA adapter loaded. The session is private, so you cannot repeat this one.

| | stock | glimmer-turbo |
|---|---|---|
| median turn | 122 | 258 |
| all tokens / all time | 110 | 203 to 214 (4 runs, different seeds) |
| milliseconds per step | 31.9 | 24.1 |
| server VRAM (MiB) | 21,446 | 20,194 |

Stock here is the older, slower setting (greedy drafts of 7 tokens), so part of this gain is the better draft setting.

**What to expect:** predictable text (code, edits, tool calls, math) gains most. Stories and open advice are slower on
every setup, because the drafter guesses fewer words correctly. Single runs vary by 5 to 10 %.

## Setup

You need:

- Linux with an NVIDIA card of 24 GB. Tested on the RTX 3090 only. RTX 30 and newer should build, but the kernels are tuned
  for the 3090. AMD, Windows and WSL are untested.
- A recent NVIDIA driver and the CUDA toolkit (tested with CUDA 13.5), plus `git`, `cmake`, `curl` and a C++ compiler
  - Arch: `sudo pacman -S --needed cuda cmake git base-devel`
  - Ubuntu: install CUDA from [NVIDIA](https://developer.nvidia.com/cuda-downloads), then `sudo apt install build-essential cmake git curl`
- About 19 GB of disk space

```bash
git clone https://github.com/NevermindNilas/glimmer-turbo && cd glimmer-turbo
./install.sh     # fetches and patches llama.cpp, builds it (about 6 minutes on a 13700K), downloads 17.6 GB of model files
./run.sh         # starts the server
```

Open http://127.0.0.1:8080 for the chat page. For other programs, use:

- Base URL: `http://127.0.0.1:8080/v1`
- Model: `muse-glimmer-1.5-30b`
- API key: anything

Already have the two model files? `MODELS=/path/to/folder ./install.sh`, and the same for `run.sh`.

### Options

| setting | default | meaning |
|---|---|---|
| `CTX` | 262144 | context size. 524288 also fits in 24 GB (about 20.2 GB for the server). Lower it if VRAM is short |
| `PORT` | 8080 | |
| `TREE` | 16 | tokens checked per step. 0 uses a plain chain of drafts |
| `MODELS` | `./models` | folder of the model files |

Anything else goes to llama-server, for example `./run.sh --lora adapter.gguf --host 0.0.0.0`. There is no password by
default, so add `--api-key` before opening it to a network.

### Run the benchmark

```bash
./run.sh                                  # in one terminal
python3 bench/bench.py mycard             # in another, 3 to 5 minutes
python3 bench/bench.py --compare stock turbo mycard
```

### Problems

- **Out of memory at start:** close other programs that use the GPU (games, browsers), or use `CTX=65536 ./run.sh`.
- **nvcc not found:** `NVCC=/path/to/cuda/bin/nvcc ./install.sh`
- **Build fails:** the reason is in `build.log`. With less than 16 GB of RAM use `JOBS=2 ./install.sh`.
- **Download stopped:** run `./install.sh` again, it continues where it left off.

## How it works

- **Smaller, faster weights.** Every block of 256 weights in Meta's INT4 file uses a single scale and offset, but the format
  stores eight. The patch checks this while loading, keeps the same values in 133 instead of 144 bytes and multiplies them
  on the GPU's INT4 tensor cores. One pass over 16 tokens drops from 31 to 24 ms, and 1.1 GB of VRAM is freed.
- **A tree of guesses instead of a chain.** The drafter's scores give several likely continuations. The model checks 16
  of them in one pass and keeps the longest correct path.
- **Less overhead.** Fused kernels for attention on the q8_0 cache, norms and the drafter, and top-k on the GPU.

## Does it change the output?

It is built not to, and this is what was tested:

- All 113.5 million weight blocks of the model and the drafter were read back from the GPU and match the file exactly.
- The new matrix kernels are more accurate than the stock ones. Average KL divergence from a high-precision reference was
  0.00006, against 0.00047 for stock (2,048 tokens). On a second text the difference was about 3 times.
- A drafted token is accepted or replaced by a rule that gives exactly the model's own distribution. Statistical tests on
  the real code (up to 200,000 trials per setting) found no difference from plain sampling.

The same seed does not give the same text as stock llama.cpp, because random numbers are used in a different order.

## Limits

- One request at a time gets the full speed. With `-np 2` or more the server falls back to plain drafts.
- The fast paths are written for Muse Glimmer 1.5 INT4 with its DFlash2 drafter and a q8_0 cache. Other models and settings
  run on normal llama.cpp code.
- Vision was not tested. Contexts above about 37,000 tokens were not benchmarked.
- 300 tokens per second is reached on some answers, not on average. Reading the weights once takes about 15 ms per step, so
  more needs a drafter that guesses better.

## License

MIT, like llama.cpp (`LICENSE`, `LICENSE.llama.cpp`). The model is not included: it is downloaded from
[Meta's page](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) under Apache 2.0 with Meta's usage policy.
This project is not affiliated with Meta or with llama.cpp.
