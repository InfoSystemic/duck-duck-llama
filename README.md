# Duck Duck Llama

**Runs AI models with 400 billion to 1.7 trillion parameters on one $4,800 server. No graphics card, no cloud.**

[![Verify repository](https://github.com/InfoSystemic/duck-duck-llama/actions/workflows/verify.yml/badge.svg)](https://github.com/InfoSystemic/duck-duck-llama/actions/workflows/verify.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

| Model | Parameters | Typical speed | Best case | Measured | Download here? |
| --- | ---: | ---: | --- | --- | --- |
| **DeepSeek V4.1 Flash** (1214) | 748 billion, 16 billion active per token | **59 tok/s** | 80 to 100, copying code with changes | 3,138 answers of 100 tokens or more, the server's own log, December 24 to 26 | no, measurements only |
| **Mistral 5 Flash** | 422 billion, 24 billion active | **51 tok/s** | 105, copying a ledger | 36 short answers, quiet machine, December 23 | no, measurements only |
| **Amazon Ergo** | 1.1 trillion, 55 billion active | **26 tok/s** | 61, copying a ledger | 12 short answers, quiet machine, December 22; 23 in a 29-minute job | no, measurements only |
| **GLM-5.4** | 754 billion | 17 tok/s | | short runs only, December 24; it's off the server again | no |
| **Kimi K3.1 Pro**, cut down | 1.76 trillion, 105 billion active | 12 tok/s | 26, one code prompt | 43 answers, December 15 | yes, engine v15.5 |

Typical is the median, with one conversation at a time. A token is about three quarters of a word, and people read about 5 of them a second.

The server is a Lenovo SR950 with four Xeon Gold 6242 processors (64 cores) and 768 GB of DDR4 memory. In summer 2026 it cost $2,786, plus $2,012 for more memory, both at resale prices. Memory has become more expensive since, so buying all of it today costs about $5,000 to $10,000.

> **You can't download all of this.** The engine published here is v15.5 from the middle of December. With it, DeepSeek writes code at 41 to 46 tok/s on a quiet machine, and ran at 29.5 in the server's log. The first four rows come from newer builds that aren't published. [What's here and what isn't](#whats-here-and-what-isnt)

## What changed in December

| | Mid-December | Now |
| --- | ---: | ---: |
| DeepSeek V4.1 Flash, the server's own log | 29.5 tok/s | **59** |
| Amazon Ergo | 8.6 tok/s, long answers | **26**, short answers; 23 in a long job |
| Mistral 5 Flash | not running | **51** |
| GLM-5.4 | not running | 17, short runs only |

Three things did it. The heart of the engine was rewritten: long chains of small operations now run as one. The engine skips what a rough first look rates as unimportant for the next word. And for DeepSeek, Mistral and GLM the weights got lighter: rounded to 2 to 4 bits, fitted on recorded inputs. The last two cost a little quality, [see below](#fast-but-is-it-right).

Every build, how it was measured, and what went wrong on the way: **[December 2026](docs/december-2026.md)**.

## Against plain llama.cpp

[llama.cpp](https://github.com/ggml-org/llama.cpp) is the free program this engine is built on. Here are both with Mistral 5 Flash on this server, the same morning, with another busy model server next to them:

| | Typical speed |
| --- | ---: |
| plain llama.cpp (3 answers) | 2.1 tok/s |
| plain llama.cpp, guessing ahead with the model's own draft head (3 answers) | 4.7 tok/s |
| this engine (36 answers) | **37 tok/s** |

The plain runs used [one set of options](benchmarks/december-2026/README.md#plain-llamacpp), not tuned, and calculate everything. This engine skips part of the work, see above.

And a look at the other side. The [llama.cpp pull request that added Ergo](https://github.com/ggml-org/llama.cpp/pull/33485) reports 23.3 tok/s on eight RTX PRO 6000 cards, untuned. This server writes 26, but it guesses ahead and skips part of the calculation, and their number does neither. Step for step the cards are about twice as fast. They also read 993 tokens a second, and this server about 95.

In December 2026 I searched for others who run models this big on ordinary server processors alone (25 searches, 259 published speeds) and found nobody above 20 tok/s. If you know one, please [open an issue](https://github.com/InfoSystemic/duck-duck-llama/issues). I'd like to link them here.

## Fast, but is it right?

- **The ledger test.** A made-up company moves to a new ERP. The two ledgers have about 37,000 lines each, and a script plants eight mistakes: a wrong vendor, an entry loaded twice, swapped digits. The model gets read-only SQL. It's told by how much accounts payable is off, not how many mistakes there are.
  - Mistral 5 Flash: six made-up companies, **48 of 48 found, no false alarms**, 11 to 23 minutes each. It ran in a slightly more exact and slower setting than in the table above.
  - Amazon Ergo: one company, 8 of 8, no false alarms, 29 minutes. Two earlier tries stopped early because of a mistake in the test script.
  - A small model for comparison, under the same rules (Qwen3.5-9B): none of the eight, and seven false alarms.
  - DeepSeek hasn't taken this test.
- **Code.** DeepSeek solves 155 to 160 of the 164 HumanEval tasks, one run per version. It's a well-known test, so it says little about how models rank.
- **What the speed costs.** On 512 multiple-choice exam questions, the fast DeepSeek versions lose 1 to 3 points against the original weights, depending on the settings. Mistral picks the same next word as plain llama.cpp in 94 to 96 % of the cases. Ergo agrees with its own full calculation in 89 %.
- **The cut-down Kimi is the weak one.** It solved 7 of 40 public tasks, Ergo 12, DeepSeek 17: [study](benchmarks/lossless-mxfp4-vs-pruned-q2k-20261215.md).

## What's here and what isn't

**Here:** patches for llama.cpp up to engine v15.5, launch scripts, tests, the [raw speeds](benchmarks/december-2026/README.md) of DeepSeek, Mistral and Ergo, and a long record of what didn't work.

**Not here:** the code and the lighter weights of the newer builds. So you can check v15.5 yourself. For the newer speeds there are only my raw measurements, and nobody outside has repeated them yet. An outside tester did run the September engine with GLM-5.3-Flash on a two-socket machine: [report](docs/independent-verification.md).

## Quick start (engine v15.5)

You need Linux, processors with AVX-512 VNNI (Xeon Cascade Lake or newer) and, for DeepSeek, a machine with at least 512 GB of memory.

```bash
git clone https://github.com/InfoSystemic/duck-duck-llama.git
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 0a069810e605f3d5486bfea489164dba46647614
git apply ../duck-duck-llama/patches/llama.cpp-b13005-sr950-hyper-v15.5.patch

cmake -S . -B build-hyper -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
  -DGGML_AVX512_VNNI=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build-hyper -j --target llama-server
```

Get the model, 441 GB from [unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF). Part 8 is left out on purpose: it's the big word table, and the smaller one from `engram/` takes its place.

```bash
R=unsloth/DeepSeek-V4.1-Flash-1214-GGUF
hf download $R --local-dir models --include "UD-Q4_K_XL/*" --exclude "UD-Q4_K_XL/*-00008-of-00009.gguf"
hf download $R --local-dir models \
  engram/DeepSeek-V4.1-Flash-1214-engram-Q5_K.gguf_file dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
```

Then check the files and start the server:

```bash
export LLAMA_SERVER=$PWD/build-hyper/bin/llama-server
export MODEL=$PWD/models/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf
export ENGRAM=$PWD/models/engram/DeepSeek-V4.1-Flash-1214-engram-Q5_K.gguf_file
export DRAFT=$PWD/models/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf

../duck-duck-llama/profiles/launch-deepseek-v41-flash-1214.sh --check
../duck-duck-llama/profiles/launch-deepseek-v41-flash-1214.sh        # serves on 127.0.0.1:8080
```

With two processors instead of four, add `DEVICES=CPU-NUMA0,CPU-NUMA1 TENSOR_SPLIT=1,1`. Set `THREADS` to the cores of one processor minus one. More: [engine v15.5 in detail](docs/engine-v15.5.md), [settings](docs/environment-variables.md), [Kimi](profiles/launch-kimi-k31-pro.sh) and [Qwen4](profiles/launch-qwen4-35b-a3b.sh) launchers.

## What it can't do

- **One conversation at a time.** Several people wait in line.
- **Reading takes time.** 100,000 new tokens take DeepSeek about three minutes, with the published engine seven to eight. After that it only reads what's new. Graphics cards read several times as fast, Ergo even ten times.
- **130 tok/s on ordinary text isn't possible on this memory.** A step reads about 8.8 GB of weights and brings about 2.6 right tokens, and the memory delivers 381 GB a second. That leaves 112 at the very best, without a single pause.
- **It wants the machine to itself.** Every processor core that another program uses makes DeepSeek about 1 % slower.
- **Other hardware is untested.** The full engine has only run on Cascade Lake Xeons. DDR5 Xeons and AMD EPYC are on the [list](docs/roadmap.md).

## How it works

1. **Every processor reads its own memory.** The weights are split over the four sockets, and only small results travel between them.
2. **The math runs on small numbers.** Own AVX-512 routines multiply 2-, 3- and 4-bit weights directly.
3. **It reads less.** A rough first look decides which parts of an expert matter for this word. The rest stays in memory, unread.
4. **It guesses ahead.** A small draft model proposes the next few tokens, and the big model checks them all in one step.
5. **Nobody waits for a slow thread.** What one thread hasn't started, another one takes over. That helps when other programs run on the machine.

The published engine has 1, 2 and 4. It has number 3 only as an option for Kimi, and number 5 is new.

## Read more

| | |
| --- | --- |
| [December 2026](docs/december-2026.md) | the newest builds: speeds, quality, mistakes, dead ends |
| [Engine v15.5 in detail](docs/engine-v15.5.md) | the published engine, with all its measurements |
| [Results](docs/results.md) and [methodology](docs/methodology.md) | selected measurements, and how to read them |
| [Model guides](docs/models/README.md) | DeepSeek, Kimi, GLM, Qwen, MiMo, one by one |
| [Hardware sizing](docs/hardware-sizing-and-deployment.md) | what fits into how much memory |
| [Case studies](docs/README.md) | how the hard problems were found and solved |
| [Roadmap](docs/roadmap.md) | open work |
| [Engineering archive](engineering/README.md) | dated snapshots of everything, failures included |

`python3 tools/check_repository.py` checks all files, checksums and links without a model.

## Who makes this

[InfoSystemic](https://infosystemic.com) sets up AI like this on companies' own servers, usually next to their ERP: [how that works, with a run you can click through](https://infosystemic.com/private-ai-assessment/).

It builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) and GGML, on the publishers of the models, and on named contributors: [provenance](docs/provenance.md), [patch attribution](patches/ATTRIBUTION.md). The engineering was done with AI tools. My own material is under the [MIT license](LICENSE); model weights stay under their own licenses. To cite it: [CITATION.cff](CITATION.cff). To contribute: [CONTRIBUTING.md](CONTRIBUTING.md).
