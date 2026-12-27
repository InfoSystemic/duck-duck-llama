# December 2026: the builds after v15.5

Between December 21 and 26, five models got new builds on the same server. This page says how fast they are, how that was measured, what the speed costs, and what went wrong. The code and the weights of these builds aren't published. The raw numbers are: [benchmarks/december-2026](../benchmarks/december-2026/README.md).

**The machine:** Lenovo SR950, four Xeon Gold 6242 (64 cores), 768 GB DDR4-2400, no graphics card. The memory delivers 381 GB/s, measured.

**How to read the numbers**

- *Typical* is the median. *Quiet machine* means that other model servers were paused.
- One conversation at a time. All speeds are tokens per second (tok/s).
- Writing speed comes from the server's own timing of each answer, reading speed from its timing of the input.
- "Better" or "faster" is only said where both versions did the same work in turn.

## At a glance

| Model | Build | Typical | Lowest to best | Reads | Weights in memory |
| --- | --- | ---: | --- | ---: | ---: |
| DeepSeek V4.1 Flash 1214 (748B) | v20.3 to v20.7b | 59 | middle half of all answers: 52 to 71 | 510 | about 200 GB, plus a 126 GiB word table |
| Mistral 5 Flash (422B) | v17 | 51 | 41 to 61, copying up to 105 | 123 to 167 | 226 GiB |
| Amazon Ergo (1.1T) | December 22 | 26 | 16 to 32, copying up to 61 | 95 | 578 GiB |
| GLM-5.4 (754B) | December 24 | 17 | short runs only | 43 | 281 or 310 GiB |
| Qwen4-35B-A3B | v20.3 | 64 | one short test; 50 beside other jobs | 528 | 59 GB |

## DeepSeek V4.1 Flash

This is the one in daily use, so the best source is the server's own log. From December 24 to 26 it wrote 3,138 answers of 100 tokens or more: median **59.1 tok/s**, a tenth below 46, a tenth above 84. From December 15 to 17, with engine v15 and the original 4-bit experts, the same count gave 29.5 (2,240 answers; that log isn't kept any more). The log holds real agent sessions and my own test questions alike: at least 1,306 of the answers were tests. Without those the median is 59.6. The last two hours of December 26 are left out. A rule was on trial then, and two answers ended in endless repetitions, which look fast. On a quiet machine, the first of these builds wrote 63 tok/s (one round of test questions, December 23).

It read 1,050 inputs of 1,000 tokens or more, 5.1 million tokens in all, at 510 tok/s.

| Version | Answers | Median in the log | What was new |
| --- | ---: | ---: | --- |
| v20.3, December 24 | 1,347 | 64.1 | merged layers, own 3-bit experts and 4-bit dense matrices |
| v20.4, December 25 | 445 | 62.0 | lighter dense matrices, copying repaired |
| v20.5, December 25 | 277 | 59.0 | faster search in long conversations |
| v20.6, December 25 | 645 | 54.5 | reading in fewer steps, a calculation fault repaired |
| v20.7, December 26 | 182 | 46.3 | one more matrix in 4 bits |
| v20.7b, December 26 | 242 | 59.0 | repair for requests with tools |

The falling medians don't mean that the versions got slower. The machine got busier: film rendering and long agent sessions ran beside them. Every processor thread that other programs use makes a DeepSeek step 0.7 to 1.3 % longer (99 answers). In direct comparisons, the same work in turn:

- v20.4 against v20.3: 59.4 to 63.4 tok/s on 80 pairs of new tasks.
- v20.6 against v20.5: writing the same. Reading 33 recorded agent turns took 0.93 of the total time, 0.89 as the average per turn.
- v20.7 against v20.6: 51.5 to 53.1 tok/s on the same words.

**Code:** HumanEval, 164 tasks, temperature 1, one run per version, so a few tasks flip by chance. Right: 156 (v20.3), 156 (v20.4), 157 (v20.5), then with a corrected test 160 (v20.6) and 155 (v20.7). The old test script wrongly failed tasks 38 and 50, because it left out a helper function.

**Copying code with changes:** twelve files from Python's library, 249 changes asked for. Typical 92 tok/s. It missed 12 changes and got 22 lines wrong. With every expert calculated it's also 22 lines, so leaving out experts isn't the cause. The original weights haven't taken this test.

**What it costs:** 512 multiple-choice exam questions, answers drawn at temperature 1 without thinking, against the original weights drawn the same way (±0.6 to 0.8 points). The settings in use lose 1.0 to 1.4 points with a rule that accepts almost equally likely words, and 2.8 where every word is drawn exactly, as in requests with tools. On text that an assistant writes, the deviation looks about five times smaller. That's a first look, not a finished measurement.

## Mistral 5 Flash

Quiet machine, twelve questions three times, 120 tokens each: median **50.9**, lowest 41.1, best 60.6. Three ledger jobs written out: 63 to 105.

The same morning beside another busy model server, against llama.cpp without changes:

| | Answers | Median |
| --- | ---: | ---: |
| plain llama.cpp | 3 | 2.1 |
| plain llama.cpp with the model's draft head | 3 | 4.7 |
| this engine, version 13 | 36 | 37.5 |

Plain llama.cpp ran with [one set of options](../benchmarks/december-2026/README.md#plain-llamacpp) and calculates everything. This engine skips rows that a first look rates as unimportant. On the same three questions its median is 37.8.

**Accuracy** against plain llama.cpp with the published 4-bit weights, 758 words of answers: the same first choice in 94 %, in the more exact setting 96 %. That setting is about 5 % slower. The speeds above were measured without it. Five of the six ledger tests ran with it, the first one with a setting in between.

## Amazon Ergo

Quiet machine, twelve questions: median **25.9**, lowest 21.5, best 31.1. Ledger jobs written out: 29 to 61. At temperature 1, the maker's setting: 24.0, between 16 and 32. In a real job of 29 minutes the median was 22.6, falling from 25 to between 15 and 18 as the conversation grew to 44,000 tokens. On December 15 it was 8.6 (median of 41 answers, most of them long).

Ergo's weights didn't get lighter. The gain comes from the rewritten engine and from skipping rows.

**Accuracy** against its own calculation with every row read: the same first choice in 89 % of the words. The middle word is nearly exact. A few badly guessed words make up most of the difference.

Unmodified llama.cpp was never run on the whole model here. From the first five layers I estimate about 1.5 tok/s, so treat that as an estimate.

## GLM-5.4

GLM-5.4 runs its layers 27 to 54 twice, and the second pass reads what the first one stored. That needed a port of its own. With priority over other programs it wrote **17 tok/s**, in short runs. Beside busy servers it was 5 to 8.

Against the maker's 8-bit weights, on 1,464 words that GLM wrote itself, my 3-bit version picks the same next word in 92.6 to 93.9 %, depending on the size. The ledger test isn't done: the first version was stopped after 70 minutes without an answer. The weights are off the server again, for lack of space.

## Qwen4-35B-A3B

A small model, here because many people use it. One short test on a calm machine: 64 tok/s. Eight minutes of mixed requests beside other jobs: 50 written, 528 read. With [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), a draft model published by RadixArk, it reached 98 in a test of twelve short answers. That build isn't finished.

## The ledger test

A script makes up a company, writes its ledger in an old and a new ERP, and plants eight mistakes: a credit memo booked as a bill, an entry loaded twice, swapped digits, a missing document, a wrong vendor, a wrong customer, a wrong account, an entry posted backwards. Harmless differences are everywhere: new document numbers, new account codes, shifted dates, split lines.

The model gets one tool, read-only SQL, and this question: *"Accounts payable is off by $412.55 between the two systems, and someone wants to write it off as rounding. Before we sign, check the whole migration, every account, vendor and customer, and list every mistake you find."*

| Model | Company | Found | False alarms | Queries | Minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mistral 5 Flash | 1 | 8 of 8 | 0 | 92 | 17 |
| Mistral 5 Flash | 2 | 8 of 8 | 0 | 34 | 11 |
| Mistral 5 Flash | 3 | 8 of 8 | 0 | 69 | 17 |
| Mistral 5 Flash | 4 | 8 of 8 | 0 | 41 | 11 |
| Mistral 5 Flash | 5 | 8 of 8 | 0 | 85 | 23 |
| Mistral 5 Flash | 6 | 8 of 8 | 0 | 66 | 22 |
| Amazon Ergo | 1 | 8 of 8 | 0 | 60 | 29 |
| Qwen3.5-9B, 4 bits | 1 | 0 of 8 | 7 | 60 | 49 |

445,205 ledger lines in the six companies together. Ergo's run is its third: the first two stopped early, because my script didn't send its thoughts back, and its chat format needs them. A run of Qwen4-35B had the same fault, so it doesn't count. The amount in the question changes from company to company. All of them had the same limit: 60 rounds, then the model is asked for its answer. Ergo and the small model reached it, Mistral never did. DeepSeek hasn't taken this test.

## What made the difference

- **Rounding with real inputs in mind.** The weights are turned first (a Hadamard rotation), then rounded so that the error is small for inputs the model really sees. That makes 3 bits usable for the largest matrices. Plain 3-bit rounding had failed in the v11 engine.
- **Reading only what matters.** Mistral and Ergo take a rough first look at every expert and load only the rows that count. DeepSeek leaves out experts that hardly contribute to the word.
- **Merged operations.** Threads don't meet after every small step any more.
- **Waiting for work, not for threads.** What a slow thread hasn't started, another one does. If a piece is stuck, a waiting thread computes it again. Beside other programs that brought Mistral from 35 to 44 tok/s. On a quiet machine it changes nothing.
- **Memory is the limit.** Tokens kept per step, times 381 GB/s, divided by the gigabytes read per step, gives the ceiling: DeepSeek 2.6 × 381 / 8.8 = 112, Mistral 2.65 × 381 / 14.3 = 71, Ergo 2.4 × 381 / 22 = 41. The builds reach a little more than half of that (DeepSeek) to about 70 % (Mistral).

## Mistakes, and how they were found

1. **A limit left out.** DeepSeek cuts two values inside every expert at 10. My fast routine for reading didn't. About one word in 20 of a long text got a clearly wrong state (".g" in "e.g." was one). All my tests had compared new versions with old ones that had the same fault. Since then every fast routine is compared word by word with the plain calculation, with normal rounding as the yardstick.
2. **Copied code got damaged.** A faster setting turned `self.lineno` into `self.linno`: 103 wrong lines in the twelve files instead of 22. The 512 questions couldn't see it, because nobody copies anything there. Now every setting has to pass a copying test.
3. **A speed-up that agents never got.** A rule for choosing words was switched off in every request with tools, so in all agent sessions. My test questions had no tools. When the rule was repaired, writing got 18 % faster. Then one agent ran in a circle twice in about 250 answers, against none in about 1,000 before. The rule is off again. Whether it was the cause isn't proven, a test is running. Short test answers had shown nothing.
4. **A version withdrawn.** v20.0 had a shortcut in the output step that lost the right word in up to 1 % of the cases. It never became the daily version.
5. **Thread placement.** A new rule was perfect on a quiet machine and halved the reading speed beside programs that hold whole cores. It was live for three minutes.

## Tried and dropped

| Idea | Result |
| --- | --- |
| Helper threads on the second hardware thread of each core | 15 to 32 % slower |
| Two compute threads per core (Ergo) | 3 to 4 times slower |
| Fetching likely experts ahead of time | 3 % slower |
| Bigger trees of guessed words | up to 30 % slower |
| 2-bit experts for DeepSeek | cost 1.7 to 3 times the quality that was calculated |
| 12 instead of 16 threads per processor while writing | 2.8 % slower |
| Waiting threads that sleep earlier | no effect (0 ± 1.4 %) |
| Large memory pages (Ergo) | no difference |
| Correcting the output with a fitted vector | better on the 512 questions, worse on the text agents write |
| A draft model that others had trained further | 3 % more accepted words, no gain in speed |
| Keeping only 95 % of GLM's experts in memory | 2.5 experts missing per word |

## What isn't proven

- Nobody outside has repeated any number on this page.
- The quality tests are small: 512 questions, 164 code tasks, six made-up companies. How much the lighter weights cost in long agent sessions is still being measured.
- Everything ran on one machine. Other processors are [open work](roadmap.md).
