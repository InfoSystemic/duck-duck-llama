# Raw rows, December 21 to 26, 2026

The numbers behind [December 2026](../../docs/december-2026.md) and the front page. Texts, times of day and paths were left out. Speeds and milliseconds are the server's own timing of the writing (or reading) part of a request.

| File | What it holds |
| --- | --- |
| [deepseek-server-log.csv](deepseek-server-log.csv) | the speed of every answer of 100 tokens or more and of every input of 1,000 tokens or more, December 24 to 26, by version. Lengths are left out, because real sessions are among them. The inputs came to 5,127,836 tokens, read at 510 tok/s in all. The last two hours of December 26 are left out: a rule was on trial then, and two answers ended in endless repetitions, which look fast |
| [deepseek-v20.6-against-v20.5.csv](deepseek-v20.6-against-v20.5.csv) | the same work given to both versions in turn: new tasks, long conversations, 33 recorded agent turns (reading them took 185.8 seconds with v20.5 and 173.5 with v20.6) |
| [deepseek-humaneval.csv](deepseek-humaneval.csv) | 164 code tasks for five versions: right or wrong, tokens, time |
| [deepseek-copy-with-changes.csv](deepseek-copy-with-changes.csv) | twelve files from Python's standard library, copied with changes |
| [mistral-5-flash.json](mistral-5-flash.json) | quiet machine, busy machine, and plain llama.cpp on the same morning |
| [amazon-ergo.json](amazon-ergo.json) | quiet machine, four sets of questions |
| [ledger-tests.json](ledger-tests.json) | the eight runs of the ledger test that count |

## Conditions

| File | Version and date | Machine |
| --- | --- | --- |
| deepseek-server-log.csv | v20.3 to v20.7b, December 24 to 26 | the live server beside other programs. At least 1,306 of the 3,138 answers are test questions: 161 are the code test, 1,145 have exactly 200, 300 or 400 tokens. Without them the median is 59.6 |
| mistral-5-flash.json | quiet: v17, December 23, evening. Busy: v13, the same morning | quiet: the other model server paused. Busy: that server writing the whole time |
| amazon-ergo.json | December 22, evening | the machine to itself |
| ledger-tests.json | December 22 to 23 | Ergo with the machine to itself, the others beside other programs |

There are no rows here for GLM-5.4, Qwen4, the 512 questions, or the comparison with the original weights.

## Plain llama.cpp

Unmodified, commit `5c9cd37`, December 2026, with the published 4-bit files in memory:

```bash
llama-server -m NemoChonk-Flash-422B-A24B-Preview-MXFP4-00001-of-00003.gguf \
  -c 8192 -np 1 -t 64 --numa distribute --no-repack --fit off --jinja
# with the draft head, add:
#   --spec-draft-model mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf --spec-type draft-mtp --spec-draft-n-max 3
```

Three questions with 64 tokens of answer each. This is one set of options, not a search for the best one. `--no-repack` is what publishers of such large files recommend on machines without a graphics card, because repacking needs a second copy of the weights.

## Check a median

Where a file has tokens and milliseconds instead of a speed: tokens divided by milliseconds, times 1,000.

```python
import csv, statistics
rows = csv.DictReader(open("deepseek-server-log.csv"))
print(statistics.median(float(r["tok_per_s"]) for r in rows if r["kind"] == "write"))
```
