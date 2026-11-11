# ASR errors versus agent score (200 validation cases)

Written November 7, 2026. Reproduce with `python -X utf8 -m codes.evaluation.asr_error_analysis` from the repo root
(train-only diagnostic: it reads gold text for analysis, never for inference, and writes
`reports/asr_error_per_case.json`).

Inputs: ASR text from `reports/validation-asr-v1` (651 clips: 200 requests, 451 history), gold text from `data/train`,
and per-case scores of the Ollama `qwen3.5:4b` fresh-ASR run (`reports/validation-agent-dev`, local score 16.96).

## 1. What kind of errors the ASR makes

| Measure | Result |
|---|---|
| WER, project metric (all 651 clips) | 3,301 / 9,449 = **34.93%** |
| WER after converting Vietnamese number words to digits on both sides | 3,237 / 9,296 = **34.82%** |
| Current requests whose text exactly equals gold after normalisation | **2 of 200** |

Number formatting is **not** the problem: converting spoken numbers changes WER by about 0.1 point. (This corrects an
earlier statement that the WER mostly overstates real errors; the number converter is approximate, but the effect is
small.)

Where the word edits fall (current requests, after number normalisation):

| Edit class | Share |
|---|---:|
| Ordinary words (misheard or merged syllables) | 67.0% |
| Number or time tokens | 16.5% |
| Capitalised words in gold (names, kin terms, brands, acronyms) | 14.9% |
| Negation words | 1.6% |

History clips look the same (68.3% / 16.8% / 13.7% / 1.2%).

Typical failures: `SJC` → `sexy`, `S+ Sport` → `aston park`, `Hương` → `hưng` / `hướng`, `tám giờ tối` → `tán cho tới`,
`SMS` → `ét mét`.

## 2. How agent score follows the text quality (agent held fixed)

| Request text | Cases | Local score /100 | State match |
|---|---:|---:|---:|
| WER 0 | 2 | 83.3 | 100% |
| WER 0 to 15% | 16 | 33.1 | 43.8% |
| WER 15 to 30% | 63 | 21.8 | 39.7% |
| WER 30 to 50% | 81 | 13.2 | 28.4% |
| WER above 50% | 38 | 6.6 | 18.4% |

| Request content | Cases | Score /100 | State match |
|---|---:|---:|---:|
| No number in request | 60 | 30.9 | 46.7% |
| All numbers preserved | 85 | 15.3 | 29.4% |
| A number lost or changed | 55 | 4.2 | 20.0% |
| No capitalised word | 86 | 23.8 | 40.7% |
| All capitalised words preserved | 45 | 24.5 | 33.3% |
| A capitalised word lost or changed | 69 | 3.6 | 20.3% |
| **All numbers and names preserved** | 100 | **29.1** | 43.0% |
| **Anything lost** | 100 | **4.8** | 21.0% |

## 3. How to read this

- Score falls steadily as WER rises, and cases where a number or name is lost score about 4 against about 29 when
  everything survives.
- This is a correlation, not proof of cause. Requests with more numbers and names are also longer, with more calls, so
  they are harder even for a perfect recognizer. The per-case gold-text run (needed to separate the two) is not on
  disk here: `reports/validation-agent-v1` does not exist locally.
- The errors are spread over ordinary words, which points to the recognizer's acoustic quality (a small model, noisy
  Vietnamese speech, brand and acronym words) rather than to text formatting. Normalising numbers will not recover the
  lost points.
- The regenerated `validation-asr-v1` has 3,301 word edits against the 3,297 recorded on November 5, so it is nearly
  identical. The differing file hash is probably caused by the per-sample timing fields stored in the file; I haven't
  confirmed that.

## 4. Suggested next experiment

Compare WER and the number/name preservation rates above on the same 651 clips for a larger Vietnamese Whisper-class
model, before running the agent. Size budget: the total must stay under 6B parameters, and Qwen3.5-4B already uses
about 4.66B, which leaves about 1.3B for ASR. PhoWhisper-medium (about 0.77B) would fit; a 1.5B large model would not.
Check the model sizes and release dates yourself before relying on them; I have not verified them here.
