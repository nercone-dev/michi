# Michi 1 data

Which data the Michi 1 models train on, why, and what was rejected. How to
prepare it is in `docs/training.md` ("Prepare the data"); how much of it
each run reads is in `michi-1-plan.md` ("Compute budget").

## Licensing rules

Every source below was checked on 2026-11-30 (Hugging Face API and dataset
card: license, gating, size; for generated data, the generator model from
the card or its paper). Licensing rules, beyond "the dataset's license
allows training and redistributing a CC BY 4.0 model":

- **No outputs of models whose terms restrict training other models**:
  OpenAI, Anthropic and Google Gemini outputs.
- **No Llama outputs** (Llama 3.1/3.3 license §1.b.i: a distributed model
  trained on them must have a name beginning with "Llama"), including
  Llama-based Nemotron models. Several popular sets are excluded for this
  alone.
- Allowed generators: DeepSeek-R1/R1-0528/V3 (MIT), Qwen3, QwQ-32B,
  Qwen2.5 up to 32B (Apache-2.0), gpt-oss (Apache-2.0), Mixtral
  (Apache-2.0), Phi-3/4 (MIT). Qwen2.5-72B outputs need "Built with Qwen" on
  the model card; none are used below.
- No NC/ND data, and nothing whose generator is undisclosed (it might be one
  of the above).
- Every source is credited on the model card; CC BY-SA sources (Wikipedia,
  StackExchange) are listed as such.

## Mixtures

Mixtures are set by the amount of each source written into a data
directory: `michi prepare` writes shards, and training draws windows
uniformly from all shards of the directory. So the shares below are shares
of the bytes put into the directory.

**Pretrain pool** (`data/pretrain/train`, about 45B tokens, ~90 GB of
shards). All four models draw from this one pool with different seeds
(1001–1004); the chain sees it less than twice in total (see "Compute
budget"). Repeating data up to about 4 epochs costs little (Muennighoff et
al., 2023, "Scaling Data-Constrained Language Models").

The pool was re-selected on 2026-11-30 for two goals: more of the
specialisation (code, mathematics, science) per byte, and more learning
per byte, because bytes are what the GPU time buys. The second goal is
why rewritten (synthetic) web text replaces half of the general web:
rephrasing web documents into structured forms (FAQ, tutorial, table,
mathematics problems) beat curated web text at equal tokens in a study at
10B+ tokens per arm, and small (1B-class) rewriting models were as good as
large ones (Niklaus et al. 2026, FinePhrase, arXiv 2604.13977: quality
peaked around 1B parameters, a 1B rewriter beat a 27B one, and the prompt
mattered more than the rewriter's size); rewriting gave about 1.5x data
efficiency in another study (Megadocs, arXiv 2603.18534: 1.48x for plain
rephrasing, levelling off, 1.80x with a "latent thoughts" variant). Most
of this evidence is in preprints, and when synthetic data helps is still
not well understood (BeyondWeb, arXiv 2508.10975), so the rewritten share
stays at about half of the general text. The original documents stay in
the mix, because rephrased text alone narrows the style the model sees.

FinePhrase has four configurations (faq 148.1B tokens, math 98.4B, table
92.4B, tutorial 147.4B). Its card says ODC-By (the paper and its Space say
CC BY 4.0); its source, FineWeb-Edu, is ODC-By under Common Crawl's terms.

| share | source | content | license |
|-------|--------|---------|---------|
| 13% | `HuggingFaceFW/fineweb-edu` | English educational web | ODC-By |
| 15% | `HuggingFaceFW/finephrase` | FineWeb-Edu rewritten as FAQ, tutorial, table and math-problem documents by SmolLM2-1.7B-Instruct (486B tokens) | ODC-By |
| 18% | `common-pile/stackv2_edu_filtered` | educational code (Stack-Edu filter, openly licensed repositories only) | per file, open licenses |
|  6% | `tokyotech-llm/swallow-code-v2` | Python from The Stack v2, rewritten for clarity by Qwen3-235B-A22B-Instruct-2507 (49.8B tokens) | Apache-2.0 (The Stack v2 terms apply to the sources) |
|  3% | `OpenCoder-LLM/opc-fineweb-code-corpus` | code-related web | MIT |
|  7% | `HuggingFaceTB/finemath` (finemath-3plus) | mathematics web | ODC-By |
|  6% | `tokyotech-llm/swallow-math-v2` | FineMath rewritten as textbooks and Q&A by Qwen3-235B | Apache-2.0 |
|  4% | `LLM360/MegaMath` (Web and Code parts only) | mathematics web and code | ODC-By |
|  6% | `allenai/peS2o` | scientific papers | ODC-By |
|  4% | `common-pile/arxiv_papers_filtered` | arXiv full texts under CC BY, CC BY-SA or CC0 (LaTeXML → text) | per paper, open licenses |
|  4% | `HuggingFaceFW/finepdfs-edu` (eng_Latn) | educational PDFs (FinePDFs filtered by a classifier trained on Qwen3-235B labels) | ODC-By |
|  2% | `common-pile/stackexchange` | Q&A (mathematics, physics, computer science) | CC BY-SA |
|  2% | `HuggingFaceFW/finewiki` (en, ja) | encyclopaedia (2025 dump) | CC BY-SA 4.0 / GFDL |
|  5% | `hotchpotch/fineweb-2-edu-japanese` | Japanese educational web | ODC-By |
|  2% | `HuggingFaceFW/finepdfs-edu` (jpn_Jpan) | Japanese educational PDFs | ODC-By |
|  2% | `HuggingFaceTB/smollm-corpus` (cosmopedia-v2) | synthetic textbooks (Mixtral) | ODC-By |
|  1% | `hpprc/llmjp-kaken` | Japanese research-grant texts | CC BY 4.0 |

By area: code 27%, mathematics 17%, science 14%, general educational
text 28% (half of it rewritten), Japanese 8%, reference and Q&A 4%,
textbooks 2%.

Changes from the first selection, and why:

- Added FinePhrase (above), and halved FineWeb-Edu (30% → 13%).
- Dropped `mlfoundations/dclm-baseline-1.0` (7%): broad web, the least
  related to the specialisation, and FineWeb-Edu and FinePhrase cover
  general English.
- Added SwallowCode-v2 (its generator, Qwen3-235B-A22B-Instruct-2507,
  is Apache-2.0; checked on the card on 2026-11-30). The rewritten code is
  Python only, so it stays at 6% next to the multi-language Stack-Edu.
  SwallowCode v1 is not usable: it is under the Llama 3.3 Community
  License.
- Code comes from `common-pile/stackv2_edu_filtered` rather than
  `HuggingFaceTB/stack-edu`: it carries the file contents, while Stack-Edu
  lists files to download separately from Software Heritage, and it keeps
  only openly licensed repositories.
- Added openly licensed arXiv papers (mathematics, physics, computer
  science in full text), and replaced FinePDFs by its educational subset
  FinePDFs-Edu (the card reports better benchmark results than FinePDFs).
- Considered and not taken: the Olmo 3 Dolmino pool
  (`allenai/dolma3_dolmino_pool`): several parts are outputs of Llama,
  GPT-4.1 or Gemini, and the generators of CraneMath and CraneCode are not
  stated on the card; `nvidia/Nemotron-CC-Math-v1` (NVIDIA data
  agreement, as for Nemotron-CC below).

**Media in the pretrain pool** (about 1% of its tokens, ~0.5B media tokens).
Media tokens are input only, so they teach the model to use images and
audio for the text that follows (captions, transcripts). Their payloads take
192 (image) or 128 (audio) bytes per token on disk, which is what limits
this share: ~0.5B media tokens are ~80 GB of payloads.

| source | content | tokens per item | license |
|--------|---------|-----------------|---------|
| `wikimedia/wit_base` | Wikipedia images with reference and caption text (en, ja and others) | 1,024 at 256x256 | CC BY-SA 4.0 (images: Wikimedia Commons licenses) |
| `google/docci` | photos with long human-written descriptions | 1,024 at 256x256 | CC BY 4.0 |
| COCO 2017 captions, images filtered by their license id (CC BY, CC BY-SA, public domain, "no known copyright" only) | photos with five captions | 1,024 at 256x256 | annotations CC BY 4.0 |
| `openslr/librispeech_asr`, `parler-tts/mls_eng` (a subset), `mythicinfinity/libritts_r` | English read speech with transcripts | 50 per second | CC BY 4.0 |
| `google/fleurs` (en_us, ja_jp) | read speech with transcripts | 50 per second | CC BY 4.0 |
| `amphion/Emilia-Dataset`, **Emilia-YODAS part only** (ja and en) | spontaneous speech with transcripts (about 1,100 h of Japanese) | 50 per second | CC BY 4.0 (the other Emilia part is CC BY-NC: excluded) |

Format the pairs as conversations (`other`: the image or audio and a
request such as "Describe the image." or "Transcribe."; `self`: the caption
or transcript), so that the same data also prepares for SFT. Resize images
to multiples of 8 (256x256 for photos; up to 384x384 for documents and
charts, 2,304 tokens) and resample audio to 16 kHz mono before writing the
JSONL.

**Anneal pool** (`data/anneal/train`, about 6B tokens). Higher-quality
subsets plus some conversations, so that the turn and thought structure is
not new at SFT time:

| share | source |
|-------|--------|
| 15% | fineweb-edu, score ≥ 4 |
| 10% | FinePhrase, `tutorial` and `math` configurations |
| 14% | stackv2_edu_filtered, int_score ≥ 4 |
|  6% | swallow-code-v2 |
|  6% | `OpenCoder-LLM/opc-annealing-corpus`, `algorithmic_corpus` only (the synthetic parts have an undisclosed generator) |
| 11% | finemath-4plus |
|  6% | swallow-math-v2 |
| 12% | conversations from the SFT sources (below), as `turns` records |
|  6% | peS2o |
|  4% | arXiv papers (above) |
|  3% | finepdfs-edu (en, ja) |
|  2% | finewiki |
|  2% | fineweb-2-edu-japanese, top scores |
|  3% | media pairs: WIT, DOCCI, LibriSpeech, Emilia-YODAS (ja), MLS, other items than in the pretrain pool (not COCO or FLEURS, which the pretrain pool reads to the end) |

**Medium's anneal pool** (`data/anneal-codemath/train`, about 4.5B
tokens): the anneal pool with code and mathematics weighted up, for
Medium's role:

| share | source |
|-------|--------|
| 20% | stackv2_edu_filtered, int_score ≥ 4 |
| 10% | swallow-code-v2 |
|  8% | opc-annealing-corpus `algorithmic_corpus` |
| 18% | finemath-4plus |
| 10% | swallow-math-v2 |
| 12% | conversations from the SFT sources, code and mathematics reasoning first |
|  6% | FinePhrase `math` configuration |
|  6% | fineweb-edu, score ≥ 4 |
|  6% | peS2o and arXiv papers |
|  2% | finewiki |
|  2% | fineweb-2-edu-japanese, top scores |

**Large's anneal pool** (`data/anneal-long/train`, about 6B tokens, at
24,576-byte windows): half long documents, half the anneal pool's short
mix, so that short-context quality is kept while the context is extended:

| share | source |
|-------|--------|
| 50% | the anneal pool's mix (above) |
| 20% | code repositories: stackv2_edu_filtered files of one repository concatenated (README first, then by path) |
| 15% | peS2o full papers, finepdfs documents of at least 12K bytes (en, ja) |
| 10% | finewiki articles of at least 12K bytes |
|  5% | long conversations (multi-turn, tool calls) from the SFT sources, only those longer than 12,288 bytes |

The windows draw from the whole stream, so long documents fill whole
windows only when they are written as single records; keep each long
document in one JSONL record.

**SFT** (`data/sft/train`, about 0.6B tokens seen twice), prepared with
`--format jsonl --loss-roles self`. Reasoning traces go into `thoughts`,
the final answer into `contents`; tool data is converted to the convention
of `docs/inference.md` ("Tools").

| share | source | purpose | generator | license |
|-------|--------|---------|-----------|---------|
| 18% | `nvidia/OpenMathReasoning`, `nvidia/Nemotron-Math-v2` | math chain-of-thought | DeepSeek-R1, QwQ-32B; gpt-oss-120b | CC BY 4.0 (some Nemotron-Math prompts CC BY-SA 4.0) |
| 16% | `nvidia/OpenCodeReasoning-2`, `nvidia/Nemotron-Competitive-Programming-v1` | code chain-of-thought | DeepSeek-R1 / R1-0528, QwQ | CC BY 4.0 |
|  8% | `nvidia/OpenScienceReasoning-2`, `nvidia/Nemotron-Science-v1` | science chain-of-thought | DeepSeek-R1-0528; gpt-oss-120b | CC BY 4.0 |
|  6% | `open-r1/Mixture-of-Thoughts` (math and code only) | reasoning | DeepSeek-R1 | see card |
|  8% | `HuggingFaceTB/smoltalk2`: Qwen3-32B `_think` regenerations of clean prompts, s1k-1.1 | general reasoning chat | Qwen3-32B, R1 | Apache-2.0 (new parts) |
|  8% | `OpenAssistant/oasst2`, `CohereLabs/aya_dataset`, `llm-jp/llm-jp-instructions`, `llm-jp/oasst2-33k-ja` | human-written chat (en, ja and others) | humans (ja: DeepL translation) | Apache-2.0 / CC BY 4.0 |
|  6% | `llm-jp/magpie-sft-v1.0` | Japanese instructions | calm3-22b, Qwen2.5-32B | Apache-2.0 |
| 12% | `Salesforce/xlam-function-calling-60k`, `nvidia/When2Call`, `nvidia/Nemotron-Agentic-v1` | tool calling, when not to call, multi-turn agents | DeepSeek-V2/Coder, Mixtral; Mixtral; Qwen3, gpt-oss | CC BY 4.0 (xlam gated, auto-approved) |
| 10% | `HuggingFaceM4/the_cauldron` subsets VQAv2, TextVQA, Localized Narratives, VSR; `facebook/textvqa`; `google/docci` | visual questions, OCR, description | humans | CC BY 4.0 |
|  8% | LibriSpeech, FLEURS, Emilia-YODAS | transcription, spoken questions | humans | CC BY 4.0 |

Excluded SFT data (all checked): `allenai/tulu-3-sft-mixture` and
`HuggingFaceTB/smoltalk` (mostly GPT-4/GPT-3.5/Claude or Llama outputs;
their clean parts, OASST and Aya, are taken directly),
`NousResearch/hermes-function-calling-v1` (undisclosed generator, includes
Glaive data), `a-m-team/AM-DeepSeek-R1-Distilled-1.4M` (CC BY-NC),
`Salesforce/APIGen-MT-5k` (CC BY-NC), PixMo and CoSyn (Claude/GPT-4o
generated; images of unknown license), olmOCR-mix (GPT-4.1), ChartQA (GPL),
ScienceQA (CC BY-NC-SA), the Llama-generated rows of
`nvidia/Llama-Nemotron-Post-Training-Dataset`, and OpenThoughts3's
OpenMath-2 and organic-chemistry parts (Llama-3.1-405B; GPT-4o-mini).
`Agent-Ark/Toucan-1.5M` (MCP tool trajectories, Apache-2.0) is a candidate
once its per-row generators are checked.

Conversations longer than one window (12,288 bytes; 24,576 for Large's
SFT) are cut by the window and lose their ending; drop them instead (most
long reasoning traces; Large keeps more of them).

**Embedding pairs** (`data/pairs/train`, `--format groups`):

| source | content | license |
|--------|---------|---------|
| `sentence-transformers/all-nli` (triplet) | NLI with hard negatives | SNLI CC BY-SA 4.0, MultiNLI mixed open |
| `sentence-transformers/natural-questions` | question → Wikipedia passage | CC BY-SA 3.0 |
| `allenai/gooaq` | question → answer | Apache-2.0 |
| `common-pile/stackexchange` | duplicate questions, title → body | CC BY-SA |
| `sentence-transformers/codesearchnet` | docstring → code | per-repository licenses |
| `cl-nagoya/ruri-v3-dataset-ft` | Japanese retrieval and paraphrase (no MMARCO) | per subset (CC BY-SA, Apache-2.0, CC BY 3.0) |

`hpprc/emb` is no longer used: its MMARCO subset derives from MS MARCO.

## How the pools are built

`tools/michi-1-data` builds every pool above (`pools.py` holds the
shares, `sources.py` where each source is and how a row becomes a
record). Decisions made while writing it, checked on 2026-12-04 against
the files and cards on Hugging Face:

- **Streaming instead of downloading.** Each part reads its source's
  files over HTTP until its share is full, and reads only the parquet
  columns it uses (WIT carries a 2048-dimension embedding per image that
  would otherwise be most of the transfer). The connection to Hugging
  Face's CDN (in the US) gave about 10–19 MB/s on one connection and no
  more on several from `nercone-desktop`, while a server in Japan gave
  80 MB/s: the limit is on the way to the CDN, so the pools are built a
  few parts at a time, not with many parallel downloads.
- **No overlap between pretraining and annealing.** The pretraining pool
  reads each source from its first file, the annealing pools from its
  last; with the shares above the two never meet for the large sources.
  Sources the pretraining pool reads to the end (COCO under its licence
  filter, FLEURS: both parts end short) are therefore not in the
  annealing pools at all: reading them in reverse would give the same
  records. Found by a review after the pretraining pool was built.
- **Validation records are held out everywhere.** A record whose hash
  falls in 1/256 of the hash space never goes into any training file of
  any pool. The alternative, the first records of each source, would let
  an annealing pool that reads the same source to its end train on the
  pretraining validation set.
- **Shares are in tokens**: bytes of text plus media tokens, plus a small
  per-turn estimate for conversations, as `michi prepare` counts them.
- **SwallowCode-v2** is `stage5-auto-format/python/medium` (the card's
  `swallowcode-v2` configuration); **SwallowMath-v2** is `stage3-qa` and
  `stage3-textbook` (Qwen3-235B-A22B); its ablation folders (some made
  with Qwen3-30B) are not used.
- **MegaMath**: only `megamath-web`. `megamath-code` holds metadata of
  Stack v2 files without their contents, and `megamath-web-pro` and the
  synthetic parts are rewritten by models; so "Web and Code parts" is in
  practice the Web part.
- **FinePhrase** rows carry the source document in `text` and the
  rewrite in `rollout_results`; the rewrite is used, and rows whose
  rewrite did not finish (`finish_reason` other than `stop`), is shorter
  than 200 characters or is "No answer" are dropped.
- **peS2o**: version 3, the newest.
- **OpenCodeReasoning-2 and Nemotron-Competitive-Programming-v1** store
  most problem statements as `"-"` with the source dataset, split and
  row index. The statements are taken from TACO (`BAAI/TACO`, Apache-2.0),
  APPS (`codeparrot/apps`, MIT) and CodeContests
  (`deepmind/code_contests`, CC BY 4.0); rows of other sources are
  dropped. OpenCodeReasoning-2 rows are used only when judged `right`.
- **SmolTalk2**: only `aya_dataset_Qwen3_32B_think` (human-written Aya
  prompts) and `s1k_1.1_think`. The other `Qwen3_32B_think`
  regenerations reuse prompts of sets that were generated by GPT-4 or
  Llama models, whose origin was not checked prompt by prompt.
- **COCO images in The Cauldron** (VQAv2, Localized Narratives, VSR) are
  kept only under the same COCO licences as the COCO captions above
  (licence ids 4, 5, 7, 8), looked up by the image id in the file name.
  Localized Narratives and VSR are not used at all: their rows carry no
  image file name, so neither the image's origin nor its licence can be
  checked; their 2.5% of SFT went to VQAv2, TextVQA and DOCCI. TextVQA
  images (Open Images, CC BY 2.0) are kept.
- **DOCCI** images come from the release archive on Google Cloud Storage
  (`docci_images.tar.gz`, train split only); the S3 URLs listed in the
  Hugging Face copy return 404.
- **Images** are scaled to fit 256 pixels (384 for TextVQA, which needs
  legible text) without cropping, both sides rounded down to multiples
  of 8: a 4:3 photo is 256x192, 768 tokens. **Audio** clips longer than
  30 s are dropped (a clip and its transcript must fit a window).
  LibriSpeech and MLS transcripts, which are in one case without
  punctuation, are lower-cased with a capital first letter.
- **SFT for Large** uses the same `data/sft` as the other models
  (conversations of at most 12,288 tokens), as `3-large-sft.toml` reads
  it; a separate set with the 24,576-token limit was not made.
- **Long conversations in Large's anneal pool** are only those longer
  than 12,288 bytes. The anneal mixture inside the same pool already
  holds the shorter ones (it drops longer ones), so without the minimum
  the part would repeat them. Few conversations of these three sources
  are that long (the SFT build dropped 1,685 of them), so this part ends
  well short of its share; the other parts are not scaled up to fill it.
- **Known small overlaps**, accepted: the same TextVQA questions are in
  SFT twice (The Cauldron's copy and `facebook/textvqa`, in different
  record forms, so one copy's validation item can be the other's training
  item); `pairs-stackexchange` reads the same files as the pretraining
  `stackexchange` part, so titles and bodies of pretraining validation
  documents can be in the embedding pairs; DOCCI's train split is read to
  the end by both SFT and the anneal pools. The held-out rule works on the
  converted record, so it does not catch the same text in another form.
- **Broken input is skipped or retried, never kept.** JSON rows whose
  strings hold a lone surrogate (a `\udXXX` escape without its pair)
  cannot be written as UTF-8 and are skipped. A download whose size does
  not match its `Content-Length` (a connection closed early ends the copy
  without an error) is retried and never stored in the cache.
- **Embedding pairs**: items are cut to 2,900 bytes (the embedding run's
  `seq_len` is 3,072) and keep at most three hard negatives.

## Evaluation

Held-out benchmarks, converted to task files (`docs/inference.md`,
"Benchmark tasks") and never trained on:

| area | benchmarks | license |
|------|------------|---------|
| math | `openai/gsm8k`, `HuggingFaceH4/MATH-500`, `juletxara/mgsm` (ja) | MIT; MIT; CC BY-SA 4.0 |
| code | `evalplus/humanevalplus`, `evalplus/mbppplus`, `kogi-jwu/jhumaneval`, `livecodebench/code_generation_lite` | Apache-2.0 / MIT |
| knowledge, science | `cais/mmlu`, `TIGER-Lab/MMLU-Pro`, `openai/MMMLU` (JA_JP), `allenai/ai2_arc`, `Idavidrein/gpqa` (gated; never redistribute) | MIT; MIT; MIT; CC BY-SA 4.0; CC BY 4.0 |
| instructions | `google/IFEval` | Apache-2.0 |
| tools | `nvidia/When2Call` (test), BFCL | CC BY 4.0, Apache-2.0 |
| vision, audio | `MMMU/MMMU`, `AI4Math/MathVista`; LibriSpeech and FLEURS test sets | Apache-2.0, CC BY-SA 4.0; CC BY 4.0 |
| embeddings | `sbintuitions/JMTEB` | CC BY-SA 4.0 |

Executing generated code (HumanEval+, MBPP+, LiveCodeBench) needs a
sandboxed runner, which is not part of this software (`inference.md`,
"Benchmark tasks").

## Rejected or deferred

- **MS MARCO** (and data derived from it, such as `msmarco-bm25`, MMARCO
  and the Japanese translations): non-commercial research terms.
- **NVIDIA Nemotron-CC and Nemotron-Pretraining-Code** sets: the NVIDIA
  Data Agreement forbids uses that would make the data subject to an
  open-source license and can be terminated with a deletion duty.
- **`bigcode/the-stack-v2-dedup`**: not quality-filtered;
  `stackv2_edu_filtered` is its educational, openly licensed subset.
- **Common Voice**: since October 2025 only through Mozilla Data Collective.
- **ReazonSpeech**: CDLA-Sharing-1.0 plus an Article 30-4 condition whose
  effect on a CC BY 4.0 model was not settled. Emilia-YODAS gives clean
  Japanese speech instead.
- **GigaSpeech** (non-commercial terms of access), **Clotho, AudioCaps**
  (non-commercial or unknown audio licenses).
- **Web-scale image-text sets** (DataComp, COYO, CC3M/CC12M, PixMo): the
  licenses cover URLs and captions, not the images.
- **DocVQA, InfographicVQA**: official terms not found; evaluation only.
- **JMMLU** (CC BY-NC-ND): replaced by MMMLU JA_JP.
