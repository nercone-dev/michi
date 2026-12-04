"""The Michi 1 data sources: where each one is and how its rows become records.

The choice of sources and their licences are in `.docs/michi-1-data.md`.
A `Source` reads rows (from Hugging Face, or from the web for COCO and
DOCCI) and converts each row into zero or more records.
"""

import hashlib
import json
import os
import tarfile
import zipfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from .chat import Chat
from .hub import Hub, Row
from .media import Audio, Image
from .record import Record, RecordDict
from .web import Web

Convert = Callable[[Row], Iterable[RecordDict]]
Stream = Callable[[Hub, bool], Iterator[Row]]


@dataclass(frozen=True)
class Source:
    """One source of records.

    Rows come from the files of `repo` matching `patterns`, in name order
    (reversed when a pool reads the source from the end, so that the
    pretraining pool, read from the start, and the annealing pools do not
    share documents), or from `stream` for data that is not in files.
    """

    name: str
    repo: str
    patterns: Tuple[str, ...]
    convert: Convert
    columns: Optional[Tuple[str, ...]] = None
    revision: Optional[str] = None
    stream: Optional[Stream] = None

    def rows(self, hub: Hub, reverse: bool) -> Iterator[Row]:
        if self.stream is not None:
            yield from self.stream(hub, reverse)
            return
        files = hub.files(self.repo, list(self.patterns), self.revision)
        if not files:
            raise ValueError("%s: no files match %s in %s" % (self.name, self.patterns, self.repo))
        if reverse:
            files = files[::-1]
        cols = list(self.columns) if self.columns else None
        for f in files:
            yield from hub.rows(self.repo, f, self.revision, cols)

    def records(self, hub: Hub, reverse: bool) -> Iterator[RecordDict]:
        for row in self.rows(hub, reverse):
            yield from self.convert(row)


class Prompt:
    """Requests that go with an image or audio clip, chosen by a stable hash
    so that a rebuild gives the same records."""

    DESCRIBE_EN = ("Describe the image.", "What does this image show?", "Write a caption for this image.")
    DESCRIBE_JA = ("この画像を説明してください。", "この画像には何が写っていますか？", "この画像にキャプションを付けてください。")
    DETAIL_EN = ("Describe the image in detail.", "Give a detailed description of this image.")
    TRANSCRIBE_EN = ("Transcribe the audio.", "Write down what is said in this recording.")
    TRANSCRIBE_JA = ("この音声を書き起こしてください。", "この録音で話されている内容を文字にしてください。")

    @staticmethod
    def pick(options: Tuple[str, ...], key: str) -> str:
        h = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")
        return options[h % len(options)]


class Coco:
    """COCO 2017 captions and the licence of every COCO image.

    Only images under CC BY (4), CC BY-SA (5), "no known copyright
    restrictions" (7) and "United States Government Work" (8) are used;
    ids 1–3 are non-commercial and 6 is no-derivatives.
    """

    ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    ALLOWED: Set[int] = {4, 5, 7, 8}
    _licenses: Optional[Dict[int, int]] = None
    _captions: Optional[List[Tuple[int, str, List[str]]]] = None

    @staticmethod
    def cache() -> str:
        return os.environ.get("MICHI_DATA_CACHE", os.path.expanduser("~/.cache/michi-1-data"))

    @staticmethod
    def _load() -> None:
        if Coco._licenses is not None:
            return
        path = Web.file(Coco.ANNOTATIONS, os.path.join(Coco.cache(), "coco", "annotations_trainval2017.zip"))
        licenses: Dict[int, int] = {}
        captions: Dict[int, List[str]] = {}
        urls: Dict[int, str] = {}
        with zipfile.ZipFile(path) as z:
            for split in ("train2017", "val2017"):
                data = json.loads(z.read("annotations/captions_%s.json" % split))
                for im in data["images"]:
                    licenses[im["id"]] = im["license"]
                    if split == "train2017":
                        urls[im["id"]] = im["coco_url"]
                if split == "train2017":
                    for a in data["annotations"]:
                        captions.setdefault(a["image_id"], []).append(a["caption"].strip())
        Coco._licenses = licenses
        Coco._captions = sorted((i, urls[i], c) for i, c in captions.items() if licenses[i] in Coco.ALLOWED)

    @staticmethod
    def allowed(image_id: int) -> bool:
        Coco._load()
        assert Coco._licenses is not None
        return Coco._licenses.get(image_id, 0) in Coco.ALLOWED

    @staticmethod
    def allowed_path(path: Optional[str]) -> bool:
        """For file names such as `COCO_train2014_000000458752.jpg`."""
        if not path or not path.startswith("COCO_"):
            return False
        try:
            return Coco.allowed(int(path.rsplit("_", 1)[1].split(".")[0]))
        except ValueError:
            return False

    @staticmethod
    def stream(hub: Hub, reverse: bool) -> Iterator[Row]:
        Coco._load()
        assert Coco._captions is not None
        items = Coco._captions[::-1] if reverse else Coco._captions

        def fetch(item: Tuple[int, str, List[str]]) -> Row:
            return {"id": item[0], "image": Web.get(item[1]), "captions": item[2]}

        yield from Web.ordered_map(items, fetch)


class CodeQuestions:
    """Problem statements for code reasoning sets that refer to them by
    dataset, split and row index (OpenCodeReasoning-2,
    Nemotron-Competitive-Programming-v1) instead of including them."""

    SOURCES: Dict[str, Tuple[str, str, str]] = {
        # dataset: (repository, file pattern with {split}, question field)
        "taco": ("BAAI/TACO", "{split}/*.arrow", "question"),
        "apps": ("codeparrot/apps", "{split}.jsonl", "question"),
        "code_contests": ("deepmind/code_contests", "data/{split}-*.parquet", "description"),
    }
    _cache: Dict[Tuple[str, str], List[str]] = {}

    @staticmethod
    def get(hub: Hub, dataset: str, split: str, index: Any) -> Optional[str]:
        if dataset not in CodeQuestions.SOURCES:
            return None
        key = (dataset, split)
        if key not in CodeQuestions._cache:
            repo, pattern, field = CodeQuestions.SOURCES[dataset]
            qs: List[str] = []
            for f in hub.files(repo, [pattern.format(split=split)]):
                for row in hub.rows(repo, f, columns=[field] if f.endswith(".parquet") else None):
                    qs.append(row.get(field) or "")
            CodeQuestions._cache[key] = qs
        qs = CodeQuestions._cache[key]
        try:
            i = int(index)
        except (TypeError, ValueError):
            return None
        return qs[i] if 0 <= i < len(qs) and qs[i].strip() else None


class Sources:
    """Factories for every source; parameters (such as a minimum quality
    score) are part of the source's name."""

    hub: Optional[Hub] = None

    # ---- documents -------------------------------------------------------

    @staticmethod
    def _text(field: str = "text", min_score: Optional[float] = None, score: str = "int_score", min_bytes: int = 0) -> Convert:
        def convert(row: Row) -> Iterable[RecordDict]:
            if min_score is not None and (row.get(score) is None or float(row[score]) < min_score):
                return []
            t = row.get(field)
            if not t or len(t.encode("utf-8")) < min_bytes:
                return []
            r = Record.document(t)
            return [r] if r else []
        return convert

    @staticmethod
    def fineweb_edu(min_score: int = 3) -> Source:
        return Source("fineweb-edu-%d" % min_score, "HuggingFaceFW/fineweb-edu", ("sample/100BT/*.parquet",),
                      Sources._text(min_score=min_score), columns=("text", "int_score"))

    @staticmethod
    def finephrase(config: str) -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            for r in row.get("rollout_results") or []:
                t = (r.get("text") or "").strip()
                if r.get("finish_reason") == "stop" and len(t) >= 200 and t.lower() != "no answer":
                    return [{"text": t}]
            return []
        return Source("finephrase-" + config, "HuggingFaceFW/finephrase", (config + "/*.parquet",), convert, columns=("rollout_results",))

    @staticmethod
    def stackv2_edu(min_score: int = 0) -> Source:
        return Source("stackv2-edu-%d" % min_score, "common-pile/stackv2_edu_filtered", ("stack-edu-*.json.gz",),
                      Sources._text(min_score=min_score if min_score else None))

    @staticmethod
    def stackv2_repos(min_bytes: int = 12288, buffer_rows: int = 200000) -> Source:
        """Files of one repository concatenated (README first, then by path),
        for long-context training. Files are grouped within a buffer of rows."""
        def stream(hub: Hub, reverse: bool) -> Iterator[Row]:
            src = Source("", "common-pile/stackv2_edu_filtered", ("stack-edu-*.json.gz",), lambda r: [])
            buf: Dict[str, List[Tuple[str, str]]] = {}
            n = 0
            for row in src.rows(hub, reverse):
                meta = row.get("metadata") or {}
                buf.setdefault(meta.get("repo_name", ""), []).append((meta.get("path", ""), row.get("text", "")))
                n += 1
                if n >= buffer_rows:
                    yield from Sources._repo_rows(buf, min_bytes)
                    buf, n = {}, 0
            yield from Sources._repo_rows(buf, min_bytes)

        def convert(row: Row) -> Iterable[RecordDict]:
            return [{"text": row["text"]}]
        return Source("stackv2-repos", "common-pile/stackv2_edu_filtered", (), convert, stream=stream)

    @staticmethod
    def _repo_rows(buf: Dict[str, List[Tuple[str, str]]], min_bytes: int) -> Iterator[Row]:
        for repo in sorted(buf):
            files = sorted(buf[repo], key=lambda f: (not f[0].lower().lstrip("/").startswith("readme"), f[0]))
            text = "\n\n".join("<file %s>\n%s" % (p, t) for p, t in files)
            if repo and len(files) > 1 and len(text.encode("utf-8")) >= min_bytes:
                yield {"text": "<repository %s>\n%s" % (repo, text)}

    @staticmethod
    def swallow_code() -> Source:
        return Source("swallow-code-v2", "tokyotech-llm/swallow-code-v2", ("stage5-auto-format/python/medium/*.jsonl",), Sources._text())

    @staticmethod
    def opc_fineweb_code() -> Source:
        return Source("opc-fineweb-code", "OpenCoder-LLM/opc-fineweb-code-corpus", ("data/*.parquet",), Sources._text(), columns=("text",))

    @staticmethod
    def opc_algorithmic() -> Source:
        return Source("opc-algorithmic", "OpenCoder-LLM/opc-annealing-corpus", ("algorithmic_corpus/*.jsonl",), Sources._text())

    @staticmethod
    def finemath(level: int = 3) -> Source:
        return Source("finemath-%dplus" % level, "HuggingFaceTB/finemath", ("finemath-%dplus/*.parquet" % level,), Sources._text(), columns=("text",))

    @staticmethod
    def swallow_math() -> Source:
        return Source("swallow-math-v2", "tokyotech-llm/swallow-math-v2", ("stage3-qa/*.jsonl", "stage3-textbook/*.jsonl"), Sources._text())

    @staticmethod
    def megamath_web() -> Source:
        return Source("megamath-web", "LLM360/MegaMath", ("megamath-web/*/*.parquet",), Sources._text(), columns=("text",))

    @staticmethod
    def pes2o(min_bytes: int = 0) -> Source:
        return Source("pes2o" + ("-long" if min_bytes else ""), "allenai/peS2o", ("data/v3/*.zst",), Sources._text(min_bytes=min_bytes))

    @staticmethod
    def arxiv() -> Source:
        return Source("arxiv-papers", "common-pile/arxiv_papers_filtered", ("arxiv-papers-*.json.gz",), Sources._text())

    @staticmethod
    def finepdfs_edu(lang: str, min_bytes: int = 0) -> Source:
        return Source("finepdfs-edu-%s%s" % (lang, "-long" if min_bytes else ""), "HuggingFaceFW/finepdfs-edu", ("data/%s/train/*.parquet" % lang,),
                      Sources._text(min_bytes=min_bytes), columns=("text",))

    STACKEXCHANGE_SITES = ("math.stackexchange.com", "mathoverflow.net", "physics.stackexchange.com", "cs.stackexchange.com",
                           "cstheory.stackexchange.com", "stats.stackexchange.com", "scicomp.stackexchange.com", "stackoverflow.com")

    @staticmethod
    def stackexchange() -> Source:
        return Source("stackexchange", "common-pile/stackexchange", tuple(s + "/documents/*.jsonl.gz" for s in Sources.STACKEXCHANGE_SITES), Sources._text())

    @staticmethod
    def finewiki(lang: str, min_bytes: int = 0) -> Source:
        return Source("finewiki-%s%s" % (lang, "-long" if min_bytes else ""), "HuggingFaceFW/finewiki", ("data/%swiki/*.parquet" % lang,),
                      Sources._text(min_bytes=min_bytes), columns=("text",))

    @staticmethod
    def fineweb2_edu_ja(min_score: float = 0.0) -> Source:
        return Source("fineweb-2-edu-ja" + ("-top" if min_score else ""), "hotchpotch/fineweb-2-edu-japanese", ("data/*.parquet",),
                      Sources._text(min_score=min_score if min_score else None, score="score"), columns=("text", "score"))

    @staticmethod
    def cosmopedia() -> Source:
        return Source("cosmopedia-v2", "HuggingFaceTB/smollm-corpus", ("cosmopedia-v2/*.parquet",), Sources._text(), columns=("text",))

    @staticmethod
    def kaken() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            r = Record.document(((row.get("title") or "") + "\n\n" + (row.get("text") or "")).strip())
            return [r] if r and row.get("text") else []
        return Source("llmjp-kaken", "hpprc/llmjp-kaken", ("data/*.parquet",), convert)

    # ---- images ----------------------------------------------------------

    @staticmethod
    def _describe(image: Optional[bytes], answer: str, ja: bool, key: str, detail: bool = False, max_side: int = Image.PHOTO) -> Iterable[RecordDict]:
        if not image or not answer.strip():
            return []
        c = Image.content(image, max_side)
        if c is None:
            return []
        prompts = Prompt.DETAIL_EN if detail else (Prompt.DESCRIBE_JA if ja else Prompt.DESCRIBE_EN)
        r = Record.conversation([
            Record.turn("other", [c, Record.data(Prompt.pick(prompts, key))]),
            Record.turn("self", [Record.data(answer.strip())]),
        ])
        return [r] if r else []

    @staticmethod
    def wit() -> Source:
        """Wikipedia images with their reference caption and the text of the
        section they appear in (English and Japanese pages)."""
        def convert(row: Row) -> Iterable[RecordDict]:
            f = row.get("wit_features") or {}
            langs = f.get("language") or []
            for want in ("en", "ja"):
                if want not in langs:
                    continue
                i = langs.index(want)

                def at(k: str) -> str:
                    v = f.get(k) or []
                    return (v[i] or "").strip() if i < len(v) else ""
                caption = at("caption_reference_description") or at("caption_alt_text_description")
                if not caption:
                    continue
                parts = [caption]
                title, section = at("page_title"), at("section_title")
                where = title + (" — " + section if section else "")
                if where:
                    parts.append(("Wikipedia: " if want == "en" else "Wikipedia：") + where)
                context = at("context_section_description") or at("context_page_description")
                if context:
                    parts.append(context[:4000])
                img = (row.get("image") or {}).get("bytes")
                return Sources._describe(img, "\n\n".join(parts), want == "ja", caption)
            return []
        return Source("wit", "wikimedia/wit_base", ("data/*.parquet",), convert, columns=("image", "wit_features"))

    @staticmethod
    def coco() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            return Sources._describe(row.get("image"), "\n".join(row["captions"]), False, str(row["id"]))
        return Source("coco", "", (), convert, stream=Coco.stream)

    @staticmethod
    def docci() -> Source:
        """The train split of DOCCI from its release on Google Cloud Storage
        (the image URLs listed on Hugging Face return 404). The archive
        (7.6 GB) is downloaded once; `reverse` has no effect, since the
        images come in archive order."""
        def stream(hub: Hub, reverse: bool) -> Iterator[Row]:
            base = "https://storage.googleapis.com/docci/data/"
            cache = os.path.join(Coco.cache(), "docci")
            desc: Dict[str, Row] = {}
            with open(Web.file(base + "docci_descriptions.jsonlines", os.path.join(cache, "docci_descriptions.jsonlines")), encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    if d["split"] == "train":
                        desc[d["image_file"]] = d
            images = Web.file(base + "docci_images.tar.gz", os.path.join(cache, "docci_images.tar.gz"))
            with tarfile.open(images, "r:gz") as tf:
                for m in tf:
                    d = desc.get(os.path.basename(m.name))
                    if d is None or not m.isfile():
                        continue
                    data = tf.extractfile(m)
                    if data is not None:
                        yield {"key": d["example_id"], "description": d["description"], "image": data.read()}

        def convert(row: Row) -> Iterable[RecordDict]:
            return Sources._describe(row.get("image"), row["description"], False, row["key"], detail=True)
        return Source("docci", "google/docci", (), convert, stream=stream)

    @staticmethod
    def cauldron(subset: str) -> Source:
        """A subset of The Cauldron as a conversation about one image. Images
        are kept only when their licence is known to allow it: COCO images
        by their COCO licence, TextVQA (Open Images, CC BY 2.0) always."""
        open_images = subset == "textvqa"

        def convert(row: Row) -> Iterable[RecordDict]:
            images = row.get("images") or []
            texts = row.get("texts") or []
            if len(images) != 1 or not texts:
                return []
            if not open_images and not Coco.allowed_path(images[0].get("path")):
                return []
            c = Image.content(images[0].get("bytes") or b"", Image.DOCUMENT if open_images else Image.PHOTO)
            if c is None:
                return []
            turns = []
            for k, t in enumerate(texts):
                q, a = (t.get("user") or "").strip(), (t.get("assistant") or "").strip()
                if not q or not a:
                    return []
                turns.append(Record.turn("other", ([c] if k == 0 else []) + [Record.data(q)]))
                turns.append(Record.turn("self", [Record.data(a)]))
            r = Record.conversation(turns)
            return [r] if r else []
        return Source("cauldron-" + subset, "HuggingFaceM4/the_cauldron", (subset + "/*.parquet",), convert)

    @staticmethod
    def textvqa() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            answers = row.get("answers") or []
            if not answers:
                return []
            best = max(sorted(set(answers)), key=answers.count)
            c = Image.content((row.get("image") or {}).get("bytes") or b"", Image.DOCUMENT)
            if c is None:
                return []
            r = Record.conversation([Record.turn("other", [c, Record.data(row["question"])]), Record.turn("self", [Record.data(best)])])
            return [r] if r else []
        return Source("textvqa", "facebook/textvqa", ("textvqa/train/*.parquet",), convert, revision="refs/convert/parquet")

    # ---- audio -----------------------------------------------------------

    @staticmethod
    def _transcribe(audio: Optional[bytes], text: str, ja: bool, key: str) -> Iterable[RecordDict]:
        if not audio or not text or not text.strip():
            return []
        c = Audio.content(audio)
        if c is None:
            return []
        r = Record.conversation([
            Record.turn("other", [c, Record.data(Prompt.pick(Prompt.TRANSCRIBE_JA if ja else Prompt.TRANSCRIBE_EN, key))]),
            Record.turn("self", [Record.data(text.strip())]),
        ])
        return [r] if r else []

    @staticmethod
    def _sentence(text: str) -> str:
        """LibriSpeech and MLS transcripts are unpunctuated and in one case."""
        t = text.strip().lower()
        return t[:1].upper() + t[1:] if t else t

    @staticmethod
    def librispeech() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            return Sources._transcribe((row.get("audio") or {}).get("bytes"), Sources._sentence(row.get("text") or ""), False, row.get("id") or "")
        return Source("librispeech", "openslr/librispeech_asr", ("clean/train.100/*.parquet", "clean/train.360/*.parquet", "other/train.500/*.parquet"),
                      convert, columns=("audio", "text", "id"))

    @staticmethod
    def mls_eng() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            return Sources._transcribe((row.get("audio") or {}).get("bytes"), Sources._sentence(row.get("transcript") or ""), False, row.get("original_path") or "")
        return Source("mls-eng", "parler-tts/mls_eng", ("data/train-*.parquet",), convert, columns=("audio", "transcript", "original_path"))

    @staticmethod
    def libritts_r() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            return Sources._transcribe((row.get("audio") or {}).get("bytes"), row.get("text_original") or "", False, row.get("id") or "")
        return Source("libritts-r", "mythicinfinity/libritts_r", ("data/train.clean.360/*.parquet", "data/train.clean.100/*.parquet"),
                      convert, columns=("audio", "text_original", "id"))

    @staticmethod
    def fleurs() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            ja = (row.get("language") or "").lower().startswith("jap")
            return Sources._transcribe((row.get("audio") or {}).get("bytes"), row.get("raw_transcription") or "", ja, str(row.get("path") or row.get("id")))
        return Source("fleurs", "google/fleurs", ("parquet-data/en_us/train-*.parquet", "parquet-data/ja_jp/train-*.parquet"),
                      convert, columns=("audio", "raw_transcription", "language", "path", "id"))

    @staticmethod
    def emilia_yodas(lang: str) -> Source:
        """Emilia-YODAS only (CC BY 4.0); the other Emilia part is CC BY-NC."""
        def convert(row: Row) -> Iterable[RecordDict]:
            meta = row.get("json") or {}
            audio = row.get("mp3") or row.get("wav") or row.get("flac")
            return Sources._transcribe(audio, meta.get("text") or "", lang == "JA", row.get("__key__") or "")
        return Source("emilia-yodas-" + lang.lower(), "amphion/Emilia-Dataset", ("Emilia-YODAS/%s/*.tar" % lang,), convert)

    # ---- conversations ---------------------------------------------------

    @staticmethod
    def _messages(field: str = "messages", tools_field: Optional[str] = "tools", skip_tool_calls: bool = False) -> Convert:
        def convert(row: Row) -> Iterable[RecordDict]:
            msgs = row.get(field) or []
            if skip_tool_calls and any(m.get("tool_calls") for m in msgs):
                return []
            tools = row.get(tools_field) if tools_field else None
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except ValueError:
                    tools = None
            r = Chat.record(msgs, tools if isinstance(tools, list) else None)
            return [r] if r else []
        return convert

    @staticmethod
    def open_math_reasoning() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            if row.get("inference_mode") != "cot":
                return []
            thought, answer = Record.split_think(row.get("generated_solution") or "")
            r = Chat.pair(row.get("problem") or "", answer.strip(), thought)
            return [r] if r and thought else []
        return Source("open-math-reasoning", "nvidia/OpenMathReasoning", ("data/cot-*.parquet",), convert,
                      columns=("problem", "generated_solution", "inference_mode"))

    @staticmethod
    def nemotron_math() -> Source:
        return Source("nemotron-math-v2", "nvidia/Nemotron-Math-v2", ("data/*.parquet",), Sources._messages(tools_field=None, skip_tool_calls=True),
                      columns=("messages",))

    @staticmethod
    def open_code_reasoning() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            if row.get("judgement") != "right":
                return []
            assert Sources.hub is not None
            q = row.get("question")
            if not q or q == "-":
                q = CodeQuestions.get(Sources.hub, row.get("dataset") or "", row.get("split") or "", row.get("index"))
            thought, answer = Record.split_think(row.get("r1_generation") or "")
            r = Chat.pair(q or "", answer.strip(), thought)
            return [r] if r and thought else []
        return Source("open-code-reasoning-2", "nvidia/OpenCodeReasoning-2", ("train/python/*.parquet", "train/cpp/*.parquet"), convert,
                      columns=("question", "r1_generation", "judgement", "dataset", "split", "index"))

    @staticmethod
    def nemotron_competitive() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            msgs = [dict(m) for m in row.get("messages") or []]
            if msgs and msgs[0].get("role") == "user" and (msgs[0].get("content") or "-") == "-":
                assert Sources.hub is not None
                q = CodeQuestions.get(Sources.hub, row.get("dataset") or "", row.get("split") or "", row.get("index"))
                if q is None:
                    return []
                msgs[0]["content"] = q
            r = Chat.record(msgs)
            return [r] if r else []
        return Source("nemotron-competitive-programming", "nvidia/Nemotron-Competitive-Programming-v1",
                      ("data/competitive_coding_python.*.jsonl", "data/competitive_coding_cpp.*.jsonl"), convert)

    @staticmethod
    def open_science_reasoning() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            thought, answer = Record.split_think(row.get("output") or "")
            r = Chat.pair(row.get("input") or "", answer.strip(), thought)
            return [r] if r and thought else []
        return Source("open-science-reasoning-2", "nvidia/OpenScienceReasoning-2", ("train/*.parquet",), convert)

    @staticmethod
    def nemotron_science() -> Source:
        return Source("nemotron-science-v1", "nvidia/Nemotron-Science-v1", ("data/*.jsonl",), Sources._messages())

    @staticmethod
    def mixture_of_thoughts(domain: str) -> Source:
        return Source("mixture-of-thoughts-" + domain, "open-r1/Mixture-of-Thoughts", (domain + "/*.parquet",), Sources._messages(tools_field=None))

    @staticmethod
    def smoltalk2() -> Source:
        """Only the Qwen3-32B regenerations of human-written prompts (Aya)
        and s1K-1.1 (R1 on curated mathematics problems)."""
        return Source("smoltalk2", "HuggingFaceTB/smoltalk2", ("SFT/aya_dataset_Qwen3_32B_think-*.parquet", "SFT/s1k_1.1_think-*.parquet"),
                      Sources._messages(tools_field=None), columns=("messages",))

    @staticmethod
    def oasst2() -> Source:
        """The best-ranked path of every conversation tree."""
        def convert(row: Row) -> Iterable[RecordDict]:
            msgs: List[Dict[str, Any]] = []
            node: Optional[Dict[str, Any]] = row.get("prompt")
            while node is not None:
                if node.get("deleted") or node.get("review_result") is False:
                    break
                msgs.append({"role": "user" if node.get("role") == "prompter" else "assistant", "content": node.get("text") or ""})
                replies = [r for r in node.get("replies") or [] if not r.get("deleted") and r.get("review_result") is not False]
                ranked = sorted((r for r in replies if r.get("rank") is not None), key=lambda r: r["rank"])
                node = ranked[0] if ranked else (replies[0] if len(replies) == 1 else None)
            while msgs and msgs[-1]["role"] != "assistant":
                msgs.pop()
            r = Chat.record(msgs) if len(msgs) >= 2 else None
            return [r] if r else []
        return Source("oasst2", "OpenAssistant/oasst2", ("2023-11-05_oasst2_ready.trees.jsonl.gz",), convert)

    @staticmethod
    def aya() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            r = Chat.pair(row.get("inputs") or "", row.get("targets") or "")
            return [r] if r else []
        return Source("aya", "CohereLabs/aya_dataset", ("data/train-*.parquet",), convert, columns=("inputs", "targets"))

    @staticmethod
    def llmjp_instructions() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            r = Chat.pair(row.get("text") or "", row.get("output") or "")
            return [r] if r else []
        return Source("llm-jp-instructions", "llm-jp/llm-jp-instructions", ("v1.0/train-*.parquet",), convert)

    @staticmethod
    def oasst2_ja() -> Source:
        return Source("oasst2-33k-ja", "llm-jp/oasst2-33k-ja", ("oasst2-33k-ja.jsonl",), Sources._messages("conversations", None))

    @staticmethod
    def magpie_ja() -> Source:
        return Source("magpie-sft-ja", "llm-jp/magpie-sft-v1.0", ("magpie-sft-v1.0.jsonl",), Sources._messages("conversations", None))

    @staticmethod
    def xlam() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            try:
                tools = json.loads(row["tools"])
                calls = json.loads(row["answers"])
            except (KeyError, ValueError):
                return []
            specs = [s for s in (Chat.tool_spec(t) for t in tools) if s]
            if not specs or not calls:
                return []
            r = Record.conversation([
                Record.tools_turn(specs),
                Record.turn("other", [Record.data(row.get("query") or "")]),
                Record.turn("self", [Record.tool_call(c["name"], c.get("arguments", {})) for c in calls]),
            ])
            return [r] if r else []
        return Source("xlam-function-calling", "Salesforce/xlam-function-calling-60k", ("xlam_function_calling_60k.json",), convert)

    @staticmethod
    def when2call() -> Source:
        return Source("when2call", "nvidia/When2Call", ("train/when2call_train_sft.jsonl",), Sources._messages())

    @staticmethod
    def nemotron_agentic() -> Source:
        return Source("nemotron-agentic-v1", "nvidia/Nemotron-Agentic-v1", ("data/tool_calling.jsonl", "data/interactive_agent.jsonl"), Sources._messages())

    # ---- embedding pairs (groups) ----------------------------------------

    @staticmethod
    def _cut(text: str, limit: int = 2900) -> str:
        b = (text or "").strip().encode("utf-8")[:limit]
        return b.decode("utf-8", "ignore")

    @staticmethod
    def _group(query: str, positive: str, negatives: Optional[List[str]] = None) -> Iterable[RecordDict]:
        q, p = Sources._cut(query), Sources._cut(positive)
        if not q or not p or q == p:
            return []
        g: RecordDict = {"query": q, "positive": p}
        negs = [Sources._cut(n) for n in (negatives or []) if n and n.strip()]
        if negs:
            g["negatives"] = negs[:3]
        return [g]

    @staticmethod
    def pairs_nli() -> Source:
        return Source("pairs-all-nli", "sentence-transformers/all-nli", ("triplet/train-*.parquet",),
                      lambda r: Sources._group(r["anchor"], r["positive"], [r["negative"]]))

    @staticmethod
    def pairs_nq() -> Source:
        return Source("pairs-natural-questions", "sentence-transformers/natural-questions", ("pair/train-*.parquet",),
                      lambda r: Sources._group(r["query"], r["answer"]))

    @staticmethod
    def pairs_gooaq() -> Source:
        return Source("pairs-gooaq", "allenai/gooaq", ("default/train/*.parquet",),
                      lambda r: Sources._group(r["question"], r.get("answer") or ""), revision="refs/convert/parquet")

    @staticmethod
    def pairs_stackexchange() -> Source:
        def convert(row: Row) -> Iterable[RecordDict]:
            title, _, body = (row.get("text") or "").partition("\n")
            return Sources._group(title, body)
        return Source("pairs-stackexchange", "common-pile/stackexchange", tuple(s + "/documents/*.jsonl.gz" for s in Sources.STACKEXCHANGE_SITES), convert)

    @staticmethod
    def pairs_codesearchnet() -> Source:
        return Source("pairs-codesearchnet", "sentence-transformers/codesearchnet", ("pair/train-*.parquet",),
                      lambda r: Sources._group(r["comment"], r["code"]))

    @staticmethod
    def pairs_ruri() -> Source:
        return Source("pairs-ruri-v3", "cl-nagoya/ruri-v3-dataset-ft", ("*/train-*.parquet",),
                      lambda r: Sources._group(r["anc"], r["pos"], list(r.get("neg") or [])))
