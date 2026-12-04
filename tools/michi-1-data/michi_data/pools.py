"""The Michi 1 data pools: how much of each source goes into each data
directory (`.docs/michi-1-data.md`, "Mixtures").

Shares are shares of tokens (bytes of text plus media tokens). A pool can
include another pool's mixture as one part, scaled by its share.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

from .sources import Source, Sources


@dataclass(frozen=True)
class Part:
    """`share` percent of a pool from `source`."""

    share: float
    source: Source
    # Conversations longer than this many tokens are dropped (the window
    # would cut off their ending); None keeps everything.
    max_tokens: Optional[int] = None
    # Conversations shorter than this many tokens are dropped; None keeps
    # everything.
    min_tokens: Optional[int] = None


@dataclass(frozen=True)
class Mix:
    """`share` percent of a pool made of another mixture."""

    share: float
    parts: Tuple[Union[Part, "Mix"], ...]


Entry = Union[Part, Mix]


@dataclass(frozen=True)
class Pool:
    """One data directory.

    - `tokens`: target size of the training split (records, for groups).
    - `reverse`: read sources from their last file (annealing pools), so
      that they do not share documents with the pretraining pool, which
      reads from the first.
    - `val_tokens`: held-out tokens (records, for groups) per part.
    - `groups`: the pool holds contrastive groups (`--format groups`).
    - `loss_roles`: passed to `michi prepare --loss-roles`.
    """

    name: str
    tokens: float
    entries: Tuple[Entry, ...]
    reverse: bool = False
    val_tokens: float = 0.0
    groups: bool = False
    loss_roles: Optional[str] = None
    max_tokens: Optional[int] = None
    # Conversations shorter than this many tokens are dropped; None keeps
    # everything.
    min_tokens: Optional[int] = None

    def parts(self) -> List[Tuple[str, float, Part]]:
        """Every part with its output name and target size, flattened."""
        out: List[Tuple[str, float, Part]] = []

        def walk(entries: Tuple[Entry, ...], scale: float, prefix: str) -> None:
            total = sum(e.share for e in entries)
            for e in entries:
                s = scale * e.share / total
                if isinstance(e, Mix):
                    walk(e.parts, s, prefix + "mix-")
                else:
                    out.append((prefix + e.source.name, s, e))
        walk(self.entries, self.tokens, "")
        names = [n for n, _, _ in out]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError("%s: parts with the same name: %s" % (self.name, sorted(dup)))
        return out


WINDOW = 12288
LONG_WINDOW = 24576

B = 1e9
M = 1e6


class Pools:
    """Every pool of Michi 1."""

    @staticmethod
    def sft_mix(max_tokens: int = WINDOW, code_math_first: bool = False) -> Tuple[Entry, ...]:
        """The SFT mixture (without media when used inside annealing pools)."""
        def p(share: float, src: Source) -> Part:
            return Part(share, src, max_tokens)
        if code_math_first:
            return (
                p(9, Sources.open_math_reasoning()), p(9, Sources.nemotron_math()),
                p(8, Sources.open_code_reasoning()), p(8, Sources.nemotron_competitive()),
                p(3, Sources.mixture_of_thoughts("math")), p(3, Sources.mixture_of_thoughts("code")),
                p(4, Sources.open_science_reasoning()), p(4, Sources.nemotron_science()),
                p(4, Sources.xlam()), p(2, Sources.when2call()), p(4, Sources.nemotron_agentic()),
            )
        return (
            p(9, Sources.open_math_reasoning()), p(9, Sources.nemotron_math()),
            p(8, Sources.open_code_reasoning()), p(8, Sources.nemotron_competitive()),
            p(4, Sources.open_science_reasoning()), p(4, Sources.nemotron_science()),
            p(3, Sources.mixture_of_thoughts("math")), p(3, Sources.mixture_of_thoughts("code")),
            p(8, Sources.smoltalk2()),
            p(2.5, Sources.oasst2()), p(2.5, Sources.aya()), p(1.5, Sources.llmjp_instructions()), p(1.5, Sources.oasst2_ja()),
            p(6, Sources.magpie_ja()),
            p(5, Sources.xlam()), p(2, Sources.when2call()), p(5, Sources.nemotron_agentic()),
        )

    @staticmethod
    def anneal_entries() -> Tuple[Entry, ...]:
        return (
            Part(15, Sources.fineweb_edu(4)),
            Part(5, Sources.finephrase("tutorial")), Part(5, Sources.finephrase("math")),
            Part(14, Sources.stackv2_edu(4)),
            Part(6, Sources.swallow_code()),
            Part(6, Sources.opc_algorithmic()),
            Part(11, Sources.finemath(4)),
            Part(6, Sources.swallow_math()),
            Mix(12, Pools.sft_mix()),
            Part(6, Sources.pes2o()),
            Part(4, Sources.arxiv()),
            Part(2, Sources.finepdfs_edu("eng_Latn")), Part(1, Sources.finepdfs_edu("jpn_Jpan")),
            Part(2, Sources.finewiki("en")),
            Part(2, Sources.fineweb2_edu_ja(3.5)),
            # Not COCO or FLEURS: the pretrain pool reads all of them (its
            # parts end short), so reading them again in reverse would give
            # the same records.
            Mix(3, (Part(55, Sources.wit()), Part(10, Sources.docci()),
                    Part(15, Sources.librispeech()), Part(15, Sources.emilia_yodas("JA")), Part(5, Sources.mls_eng()))),
        )

    @staticmethod
    def all() -> List[Pool]:
        pretrain = Pool("pretrain", 45 * B, (
            Mix(99, (
                Part(13, Sources.fineweb_edu(3)),
                Part(3.75, Sources.finephrase("faq")), Part(3.75, Sources.finephrase("math")),
                Part(3.75, Sources.finephrase("table")), Part(3.75, Sources.finephrase("tutorial")),
                Part(18, Sources.stackv2_edu()),
                Part(6, Sources.swallow_code()),
                Part(3, Sources.opc_fineweb_code()),
                Part(7, Sources.finemath(3)),
                Part(6, Sources.swallow_math()),
                Part(4, Sources.megamath_web()),
                Part(6, Sources.pes2o()),
                Part(4, Sources.arxiv()),
                Part(4, Sources.finepdfs_edu("eng_Latn")),
                Part(2, Sources.stackexchange()),
                Part(1.5, Sources.finewiki("en")), Part(0.5, Sources.finewiki("ja")),
                Part(5, Sources.fineweb2_edu_ja()),
                Part(2, Sources.finepdfs_edu("jpn_Jpan")),
                Part(2, Sources.cosmopedia()),
                Part(1, Sources.kaken()),
            )),
            Mix(1, (
                Part(40, Sources.wit()), Part(10, Sources.coco()),
                Part(12, Sources.librispeech()), Part(12, Sources.mls_eng()), Part(4, Sources.libritts_r()),
                Part(2, Sources.fleurs()), Part(14, Sources.emilia_yodas("JA")), Part(6, Sources.emilia_yodas("EN")),
            )),
        ), val_tokens=1 * M)

        anneal = Pool("anneal", 6 * B, Pools.anneal_entries(), reverse=True, max_tokens=WINDOW)

        anneal_codemath = Pool("anneal-codemath", 4.5 * B, (
            Part(20, Sources.stackv2_edu(4)),
            Part(10, Sources.swallow_code()),
            Part(8, Sources.opc_algorithmic()),
            Part(18, Sources.finemath(4)),
            Part(10, Sources.swallow_math()),
            Mix(12, Pools.sft_mix(code_math_first=True)),
            Part(6, Sources.finephrase("math")),
            Part(6, Sources.fineweb_edu(4)),
            Part(3, Sources.pes2o()), Part(3, Sources.arxiv()),
            Part(2, Sources.finewiki("en")),
            Part(2, Sources.fineweb2_edu_ja(3.5)),
        ), reverse=True, max_tokens=WINDOW)

        anneal_long = Pool("anneal-long", 6 * B, (
            Mix(50, Pools.anneal_entries()),
            Part(20, Sources.stackv2_repos()),
            Part(10, Sources.pes2o(12288)), Part(4, Sources.finepdfs_edu("eng_Latn", 12288)), Part(1, Sources.finepdfs_edu("jpn_Jpan", 12288)),
            Part(8, Sources.finewiki("en", 12288)), Part(2, Sources.finewiki("ja", 12288)),
            # Only conversations that do not fit a short window: the others
            # are already in this pool through the anneal mixture.
            Mix(5, (Part(3, Sources.nemotron_agentic(), LONG_WINDOW, WINDOW), Part(1, Sources.smoltalk2(), LONG_WINDOW, WINDOW),
                    Part(1, Sources.oasst2(), LONG_WINDOW, WINDOW))),
        ), reverse=True, max_tokens=LONG_WINDOW)

        sft = Pool("sft", 0.6 * B, (
            Mix(82, Pools.sft_mix()),
            # Localized Narratives and VSR of The Cauldron are not used: their
            # images carry no file name, so their licence cannot be checked.
            Mix(10, (Part(4, Sources.cauldron("vqav2")), Part(2, Sources.cauldron("textvqa")), Part(1.5, Sources.textvqa()),
                     Part(2.5, Sources.docci()))),
            Mix(8, (Part(3, Sources.librispeech()), Part(1, Sources.fleurs()), Part(3, Sources.emilia_yodas("JA")), Part(1, Sources.emilia_yodas("EN")))),
        ), val_tokens=0.5 * M, loss_roles="self", max_tokens=WINDOW)

        pairs = Pool("pairs", 800000, (
            Part(25, Sources.pairs_nli()), Part(12, Sources.pairs_nq()), Part(18, Sources.pairs_gooaq()),
            Part(12, Sources.pairs_stackexchange()), Part(13, Sources.pairs_codesearchnet()), Part(20, Sources.pairs_ruri()),
        ), val_tokens=500, groups=True)

        return [pretrain, anneal, anneal_codemath, anneal_long, sft, pairs]

    @staticmethod
    def get(name: str) -> Pool:
        for p in Pools.all():
            if p.name == name:
                return p
        raise KeyError("unknown pool %r (known: %s)" % (name, ", ".join(p.name for p in Pools.all())))
