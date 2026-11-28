# Developer documentation

Documents for people (and agents) who change Michi: how it is built, why,
what was measured, and what was learned. Documents for people who use
Michi are in `docs/`.

Start with `lessons.md`: it summarises what development has taught so
far and points to the details.

| file | about |
|------|-------|
| `lessons.md` | the lessons of development so far, in short, with pointers |
| `codebase.md` | layout of the code, the rules it keeps (determinism, exact arithmetic), kernel pitfalls, testing, open items |
| `development.md` | building and testing, the GPU test machine, running experiments, measuring correctly |
| `march1.md` | the MArch 1 architecture: tokens, patches, the two stacks, mixture of experts, presets |
| `march1-growth.md` | growing a trained model into a larger one that computes the same function |
| `march1-media.md` | image and audio input |
| `optimizer.md` | AdamW, Muon and NorMuon: design, placement on host or device, cost |
| `performance.md` | what makes training fast, what was measured, what was tried and dropped |
| `inference.md` | generation without a KV cache, sampling, tools, benchmark tasks |
| `michi-1-plan.md` | the Michi 1 plan: goals, target, compute budget, machine, hyperparameters, presets |
| `michi-1-data.md` | the Michi 1 data: licensing rules, mixtures, evaluation, rejected sources |
| `michi-1-experiments.md` | the A/B experiments behind the plan, their method and limits |

## Writing these documents

- Record why: the reasons for a decision, the alternatives considered,
  and why they were not taken. Record measurements with the setup they
  came from and their limits.
- Write for any reader: the same text serves people and AI agents.
- One topic per file; link to the file that holds a detail instead of
  repeating it, so numbers do not drift apart. When a number changes,
  search for it in `docs/` and `.docs/`.
- Date facts that can go stale (dataset licences, external model
  specifications, measurements of a library version).
- Describe the project as it is, not the order of the work that made it.
