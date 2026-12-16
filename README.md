# brainstorm

A brainstorming agent for developers. It looks for repeated work in your shell history and git repos, generates
lots of varied automation ideas, makes them compete in a tournament, and writes a buildable spec for the one you pick.

## How it works

```
interview + local evidence + memory
        -> 5 parallel generators (verbalized sampling, SCAMPER, reverse brainstorming, role storming, "lazy dev")
        -> de-duplicate (embeddings, or TF-IDF fallback)
        -> steering checkpoint (you boost or drop ideas)
        -> critic: GitHub prior-art search, feasibility, edge cases, revised pitch
        -> Swiss Elo tournament, every match judged twice with the order swapped
        -> evolution of the top ideas, 2 more rounds
        -> final debates among the top 4 (stronger model)
        -> shortlist -> you pick -> one-page spec
```

## Install

```bash
uv tool install .            # or: pipx install .   /   pip install .
uv tool install '.[embeddings]'   # optional: better de-duplication with a local embedding model
```

Needs Python 3.11+ and an API key set in `ANTHROPIC_API_KEY`.
For faster prior-art search, set `GITHUB_TOKEN` or be logged in with `gh`.

## Use

```bash
brainstorm mine                     # preview what the miner found locally; nothing is sent
brainstorm run                      # interview, then the full pipeline (default budget $1.00)
brainstorm run --goal "speed up my PR reviews" --repos ~/work --budget 0.50
brainstorm backlog                  # print ~/.brainstorm/ideas.md
brainstorm pick <id>                # write a spec for an idea from the backlog
brainstorm reject <id>              # never suggest it again; also teaches the judge your taste
```

During `run` you see the redacted evidence and approve it before the first API call, then get a steering
checkpoint (`+3 -7 -reverse`), then the shortlist where you pick an idea or reject ones with `x2`.
Specs land in `~/.brainstorm/specs/`.

## Phase 0 test bench

Check that the pipeline beats a plain prompt on your own problems before trusting it:

```bash
brainstorm bench add "I lose time setting up local envs for each microservice"
brainstorm bench add "..."            # 5 problems is a good start
brainstorm bench baseline             # one plain prompt per problem
brainstorm bench agent                # the full pipeline per problem
brainstorm bench rate                 # rate all ideas blind, both systems mixed and unlabeled
brainstorm bench report               # useful ideas, near-duplicate share, cost per problem
```

## Privacy

The miner reads shell history and Git repositories locally. The preview can contain
command arguments, commit messages, paths and TODO excerpts. Redaction can miss
sensitive data. Review the preview before sharing it with the model provider.
Press Enter to skip sharing, use `--no-mine` to skip collection, or use `--yes`
to send the patterns without review.

The provider also receives your goal, context and relevant ideas from prior sessions.
GitHub search receives keywords from idea titles. Use `--no-prior-art` to skip it.

## Models and cost

Set `BRAINSTORM_SMART_MODEL` for generation, evolution, final debates and specs.
Set `BRAINSTORM_FAST_MODEL` for critiques and preliminary matches.

The budget is an estimate. Requests already in progress can exceed it, and
writing a spec can incur additional charges.

Local data lives in `~/.brainstorm/`. Set `BRAINSTORM_HOME` to change the location.

## Development

```bash
pip install -e '.[dev]' && pytest
```

The tests run the whole pipeline with a fake model, so they need no API key or network.
