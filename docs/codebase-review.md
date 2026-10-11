# Codebase review: proposals for a simpler, more elastic source tree

Scope: the code around the model (entrypoints, configuration, data, checkpoint and tracking plumbing, tooling, tests, docs). Model math and recipe values are out of scope. Line numbers refer to commit `4d407e4`.

**Status (2026-10-11): implemented.** All seven recommendations in §1 are done. The owner also approved the following, now done too:
- S1 from §5 row 1: `verify_bundle` returns `screen_arm`, and plan checks apply only to the plan's arm.
- §8 Q3: a hermetic `verify_bundle` test in `tests/test_validate_screening_bundle.py`.
- §8 Q2: a regenerated `verification.json` receipt.

The rest of this document records the review as written, so its line numbers describe the tree before these changes.

## 1. Verdict

The codebase fits its job well: one stage, one H100, strict provenance. No advisor found a structural problem that justifies re-architecting it. The devil's advocate rejected every proposal that added a layer, including a `main()` re-indent, per-rank config patching, a launcher recipe variable and a merged test fixture. Each author then withdrew or shrank their proposal with evidence. The survivors are deletions and drift fixes: seven small changes that net out to roughly −350 lines [estimate]. Elasticity comes from §5: named seams with explicit triggers, built when a trigger fires and not before.

| # | ID | Change | Why | Size | Priority |
|---|---|---|---|---|---|
| 1 | S3 | Delete `random` sampling and the nanoGPT char-level legacy; `SequentialTokenLoader` becomes the only data path | The default sampler is used only by a config whose data does not exist; 13 branch sites in `train.py`; untested | M (2 steps) | P1 |
| 2 | E2 | Reset `t0` once at the top of the loop and print the eval/checkpoint duration | Eval and save stalls land in the next logged step, which skews time, MFU and throughput; eval cost is never measured | S | P1 |
| 3 | R5 | Fix tracking and secrets doc drift | `secrets/README.md` points credentials at a path the loader never reads; `docs/tracking.md` misstates the contract | S | P1 |
| 4 | S5+E6 | Delete two redundant tests; use one import style for tools in tests | Three tool-import conventions; recipe values pinned three times; a test that only forwards a re-export | S | P2 |
| 5 | S4 | Retire experiment schema v1 | 10 version-conditional sites; no v1 file or test exists | S | P2 |
| 6 | R6 | Delete `tests/compare_checkpoints.py` | Not a test, and nothing references it | S | P3 |
| 7 | R4 | Replace two nanoGPT pop-loops with the existing one-liner and write a correct comment | Duplicate idiom, and a misleading "no idea" comment | S | P3 |

## 2. Keep as is

- **Strict JSON loading**: duplicate-key rejection (`experiment_config.py:63-69`), exact key sets (`:155`), a version gate (`:157-161`), and SHA-256 plus canonical JSON for provenance.
- **Configurator**: explicit precedence file → model spec → experiment → CLI, rejecting unknown keys and type mismatches (`configurator.py:24-99`). No config framework.
- **Integrity is fatal on every entry path**, including bare `torchrun` (`train.py:237-273`), plus the launch-time validator hashes (`tools/validate_screening_bundle.py:144-161`).
- **Global grad-accum semantics** with runtime cross-checks (`train.py:165-180`, `experiment_config.py:185-189`). This is correct as written; R1 was withdrawn.
- **Resume refuses** a mismatched experiment hash or resolved config (`train.py:375-382`).
- **Checkpoint I/O**: atomic save, hardlink alias with copy fallback, and rotation from a single `listdir` (`train.py:566-599`).
- **Tracking**: off by default; 6-method contract (`tracking/base.py:4-23`); two-entry `BACKENDS` with a lazy import (`tracking/factory.py:8,36-53`); stdlib adapter with a durable spool. A new backend costs one set entry and one branch.
- **`train.py` as one linear nanoGPT script** (`train.py:704-839`). No `Trainer` class and no callbacks.
- **`SequentialTokenLoader`**: deterministic, sharded by rank, resumable with validated state (`token_loader.py:90-138,155-170`). It is already the right seam for future data formats.
- **Two model files, kept apart on purpose**: `modeling_pollock.py` imports nothing from the repo (`:1-11`) so it ships with HF exports, and parity is enforced numerically (`tools/convert_pollock_checkpoint.py:123-133`).
- **Tests**: stdlib `unittest`, CPU-only and hermetic; 77 tests run in 15.0 s (measured locally).

## 3. Fix now: correctness and drift

### E2: keep eval and checkpoint stalls out of step timing
- **Problem**: `t0` is set at `train.py:691` and advanced only at `:795`, so the eval and save at `:833-836` fall inside the next iteration's `dt`. With eval 250 and log 10, that iteration is always logged (`:796`); it prints as `iter 250`, `iter 500`, … and reaches the tracker as step 251, 501, …. Its printed time, its MFU sample (`:807-808`) and the tracker's `throughput/tokens_sec` (`:819`) all include the stall. The 0.9/0.1 EMA (`:808`) then carries the dip forward [INFERENCE arithmetic: one eval ≈ 4.6 update-equivalents of forward work].
- **Change**:
  - Delete `train.py:691` and `:795`, and make `t0 = time.time()` the first statement of the loop body.
  - Add a 2-line `eval/checkpoint step N took Xs` print inside `evaluate_and_checkpoint`. Its prefix matches neither regex in `tools/plot_training.py:14-19`.
- **Payoff**: unbiased step metrics, and a logged eval and checkpoint cost that the §5 triggers need.

### R5: make tracking and secrets docs match the code
- `secrets/README.md:20` says `$HOME/.config/pollock/fabryka.env`. The code uses `.config/pretraining` (`tools/install_fabryka_env.sh:11`, `tools/fabryka_env.sh:10-11`). Fix the doc.
- `docs/tracking.md:20` lists `log_message` among the methods `train.py` calls, but `train.py` never calls it (callers are `tracking/fabryka.py:185`, `tools/test_fabryka.py:59` and `tests/test_tracking.py:61`). Remove it from that sentence.
- `docs/tracking.md:26-29` says the training loop must not refer to adapter env vars, yet `train.py:233-236` requires `FABRYKA_API_KEY`. **Decision: keep the guard and document the exception.**
  - The guard fails before corpus hashing and the model build.
  - Moving it into `tracking/factory.py` would delay the failure until after corpus hashing (`train.py:237-247`), the token-ID scan (`:416-420`), the model build and optimizer setup, because the tracker is created at `:476`.
  - Deleting it would let a bare-`torchrun` production run continue with only a one-line stdout warning (`tracking/fabryka.py:201-204`, printed at `train.py:486-487`) while events pile up in the local spool. That contradicts AGENTS.md ("verify the live connection first").

### R4: one idiom for the compile prefix
- **Change**: rewrite the pop-loops at `train.py:394-397` and `sample.py:45-48` as the dict-comprehension already used at `train.py:363-366`. Replace the comment at `train.py:392-393` with the real cause: `raw_model` is the compiled module (`:456,471`), so saved keys carry `_orig_mod.`.
- No new helper: a `model.py` export would add an API and imports to save about 6 lines.

## 4. Simplify: deletion and single source of truth

### S3: one data path (two steps of ≤150 lines each)
- **Evidence**:
  - `data_sampling` defaults to `'random'` (`train.py:76`).
  - Only `config/train_shakespeare_char.py` relies on that default (it does not set the key), and `data/shakespeare_char/` has no `.bin` files.
  - Both training tests set `sequential` (`tests/test_pollock.py:599`, `tests/test_checkpoint_schedule.py:95`).
  - The screen requires `sequential` (`tools/validate_screening_bundle.py:83`).
- **Step (a)**: delete `config/train_shakespeare_char.py`, `data/shakespeare_char/`, and the char-level fallback in `sample.py`: the docstring at `:6-7`, `import pickle` at `:10`, the comment at `:56`, and the else-branch at `:65-76`, which becomes one `SystemExit`. Keep the `meta.pkl` vocab fallback in `train.py`, because the bundle builder writes it (`tools/data_prep/build_screening_bundle.py:195-198`).
- **Step (b)**:
  - Delete `get_batch` (`train.py:202-217`).
  - Delete the `data_sampling` key (`train.py:76`, `config/train_pollock.py:30`, `tools/validate_screening_bundle.py:83`, and the two test config lines).
  - Delete every `data_sampling` and `train_loader is None` / `eval_loader is None` branch (`train.py:219,221,250,291,448,503,517,521,562,670,704,726,740`).
- **Growth payoff**: a future data format, such as the SFT switch in `docs/proposed-changes.md`, touches 2 loader-construction sites (`train.py:251,504`) instead of up to 13.

### S4: retire experiment schema v1
- No tracked file uses v1. The only tracked experiment is v2 (`experiments/pretrain-500m-screen.json:2`), v3 is tested (`tests/test_checkpoint_schedule.py:18`) and documented (`README.md:128-131`), and `git log -S'"schema_version": 1' -- experiments` is empty.
- **Change**:
  - Set `SUPPORTED_SCHEMA_VERSIONS = {2, 3}`.
  - Delete the v1 arms (`experiment_config.py:209-213,275-277`).
  - Make the v1-exclusion conditionals unconditional (`:264-265,269-270,349-350,375`).
  - Add no policy prose.

### S5 + E6: smaller, consistent tests
- **Delete two tests from `tests/test_pollock.py`, plus their now-unused imports. Move nothing.**
  - `:24-40` re-asserts recipe values already pinned in `tests/test_experiment_config.py:44-49,208`. The frozen budget is enforced at launch anyway (`tools/validate_screening_bundle.py:124-133`).
  - `:559-571` tests a re-export (`tools/validate_screening_bundle.py:18`) that `tests/test_corpus_check.py` already covers.
- **Fix the import style**: replace the two remaining importlib loaders (`tests/test_storage_audit.py:11-16`, `tests/test_build_screening_bundle.py:13-18`) with `from tools… import`, as `tests/test_plot_training.py:7` already does. Delete the `sys.path.insert` at `tests/test_benchmark_ddp.py:11`. Keep the `sys.path` lines in the tools themselves: they make `python tools/x.py` work for the shell scripts.

### R6: delete `tests/compare_checkpoints.py`
A 100-line argparse CLI with no `test_` methods and no references (grep). Git history keeps it.

## 5. Seams on demand (elasticity without building ahead)

Each row names a real or documented growth step, the trigger that justifies the work, and the smallest change that serves it.

| Growth step | Trigger | Minimal change at that point | Touch count today → after |
|---|---|---|---|
| Launch non-screen experiments (smoke, ablations) through `launch_training.sh` | Owner wants it; `experiments/smoke.json` is untracked WIP today | **S1**: inside `verify_bundle`, always run integrity checks (fatal); run plan-conformance checks (`tools/validate_screening_bundle.py:91-94,128-134` and the `== target_tokens + 1` half of `:136`) only when the experiment is the plan's arm; record `screen_arm` in the output. **Precondition**: a tmpdir fixture test of `verify_bundle` | 2 plan edits plus plan-SHA churn → 0 |
| First multi-GPU experiment | `expected_world_size > 1` | S1 (skips the world-size-1 check at `:134` for experiments other than the plan's arm) plus eval sharding: rank and world size in the eval loader (`train.py:509-510`) and one `all_reduce` of the four sums (`:497-536`), ≈15 lines. Eval share grows from 2.7 % at N=1 to ≈17.9 % at N=8 if left unsharded [INFERENCE] | code edit + plan edit → 0 |
| Second recipe or stage (SFT per `docs/proposed-changes.md`) | SFT adopted | (1) one `CONFIG` variable in the launcher, passed to the validator, `resolve_experiment.py` and `train.py` (4 hardcoded copies today, including `tools/benchmark_ddp.py:168,208`); (2) one loader-construction helper with 2 callers (after S3); (3) extract shared setup, eval and checkpoint code from `train.py` only at that point; (4) weigh letting the experiment JSON name its model spec and bundle against the configurator ordering (`experiment_config.py:178` reads `block_size` from the spec-resolved baseline; see `configurator.py:37-38`) | 4 → 2 recipe literals; ≤13 → 2 data sites |
| Storage preflight becomes slow | `audit_storage` > 10 s on the pod (`.venv` sits under the scanned `/workspace`) | scandir/`lstat` walk: 1.63 s → 0.23 s locally on 34,633 files | 1 function |
| Checkpoint saves become costly | E2's print shows saves > 1 % of wall time | First drop the step-0 save of a scratch model. Never add an async writer | 1 condition |
| New tracker backend | Needed | Nothing: one `BACKENDS` entry plus one lazy branch (`tracking/factory.py:8,39-53`) | already minimal |
| Multi-node | Not documented | Anti-goal. Only `--standalone` (`tools/launch_training.sh:176`) and the validator's world-size check stand in the way | — |

## 6. Efficiency

Measured locally (arm64 Mac, Python 3.13.3, torch 2.13.0 rather than the pinned 2.14, warm cache):

| Path | Cost |
|---|---|
| Full test suite (77 tests) | 15.0 s wall; the two `train.py` subprocess tests take 10.4 s (77 % of in-test time) |
| Fail-fast `train.py` config error | 0.98 s (mostly `import torch`) |
| `sha256_file(train.bin)` (999,751,682 B) / `max_token_id` / both fused | 0.62 s / 0.11 s / 0.64 s |
| `resolve_experiment.py` | 0.15 s per call, 3 calls per launch |
| `audit_storage.scan_tree` (34,633 files) | 1.63 s |

The plumbing is cheap next to `torch.compile` (about a minute, `train.py:454`). The only accepted efficiency item is E2, and it is accepted for metric accuracy rather than speed. Eval sharding and checkpoint cadence are deferred with triggers (§5).

## 7. Considered and rejected or deferred

- **R1, patch `config['gradient_accumulation_steps']` per rank**: withdrawn. `config` holds the global value by definition (`experiment_config.py:185-189`; `EXPERIMENT_RESOLVED_KEYS`, `:21`). Patching would store two conflicting values in one checkpoint (`train.py:665-668`).
- **R2, `main()` / `__main__` guard for `train.py`**: withdrawn.
  - `exec(open('configurator.py'))` parses `sys.argv` at import (`train.py:141`).
  - The helpers at `:566-611` would have to be hoisted: a reorder of more than 150 lines that breaks the linear read, to save about 2 s (13 %) of suite time.
  - Revisit with the SFT trigger (§5).
- **S1, validator split**: deferred (§5). Its evidence rested on the untracked `smoke.json`. It also has a silent-skip risk: a copied screen JSON would bypass plan checks, so it needs a fixture test first.
- **S2, launcher `CONFIG` variable now**: withdrawn. No second recipe exists. Deferred to the SFT trigger.
- **E5, merge the `train.py` integration fixtures**: withdrawn. The configs differ in 11 keys. The v3 fixture would also move the resume chain off the shipped v2 checkpoint path (`train.py:652-654`).
- **E1, fuse the hash and token scans**: saves about 0.1 s per launch and couples two checks.
- **E3 (checkpoint cadence) and E4 (launcher fan-out)**: cost 6 × 1.05 GB synchronous saves and 0.45 s respectively. Both stay until measured or until §5 triggers fire.
- **Delete or move the `FABRYKA_API_KEY` guard**: rejected (§3, R5). It would delay or remove a fail-fast check.
- **Unify configurator `--model_spec` handling with `resolve_baseline`; the architecture key list ×3; `weights_only` differences; `assert` vs `raise`; `dtype`/`seed` restated in `sample.py`**: each is either intentional or has no demonstrable defect.
- **`pyproject.toml`, `tools/__init__.py`, `python -m tools.x`**: namespace imports already resolve, and `-m` would need `cd` in three scripts.
- **Anti-goals**: config/CLI frameworks, registries and plugins, `Trainer` or stage classes, merging `model.py` with `modeling_pollock.py`, and shell-to-Python rewrites.

## 8. Open questions for the owner

1. Should experiments other than the frozen screen go through `launch_training.sh`? A yes unlocks S1 and its fixture test.
2. `data/screening_500m_gollem_v5/verification.json:25` records config SHA `b3a41f3a…`, but `config/train_pollock.py` at HEAD hashes to `2e74fd79…`. Staging regenerates the receipt (`tools/stage_screening_bundle.sh:41`). Should we commit a fresh receipt, or stop tracking this derived file?
3. `verify_bundle` (`tools/validate_screening_bundle.py:49-228`, 30 `require` checks) is the fatal launch gate, and no test covers it. Its signature already takes explicit paths (`:49-56`), so a tmpdir fixture test is cheap. Should it be added now, or only together with S1?

---
*Process: 4 surveyors mapped the code. Four advisors (code reviewer, scalability, efficiency, devil's advocate) fixed the scope, acceptance test and a 3-round cap. Round 1 produced 13 proposals; Round 2 challenged each one; Round 3 allowed each author one reply per challenged proposal. Outcome: 7 recommendations (8 proposals, with S5 and E6 merged), 1 deferred, 4 withdrawn.*
