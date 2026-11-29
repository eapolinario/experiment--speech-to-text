# Repository Update Plan

## Python 3.14 / pyannote 4 Migration Status

- **Implementation status:** integrated on `main` after separate configuration, source, test, and review lanes.
- **Runtime:** CPython 3.14.3 managed by `uv` inside the Nix flake; no Nix-provided Python package is used.
- **Diarization:** pyannote-audio 4.1.1 loads `pyannote/speaker-diarization-3.1` through `Pipeline.from_pretrained` and processes the full recording in memory.
- **Validation:** Nix shell sync, `uv lock --check`, `uv pip check`, Python compilation, 16 pytest tests, and 85% source coverage pass.
- **Credentialed smoke test:** pipeline load and a silent 2-second CPU inference completed successfully on Python 3.14.3.
- **Remaining action:** live CUDA/MPS/microphone smoke tests and owner decisions on branch cleanup and model-revision pinning.

## Baseline

- **Original state:** `main` matched `origin/main` at `d617821`.
- **Open GitHub issues:** none.
- **Open or draft pull requests:** all PRs 1-12 were merged.
- **Stale work:** remote feature branches from merged PRs remain candidates for deletion.
- **Initial validation:** `uv lock --check`, `uv pip check`, Python compilation, and 5 pytest tests passed.
- **Initial coverage:** 53% for `src/main.py`.

## Goals

1. Make project identity and user-facing documentation consistent with the actual speech-to-text/diarization behavior.
2. Make runtime configuration explicit and remove avoidable startup and empty-recording failures.
3. Raise automated coverage around configuration, recording, and resampling.
4. Add CI for supported platforms.
5. Bring GitHub metadata and stale branch references up to date without merging or publishing dependency upgrades blindly.
6. Stage dependency upgrades only after compatibility evidence is collected.

## GitHub and Repository Audit

| Item | Finding | Required action |
|---|---|---|
| Issues | No issues exist; Issues are enabled | No issue updates or issue creation is needed |
| PR #11 | Merged and represented by commit `d617821` | Update the PR description: the final implementation passes `HF_TOKEN` explicitly to diart model loaders and no longer calls `huggingface_hub.login()` |
| PR #12 | Merged and its description matches the final cleanup, dependency, and test changes | No update needed |
| Open PRs | None | No merge action needed |
| Merged remote branches | `claude/*`, `copilot/*`, and `fix/dependency-environments` refs remain | Treat as cleanup candidates; deletion is proposal-only until repository policy is confirmed |
| CI | No workflow files exist | Add unit-test CI |
| Releases | No releases exist | No release changes requested |

## Workstreams

### W1: Configuration and project identity

**Files:** `README.md`, `pyproject.toml`, `flake.nix`, `.env.example`

- Rename package identity and the Nix description from text-to-speech to speech-to-text/diarization.
- Keep the GitHub repository remote name unchanged unless the owner explicitly requests a repository rename.
- Add a `.env.example` containing `HF_TOKEN=` and `TRANSCRIPTION_LANGUAGE=portuguese`.
- Declare NumPy as a direct runtime dependency.
- Add a brief setup note explaining that gated Hugging Face access is needed for `pyannote/segmentation` and `pyannote/embedding`.
- Remove or align stale model names in the README with the models/configuration used by `src/main.py`.
- Do not change the runtime language default until W2 implementation and tests agree on `portuguese` as the default.

**Acceptance:** setup instructions match `src/main.py`; no direct-runtime dependency is undeclared; no secret value is committed.

### W2: Runtime robustness and language configuration

**Files:** `src/main.py`

- Add `TRANSCRIPTION_LANGUAGE` environment handling with default `portuguese`.
- Pass the selected language to the Whisper pipeline.
- Consider passing `HF_TOKEN` explicitly to `hf_pipeline` for fresh environments, while preserving no-secret logging.
- In `record_until_enter()`, raise a clear `RuntimeError` instead of allowing `np.concatenate()` to fail when no input frames were captured.
- In `record_until_enter()`, handle an empty or unavailable resampling input safely.
- In `transcribe_segments()`, return no results for empty audio and ensure time boundaries do not produce out-of-range chunks.
- Preserve the existing hardware priority: CUDA, then MPS, then CPU.
- Preserve 16 kHz transcription and chunked temporary-WAV cleanup behavior.

**Acceptance:** startup/configuration behavior is explicit, immediate Enter produces a readable error, and the existing 16 kHz/transcription flow remains intact.

### W3: Tests and CI

**Files:** `tests/conftest.py`, `tests/test_main.py`, `.github/workflows/*.yml`

- Keep `sounddevice` mocked in unit tests so tests do not require live hardware.
- Add tests for:
  - immediate stop or no captured frames;
  - empty audio in `transcribe_segments()`;
  - resampling through the existing mocked-device path;
  - `TRANSCRIPTION_LANGUAGE` default and override;
  - missing `HF_TOKEN` startup behavior;
  - CUDA/MPS/CPU device-priority branches;
  - clipping/out-of-range segment boundaries;
  - inference exception cleanup already covered by existing tests.
- Add GitHub Actions to install Python 3.12 and run `uv sync --all-groups`, `uv pip check`, `uv run pytest`, and `uv run pytest --cov=src --cov-report=term-missing`.
- Run Linux CI first; add macOS only after native PortAudio/model-test behavior is verified. Do not add Windows CI because the project explicitly excludes Windows in `pyproject.toml`.

**Acceptance:** tests cover configuration and recording failure paths, CI is reproducible, and no live Hugging Face credentials are needed for normal unit tests.

### W4: Dependency compatibility audit and staged upgrade

**Files:** `pyproject.toml`, `uv.lock` only after compatibility evidence

- Audit direct dependencies separately from transitive packages.
- Keep the current Torch/Torchaudio `<2.6` constraint until a compatibility matrix proves that diart/pyannote-audio work with a newer stack.
- Check Transformers, huggingface-hub, diart, pyannote-audio, NumPy, pytest, and pytest-cov for compatible target versions.
- Upgrade direct dependencies in one reviewed PR, then update `uv.lock` and rerun tests plus a credentialed real-model smoke test.
- Do not upgrade every package reported as outdated in one PR.

**Acceptance:** an upgrade has a documented compatibility reason, lockfile change, test result, and real-model smoke-test record when credentials and hardware are available.

### W5: GitHub metadata and branch cleanup

**Files:** GitHub PR metadata and remote Git refs; no source file required

- Update PR #11's description to match the merged implementation and remove the obsolete `huggingface_hub.login()` claim.
- Leave PR #12 unchanged.
- Do not create or close issues because none exist.
- Delete merged remote branches only after owner confirmation; proposed refs are:
  - `claude/diarization-models-research-kAsHU`
  - `claude/fix-audio-oom-error-IDf97`
  - `claude/refactor-backend-config-zmJp7`
  - `claude/remove-diarizers-submodule-9jC6X`
  - `claude/speaker-consistency-diarization-KrmuX`
  - `claude/update-readme-gpu-support-yAKZg`
  - `copilot/sub-pr-11`
  - `copilot/sub-pr-3`
  - `copilot/sub-pr-5`
  - `copilot/sub-pr-8`
  - `fix/dependency-environments`
- Enable GitHub automatic deletion of merged branches after policy confirmation.

**Acceptance:** PR description matches `main`; branch deletion is explicit and reversible or owner-approved.

## Parallel Lane Board

| Lane | CWD/isolation | Owned files or contract | Next gate |
|---|---|---|---|
| W1 docs/config | managed Git worktree | README/config/env template only | lock/sync and source-to-doc consistency review |
| W2 runtime | managed Git worktree | `src/main.py` only | focused test repro and source review |
| W3 tests/CI | managed Git worktree | `tests/**` and `.github/workflows/**` | unit suite and workflow syntax review |
| W4 dependency audit | read-only or separate worktree | compatibility report only; no lockfile mutation in the audit pass | owner approval of target versions |
| W5 GitHub metadata | repository/`gh` only | PR #11 body; no source mutation | PR description review |
| W6 branch cleanup | proposal-only | remote branch deletion commands only | owner confirmation |

W1 and W2 are independent and may start together. W3 should use the same agreed `TRANSCRIPTION_LANGUAGE` contract as W2 but does not need to wait for implementation if its test contract is recorded first. W4 is independent. W5 and W6 are independent repository-administration lanes.

## Execution Order

1. **Start in parallel:** W1, W2, W3 test/CI design, W4 compatibility audit, W5 PR metadata, and W6 branch cleanup proposal.
2. **Integrate:** merge lane diffs only after one owner per worktree and focused validation.
3. **Review:** use fresh read-only reviewers for correctness, tests/CI, and documentation consistency.
4. **Fix:** assign accepted findings back to the original lane writer.
5. **Validate:** rerun affected tests and lock checks after integration.
6. **Publish:** push, PR, or branch actions only after explicit publication authority and final review.

## Verification Gates

- `git diff --check`
- `uv lock --check`
- `uv pip check`
- `uv run python -m compileall -q src tests`
- `uv run pytest`
- `uv run pytest --cov=src --cov-report=term-missing`
- Fresh review of source, tests, docs, and external metadata.
- Real microphone/model smoke test remains a credentialed, hardware-dependent gate; unit-test success does not replace it.

## Explicitly Deferred or Out of Scope

- Repository rename from `experiment--speech-to-text` to a new GitHub slug.
- Merge of a dependency upgrade PR without compatibility evidence.
- Windows support despite the [pyproject.toml](../../pyproject.toml) platform exclusion.
- Persistent storage or a database.
- Realtime streaming transcription/UI changes.
- Batch ASR optimization or a new diarization backend.
- Deletion or creation of GitHub branches/issues/PRs without final owner confirmation, except approved PR description updates.
