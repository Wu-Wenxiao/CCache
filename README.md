# CCache

Official implementation for the NeurIPS 2026 paper,
"Conformal Cache: Reliable Proxy-Discrepancy Caching for Fast Generative Inference".

This repository contains the CCache research implementations for TeaCache and
DiCache on FLUX and Wan2.1, with portable launchers and without private machine
paths, checkpoints or experiment outputs. This README is the single documentation
entry point, including usage, validation limits and outstanding release items.

## Contents

- [Included implementations](#included-implementations)
- [Environment](#environment)
- [Prompt JSON formats](#prompt-json-formats)
- [Launcher interface and defaults](#launcher-interface-and-defaults)
- [TeaCache + CCache on FLUX](#teacache--ccache-on-flux)
- [TeaCache + CCache on Wan2.1](#teacache--ccache-on-wan21)
- [DiCache + CCache on Wan2.1](#dicache--ccache-on-wan21)
- [DiCache + CCache on FLUX](#dicache--ccache-on-flux)
- [Outputs and reproducibility](#outputs-and-reproducibility)
- [Additional parameters and troubleshooting](#additional-parameters-and-troubleshooting)
- [Validation and packaging](#validation-and-packaging)
- [Attribution and licensing](#attribution-and-licensing)
- [Release status](#release-status)

## Included implementations

| Integration | Status | Entry point |
| --- | --- | --- |
| TeaCache + CCache / FLUX | Calibration and adaptive inference | `integrations/teacache/flux/p_teacache_flux_v4_cal_aci.py` |
| TeaCache + CCache / Wan2.1 | Calibration, quantile building and adaptive inference | `integrations/teacache/wan/` |
| DiCache + CCache / Wan2.1 | Joint-stream calibration and adaptive inference | `integrations/dicache/wan/` |
| DiCache + CCache / FLUX | Calibration, quantile building, static CP and adaptive inference | `integrations/dicache/flux/` |

CCache calibrates the discrepancy between a cheap cache proxy and an observed
full-computation discrepancy, then uses timestep-dependent quantiles in the
refresh rule. The source integrations have distinct proxy definitions, score
conventions and timestep indexing; quantile banks must not be interchanged.

```text
integrations/teacache/{flux,wan}/  Research calibration and inference entries
integrations/dicache/{flux,wan}/  Research calibration and inference entries
run_scripts/                    Shell shortcuts for the four integrations
tools/                          Portable launcher, conversion, audit and packaging
examples/                       Synthetic JSON examples (not an evaluation set)
tests/                          CPU-only interface and calibration tests
licenses/                       Preserved upstream license texts
provenance.json                 Original and prepared research-source hashes
```

## Environment

Use Python 3.10+ and a CUDA-capable PyTorch environment for generation. Install
PyTorch for your CUDA version first. The model environments have not been
reconstructed as a version-locked environment in this cleanup.

For FLUX, install `requirements-flux.txt`. A compatible Diffusers version is
required. The TeaCache forward includes compatibility branches. The DiCache
FLUX CCache entries use the separate text/image-token single-block API; the
retained upstream `run_flux_dicache.py` demo uses the older concatenated-token
API. Verify compatibility with your installed Diffusers version.

For Wan, use a separate checkout of the upstream Wan2.1 project and install its
requirements. Set `WAN_ROOT` to the directory containing the `wan` package and
`CKPT_DIR` to your local checkpoint directory. The upstream Wan model code and
model weights are not vendored here. Obtain model access and weights through
the model provider; never put credentials in this repository.

```bash
python -m pip install -r requirements-calibration.txt
# For FLUX generation, after installing CUDA-compatible PyTorch:
python -m pip install -r requirements-flux.txt

# For Wan generation, after preparing the upstream Wan environment:
export WAN_ROOT=/path/to/Wan2.1
export CKPT_DIR=/path/to/Wan2.1-T2V-1.3B
```

All examples below run from the repository root. `--dry-run` prints the command
without loading a model. Set `PYTHON` when invoking shell launchers to select a
specific interpreter; otherwise they use `python3` from the active environment.

The sample JSON files contain only two synthetic prompts for interface checks.
Use a sufficiently large, held-out calibration set for experiments and a
separate evaluation set. No calibration data or fitted quantile bank is shipped.

## Prompt JSON formats

TeaCache FLUX uses a JSON list with `caption` and `image_file` fields:

```json
[
  {
    "caption": "A small cabin beside a mountain lake at sunrise.",
    "image_file": "example_001.png",
    "category": "landscape"
  }
]
```

`image_file` is an output identifier, not an input image. `category` is optional.
Use unique category/filename combinations. See `examples/flux_prompts.json`.

Both Wan integrations and DiCache FLUX accept this common format:

```json
[
  {"prompt": "A small cabin beside a mountain lake at sunrise."},
  {"prompt": "A paper boat floating along a quiet stream."}
]
```

See `examples/prompts.json`. Pass the JSON filename using `--prompts` or
`PROMPT_JSON`; do not place a JSON filename in a single-prompt `PROMPT` variable.
The portable launcher does not automatically convert between these schemas.

## Launcher interface and defaults

```bash
python tools/run.py INTEGRATION ACTION [launcher options] -- [entry-specific options]
python tools/run.py --help
```

Use `calibrate` to collect scores and `infer` for adaptive CCache inference.
`build` is a separate step only for TeaCache Wan and DiCache FLUX; the other
two integrations build their quantile bank during calibration. `baseline` and
`static` are available through this launcher only for DiCache FLUX.

The shell scripts accept the same arguments, omitting `INTEGRATION`:

| Integration | Shell shortcut |
| --- | --- |
| `teacache-flux` | `./run_scripts/run_teacache_flux_ccache.sh` |
| `teacache-wan` | `./run_scripts/run_teacache_wan_ccache.sh` |
| `dicache-flux` | `./run_scripts/run_dicache_flux_ccache.sh` |
| `dicache-wan` | `./run_scripts/run_dicache_wan_ccache.sh` |

For example, calibration from a JSON file on two visible GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
PROMPT_JSON=examples/prompts.json \
MODEL_ID=/path/to/FLUX.1-dev \
OUTPUT_DIR=outputs/dicache-flux/calibration \
./run_scripts/run_dicache_flux_ccache.sh calibrate
```

Command-line options override the corresponding environment variables:

| Option | Environment fallback | Meaning / default |
| --- | --- | --- |
| `--prompts` | `PROMPT_JSON` | Input JSON; required except for `build` |
| `--model-id` | `MODEL_ID` | FLUX model ID or local directory; `black-forest-labs/FLUX.1-dev` |
| `--wan-root` | `WAN_ROOT` | Upstream checkout containing the `wan` package |
| `--checkpoint` | `CKPT_DIR` | Wan local model directory; must match `--task` |
| `--output` | `OUTPUT_DIR` | Output directory; `outputs/INTEGRATION/ACTION` under the repository |
| `--qhat` | `QHAT_JSON` | Quantile master JSON for `infer`/`static`; output JSON for TeaCache Wan `build` |
| `--csv` | `CALIBRATION_CSV` | Calibration CSV input for `build` |
| `--workers` | `GPUS_PER_NODE` | Number of independent inference workers where torchrun is used; `1` |
| `--steps` | `SAMPLE_STEPS` | Sampling steps; see defaults below |
| `--seed` | `SEED` | Base seed; `42`; per-prompt seed handling is integration-specific |
| `--threshold` | `THRESHOLD` | Refresh threshold for inference; see defaults below |
| `--init-q` | `INIT_Q` | Initial coverage level for adaptive inference, not miscoverage alpha |
| `--cp-level` | None | Fixed coverage key for DiCache FLUX `static`; `0.90` |
| `--task` | `TASK` | `flux-dev` for DiCache FLUX; `t2v-1.3B` for Wan |
| `--size` | `SIZE` | Wan resolution; `832*480`; quote this value in shell commands |
| `--skip-save` | None | Disable calibration image saving for TeaCache FLUX only |
| `--dry-run` | None | Print the generated command without running or loading a model |

`PYTHON` selects the interpreter only for the shell shortcuts.
`CUDA_VISIBLE_DEVICES` controls which GPUs the underlying entries can see.
The launcher converts its own path arguments to absolute paths before running
the entry inside `--output`. Extra path arguments forwarded after `--` should
therefore be absolute paths.

| Integration | Sampling steps | Refresh threshold | Initial coverage |
| --- | --- | --- | --- |
| TeaCache FLUX | 28 | 0.6 | 0.95 |
| TeaCache Wan | 50 | 0.2 | 0.95 |
| DiCache FLUX | 30 | 0.4 | 0.80 |
| DiCache Wan | 50 | 0.08 | 0.95 |

These are launcher defaults, not universal optimal settings or measured
speedup guarantees. They do not override every option in the research entries.
For a different Wan model, set both `--task` and `--checkpoint` consistently.

### Multiple GPUs

| Integration | Calibration | Inference |
| --- | --- | --- |
| TeaCache FLUX | Internal GPU worker spawning | Internal GPU worker spawning |
| TeaCache Wan | Internal worker spawning over visible GPUs | torchrun; set `--workers` |
| DiCache FLUX | Internal worker spawning over visible GPUs | torchrun; set `--workers` |
| DiCache Wan | Internal worker spawning over visible GPUs | torchrun; set `--workers` |

These launcher configurations parallelize independent prompts on one machine;
they do not shard a single generation across GPUs. Each worker needs enough
memory for its model. Do not wrap `tools/run.py` or the shell shortcuts in a
second torchrun invocation. For torchrun-backed inference, set `--workers` to
the number of GPUs selected by `CUDA_VISIBLE_DEVICES`; for calibration,
`--workers` is not used. TeaCache FLUX also ignores `--workers` during inference:
use visible devices or its forwarded `--gpus` option instead.

## TeaCache + CCache on FLUX

TeaCache FLUX input records require `caption` and `image_file`; `category` is optional.
The image filename is an output identifier, not a required input image.

```bash
CUDA_VISIBLE_DEVICES=0,1 python tools/run.py teacache-flux calibrate \
  --prompts examples/flux_prompts.json \
  --model-id black-forest-labs/FLUX.1-dev \
  --output outputs/teacache-flux/calibration --skip-save

CUDA_VISIBLE_DEVICES=0,1 python tools/run.py teacache-flux infer \
  --prompts /path/to/flux_eval_prompts.json \
  --qhat outputs/teacache-flux/calibration/calibration_stepwise_q_hat_master.json \
  --output outputs/teacache-flux/inference --threshold 0.6 --init-q 0.95
```

Calibration writes the CSV and quantile bank automatically. The default is
28 sampling steps. FLUX uses its own GPU worker spawning; visible devices are
controlled by `CUDA_VISIBLE_DEVICES` or the forwarded `--gpus` option.
The older `p_teacache_flux_cal_v2.py` calibration entry is retained for reference;
the portable launcher uses the combined `v4_cal_aci` entry for calibration and inference.

## TeaCache + CCache on Wan2.1

Wan examples use a JSON list of objects with a `prompt` field. The wrapper
defaults to `t2v-1.3B`, `832*480`, 50 sampling steps and seed 42. Thresholds are
configuration values, not claims about a fixed speedup.

```bash
CUDA_VISIBLE_DEVICES=0,1 python tools/run.py teacache-wan calibrate \
  --prompts examples/prompts.json \
  --output outputs/teacache-wan/calibration

python tools/csv_to_true_cp.py \
  outputs/teacache-wan/calibration/t2v-1.3B_seed42_cp_calibration_results.csv

python tools/run.py teacache-wan build \
  --csv outputs/teacache-wan/calibration/t2v-1.3B_seed42_cp_calibration_results-true.csv \
  --qhat outputs/teacache-wan/qhat.json

CUDA_VISIBLE_DEVICES=0,1 python tools/run.py teacache-wan infer \
  --prompts /path/to/wan_eval_prompts.json --workers 2 \
  --qhat outputs/teacache-wan/qhat.json \
  --output outputs/teacache-wan/inference --threshold 0.2 --init-q 0.95
```

The original Wan calibration records `max(0, gt_diff - pred_diff)`. The separate
conversion command reconstructs the signed `gt_diff - pred_diff` score used by
the signed-score workflow. It writes a new CSV and preserves the original.
The legacy quantile estimator is retained without numerical changes. Its bank
interleaves conditional/unconditional forward calls (up to 100 entries for
50 sampling steps), with zero placeholders where no score exists.

Calibration uses the original multiprocessing entry and all visible GPUs.
Inference uses independent `torchrun` workers; `--workers` should match the
number of visible GPUs. Calibration output directories must be fresh to avoid
mixing temporary records from different jobs.

## DiCache + CCache on Wan2.1

```bash
CUDA_VISIBLE_DEVICES=0,1 python tools/run.py dicache-wan calibrate \
  --prompts examples/prompts.json \
  --output outputs/dicache-wan/calibration

CUDA_VISIBLE_DEVICES=0,1 python tools/run.py dicache-wan infer \
  --prompts /path/to/wan_eval_prompts.json --workers 2 \
  --qhat outputs/dicache-wan/calibration/dicache_q_hat_seed42.json \
  --output outputs/dicache-wan/inference --threshold 0.08 --init-q 0.95
```

This implementation calibrates both CFG streams and exports an interleaved
quantile bank directly. Its existing calibration uses the nonnegative score
`max(0, gt_diff - delta_y)`. This convention is preserved in this release
candidate; it should not be described as the signed-score workflow above.
Use the same task, sampling steps and forwarded `--ret_ratio` configuration
for calibration and inference.

## DiCache + CCache on FLUX

The CCache implementation is supplied by four research source files:

- `cp_calibrate_flux.py`: full-computation calibration with a shallow-block probe.
- `cp_aggregate_flux.py`: timestep-wise quantile-bank construction.
- `p_dicache_generate_flux.py`: batch baseline or fixed-coverage CP inference.
- `p_dicache_generate_flux_aci.py`: batch CP + adaptive coverage inference.

DiCache FLUX accepts the ordinary `prompt` JSON schema in `examples/prompts.json`.
It defaults to 30 steps, guidance 3.5, a one-block probe, threshold 0.4 and
initial coverage 0.80. The portable launcher uses seed 42 unless overridden.
Calibration uses visible-GPU multiprocessing; inference uses `--workers`
independent torchrun workers.

```bash
CUDA_VISIBLE_DEVICES=0,1 python tools/run.py dicache-flux calibrate \
  --prompts examples/prompts.json \
  --model-id black-forest-labs/FLUX.1-dev \
  --output outputs/dicache-flux/calibration --steps 30

python tools/run.py dicache-flux build \
  --csv outputs/dicache-flux/calibration/flux-dev_seed42_cp_calibration_results.csv \
  --output outputs/dicache-flux/quantiles --seed 42 -- --clip_nonneg

CUDA_VISIBLE_DEVICES=0,1 python tools/run.py dicache-flux infer \
  --prompts /path/to/flux_eval_prompts.json \
  --model-id black-forest-labs/FLUX.1-dev --workers 2 \
  --qhat outputs/dicache-flux/quantiles/stepwise_q_hat_master_seed42.json \
  --output outputs/dicache-flux/inference --steps 30 \
  --threshold 0.4 --init-q 0.80
```

Calibration computes signed `cp_score = delta_residual - delta_y`, where
`delta_y` measures probe-output change and `delta_residual` measures change in
the image-token residual cached by DiCache. The example uses `--clip_nonneg`
to match the source calibration launcher; omit it to aggregate signed scores.
The bank is indexed once per sampling step, with no conditional/unconditional
interleaving. Keep the sampling steps, model, resolution and probe depth
consistent across calibration and inference. The supplied calibration targets
`delta_y`; the alternative inference-only `delta_minus` mode requires matching
calibration and should not reuse this bank.

To compare the batch baseline and fixed-coverage CP with the adaptive run:

```bash
CUDA_VISIBLE_DEVICES=0,1 python tools/run.py dicache-flux baseline \
  --prompts /path/to/flux_eval_prompts.json --workers 2 \
  --output outputs/dicache-flux/baseline --steps 30 --threshold 0.4

CUDA_VISIBLE_DEVICES=0,1 python tools/run.py dicache-flux static \
  --prompts /path/to/flux_eval_prompts.json --workers 2 \
  --qhat outputs/dicache-flux/quantiles/stepwise_q_hat_master_seed42.json \
  --output outputs/dicache-flux/static --steps 30 \
  --threshold 0.4 --cp-level 0.90
```

Use the same model ID/local checkpoint, prompts, seed and generation settings
for all comparison runs. `baseline` does not load a quantile bank.
The older `run_flux_dicache.py` upstream demo remains as a baseline reference;
the portable launcher uses the newer batch implementations.

## Outputs and reproducibility

The filenames below correspond to the example task and seed; changing them
changes task/seed-qualified filenames. All paths are relative to `--output`.

| Integration / action | Main output |
| --- | --- |
| TeaCache FLUX calibration | `calibration_results.csv`, `calibration_stepwise_q_hat_master.json` and a timestep summary CSV |
| TeaCache Wan calibration | `t2v-1.3B_seed42_cp_calibration_results.csv` |
| TeaCache Wan signed-score conversion | Adjacent `*-true.csv`; the original CSV is preserved |
| TeaCache Wan build | The `--qhat` file (or `qhat.json` in `--output`) and per-level JSON files |
| DiCache Wan calibration | `dicache_t2v-1.3B_seed42_cp_calibration_results.csv` and `dicache_q_hat_seed42.json` |
| DiCache FLUX calibration | `flux-dev_seed42_cp_calibration_results.csv` |
| DiCache FLUX build | `stepwise_q_hat_master_seed42.json` and per-level JSON files |

DiCache FLUX `build` uses `--output` to choose the directory, not `--qhat` to
rename its output. Quantile construction needs only the calibration dependencies,
not model weights or a GPU.

TeaCache FLUX generation saves images as `<category>/<image_stem>-0.png`, with
per-worker timing/skip-statistics CSVs. The ordinary DiCache FLUX prompt mode
saves prompt-derived PNG filenames and per-rank skip statistics. Wan text-to-video
entries save MP4 files and per-rank skip statistics; supported text-to-image
tasks use PNG instead. Names and auxiliary files remain integration-specific.

Use a fresh calibration directory: the launcher rejects nonempty calibration
outputs to prevent mixing temporary records. Also use distinct inference
directories for different settings; entries may skip existing image/video
filenames. Duplicate prompt-derived names can collide, so keep evaluation
identifiers/prompts unique as required by the selected entry.

Keep calibration and inference configurations aligned: model, sampling steps,
scheduler-related options, resolution, guidance, proxy/probe settings and score
convention. A quantile bank is not portable across the four integrations.
Recorded score counts need not equal the sampling-step count: an initial step
may lack a previous reference, and Wan CFG streams can yield two forward-call
indices per sampling step. Inspect score rows and timestep indices rather than
assuming one calibration record per sampler step. Missing-score placeholders
are not observed zero errors.

## Additional parameters and troubleshooting

Model-specific arguments can be forwarded after `--`, for example:

```bash
python tools/run.py teacache-flux infer \
  --prompts examples/flux_prompts.json --qhat /path/to/qhat.json \
  --dry-run -- --height 1024 --width 1024 --ignore_aspect_ratio
```

Arguments after `--` belong to the selected entry, not the wrapper; their names
can differ across integrations. Consult that entry's `--help` in the installed
model environment. Do not repeat wrapper-managed options after `--` unless you
intentionally need to override the generated command.

- **Missing `wan` package:** set `WAN_ROOT` to the checkout containing `wan/`,
  not to the package directory itself; install that checkout's dependencies.
- **Only one GPU used for inference:** Wan and DiCache FLUX default to one
  torchrun worker even when more GPUs are visible. Pass `--workers N`.
- **Missing or incompatible quantile bank:** finish the matching calibration
  and, where needed, build stage. Pass the master JSON, not an individual-level
  file. Ensure requested coverage levels exist; adaptive inference needs the
  levels it can visit, not just the initial one.
- **TeaCache Wan CSV schema error:** its builder expects `even_cond`/`odd_uncond`
  stream labels and signed scores; do not feed it DiCache CSVs.
- **Diffusers forward/signature error:** these research forwards depend on
  transformer-block APIs. Check the environment compatibility note above;
  no universally compatible Diffusers version is claimed.
- **Empty or fewer outputs than prompts:** check worker logs, JSON fields,
  filename collisions and pre-existing output files before changing parameters.

## Validation and packaging

Run the CPU checks from the repository root after installing the calibration
dependencies. These commands do not download models or invoke CUDA generation:

```bash
python -m unittest discover -s tests -v
python tools/audit_release.py
python tools/package_release.py --output ../CCache-source.zip
```

The packager requires a new archive filename outside the source tree. It runs
the audit, verifies ZIP integrity and writes an adjacent `.sha256` file. It
excludes Git history, Python bytecode and Finder metadata. The audit is a
heuristic private-path/credential/artifact scan, not a proof that arbitrary new
content is safe to publish. Generated traces contain prompts and may contain
local paths; keep experiment outputs out of the source release.

### Validation record

Local validation date: 2026-10-30.

- Nine CPU tests passed using Python 3.12.14. They cover emitted CLI arguments
  for all four integrations, paths containing spaces, argument forwarding,
  model-independent quantile building, signed-score conversion, rejection of
  incompatible calibration schemas, and DiCache FLUX signed versus nonnegative
  quantile aggregation.
- All Python files passed AST parsing and all shell launchers passed `bash -n`.
- All 15 runnable launcher/help examples in this README passed dry-run or help
  checks. Internal section links were checked, and README is the only Markdown
  file in the prepared source tree.
- Source comparison confirmed that 130 original top-level functions/classes
  across 14 research files are unchanged at the AST level.
- The source tree passed the private-path/credential/artifact scan. A separate
  check for the source account and host identifiers found no matches.
- All 40 files in the first download matched their source-host SHA-256 hashes.
  The second checkout supplied four DiCache FLUX implementations plus an
  original launcher and README; all six also matched their source-host hashes.
  The raw launcher and README contain private configuration and remain only in
  the private snapshot, outside this package.
- Original snapshots and deferred integrations are outside this candidate and
  excluded from the archive. All source-host operations were read-only.

Not validated here: full CUDA generation, image/video quality, speedup,
compatibility with a particular upstream checkout or Diffusers version, or
formal coverage under an adaptive deployment trajectory. No new experimental
results are claimed. Model dependencies and weights were not downloaded for
these CPU packaging checks.

## Attribution and licensing

The integrations build on TeaCache, DiCache, Wan2.1 and the FLUX implementation
in Diffusers. Original copyright notices are retained. File names reflect the
research implementations so they can be traced back to the source snapshot.
`provenance.json` records original and prepared research-file hashes without
private host paths or account identifiers.

| Component | Upstream project | License evidence in the downloaded source |
| --- | --- | --- |
| TeaCache-derived integrations | [TeaCache](https://github.com/ali-vilab/TeaCache) | Apache-2.0; copied unchanged to `licenses/TeaCache-Apache-2.0.txt` |
| Wan-derived integrations | [Wan2.1](https://github.com/Wan-Video/Wan2.1) | Apache-2.0; copied unchanged to `licenses/Wan-Apache-2.0.txt` |
| DiCache-derived integrations | [DiCache](https://github.com/Bujiazi/DiCache) | No standalone license was found in the inspected source checkout; redistribution terms remain to be confirmed |
| FLUX / Diffusers | [Diffusers](https://github.com/huggingface/diffusers) | External dependency; not vendored as a package |

The upstream licenses do not determine the license of new CCache contributions.
No blanket repository license has been assigned to the CCache contributions.
Licensing remains to be finalized; availability of the source is not itself
a blanket license grant. Preserve all applicable upstream notices. Model weights
and datasets have their own terms and are not included.

Release-preparation changes include portable launchers and synthetic examples,
removal of hardcoded private jobs from the legacy Wan quantile script, and a
main guard plus configurable arguments for the DiCache FLUX demo. The DiCache
FLUX calibration, static-CP and adaptive-inference sources were collected from
a second checkout; personal shorthand in comments/help text was removed. The
cache forward functions and numerical quantile implementations are preserved.

## Release status

Scope is limited to TeaCache + CCache and DiCache + CCache, each on FLUX and
Wan. DiCache FLUX also includes baseline and fixed-coverage inference entries.
No other baseline integrations are included.

Release preparation: source-only selection, checksummed private snapshots kept
outside the repository, private paths and machine-specific launch settings removed,
portable launchers, usage instructions and retained upstream notices/licenses.
No model weights, generated media, real prompt datasets, fitted calibration
artifacts, experiment logs, credentials or source-server Git history are included.

Outstanding release items:

- Select a license for the CCache contributions and confirm DiCache
  redistribution terms.
- Add complete paper/citation metadata when available.
- Run end-to-end GPU checks for all four integrations with the intended Wan
  and Diffusers environments and record their versions. Include the newly
  collected DiCache FLUX calibration, static and adaptive entries; their
  presence and CPU interfaces were checked, not end-to-end GPU execution.

Repository: [Wu-Wenxiao/CCache](https://github.com/Wu-Wenxiao/CCache).
The original repository history is preserved. Source-server operations were
read-only; no code on the source servers was modified during preparation.
