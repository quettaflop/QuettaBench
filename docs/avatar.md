# Saved avatar renders

Run `just probe avatar` on trusted, local MP4s on Linux x86-64. The probe never requests a render, contacts a judge or uploads media. It invokes the original evaluators as CPU tools in separate environments. The package and serving image need no additional ML dependencies.

## Input and output

Write one JSON object per line. Use a short opaque system and case ID. Paths resolve from the manifest. Each system and case pair must be unique. For a single input in the current directory, run

```sh
printf '{"system":"demo","case":"001","video":"clip.mp4","sha256":"%s"}\n' \
  "$(sha256sum clip.mp4 | cut -d' ' -f1)" > clips.jsonl
```

Match the portrait, narration, language and duration before comparing two systems. A filename or a shared case ID cannot prove those match. The SHA identifies the actual MP4. Keep media, traces and model files private.

Give each run a fresh parent directory under `results/probes/`. The probe verifies all media hashes, reads code from a fixed Git commit, checks the package pins and FFmpeg digest, and flushes each result to `scores.jsonl`. Use results only if `run.json` has `run_status.status == "ok"`. A crash may leave partial rows. Individual unavailable measurements are withheld. A run with none observed fails.

## Original SyncNet

[Chung and Zisserman, *Out of time*](https://www.robots.ox.ac.uk/~vgg/software/lipsync/) describe the model and the research terms for the weights. The [code](https://github.com/joonson/syncnet_python/tree/907c0b579c2e2d83f0eae1b2ac9e720cde4e5623) is MIT. Check permission for the weights separately before downloading. No code, weights or video from upstream ship here.

Install once outside the checkout with `git`, `uv` and `curl`. The kit needs no Git submodules.

```sh
kit="$HOME/avatar-kits/syncnet"
mkdir -p "$kit/weights"
git clone --no-checkout https://github.com/joonson/syncnet_python.git "$kit/src"
uv venv --python 3.10.20 --no-project "$kit/env"
uv pip sync --python "$kit/env/bin/python" --torch-backend cpu quettabench/probes/_avatar/syncnet.txt
base=https://www.robots.ox.ac.uk/~vgg/software/lipsync/data
for file in sfd_face.pth syncnet_v2.model; do
  curl -fLSs "$base/$file" -o "$kit/weights/$file" || exit 1
done
taskset -c 0-2 just probe avatar syncnet --kit "$kit" --manifest clips.jsonl \
  --out results/probes/cpu/avatar/syncnet-01/scores.jsonl
```

Keep the number of visible CPUs constant across runs. Replace `0-2` with three CPUs allowed on your host. SyncNet lets FFmpeg choose its thread count when it converts the video. On two test clips, changing the visible CPU count from three to 16 changed the decoded frames and shifted the minimum distances by 0.045 and 0.016. Audio and offsets were unchanged. Each row records `visible_cpus`.

Both checkpoint digests are pinned. The original `run_pipeline.py` detects, tracks and crops faces at 25 fps, with the default 100-frame minimum track setting. `run_syncnet.py` reports a signed offset (one frame is 40 ms), minimum distance and confidence per crop. A missing track has no offset. A track near the end of the search range (±15 frames) may be clipped. An offset of zero does not establish local lip timing, speaker identity or preservation of the original words. Listen to the input and the soundtrack separately.

## THEval clip measurements

The [THEval release](https://github.com/Newbyl/THEval/tree/cfe23fe1804c29bbc1b84fe6eeb2cd94c24098f5) uses Apache-2.0 for its code. The CPU profile calls the original lip dynamics, eyebrow dynamics, silent lip stability and lip sync scripts on one clip at a time. Both synchronization scripts receive the same mono 16 kHz WAV extracted from the MP4 by THEval. Using a different soundtrack or resampling path can change the measurements.

```sh
kit="$HOME/avatar-kits/theval"
git clone --no-checkout https://github.com/Newbyl/THEval.git "$kit/src"
uv venv --python 3.10.20 --no-project "$kit/env"
uv pip sync --python "$kit/env/bin/python" --torch-backend cpu quettabench/probes/_avatar/theval.txt
just probe avatar theval --kit "$kit" --manifest clips.jsonl \
  --out results/probes/cpu/avatar/theval-01/scores.jsonl
```

On Debian the OpenCV wheels need the OpenGL and GLib runtime libraries. Decord 0.6.0's Linux wheel has an inconsistent internal Python tag. `uv pip check` can flag it even after a successful install. Verify decoding with the intended inputs before a large run.

The `raw` object holds native values in the scripts' own units. `missing` identifies the unmeasured metrics and any upstream NaN, including clips without a qualifying silent interval. A zero is a measurement. These values have no common direction or scale and cannot be averaged into a THEval score.

The quality metrics require TOPIQ and MUSIQ. The [weight repository](https://huggingface.co/chaofengc/IQA-PyTorch-Weights) lists CC BY-NC-SA 4.0 and points to the individual model terms. Head motion requires [FaceXFormer](https://github.com/Kartik-3004/facexformer) and [RetinaFace](https://github.com/serengil/retinaface) with additional model assets. The CPU profile neither obtains those checkpoints nor scores substitutes.

## Complete THEval reports

Use `theval-score` only when you already have all eight original reports for the same cases, including real matched ground truth. Generate them with the [pinned metric scripts](https://github.com/Newbyl/THEval/tree/cfe23fe1804c29bbc1b84fe6eeb2cd94c24098f5#run-the-metrics) where licensed. Put the files for each system in a directory named for that system, using `GT` for the matched reference set. The filenames are `global_aesthetic.csv`, `mouth_quality.csv`, `face_quality.csv`, `lip_dynamics.csv`, `head_motion_dynamics.csv`, `eyebrow_dynamics.csv`, `silent_lip_stability.csv` and `lip_sync.csv`.

```sh
printf '%s\n' reports/GT reports/candidate > sets.txt
just probe avatar theval-score --kit "$HOME/avatar-kits/theval" --manifest sets.txt \
  --out results/probes/cpu/avatar/theval-score-01/scores.jsonl
```

The manifest lists one report directory per line. Each video basename without its extension identifies one case. Confirm that equal IDs represent the same task and that every required case is present. The probe checks the same unique IDs across all files, rejects missing values and verifies the native summaries against the individual rows within rounding error. It uses the original collector and default eight-metric scorer. Under `normalized`, 1 means an exact match to the GT means. Values can be negative. The output excludes the reference and the rank that counts it as a contender.

A complete score on custom cases is specific to those cases. The shipped example GT row does not match arbitrary videos. Only the original evaluation set and protocol support comparisons to published THEval results.

## StreamEval avatar performance

This profile replays local decisions with the [StreamEval evaluator](https://github.com/StreamEval/StreamEval/blob/e3babc20b83457dfc02914e2b64172401cdc833c/docs/evaluation.md). Its code is Apache-2.0. Its [benchmark timelines, oracles and generated media](https://github.com/StreamEval/StreamEval/tree/e3babc20b83457dfc02914e2b64172401cdc833c/benchmark/v1) are CC BY 4.0. The kit uses the bundled full roster. It never downloads the media.

```sh
kit="$HOME/avatar-kits/streameval"
git clone --no-checkout https://github.com/StreamEval/StreamEval.git "$kit/src"
uv venv --python 3.10.20 --no-project "$kit/env"
uv pip sync --python "$kit/env/bin/python" quettabench/probes/_avatar/streameval.txt
printf '{"observations":[]}\n' > roster.json
just probe avatar streameval --kit "$kit" --manifest roster.json \
  --out results/probes/cpu/avatar/roster-01/scores.jsonl
```

An empty list inventories 60 `avatar_performance` cases, 12 at each of 15, 30, 60, 120 and 300 seconds. Three repeats give 180 job IDs. To validate local copies of the 180 source assets, add `"media":"path/to/data"` pointing at StreamEval's data root. A missing or mismatched asset fails that check.

For offline scoring, list the relative files for one frozen system in `observations`. Each file uses the original [prepared run format](https://github.com/StreamEval/StreamEval/blob/e3babc20b83457dfc02914e2b64172401cdc833c/streameval/scoring/report.py) with `job_id`, `system_id`, `system_config_sha256` and `metric_decisions`. Each decision needs its unit ID, status, any applicable value and an `evidence` object with `artifact_ref` and `sha256`. The manifest directory is the evidence root. Use the same command with the new manifest and a fresh output directory.

StreamEval checks evidence hashes and case membership. The probe rejects duplicate repeats and mixed configurations. Each of visual quality, AV sync, stability, following and identity has a separate coverage count. Only complete metrics get scores. Replayed decisions are provisional. They cannot establish judge provenance, latency, client presentation timing or leaderboard eligibility. Arbitrary MP4 files lack the input events and decisions required here.

## Adapted AV check on existing clips

Use the StreamEval kit above and an ordinary clip manifest. The public [input media](https://huggingface.co/datasets/StreamEval/StreamEval/tree/9cde56a10e3a5b081bff07b5d634564c8c974cd3/data) are only for verifying the roster or a separate benchmark run. Keep saved clip results separate from the benchmark.

```sh
just probe avatar streameval-av --kit "$kit" --manifest clips.jsonl \
  --out results/probes/cpu/avatar/av-01/scores.jsonl
```

Each system needs independent single-speaker sessions with an audio track of at least one second. Use one short MP4 per session and one system ID per fixed configuration. Keep different prompts in different sessions. The probe rejects identical files or repeated decoded audio within a system. It cannot detect a repeat that has been re-encoded.

Two substitutions make the result a diagnostic. FFmpeg samples the MP4 timeline every 250 ms with one event per clip in place of client presentation times and event windows. The local [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe/tree/v0.10.21) supplies opening labels in place of a vision judge. Divide the pixel gap between landmarks 13 and 14 by the distance between mouth corners 61 and 291. The three fixed boundaries 0.03, 0.10 and 0.25 map this ratio to 0 through 3. Missing, ambiguous and degenerate faces count as invisible. These heuristic labels can miss occlusions and pose changes.

The original [AV rule](https://github.com/StreamEval/StreamEval/blob/e3babc20b83457dfc02914e2b64172401cdc833c/evaluation/protocol/av_sync_rule_v2.json) then selects frames, measures the output speech envelope at 48 kHz and pools correlations across sessions. Positive `tau_ms` means the lips lag the audio. The offset and bootstrap interval are shared by every row for a system. Fewer than ten usable sessions with changing mouths yield no offset. The rule tests a 200 ms tolerance at system level. It cannot certify 100 ms local alignment, correct words or identity. Treat `undetermined` as insufficient evidence. No leaderboard score is produced.
