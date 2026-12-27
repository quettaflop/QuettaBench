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
just probe avatar syncnet --kit "$kit" --manifest clips.jsonl \
  --out results/probes/cpu/avatar/syncnet-01/scores.jsonl
```

Both checkpoint digests are pinned. The original `run_pipeline.py` detects, tracks and crops faces at 25 fps, with the default 100-frame minimum track setting. `run_syncnet.py` reports a signed offset (one frame is 40 ms), minimum distance and confidence per crop. A missing track has no offset. A track near the end of the search range (±15 frames) may be clipped. An offset of zero does not establish local lip timing, speaker identity or preservation of the original words. Listen to the input and the soundtrack separately.
