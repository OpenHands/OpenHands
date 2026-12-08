# Canvas filelock verification

Regenerated 2026-12-03 after replacing the exact `filelock==4.2.9` pin with the
floor `filelock>=4.2.9`. The exact pin could not be resolved with SDK 1.65 or
later (openhands-tools 1.65 needs `filelock>=4.2.12`, 1.66 needs `>=4.3.1`),
so the earlier evidence for image `sha-23e4ab3` (SDK 1.63.0) no longer
describes this branch.

## Image

Built locally on arm64 Docker from this branch with the build args that
`.github/workflows/docker.yml` derives from `config/defaults.json`:

```sh
docker build -f docker/Dockerfile \
  --build-arg AGENT_SERVER_IMAGE=ghcr.io/openhands/agent-server:1.66.0-python \
  --build-arg AGENT_SERVER_VERSION=1.66.0 \
  --build-arg AUTOMATION_VERSION=1.38.0 \
  -t canvas-pr19878:local .
```

The install step resolved `filelock==4.3.2`, and the final-environment check
(`filelock >= 4.2.9`) passed.

## Files

- `image-dependencies.log`: installed versions (filelock 4.3.2; SDK, server,
  tools, workspace 1.66.0; automation 1.38.0), `uv pip check` (210 packages
  compatible), a real FileLock acquire/release, filelock artifacts in the
  root and openhands uv/pip cache paths (none), and every filelock
  `dist-info` in the image (only 4.3.2). `/root/.cache/uv` exists only because
  `uv pip check` ran first in the same container.
- `image-smoke.log`: `docker/smoke-test.sh` status lines, run as
  `EXPECTED_AGENT_SERVER_VERSION=1.66.0 SMOKE_CANVAS_BASE_PATH=/canvas
  SMOKE_STABLE_SECONDS=10 bash docker/smoke-test.sh canvas-pr19878:local 18879`.
  The first run's browser phase failed because the pinned Chromium headless
  shell was missing locally; after `npx playwright install --only-shell
  chromium` the rerun passed with no product change.
- `running-canvas.png`: the running image at `http://127.0.0.1:18878/canvas/`
  (`-e AGENT_CANVAS_ALLOW_LAN_SESSION_KEY=true`, loopback port, no mounts),
  onboarding skipped, made with `node .pr/canvas-filelock/capture.mjs`. It
  shows startup and rendering only; no LLM configured, no conversation run.
- `dependency-comparison.json`: carried over unchanged from the earlier
  revision. Its `before` side lists the 13 filelock advisory records for
  released `agent-canvas:1.42.0` (filelock 3.32.7, fixed in 4.0.9 or 4.2.1).
  Its `after` side describes the earlier `sha-23e4ab3` image, not this build,
  and its source receipts are not in this repository.

## Limits

No Trivy scan of this build: the local machine ran out of disk while exporting
the images. The security claim for this build rests on the installed version:
the only filelock in the image is 4.3.2, above every fixed version in the
baseline. Not checked on amd64 locally; the PR's CI builds both architectures.
