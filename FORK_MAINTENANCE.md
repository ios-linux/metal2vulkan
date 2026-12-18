# Fork Maintenance — `ios-linux/metal2vulkan`

This repository is the `ios-linux` organization's maintained fork of [`x86sim/metal2vulkan`](https://github.com/x86sim/metal2vulkan) (downstream of [`steelbrain/metal2vulkan`](https://github.com/steelbrain/metal2vulkan)).

## Attribution and License Preservation

- Created as a proper GitHub fork preserving the full upstream commit history, contributors, copyright notices, and dual `GPL-2.0-or-later OR LGPL-3.0-or-later` licenses (`LICENSE`, `LICENSE-GPL-2.0`, `LICENSE-LGPL-3.0`).
- Upstream parent remote: `https://github.com/x86sim/metal2vulkan.git` (integration branch `x86sim`).

## Branching Strategy

- `x86sim`: Maintained `ios-linux` default integration branch containing upstream `x86sim/metal2vulkan` history plus reviewed Vulkan/IOSurface performance optimizations.
- `sync/upstream-x86sim`: Automated synchronization branch refreshed daily (06:00 UTC) and on manual `workflow_dispatch` by [`.github/workflows/upstream-sync.yml`](.github/workflows/upstream-sync.yml).
- `sync/upstream-raw-x86sim`: Updated only when an automated merge hits conflicts so engineers can fetch and resolve manually without overwriting maintained patches.

## CI and Synchronization Policy

1. [`.github/workflows/fork-ci.yml`](.github/workflows/fork-ci.yml) runs on every `push` and `pull_request` targeting `x86sim` (and `workflow_dispatch`) on standard GitHub-hosted `ubuntu-24.04` runners, executing runtime unit tests, warning-denied Clippy, private rustdoc, `api_signatures`, and deterministic Mesa lavapipe CPU-ICD draw/barrier/retained-import tests without touching upstream `.github/workflows/ci.yml`.
2. Upstream commits and releases are monitored automatically via `.github/scripts/upstream-sync.py`, preserving all `ios-linux` commits via `git merge --no-ff` and never auto-merging unverified changes into `x86sim`.
3. Cross-repository issue tracking is anchored at [`ios-linux/ios-linux-qualification#9`](https://github.com/ios-linux/ios-linux-qualification/issues/9).
