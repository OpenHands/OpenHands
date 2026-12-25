# Agent tools on long conversations

Mock-mode captures for issue #19555 / PR #19576.

- `before.png` — `origin/main` with a 101-event conversation: the title menu has no "Show Agent Tools & Metadata".
- `after.png` — this branch: the same menu includes "Show Agent Tools & Metadata".
- `after-modal.png` — the modal opened from that item, showing the fetched system prompt.

The temporary mock fixture prepends a `SystemPromptEvent` to the existing
`pagination-local` history (101 events total, newest 50 loaded on reload) and is
not part of the PR diff.
