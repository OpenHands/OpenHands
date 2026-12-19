# Planner vs. code-agent error banners — evidence

Issue: [#20045](https://github.com/OpenHands/OpenHands/issues/20045)

## What the two screenshots show

Both runs use the same page (`/conversations/canvas-demo` on `npm run dev:mock`) and
inject the *same kind* of failure for both roles — `ACPAuthRequired`, one for the
code agent and one for the planner — because a shared error slot can only be seen
losing data when both roles actually have an error.

| | before (`729b3b2`) | after |
|---|---|---|
| banners | 1 | 2 |
| planner label | — | `PLANNER` |
| code agent's message | lost | kept, with its own "Update credentials" |
| dismiss | clears whichever error arrived last | one per banner |

`before: planner error replaced the code agent's banner (1 banner)` —
the planner write landed in the single shared slot, so the code agent's message,
code and recovery action were gone.

`after: 2 independent banners — planner labelled "Planner"` — the planner error
has its own banner, its own label, its own recovery action and its own dismiss
button; dismissing either leaves the other in place.

## How to reproduce

```bash
npm run dev:mock                      # MSW-backed app on http://127.0.0.1:3001
node .pr/planner-error-evidence.mjs http://127.0.0.1:3001 after
```

The script loads the real composer, then — through the same store module the app
imports (`/src/stores/error-message-store.ts`, served by Vite) — writes one error
for each role. Everything rendered is the app's own `ErrorMessageBanner`.

On the pre-fix store (`git checkout 729b3b2 -- src/`, restart the dev server, run
the same command with the `before` label) there is no planner slot, so the script
writes the planner error the way the old planning-socket handler did: a second
`setErrorMessage` on the shared slot. That is the bug, rendered.

## Why not a socket capture

The mock backend has no WebSocket server, so a planner `ConversationErrorEvent`
cannot be pushed through the real socket in this setup. The socket → slot routing
itself is covered by unit tests instead:

- `__tests__/contexts/conversation-websocket-provider.behavior.test.tsx`
  - `stores a rejected-message ErrorFrame on the main/planning socket's own role`
  - `flushes main/planning streaming deltas on the next frame and clears connection errors`
  - `flushes planning deltas before later events and ignores replayed error side effects`
  - `routes planning-agent events to the shared conversation experience`
- `__tests__/stores/error-message-store.test.ts` — per-role set/dismiss/clear
- `__tests__/components/chat/chat-interface.test.tsx` → `planner error banner`