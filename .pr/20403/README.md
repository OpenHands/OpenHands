# #20403 evidence

Mock-API Canvas (`npm run dev:mock`), New Chat, two profiles (`default`, `research`).

| width | before | after |
| --- | --- | --- |
| 390 px | `before-390.png` (no profile control) | `after-390.png` (`default` pill) |
| 320 px | `before-320.png` (no profile control) | `after-320.png` (`default` pill) |

`after-menu-390.png`: the pill's menu at 390 px, no overflow menu needed.

The no-profiles empty state is covered by unit tests, not by a screenshot.
