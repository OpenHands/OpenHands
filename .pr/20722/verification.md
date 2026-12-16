# Live Canvas verification

The baseline was `ac6aaa08b3` and the fix was `7a3a75aea2`. Both ran in isolated local Canvas stacks with Agent Server 1.69.0 and the same OpenHands agent profile using `openhands/deepseek-v4.1-flash`.

Each recording starts on the template page. Change the visible field values and click **Get help from an agent**. Both builds opened a live conversation for both templates. For Daily news digest, the adjacent editor opened with a blank prompt on the baseline and carried the edited feed on the fix.

Upstream Fork Sync's options are passed in the agent's system context. The chat bubble does not display that context. To verify delivery, query the conversation's events on the same run and check its actual `SystemPromptEvent` for the sample values:

```sh
control-openhands api GET "/api/conversations/$conversation_id/events/search?limit=100" --max-bytes 300000 |
  jq '[.body.items[] | select(.kind == "SystemPromptEvent") | {
    feed: (tostring | contains("https://planet.python.org/rss20.xml")),
    remote: (tostring | contains("https://github.com/example/canvas-upstream.git")),
    verify: (tostring | contains("npm run verify-fork"))
  }]'
```

| Value in the recorded conversation's system prompt | Baseline | Fix |
| --- | --- | --- |
| Daily news digest feed | false | true |
| Upstream Fork Sync remote | false | true |
| Upstream Fork Sync verification command | false | true |
