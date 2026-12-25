# OpenHands: read the route's own facts when validating an LLM profile

- Upstream: `OpenHands/OpenHands`, LLM settings/profiles per
  https://docs.openhands.dev/openhands/usage/settings/llm-settings (any
  LiteLLM-supported provider; local OpenAI-compatible profiles validate the
  exact model ID served by the endpoint's `GET /v1/models`).
- Deliverables: `client/check.ts` (reference client, bun/node, no dependencies)
  and `server/` (a listing item whose `describedby` carries a model-layer
  facts document inline, contract H4 — the spec repo's OpenAI example listing
  reused as the fixture).
- Integration point: LLM profile creation/validation for OpenAI-compatible
  endpoints — facts `limit.context`/`limit.output` would feed the profile's
  model metadata next to the served-model check, under explicit user
  configuration (contract C4).
- Behavior: decode `describedby` data, verify size and sha256 over the exact
  bytes, read limits type-checked; any failure is a warning and behavior is
  unchanged (C1-C5).
- Verification: `bun client/check.ts server/listing.json gpt-6.1-sol` prints
  `{"model":"gpt-6.1-sol","layer":"model","context":1050000,"output":128000}`
  with digest and size verified. Not wired into an OpenHands checkout; the
  checker is the contract logic the profile-validation path would call.
