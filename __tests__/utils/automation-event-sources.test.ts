import { describe, expect, it } from "vitest";
import type { CustomWebhook } from "#/api/automation-service/automation-service.api";
import { eventSourceStatus } from "#/utils/automation-event-sources";

function webhook(source: string, eventKeyExpr: string, scheme: string) {
  return {
    source,
    event_key_expr: eventKeyExpr,
    signature_scheme: scheme,
    enabled: true,
  } as CustomWebhook;
}

const REPORTED = ["github", "gitlab-signed", "legacy-hmac", "stream"];
const WEBHOOKS = [
  webhook("gitlab-signed", "object_kind", "standard_webhooks"),
  webhook("legacy-hmac", "type", "hmac_sha256_hex"),
];

describe("eventSourceStatus", () => {
  it.each([
    ["gitlab-signed", WEBHOOKS, "ready"],
    ["legacy-hmac", WEBHOOKS, "mismatch"],
    ["github", WEBHOOKS, "builtIn"],
    ["gitlab", WEBHOOKS, "unregistered"],
    ["stream", WEBHOOKS, "unchecked"],
    ["legacy-hmac", undefined, "unchecked"],
  ])("reports %s for a GitLab template as %s", (source, webhooks, kind) => {
    expect(eventSourceStatus(source, "gitlab", REPORTED, webhooks)?.kind).toBe(
      kind,
    );
  });

  it("says nothing about a received source when the provider has no requirements", () => {
    expect(
      eventSourceStatus("legacy-hmac", "github", REPORTED, WEBHOOKS),
    ).toBeNull();
  });
});
