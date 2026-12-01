import { describe, expect, it } from "vitest";
import { AUTOMATION_CATALOG } from "@openhands/extensions/automations";
import {
  OPENHANDS_CLOUD_INTEGRATIONS_URL,
  isResponderAutomation,
  resolveResponderDeploymentOption,
} from "#/utils/responder-deployment";

const automationById = (id: string) =>
  AUTOMATION_CATALOG.find((automation) => automation.id === id)!;

describe("isResponderAutomation", () => {
  it("matches pure GitHub/Slack automations and excludes multi-tool or other integrations", () => {
    // Arrange / Act / Assert — representative pure GitHub/Slack responders.
    expect(isResponderAutomation(automationById("github-repo-monitor"))).toBe(
      true,
    );
    expect(isResponderAutomation(automationById("slack-channel-monitor"))).toBe(
      true,
    );
    expect(isResponderAutomation(automationById("slack-standup-digest"))).toBe(
      true,
    );
    // Multi-tool digest (slack + linear + notion) is not a pure responder.
    expect(
      isResponderAutomation(automationById("incident-retrospective-drafter")),
    ).toBe(false);
    // No GitHub/Slack integration at all.
    expect(
      isResponderAutomation(automationById("linear-triage-assistant")),
    ).toBe(false);
  });

  it("ignores an integration the automation can start without", () => {
    // Arrange — a GitHub responder that also publishes to Notion, but is
    // willing to run before Notion is connected.
    const automation = {
      ...automationById("github-repo-monitor"),
      requires: {
        integrations: {
          github: { message: "Reads pull requests." },
          notion: { message: "Publishes a summary.", required: false as const },
        },
      },
    };

    // Act / Assert — where it runs is decided by what it needs.
    expect(isResponderAutomation(automation)).toBe(true);
  });
});

describe("isResponderAutomation for GitHub workers", () => {
  it.each([
    "github-pr-reviewer",
    "github-issue-to-pr",
    "github-issue-triage",
    "github-delivery-watchdog",
    "github-stale-ci-pr-closer",
  ])(
    "does not treat %s, which reads a GitHub token secret, as a responder",
    (id) => {
      // Arrange
      const automation = automationById(id);

      // Act / Assert — its form authenticates GitHub, so nothing gates it.
      expect(automation.setup?.form.args.githubTokenSecret).toBeDefined();
      expect(isResponderAutomation(automation)).toBe(false);
    },
  );
});

describe("resolveResponderDeploymentOption", () => {
  it("resolves each supported target to its action and rejects unsupported targets", () => {
    expect(resolveResponderDeploymentOption("local").action).toEqual({
      kind: "launch-local",
    });
    expect(resolveResponderDeploymentOption("openhands-cloud").action).toEqual({
      kind: "open-url",
      url: OPENHANDS_CLOUD_INTEGRATIONS_URL,
    });
    expect(OPENHANDS_CLOUD_INTEGRATIONS_URL).toBe(
      "https://app.all-hands.dev/settings/integrations",
    );
    expect(() => resolveResponderDeploymentOption("user-cloud")).toThrow();
  });
});
