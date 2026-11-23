import { describe, expect, it } from "vitest";
import {
  groupTemplateFields,
  templatePayloadToSetupDraft,
} from "#/utils/automation-template-setup";
import type { SetupFormFields } from "#/manifests/types";

describe("groupTemplateFields", () => {
  it("asks what has no answer yet and groups defaulted fields under Template Options", () => {
    // Arrange
    const fields: SetupFormFields = {
      repositories: {
        type: "repo-picker",
        label: "Repositories",
        help: "",
        provider: "github",
        required: false,
      },
      triggerLabel: {
        type: "text",
        label: "Trigger label",
        help: "",
        default: "openhands",
        required: true,
      },
      project: { type: "text", label: "Project", help: "", required: true },
      model: { type: "llm-profile", label: "Model", help: "", required: false },
    };

    // Act
    const { essential, options } = groupTemplateFields(fields);

    // Assert — a repository is always the substance of a template, even
    // when optional; a required field with a default is already answered.
    expect(Object.keys(essential)).toEqual(["repositories", "project"]);
    expect(Object.keys(options)).toEqual(["triggerLabel", "model"]);
  });
});

describe("templatePayloadToSetupDraft", () => {
  it("turns a prompt template's create request into an editor draft", () => {
    // Act
    const draft = templatePayloadToSetupDraft({
      name: "Repo monitor - acme/app",
      prompt: "Watch acme/app.",
      repos: [{ url: "acme/app", provider: "github" }],
      timeout: 600,
      trigger: { type: "cron", schedule: "0 9 * * 1-5", timezone: "UTC" },
    });

    // Assert
    expect(draft).toEqual({
      kind: "prompt",
      prompt: "Watch acme/app.",
      form: {
        kind: "prompt",
        name: "Repo monitor - acme/app",
        prompt: "Watch acme/app.",
        repository: "acme/app",
        model: "",
        agentProfileId: "",
        showTimeout: true,
        timeoutSeconds: "600",
        triggerKind: "cron",
        frequency: "weekdays",
        time: "09:00",
        timezone: "UTC",
      },
    });
  });

  it("carries an event trigger's source, keys and filter", () => {
    // Act
    const draft = templatePayloadToSetupDraft({
      name: "QA",
      prompt: "Test the change.",
      trigger: {
        type: "event",
        source: "github",
        on: ["pull_request.opened", "pull_request.synchronize"],
        filter: "contains(labels, 'qa')",
      },
    });

    // Assert
    expect(draft?.form).toMatchObject({
      triggerKind: "event",
      eventSource: "github",
      eventKey: "pull_request.opened,pull_request.synchronize",
      eventFilter: "contains(labels, 'qa')",
    });
  });

  it.each([
    ["no request", null],
    ["a script bundle", { name: "x", tarball_path: "oh-internal://x" }],
    [
      "a plugin",
      { name: "x", prompt: "Run it.", plugins: [{ source: "github:a/b" }] },
    ],
  ])("offers no draft for %s", (_case, payload) => {
    expect(templatePayloadToSetupDraft(payload)).toBeNull();
  });
});
