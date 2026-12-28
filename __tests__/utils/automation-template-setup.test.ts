import { describe, expect, it } from "vitest";
import {
  findTokenSecretField,
  getRepositoryProviderConnections,
  groupTemplateFields,
  templatePayloadToSetupDraft,
} from "#/utils/automation-template-setup";
import type { SetupFormFields } from "#/manifests/types";
import { createSetup } from "../manifests/manifest-test-data";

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
      repos: [{ url: "acme/app", provider: "github", ref: "release" }],
      timeout: 600,
      trigger: { type: "cron", schedule: "0 9 * * 1-5", timezone: "UTC" },
    });

    // Assert
    expect(draft).toEqual({
      existingRepositories: [
        { url: "acme/app", provider: "github", ref: "release" },
      ],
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

describe("getRepositoryProviderConnections", () => {
  it("lists a repository provider only while the manifest names it nowhere", () => {
    // Arrange — the repository picker lists GitHub.
    const setup = createSetup();

    // Act
    const unnamed = getRepositoryProviderConnections(setup, []);
    const named = getRepositoryProviderConnections(setup, ["github"]);

    // Assert — once named, it is listed as declared instead.
    expect(unnamed).toEqual([{ id: "github", fieldLabel: "Repository" }]);
    expect(named).toEqual([]);
  });
});

describe("findTokenSecretField", () => {
  it("recognises the token secret field by its default, not its name", () => {
    // Arrange — one field defaults to the secret GitHub saves its token as;
    // another names a secret no connection saves.
    const base = createSetup();
    const setup = createSetup({
      form: {
        ...base.form,
        args: {
          ...base.form.args,
          reviewToken: {
            type: "text",
            label: "Token secret",
            help: "Secret holding the token.",
            default: "GITHUB_PERSONAL_ACCESS_TOKEN",
            required: true,
          },
          webhookSecret: {
            type: "text",
            label: "Webhook secret",
            help: "Secret signing the webhook.",
            default: "WEBHOOK_SECRET",
            required: true,
          },
        },
      },
    });

    // Act
    const github = findTokenSecretField(setup, [
      "GITHUB_PERSONAL_ACCESS_TOKEN",
    ]);
    const gitlab = findTokenSecretField(setup, ["GITLAB_TOKEN"]);

    // Assert
    expect(github).toEqual({
      name: "reviewToken",
      defaultName: "GITHUB_PERSONAL_ACCESS_TOKEN",
    });
    expect(gitlab).toBeNull();
  });
});
