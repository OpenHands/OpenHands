import { beforeEach, describe, expect, it } from "vitest";

import {
  getAutomationFormSession,
  initializeAutomationFormSession,
  patchAutomationFormSession,
} from "#/api/automation-form-session";
import { AUTOMATION_FORM_UPDATE_ACTION_KIND } from "#/constants/automation-form";
import { handleAutomationFormUpdateAction } from "#/services/automation-form";
import { isAutomationFormUpdateActionEvent } from "#/types/agent-server/type-guards";

describe("handleAutomationFormUpdateAction", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
  });

  it("recognizes automation form update action events", () => {
    expect(
      isAutomationFormUpdateActionEvent({
        id: "event-1",
        timestamp: "2026-01-01T00:00:00.000Z",
        source: "agent",
        tool_name: "automation_form_update",
        tool_call_id: "tool-call-1",
        action: {
          kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
          fields: { name: "Daily triage" },
        },
      } as never),
    ).toBe(true);
  });

  it("applies agent patches to an existing automation setup draft", () => {
    initializeAutomationFormSession("conv-1", {
      prompt: "Initial automation",
      kind: "prompt",
    });

    const result = handleAutomationFormUpdateAction(
      {
        kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
        fields: {
          name: "Daily triage",
          prompt: "Summarize incoming issues every morning",
          triggerKind: "cron",
          frequency: "daily",
        },
      },
      "conv-1",
      "event-1",
      "2026-01-01T00:00:00.000Z",
    );

    expect(result).toEqual({
      applied: ["name", "prompt", "triggerKind", "frequency"],
      skipped: [],
      duplicate: false,
    });
    expect(getAutomationFormSession("conv-1")?.form).toMatchObject({
      name: "Daily triage",
      prompt: "Summarize incoming issues every morning",
      frequency: "daily",
    });
    expect(
      getAutomationFormSession("conv-1")?.fieldMetadata?.name,
    ).toMatchObject({
      updatedBy: "agent",
      userDirty: false,
    });
  });

  it("applies multiple event keys without rewriting the saved advanced filter", () => {
    const filter = "contains(labels[].name, 'ready') || author.login == 'bot'";
    initializeAutomationFormSession("conv-1", {
      prompt: "Review updates",
      kind: "prompt",
      form: { eventKey: "*", eventFilter: filter },
      existingEventTrigger: { destination: "continue_conversation" },
    });
    handleAutomationFormUpdateAction(
      {
        kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
        fields: { eventKey: "pr:opened, pr:comment:*" },
      },
      "conv-1",
      "event-keys-1",
    );
    expect(getAutomationFormSession("conv-1")).toMatchObject({
      form: { eventKey: "pr:opened, pr:comment:*", eventFilter: filter },
      existingEventTrigger: { destination: "continue_conversation" },
    });
    patchAutomationFormSession(
      "conv-1",
      { eventKey: "custom:*" },
      { source: "user" },
    );
    const result = handleAutomationFormUpdateAction(
      {
        kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
        fields: { eventKey: "*" },
      },
      "conv-1",
      "event-keys-2",
    );
    expect(result.skipped).toEqual(["eventKey"]);
    expect(getAutomationFormSession("conv-1")?.form?.eventKey).toBe("custom:*");
  });

  it("does not replay duplicate agent events", () => {
    initializeAutomationFormSession("conv-1", {
      prompt: "Initial automation",
      kind: "prompt",
    });

    handleAutomationFormUpdateAction(
      {
        kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
        fields: { name: "First value" },
      },
      "conv-1",
      "event-1",
    );
    const result = handleAutomationFormUpdateAction(
      {
        kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
        fields: { name: "Second value" },
      },
      "conv-1",
      "event-1",
    );

    expect(result.duplicate).toBe(true);
    expect(getAutomationFormSession("conv-1")?.form?.name).toBe("First value");
  });

  it.each([
    {
      name: "protects user-edited fields by default",
      overwriteUserEdits: undefined,
      expectedResult: { applied: [], skipped: ["name"] },
      expectedName: "Manual title",
    },
    {
      name: "overwrites user-edited fields when explicit",
      overwriteUserEdits: true,
      expectedResult: { applied: ["name"], skipped: [] },
      expectedName: "Agent title",
    },
  ])("$name", ({ overwriteUserEdits, expectedResult, expectedName }) => {
    initializeAutomationFormSession("conv-1", {
      prompt: "Initial automation",
      kind: "prompt",
    });
    patchAutomationFormSession(
      "conv-1",
      { name: "Manual title" },
      { source: "user" },
    );

    const result = handleAutomationFormUpdateAction(
      {
        kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
        fields: { name: "Agent title" },
        overwrite_user_edits: overwriteUserEdits,
      },
      "conv-1",
      "event-2",
    );

    expect(result).toMatchObject(expectedResult);
    expect(getAutomationFormSession("conv-1")?.form?.name).toBe(expectedName);
  });

  it("never lets the agent set a run budget", () => {
    // Arrange
    initializeAutomationFormSession("conv-1", {
      prompt: "Review PRs",
      kind: "prompt",
      form: { runBudgetUsd: "5" },
    });

    // Act
    const result = handleAutomationFormUpdateAction(
      {
        kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
        fields: { name: "Reviewer", runBudgetUsd: "500" },
        overwrite_user_edits: true,
      },
      "conv-1",
      "event-1",
    );

    // Assert
    expect(result.applied).toEqual(["name"]);
    expect(getAutomationFormSession("conv-1")?.form?.runBudgetUsd).toBe("5");
  });
});
