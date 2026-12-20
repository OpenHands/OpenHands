import { beforeEach, describe, expect, it } from "vitest";

import {
  getAutomationFormSession,
  initializeAutomationFormSession,
  patchAutomationFormSession,
  setAutomationFormSessionMaxBudgetPerRun,
} from "#/api/automation-form-session";

const BUNDLE_PATH =
  "oh-internal://uploads/97b19046-c2fb-4846-af9b-f596218b100e";

describe("automation form session", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
  });

  it("keeps the existing custom bundle path when the draft is initialized", () => {
    initializeAutomationFormSession("conv-1", {
      prompt: "",
      kind: "custom",
      editingAutomationId: "automation-1",
      existingCustomTarballPath: BUNDLE_PATH,
    });

    expect(getAutomationFormSession("conv-1")?.existingCustomTarballPath).toBe(
      BUNDLE_PATH,
    );
  });

  it("keeps the factory a new automation is created in through an edit", () => {
    initializeAutomationFormSession("conv-1", {
      prompt: "",
      kind: "prompt",
      factoryId: "factory-1",
    });

    patchAutomationFormSession(
      "conv-1",
      { name: "Reviewer" },
      { source: "user" },
    );

    expect(getAutomationFormSession("conv-1")?.factoryId).toBe("factory-1");
  });

  it("keeps the existing custom bundle path after a field is edited", () => {
    initializeAutomationFormSession("conv-1", {
      prompt: "",
      kind: "custom",
      editingAutomationId: "automation-1",
      existingCustomTarballPath: BUNDLE_PATH,
      form: { kind: "custom", entrypoint: "python3 main.py" },
    });

    patchAutomationFormSession(
      "conv-1",
      { customSchedule: "0 7 * * 1-5" },
      { source: "user" },
    );

    expect(getAutomationFormSession("conv-1")?.existingCustomTarballPath).toBe(
      BUNDLE_PATH,
    );
  });

  it("keeps the saved repositories and whether they can change after a field is edited", () => {
    const repositories = [
      { url: "acme/api", ref: "release", provider: "github" },
      { url: "https://gitlab.com/acme/tools" },
    ];
    initializeAutomationFormSession("conv-1", {
      prompt: "Review new pull requests.",
      kind: "prompt",
      editingAutomationId: "automation-1",
      existingRepositories: repositories,
      canUpdateRepositories: true,
    });

    patchAutomationFormSession(
      "conv-1",
      { name: "Reviewer" },
      { source: "user" },
    );

    const session = getAutomationFormSession("conv-1");
    expect(session?.existingRepositories).toEqual(repositories);
    expect(session?.canUpdateRepositories).toBe(true);
  });

  it("keeps the selected run-as identity through form session updates", () => {
    initializeAutomationFormSession("conv-1", {
      prompt: "Review pull requests.",
      kind: "prompt",
      form: { runAsUserId: "sa-1" },
    });

    patchAutomationFormSession(
      "conv-1",
      { name: "Reviewer" },
      { source: "user" },
    );

    expect(getAutomationFormSession("conv-1")?.form?.runAsUserId).toBe("sa-1");
  });

  it("keeps All Hands Mode through form session updates", () => {
    // Arrange
    initializeAutomationFormSession("conv-1", {
      prompt: "Review pull requests.",
      kind: "prompt",
      existingAllHandsMode: false,
      form: { allHandsMode: true },
    });

    // Act
    patchAutomationFormSession(
      "conv-1",
      { name: "Reviewer" },
      { source: "user" },
    );

    // Assert
    const session = getAutomationFormSession("conv-1");
    expect(session?.form?.allHandsMode).toBe(true);
    expect(session?.existingAllHandsMode).toBe(false);
  });

  it("keeps a typed run budget and the saved one through a field edit", () => {
    // Arrange
    initializeAutomationFormSession("conv-1", {
      prompt: "Review PRs",
      kind: "prompt",
      editingAutomationId: "automation-1",
      existingMaxBudgetPerRun: 5,
      form: { runBudgetUsd: "5" },
    });

    // Act
    patchAutomationFormSession(
      "conv-1",
      { runBudgetUsd: "2.5" },
      { source: "user" },
    );

    // Assert
    const session = getAutomationFormSession("conv-1");
    expect(session?.form?.runBudgetUsd).toBe("2.5");
    expect(session?.existingMaxBudgetPerRun).toBe(5);
  });

  it("records a saved budget without replacing budget text edited since the save", () => {
    // Arrange
    initializeAutomationFormSession("conv-1", {
      prompt: "Review PRs",
      kind: "prompt",
      existingMaxBudgetPerRun: 5,
      form: { runBudgetUsd: "" },
    });

    // Act
    setAutomationFormSessionMaxBudgetPerRun("conv-1", 5, {
      untouchedRunBudgetUsd: "5",
    });
    const edited = getAutomationFormSession("conv-1");
    setAutomationFormSessionMaxBudgetPerRun("conv-1", 4, {
      untouchedRunBudgetUsd: "",
    });
    const untouched = getAutomationFormSession("conv-1");

    // Assert
    expect(edited?.form?.runBudgetUsd).toBe("");
    expect(edited?.existingMaxBudgetPerRun).toBe(5);
    expect(untouched?.form?.runBudgetUsd).toBe("4");
    expect(untouched?.existingMaxBudgetPerRun).toBe(4);
  });

  it("keeps a saved budget of none apart from one the service did not report", () => {
    // Arrange
    initializeAutomationFormSession("conv-1", {
      prompt: "Review PRs",
      kind: "prompt",
      existingMaxBudgetPerRun: 5,
    });

    // Act
    setAutomationFormSessionMaxBudgetPerRun("conv-1", null);
    const cleared = getAutomationFormSession("conv-1");
    setAutomationFormSessionMaxBudgetPerRun("conv-1", undefined);
    const unreported = getAutomationFormSession("conv-1");

    // Assert
    expect(cleared?.existingMaxBudgetPerRun).toBeNull();
    expect(unreported).not.toHaveProperty("existingMaxBudgetPerRun");
  });

  it("drops a saved run budget that is not a positive finite amount", () => {
    // Arrange
    initializeAutomationFormSession("conv-1", {
      prompt: "Review PRs",
      kind: "prompt",
      existingMaxBudgetPerRun: 5,
    });

    // Act
    setAutomationFormSessionMaxBudgetPerRun("conv-1", Infinity);

    // Assert
    expect(getAutomationFormSession("conv-1")).not.toHaveProperty(
      "existingMaxBudgetPerRun",
    );
  });
});
