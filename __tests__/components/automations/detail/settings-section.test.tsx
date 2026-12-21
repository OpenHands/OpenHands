import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { SettingsSection } from "#/components/features/automations/detail/settings-section";
import type { Automation } from "#/types/automation";

const automation: Automation = {
  id: "auto-1",
  name: "Daily digest",
  prompt: "Summarize PRs",
  trigger: { type: "cron", schedule: "0 9 * * *" },
  enabled: true,
  created_at: "2024-04-10T12:00:00Z",
  updated_at: "2024-04-10T12:00:00Z",
  timeout: 600,
};

describe("SettingsSection", () => {
  it("shows who it runs as, its timeout and when it was created", () => {
    render(<SettingsSection automation={automation} runsAs="jdoe@acme.com" />);

    expect(screen.getByText("jdoe@acme.com")).toBeInTheDocument();
    expect(screen.getByText("10m")).toBeInTheDocument();
    expect(screen.getByText("Apr 10, 2024")).toBeInTheDocument();
    expect(
      screen.queryByTestId("service-account-badge"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText("AUTOMATIONS$DETAIL$CREATED_BY"),
    ).not.toBeInTheDocument();
  });

  it("badges a service account under Runs As and shows its creator", () => {
    render(
      <SettingsSection
        automation={automation}
        runsAs="ci-bot"
        runsAsServiceAccount
        createdBy="jdoe@acme.com"
      />,
    );

    expect(screen.getByText("ci-bot")).toBeInTheDocument();
    expect(screen.getByTestId("service-account-badge")).toHaveAttribute(
      "title",
      "AUTOMATIONS$SERVICE_ACCOUNT_LABEL",
    );
    expect(
      screen.getByText("AUTOMATIONS$DETAIL$CREATED_BY"),
    ).toBeInTheDocument();
    expect(screen.getByText("jdoe@acme.com")).toBeInTheDocument();
  });

  it.each([
    { visibility: "private" as const, shown: true },
    { visibility: "organization" as const, shown: false },
  ])(
    "says an automation is private only when it is ($visibility)",
    ({ visibility, shown }) => {
      // Arrange
      const subject = { ...automation, visibility };

      // Act
      render(<SettingsSection automation={subject} />);

      // Assert
      expect(
        screen.queryByText("AUTOMATION_SETUP$VISIBILITY_PRIVATE") !== null,
      ).toBe(shown);
    },
  );

  it.each([
    { allHandsMode: true, label: "AUTOMATIONS$GIT_SYNC$ENABLED" },
    { allHandsMode: false, label: "AUTOMATIONS$GIT_SYNC$DISABLED" },
  ])(
    "says whether All Hands Mode is on for a service account automation ($allHandsMode)",
    ({ allHandsMode, label }) => {
      // Arrange
      const subject = {
        ...automation,
        run_as_kind: "service" as const,
        all_hands_mode: allHandsMode,
      };

      // Act
      render(<SettingsSection automation={subject} isAllHandsModeEnabled />);

      // Assert
      expect(screen.getByTestId("automation-all-hands-mode")).toHaveTextContent(
        label,
      );
    },
  );

  it("leaves All Hands Mode out while the organization has it off", () => {
    // Arrange
    const subject = {
      ...automation,
      run_as_kind: "service" as const,
      all_hands_mode: true,
    };

    // Act
    render(<SettingsSection automation={subject} />);

    // Assert
    expect(
      screen.queryByTestId("automation-all-hands-mode"),
    ).not.toBeInTheDocument();
  });

  it("leaves All Hands Mode out for an automation that runs as a person", () => {
    // Arrange
    const subject = {
      ...automation,
      run_as_kind: "user" as const,
      all_hands_mode: false,
    };

    // Act
    render(<SettingsSection automation={subject} isAllHandsModeEnabled />);

    // Assert
    expect(
      screen.queryByTestId("automation-all-hands-mode"),
    ).not.toBeInTheDocument();
  });

  it("leaves out runs-as and timeout when there is nothing to show", () => {
    // Local backends and in-flight lookups pass no identity.
    render(<SettingsSection automation={{ ...automation, timeout: null }} />);

    expect(
      screen.queryByText("AUTOMATIONS$DETAIL$RUNS_AS"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText("AUTOMATIONS$DETAIL$TIMEOUT"),
    ).not.toBeInTheDocument();
  });

  it.each([
    { max_budget_per_run: 2.5, shown: "$2.50" },
    { max_budget_per_run: 1e-7, shown: "$0.0000001" },
    { max_budget_per_run: null, shown: null },
    { max_budget_per_run: undefined, shown: null },
  ])(
    "shows the run budget only when one is saved ($max_budget_per_run)",
    ({ max_budget_per_run, shown }) => {
      // Act
      render(
        <SettingsSection automation={{ ...automation, max_budget_per_run }} />,
      );

      // Assert
      expect(
        screen.queryByText("AUTOMATIONS$DETAIL$RUN_BUDGET") !== null,
      ).toBe(shown !== null);
      if (shown) expect(screen.getByText(shown)).toBeInTheDocument();
    },
  );
});
