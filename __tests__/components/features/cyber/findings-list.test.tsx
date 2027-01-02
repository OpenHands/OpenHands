import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import type { CyberFinding } from "#/api/cloud/cyber-service.api";
import { FindingsList } from "#/components/features/cyber/findings-list";

function finding(overrides: Partial<CyberFinding>): CyberFinding {
  return {
    id: "finding-1",
    run_id: "run-1",
    title: "Environment file is publicly readable",
    severity: "critical",
    confidence: "confirmed",
    location: "https://app.example.com/.env",
    summary: "Anyone on the internet can download a settings file.",
    evidence: "GET /.env -> 200 OK\nDB_PASSWORD=••••••••",
    impact: "An attacker could read your database.",
    remediation: "Block access to files that start with a dot.",
    confidence_note: "The file was downloaded during the test.",
    status: "open",
    created_at: "2027-01-02T09:41:00Z",
    fix: null,
    ...overrides,
  };
}

const FINDINGS = [
  finding({}),
  finding({
    id: "finding-2",
    title: "Admin page opens without signing in",
    severity: "high",
    confidence: "likely",
    location: "https://app.example.com/admin/reports",
  }),
  finding({
    id: "finding-3",
    title: "Old TLS versions are still accepted",
    severity: "low",
    location: "app.example.com:443",
  }),
];

function renderList(props: Partial<Parameters<typeof FindingsList>[0]> = {}) {
  const onSetStatus = vi.fn();
  renderWithProviders(
    <FindingsList findings={FINDINGS} onSetStatus={onSetStatus} {...props} />,
  );
  return { onSetStatus };
}

describe("FindingsList", () => {
  it("opens a finding in place with what was found, why it matters, and how to fix it", async () => {
    // Arrange
    renderList();
    const [first] = screen.getAllByTestId("cyber-finding");

    // Act
    await userEvent.click(within(first).getByTestId("cyber-finding-toggle"));

    // Assert
    expect(
      within(first).getByTestId("cyber-finding-severity"),
    ).toHaveTextContent("CYBER$SEVERITY_CRITICAL");
    expect(
      await within(first).findByText(
        "Anyone on the internet can download a settings file.",
      ),
    ).toBeInTheDocument();
    expect(within(first).getByText(/DB_PASSWORD=••••••••/)).toBeInTheDocument();
    expect(
      within(first).getByText("Block access to files that start with a dot."),
    ).toBeInTheDocument();
  });

  it("shows only the findings of the severity that is chosen", async () => {
    // Arrange
    renderList();

    // Act
    await userEvent.click(screen.getByTestId("cyber-findings-filter-high"));

    // Assert
    const shown = screen.getAllByTestId("cyber-finding");
    expect(shown).toHaveLength(1);
    expect(shown[0]).toHaveTextContent("Admin page opens without signing in");
  });

  it("hands the findings that were ticked to the fix flow", async () => {
    // Arrange
    const onFix = vi.fn();
    renderList({ onFix });

    // Act
    await userEvent.click(screen.getByTestId("cyber-fix-findings"));
    const boxes = screen.getAllByTestId("cyber-finding-select");
    await userEvent.click(boxes[0]);
    await userEvent.click(boxes[2]);
    await userEvent.click(screen.getByTestId("cyber-fix-findings"));

    // Assert
    expect(onFix).toHaveBeenCalledWith([FINDINGS[0], FINDINGS[2]]);
  });

  it("offers a fix for one finding at a time while several cannot be fixed together", async () => {
    // Arrange: a test that is still running.
    renderList({ onFix: vi.fn(), canFixSeveral: false });
    const [first] = screen.getAllByTestId("cyber-finding");

    // Act
    await userEvent.click(within(first).getByTestId("cyber-finding-toggle"));

    // Assert
    expect(screen.queryByTestId("cyber-fix-findings")).not.toBeInTheDocument();
    expect(
      await within(first).findByTestId("cyber-finding-fix"),
    ).toBeInTheDocument();
  });

  it("shows where a fix stands instead of offering to fix the finding again", async () => {
    // Arrange
    const onFix = vi.fn();
    renderList({
      onFix,
      findings: [
        finding({
          fix: {
            conversation_id: "conversation-9",
            repository: "example-org/storefront-web",
            status: "pull_request",
            pull_request_number: 482,
          },
        }),
      ],
    });

    // Act
    await userEvent.click(screen.getByTestId("cyber-finding-toggle"));

    // Assert
    expect(screen.getByTestId("cyber-fix-status")).toHaveTextContent(
      "CYBER$FIX_STATUS_PR",
    );
    expect(screen.queryByTestId("cyber-finding-fix")).not.toBeInTheDocument();
    expect(screen.queryByTestId("cyber-fix-findings")).not.toBeInTheDocument();
  });

  it("dismisses a finding when asked to", async () => {
    // Arrange
    const { onSetStatus } = renderList();
    const [first] = screen.getAllByTestId("cyber-finding");
    await userEvent.click(within(first).getByTestId("cyber-finding-toggle"));

    // Act
    await userEvent.click(
      await within(first).findByTestId("cyber-finding-dismiss"),
    );

    // Assert
    expect(onSetStatus).toHaveBeenCalledWith(FINDINGS[0], "dismissed");
  });

  it("says in words that a finding was dismissed", () => {
    // Arrange / Act
    renderList({
      findings: [finding({ status: "dismissed" }), FINDINGS[1]],
    });
    const [dismissed, open] = screen.getAllByTestId("cyber-finding");

    // Assert
    expect(
      within(dismissed).getByTestId("cyber-finding-dismissed"),
    ).toHaveTextContent("CYBER$DISMISSED");
    expect(
      within(open).queryByTestId("cyber-finding-dismissed"),
    ).not.toBeInTheDocument();
  });
});
