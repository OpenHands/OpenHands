import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import {
  getCyberRunForConversation,
  stopCyberRun,
  type CyberRun,
} from "#/api/cloud/cyber-service.api";
import {
  CyberRunActions,
  CyberRunChips,
} from "#/components/features/cyber/cyber-run-header";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";

vi.mock("#/api/cloud/cyber-service.api", () => ({
  getCyberRunForConversation: vi.fn(),
  stopCyberRun: vi.fn(),
  downloadCyberRunReport: vi.fn(),
  listCyberRunFindings: vi.fn(),
  listCyberFindings: vi.fn(),
  setCyberFindingStatus: vi.fn(),
}));

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "OpenHands Cloud",
  host: "https://app.example.com",
  apiKey: "token",
  kind: "cloud",
};

const RUN: CyberRun = {
  id: "run-1",
  conversation_id: "conversation-1",
  hostname: "app.example.com",
  status: "running",
  stop_reason: null,
  phase: "check",
  started_at: "2027-01-02T09:41:00Z",
  ended_at: null,
};

function setMount(mount?: string) {
  const globals = window as unknown as Record<string, unknown>;
  if (mount) globals.__AGENT_CANVAS_MOUNT__ = mount;
  else delete globals.__AGENT_CANVAS_MOUNT__;
}

function renderHeader() {
  return renderWithProviders(
    <ActiveBackendProvider>
      <CyberRunChips />
      <CyberRunActions />
    </ActiveBackendProvider>,
    { navigation: { conversationId: "conversation-1" } },
  );
}

describe("a security test's header", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    __resetActiveStoreForTests();
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    setMount("/cyber");
  });

  afterEach(() => setMount());

  it("names the only hostname the test can reach and lets the user stop it", async () => {
    // Arrange
    vi.mocked(getCyberRunForConversation).mockResolvedValue(RUN);
    vi.mocked(stopCyberRun).mockResolvedValue({
      ...RUN,
      status: "stopped",
      stop_reason: "user",
    });
    renderHeader();

    // Act
    await userEvent.click(await screen.findByTestId("cyber-stop-test"));

    // Assert
    expect(screen.getByTestId("cyber-run-scope")).toHaveTextContent(
      "CYBER$SCOPE_CHIP",
    );
    expect(screen.getByTestId("cyber-run-status")).toHaveTextContent(
      "CYBER$RUN_TESTING",
    );
    await waitFor(() => expect(stopCyberRun).toHaveBeenCalledWith("run-1"));
  });

  it("shows no status it does not know instead of breaking the page", async () => {
    // Arrange: a newer server reports a status this build has no words for.
    vi.mocked(getCyberRunForConversation).mockResolvedValue({
      ...RUN,
      status: "queued",
    } as unknown as CyberRun);

    // Act
    renderHeader();

    // Assert
    await waitFor(() => expect(getCyberRunForConversation).toHaveBeenCalled());
    expect(screen.queryByTestId("cyber-run-status")).not.toBeInTheDocument();
  });

  it.each([
    ["user", "CYBER$RUN_STOPPED_BY_YOU"],
    ["verification_lapsed", "CYBER$RUN_STOPPED"],
  ])(
    "tells a stop the person asked for (%s) from one they did not",
    async (stopReason, label) => {
      // Arrange
      vi.mocked(getCyberRunForConversation).mockResolvedValue({
        ...RUN,
        status: "stopped",
        stop_reason: stopReason,
      });

      // Act
      renderHeader();

      // Assert
      expect(await screen.findByTestId("cyber-run-status")).toHaveTextContent(
        label,
      );
    },
  );

  it("offers the report instead of Stop once the test is over", async () => {
    // Arrange
    vi.mocked(getCyberRunForConversation).mockResolvedValue({
      ...RUN,
      status: "finished",
    });

    // Act
    renderHeader();

    // Assert
    expect(
      await screen.findByTestId("cyber-download-report"),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("cyber-stop-test")).not.toBeInTheDocument();
    expect(screen.getByTestId("cyber-run-status")).toHaveTextContent(
      "CYBER$RUN_FINISHED",
    );
  });

  it("shows nothing for a Cyber conversation that is not a security test", async () => {
    // Arrange
    vi.mocked(getCyberRunForConversation).mockRejectedValue(
      Object.assign(new Error("Not Found"), { status: 404 }),
    );

    // Act
    renderHeader();

    // Assert
    await waitFor(() => expect(getCyberRunForConversation).toHaveBeenCalled());
    expect(screen.queryByTestId("cyber-run-scope")).not.toBeInTheDocument();
    expect(screen.queryByTestId("cyber-stop-test")).not.toBeInTheDocument();
  });
});
