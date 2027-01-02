import { screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import {
  listCyberDomains,
  type CyberDomain,
} from "#/api/cloud/cyber-service.api";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import CyberDomainsRoute from "#/routes/cyber-domains";

vi.mock("#/api/cloud/cyber-service.api", () => ({
  listCyberDomains: vi.fn(),
  addCyberDomain: vi.fn(),
  checkCyberDomain: vi.fn(),
  removeCyberDomain: vi.fn(),
  confirmCyberAuthorization: vi.fn(),
}));

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "OpenHands Cloud",
  host: "https://app.example.com",
  apiKey: "token",
  kind: "cloud",
};

function domain(overrides: Partial<CyberDomain>): CyberDomain {
  return {
    id: "domain-1",
    hostname: "app.example.com",
    status: "verified",
    record_name: "_openhands-challenge.app.example.com",
    record_value: "openhands-verify=7f3c9a21d84e4b0fa6c2e95d1b7730aa",
    added_by_you: true,
    created_at: "2027-01-02T09:38:00Z",
    last_checked_at: "2027-01-02T09:41:00Z",
    last_check_result: "found",
    expires_at: "2027-04-02T09:41:00Z",
    authorized: true,
    ...overrides,
  };
}

function setMount(mount?: string) {
  const globals = window as unknown as Record<string, unknown>;
  if (mount) globals.__AGENT_CANVAS_MOUNT__ = mount;
  else delete globals.__AGENT_CANVAS_MOUNT__;
}

function renderPage() {
  return renderWithProviders(
    <ActiveBackendProvider>
      <CyberDomainsRoute />
    </ActiveBackendProvider>,
  );
}

describe("the Domains page", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    __resetActiveStoreForTests();
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
  });

  afterEach(() => setMount());

  it("offers for each domain the one step its verification needs next", async () => {
    // Arrange
    setMount("/cyber");
    vi.mocked(listCyberDomains).mockResolvedValue({
      items: [
        domain({}),
        domain({
          id: "domain-2",
          hostname: "shop.example.com",
          status: "pending",
        }),
        domain({
          id: "domain-3",
          hostname: "legacy.example.com",
          status: "needs_attention",
        }),
      ],
      authorization_text_version: "wording-1",
    });

    // Act
    renderPage();

    // Assert
    const [verified, pending, lapsed] =
      await screen.findAllByTestId("cyber-domain-row");
    expect(verified).toHaveTextContent("app.example.com");
    expect(
      within(verified).getByTestId("cyber-domain-status"),
    ).toHaveTextContent("CYBER$STATUS_VERIFIED");
    expect(
      within(verified).getByTestId("cyber-domain-start-test"),
    ).toBeInTheDocument();
    expect(
      within(pending).getByTestId("cyber-domain-finish"),
    ).toBeInTheDocument();
    expect(
      within(lapsed).getByTestId("cyber-domain-check-again"),
    ).toBeInTheDocument();
  });

  it("invites the first domain when there is none", async () => {
    // Arrange
    setMount("/cyber");
    vi.mocked(listCyberDomains).mockResolvedValue({
      items: [],
      authorization_text_version: "wording-1",
    });

    // Act
    renderPage();

    // Assert
    expect(await screen.findByTestId("cyber-domains-empty")).toHaveTextContent(
      "CYBER$DOMAINS_EMPTY_TITLE",
    );
    expect(screen.getByTestId("cyber-add-domain")).toBeInTheDocument();
  });

  it("does not exist outside Cyber", () => {
    // Arrange
    setMount("/finance");

    // Act
    renderPage();

    // Assert
    expect(screen.getByTestId("not-found-screen")).toBeInTheDocument();
    expect(listCyberDomains).not.toHaveBeenCalled();
  });
});
