import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  addCyberDomain,
  checkCyberDomain,
  type CyberDomain,
} from "#/api/cloud/cyber-service.api";
import { DomainVerifyModal } from "#/components/features/cyber/domain-verify-modal";

vi.mock("#/api/cloud/cyber-service.api", () => ({
  addCyberDomain: vi.fn(),
  checkCyberDomain: vi.fn(),
  confirmCyberAuthorization: vi.fn(),
  removeCyberDomain: vi.fn(),
  listCyberDomains: vi.fn(),
}));

const PENDING: CyberDomain = {
  id: "domain-1",
  hostname: "shop.example.com",
  status: "pending",
  record_name: "_openhands-challenge.shop.example.com",
  record_value: "openhands-verify=7f3c9a21d84e4b0fa6c2e95d1b7730aa",
  added_by_you: true,
  created_at: "2027-01-02T09:38:00Z",
  last_checked_at: null,
  last_check_result: null,
  expires_at: null,
  authorized: false,
};

function renderModal(domain?: CyberDomain) {
  const onStartTest = vi.fn();
  render(
    <QueryClientProvider client={new QueryClient()}>
      <DomainVerifyModal
        domain={domain}
        onClose={vi.fn()}
        onStartTest={onStartTest}
      />
    </QueryClientProvider>,
  );
  return { onStartTest };
}

describe("DomainVerifyModal", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("shows the DNS record to add once the hostname is accepted", async () => {
    // Arrange
    vi.mocked(addCyberDomain).mockResolvedValue(PENDING);
    renderModal();

    // Act
    await userEvent.type(
      screen.getByTestId("cyber-domain-hostname"),
      "shop.example.com",
    );
    await userEvent.click(screen.getByTestId("cyber-domain-continue"));

    // Assert
    expect(vi.mocked(addCyberDomain).mock.calls[0][0]).toBe("shop.example.com");
    expect(
      await screen.findByText("_openhands-challenge.shop.example.com"),
    ).toBeInTheDocument();
    expect(
      screen.getByText("openhands-verify=7f3c9a21d84e4b0fa6c2e95d1b7730aa"),
    ).toBeInTheDocument();
  });

  it("says what to enter when the server refuses the hostname", async () => {
    // Arrange
    vi.mocked(addCyberDomain).mockRejectedValue(
      Object.assign(new Error("Unprocessable"), { status: 422 }),
    );
    renderModal();

    // Act
    await userEvent.type(
      screen.getByTestId("cyber-domain-hostname"),
      "https://shop.example.com",
    );
    await userEvent.click(screen.getByTestId("cyber-domain-continue"));

    // Assert
    expect(
      await screen.findByText("CYBER$HOSTNAME_INVALID"),
    ).toBeInTheDocument();
  });

  it("says that the record was not found, and lets the user check again", async () => {
    // Arrange
    vi.mocked(checkCyberDomain).mockResolvedValue({
      ...PENDING,
      last_check_result: "not_found",
    });
    renderModal(PENDING);

    // Act
    await userEvent.click(screen.getByTestId("cyber-verify-check"));

    // Assert
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "CYBER$VERIFY_FAILED_TITLE",
    );
    expect(screen.getByTestId("cyber-verify-check")).toHaveTextContent(
      "CYBER$CHECK_AGAIN",
    );
  });

  it("offers to start a security test once the record is found", async () => {
    // Arrange
    const verified: CyberDomain = { ...PENDING, status: "verified" };
    vi.mocked(checkCyberDomain).mockResolvedValue(verified);
    const { onStartTest } = renderModal(PENDING);

    // Act
    await userEvent.click(screen.getByTestId("cyber-verify-check"));
    await userEvent.click(await screen.findByTestId("cyber-verify-start-test"));

    // Assert
    expect(screen.getByTestId("cyber-verify-notice-success")).toHaveTextContent(
      "CYBER$VERIFY_DONE_TITLE",
    );
    expect(onStartTest).toHaveBeenCalledWith(verified);
  });
});
