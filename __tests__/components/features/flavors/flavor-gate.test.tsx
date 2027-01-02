import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { callCloudProxy } from "#/api/cloud/proxy";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { FlavorGate } from "#/components/features/flavors/flavor-gate";

vi.mock("#/api/cloud/proxy", () => ({ callCloudProxy: vi.fn() }));

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "OpenHands Cloud",
  host: "https://app.example.com",
  apiKey: "token",
  kind: "cloud",
};

function setMount(mount?: string) {
  const globals = window as unknown as Record<string, unknown>;
  if (mount) globals.__AGENT_CANVAS_MOUNT__ = mount;
  else delete globals.__AGENT_CANVAS_MOUNT__;
}

function useCloudBackend() {
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id });
}

function renderGate() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>
        <FlavorGate>
          <div data-testid="the-app" />
        </FlavorGate>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  vi.mocked(callCloudProxy).mockReset();
});

afterEach(() => {
  setMount();
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("FlavorGate", () => {
  it("shows the app without asking the server at the build's own path", () => {
    useCloudBackend();

    renderGate();

    expect(screen.getByTestId("the-app")).toBeInTheDocument();
    expect(callCloudProxy).not.toHaveBeenCalled();
  });

  it("shows the app under the mount of a flavor the user may open", async () => {
    setMount("/cyber");
    useCloudBackend();
    vi.mocked(callCloudProxy).mockResolvedValue({ items: [{ id: "cyber" }] });

    renderGate();

    expect(await screen.findByTestId("the-app")).toBeInTheDocument();
  });

  it("says the flavor is not available when the server does not list it", async () => {
    setMount("/cyber");
    useCloudBackend();
    vi.mocked(callCloudProxy).mockResolvedValue({ items: [{ id: "finance" }] });

    renderGate();

    expect(
      await screen.findByText("FLAVOR$NOT_AVAILABLE_TITLE"),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("the-app")).not.toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "FLAVOR$GO_TO_OPENHANDS" }),
    ).toBeInTheDocument();
  });

  it("says the flavor is not available when the server cannot be asked", async () => {
    setMount("/finance");
    useCloudBackend();
    vi.mocked(callCloudProxy).mockRejectedValue(new Error("unreachable"));

    renderGate();

    expect(
      await screen.findByText("FLAVOR$NOT_AVAILABLE_TITLE"),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("the-app")).not.toBeInTheDocument();
  });

  it("says the flavor is not available on a backend that is not Cloud", async () => {
    setMount("/cyber");

    renderGate();

    await waitFor(() =>
      expect(
        screen.getByText("FLAVOR$NOT_AVAILABLE_TITLE"),
      ).toBeInTheDocument(),
    );
    expect(callCloudProxy).not.toHaveBeenCalled();
  });
});
