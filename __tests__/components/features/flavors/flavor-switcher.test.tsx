import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { callCloudProxy } from "#/api/cloud/proxy";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { FlavorSwitcher } from "#/components/features/flavors/flavor-switcher";
import { rememberFlavorLocation } from "#/flavors/last-location";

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

function enableFlavors(...ids: string[]) {
  vi.mocked(callCloudProxy).mockResolvedValue({
    items: ids.map((id) => ({ id })),
  });
}

function renderSwitcher() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>
        <FlavorSwitcher />
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

async function openMenu() {
  await userEvent.click(
    screen.getByRole("button", { name: /FLAVOR\$CYBER_NAME/ }),
  );
  return screen.findByRole("menu");
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id });
  vi.mocked(callCloudProxy).mockReset();
});

afterEach(() => {
  setMount();
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("FlavorSwitcher", () => {
  it.each([undefined, "/code"])(
    "is absent when the page is at %s, which must look like the general app",
    (mount) => {
      setMount(mount);

      const { container } = renderSwitcher();

      expect(container).toBeEmptyDOMElement();
    },
  );

  it("lists the flavors the user may open, each at its own path", async () => {
    setMount("/cyber");
    enableFlavors("code", "cyber", "finance");
    renderSwitcher();

    await openMenu();

    await waitFor(() =>
      expect(
        screen.getByRole("menuitem", { name: /FLAVOR\$FINANCE_NAME/ }),
      ).toHaveAttribute("href", "/finance/"),
    );
    expect(
      screen.getByRole("menuitem", { name: /FLAVOR\$CODE_NAME/ }),
    ).toHaveAttribute("href", "/code/");
    expect(
      screen.getByRole("menuitem", { name: /FLAVOR\$CYBER_NAME/ }),
    ).toHaveAttribute("aria-current", "true");
  });

  it("leaves out a flavor the user may not open", async () => {
    setMount("/cyber");
    enableFlavors("cyber", "finance");
    renderSwitcher();

    await openMenu();

    await screen.findByRole("menuitem", { name: /FLAVOR\$FINANCE_NAME/ });
    expect(
      screen.queryByRole("menuitem", { name: /FLAVOR\$CODE_NAME/ }),
    ).not.toBeInTheDocument();
  });

  it("returns to the conversation the user last had open in the other flavor", async () => {
    setMount("/cyber");
    enableFlavors("cyber", "finance");
    rememberFlavorLocation("finance", "/conversations/budget-review");
    renderSwitcher();

    await openMenu();

    expect(
      await screen.findByRole("menuitem", { name: /FLAVOR\$FINANCE_NAME/ }),
    ).toHaveAttribute("href", "/finance/conversations/budget-review");
  });

  it("closes on Escape", async () => {
    setMount("/cyber");
    enableFlavors("cyber", "finance");
    renderSwitcher();
    await openMenu();

    await userEvent.keyboard("{Escape}");

    await waitFor(() =>
      expect(screen.queryByRole("menu")).not.toBeInTheDocument(),
    );
  });
});
