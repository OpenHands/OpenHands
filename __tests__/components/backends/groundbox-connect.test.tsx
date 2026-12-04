import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { __resetActiveStoreForTests } from "#/api/backend-registry/active-store";
import { readStoredBackends } from "#/api/backend-registry/storage";
import type { GroundboxBridge } from "#/api/groundbox/groundbox-bridge";
import {
  ActiveBackendProvider,
  useActiveBackendContext,
} from "#/contexts/active-backend-context";
import {
  NavigationProvider,
  type NavigationContextValue,
} from "#/context/navigation-context";
import { AddBackendModal } from "#/components/features/backends/add-backend-modal";
import { ManageBackendsModal } from "#/components/features/backends/manage-backends-modal";

vi.mock("@openhands/typescript-client/clients", () => ({
  ServerClient: vi.fn(function ServerClientMock() {
    return { getServerInfo: vi.fn().mockResolvedValue({ version: "1.66.0" }) };
  }),
  SettingsClient: vi.fn(function SettingsClientMock() {
    return { getSettings: vi.fn().mockResolvedValue({}) };
  }),
}));

vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => ({ data: { user_consents_to_analytics: false } }),
}));

const SANDBOX = {
  sandboxId: "sbx_abc",
  host: "https://abc-8000.groundbox.page",
  sessionApiKey: "session-key",
};

function fakeGroundboxBridge({ signedIn }: { signedIn: boolean }) {
  let state = { signedIn, isPersistent: true };
  const bridge = {
    getAuthState: vi.fn(async () => state),
    signIn: vi.fn(async () => {
      state = { ...state, signedIn: true };
      return state;
    }),
    signOut: vi.fn(async () => {
      state = { ...state, signedIn: false };
      return state;
    }),
    launchSandbox: vi.fn(async () => SANDBOX),
    deleteSandbox: vi.fn(async () => {}),
  } satisfies GroundboxBridge;
  window.groundboxBridge = bridge;
  return bridge;
}

function renderModal({
  onClose = vi.fn(),
  navigate = vi.fn(),
  extra = null as React.ReactNode,
} = {}) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const navigation: NavigationContextValue = {
    currentPath: "/",
    conversationId: null,
    isNavigating: false,
    navigate,
  };
  render(
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>
        <NavigationProvider value={navigation}>
          <AddBackendModal onClose={onClose} />
          {extra}
        </NavigationProvider>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
  return { onClose, navigate };
}

async function openGroundbox(user = userEvent.setup()) {
  await user.click(screen.getByTestId("add-backend-option-providers"));
  await user.click(screen.getByTestId("add-backend-provider-groundbox"));
  return user;
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

afterEach(() => {
  delete window.groundboxBridge;
  delete window.marsBridge;
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("AddBackendModal – Groundbox", () => {
  it("offers Groundbox under Providers when only its bridge exists", async () => {
    fakeGroundboxBridge({ signedIn: false });
    renderModal();

    await userEvent.click(screen.getByTestId("add-backend-option-providers"));

    expect(screen.getByTestId("add-backend-provider-groundbox")).toBeVisible();
    expect(
      screen.queryByTestId("add-backend-provider-digitalocean"),
    ).toBeNull();
  });

  it("hides Providers without the desktop bridges", () => {
    renderModal();
    expect(screen.queryByTestId("add-backend-option-providers")).toBeNull();
  });

  it("signs in with one click, then offers to start a sandbox", async () => {
    const bridge = fakeGroundboxBridge({ signedIn: false });
    renderModal();
    const user = await openGroundbox();

    await user.click(await screen.findByTestId("groundbox-sign-in"));

    expect(bridge.signIn).toHaveBeenCalledWith({ signUp: false });
    expect(await screen.findByTestId("groundbox-launch")).toBeVisible();
  });

  it("opens Groundbox's sign-up page for new users", async () => {
    const bridge = fakeGroundboxBridge({ signedIn: false });
    renderModal();
    const user = await openGroundbox();

    await user.click(await screen.findByTestId("groundbox-sign-up"));

    expect(bridge.signIn).toHaveBeenCalledWith({ signUp: true });
  });

  it("registers the sandbox as a backend and opens a new chat on it", async () => {
    const bridge = fakeGroundboxBridge({ signedIn: true });
    const { onClose, navigate } = renderModal();
    const user = await openGroundbox();

    await user.click(await screen.findByTestId("groundbox-launch"));

    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(bridge.launchSandbox).toHaveBeenCalledTimes(1);
    expect(readStoredBackends()).toContainEqual(
      expect.objectContaining({
        host: SANDBOX.host,
        apiKey: SANDBOX.sessionApiKey,
        kind: "local",
        groundboxSandboxId: SANDBOX.sandboxId,
      }),
    );
    expect(navigate).toHaveBeenCalledWith(
      expect.stringContaining("/conversations"),
    );
  });

  it("shows why a launch failed, without Electron's IPC wrapper", async () => {
    const bridge = fakeGroundboxBridge({ signedIn: true });
    bridge.launchSandbox.mockRejectedValueOnce(
      new Error(
        "Error invoking remote method 'groundbox:launchSandbox': GroundboxApiError: Your Groundbox free credit is used up.",
      ),
    );
    const { onClose } = renderModal();
    const user = await openGroundbox();

    await user.click(await screen.findByTestId("groundbox-launch"));

    expect(await screen.findByTestId("groundbox-error")).toHaveTextContent(
      /^Your Groundbox free credit is used up\.$/,
    );
    expect(onClose).not.toHaveBeenCalled();
  });

  it("signs out", async () => {
    const bridge = fakeGroundboxBridge({ signedIn: true });
    renderModal();
    const user = await openGroundbox();

    await user.click(await screen.findByTestId("groundbox-sign-out"));

    expect(bridge.signOut).toHaveBeenCalled();
    expect(await screen.findByTestId("groundbox-sign-in")).toBeVisible();
  });
});

describe("removing a Groundbox backend", () => {
  function RemoveFirstGroundbox() {
    const { backends, removeBackend } = useActiveBackendContext();
    const target = backends.find((b) => b.groundboxSandboxId);
    return target ? (
      <button type="button" onClick={() => removeBackend(target.id)}>
        remove
      </button>
    ) : null;
  }

  it("deletes its sandbox", async () => {
    const bridge = fakeGroundboxBridge({ signedIn: true });
    renderModal({ extra: <RemoveFirstGroundbox /> });
    const user = await openGroundbox();
    await user.click(await screen.findByTestId("groundbox-launch"));

    await user.click(await screen.findByText("remove"));

    expect(bridge.deleteSandbox).toHaveBeenCalledWith(SANDBOX.sandboxId);
  });

  it("warns that removing it deletes the sandbox", async () => {
    fakeGroundboxBridge({ signedIn: true });
    renderModal({ extra: <ManageBackendsModal onClose={vi.fn()} /> });
    const user = await openGroundbox();
    await user.click(await screen.findByTestId("groundbox-launch"));

    await user.click(
      await screen.findByTestId(
        `manage-backends-remove-Groundbox ${SANDBOX.sandboxId}`,
      ),
    );

    expect(
      await screen.findByText(
        /GROUNDBOX\$REMOVE_DELETES_SANDBOX/,
      ),
    ).toBeVisible();
  });
});
