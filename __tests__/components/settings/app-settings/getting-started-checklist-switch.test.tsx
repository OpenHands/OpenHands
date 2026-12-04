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
import SettingsService from "#/api/settings-service/settings-service.api";
import { GettingStartedChecklistSwitch } from "#/components/features/settings/app-settings/getting-started-checklist-switch";
import { SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY } from "#/components/features/sidebar/sidebar-onboarding-checklist.constants";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { DEFAULT_SETTINGS } from "#/services/settings";

vi.mock("#/api/settings-service/settings-service.api");

const localBackend: Backend = {
  id: "local-1",
  name: "Local",
  host: "http://localhost:8000",
  apiKey: "session-key",
  kind: "local",
};

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-key",
  kind: "cloud",
};

function activate(backend: Backend) {
  setRegisteredBackends([backend]);
  setActiveSelection({ backendId: backend.id });
}

/** Opens the settings switch the way a separate browser would. */
function openInBrowser() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  const view = render(
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>
        <GettingStartedChecklistSwitch />
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
  return {
    ...view,
    toggle: screen.getByTestId("show-getting-started-checklist-switch"),
  };
}

/** The preference the mocked agent-server holds; `undefined` is "never set". */
let serverDismissed: boolean | undefined;

beforeEach(() => {
  window.localStorage.clear();
  serverDismissed = undefined;
  vi.mocked(SettingsService.getSettings).mockImplementation(async () => ({
    ...DEFAULT_SETTINGS,
    getting_started_checklist_dismissed: serverDismissed,
  }));
  vi.mocked(SettingsService.saveSettings).mockImplementation(async (update) => {
    serverDismissed = update.getting_started_checklist_dismissed;
    return true;
  });
});

afterEach(() => {
  __resetActiveStoreForTests();
  vi.clearAllMocks();
});

describe("GettingStartedChecklistSwitch on a local backend", () => {
  it("saves the preference on the agent-server so another browser sees it", async () => {
    // Arrange
    activate(localBackend);
    const user = userEvent.setup();
    const first = openInBrowser();
    await waitFor(() => expect(first.toggle).toBeEnabled());
    expect(first.toggle).toBeChecked();

    // Act: hide the checklist, then open Canvas in a browser with no storage.
    await user.click(first.toggle);
    await waitFor(() => expect(first.toggle).not.toBeChecked());
    await waitFor(() =>
      expect(SettingsService.saveSettings).toHaveBeenCalledExactlyOnceWith({
        getting_started_checklist_dismissed: true,
      }),
    );
    first.unmount();
    window.localStorage.clear();
    const second = openInBrowser();

    // Assert
    await waitFor(() => expect(second.toggle).not.toBeChecked());

    // Act + Assert: showing it again persists the same way.
    await user.click(second.toggle);
    await waitFor(() => expect(second.toggle).toBeChecked());
    await waitFor(() => expect(serverDismissed).toBe(false));
  });

  it("returns to the saved state when the save fails", async () => {
    // Arrange
    activate(localBackend);
    serverDismissed = true;
    vi.mocked(SettingsService.saveSettings).mockRejectedValue(
      new Error("save failed"),
    );
    const user = userEvent.setup();
    const { toggle } = openInBrowser();
    await waitFor(() => expect(toggle).not.toBeChecked());

    // Act
    await user.click(toggle);

    // Assert
    await waitFor(() =>
      expect(SettingsService.saveSettings).toHaveBeenCalled(),
    );
    await waitFor(() => expect(toggle).not.toBeChecked());
    expect(serverDismissed).toBe(true);
  });

  it("copies an older browser value to the server when the server has none", async () => {
    // Arrange
    activate(localBackend);
    window.localStorage.setItem(
      SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
      "true",
    );

    // Act
    const { toggle } = openInBrowser();

    // Assert
    await waitFor(() => expect(serverDismissed).toBe(true));
    expect(SettingsService.saveSettings).toHaveBeenCalledExactlyOnceWith({
      getting_started_checklist_dismissed: true,
    });
    expect(toggle).not.toBeChecked();
  });

  it("prefers the server value over an older browser value", async () => {
    // Arrange
    activate(localBackend);
    serverDismissed = false;
    window.localStorage.setItem(
      SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
      "true",
    );

    // Act
    const { toggle } = openInBrowser();

    // Assert
    await waitFor(() => expect(toggle).toBeChecked());
    expect(SettingsService.saveSettings).not.toHaveBeenCalled();
  });
});

describe("GettingStartedChecklistSwitch on a cloud backend", () => {
  it("keeps the preference in this browser", async () => {
    // Arrange
    activate(cloudBackend);
    const user = userEvent.setup();
    const { toggle } = openInBrowser();
    expect(toggle).toBeChecked();

    // Act
    await user.click(toggle);

    // Assert
    expect(toggle).not.toBeChecked();
    expect(
      window.localStorage.getItem(
        SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
      ),
    ).toBe("true");
    expect(SettingsService.saveSettings).not.toHaveBeenCalled();

    // Act + Assert: turning it back on stays in the browser too.
    await user.click(toggle);
    expect(toggle).toBeChecked();
    expect(SettingsService.saveSettings).not.toHaveBeenCalled();
  });
});
