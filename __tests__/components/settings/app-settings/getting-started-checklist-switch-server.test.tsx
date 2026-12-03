import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { GettingStartedChecklistSwitch } from "#/components/features/settings/app-settings/getting-started-checklist-switch";
import { SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY } from "#/components/features/sidebar/sidebar-onboarding-checklist.constants";
import { readSidebarOnboardingChecklistDismissed } from "#/components/features/sidebar/sidebar-onboarding-checklist-storage";
import SettingsService from "#/api/settings-service/settings-service.api";
import { DEFAULT_SETTINGS } from "#/services/settings";
import { displayErrorToast } from "#/utils/custom-toast-handlers";

vi.mock("#/utils/custom-toast-handlers", async (importOriginal) => ({
  ...(await importOriginal<typeof import("#/utils/custom-toast-handlers")>()),
  displayErrorToast: vi.fn(),
}));

const SWITCH_TEST_ID = "show-getting-started-checklist-switch";

const LOCAL_BACKEND = {
  id: "local-1",
  name: "Local",
  host: "http://localhost:9000",
  apiKey: "session-key",
  kind: "local" as const,
};

interface AgentServerState {
  dismissed: boolean;
}

let serverState: AgentServerState;

function makeQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
}

function renderSwitch(queryClient = makeQueryClient()) {
  return render(
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>
        <GettingStartedChecklistSwitch />
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

async function findEnabledSwitch() {
  const toggle = await screen.findByTestId(SWITCH_TEST_ID);
  await waitFor(() => expect(toggle).toBeEnabled());
  return toggle;
}

describe("GettingStartedChecklistSwitch persistence", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    serverState = { dismissed: false };
    window.localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([LOCAL_BACKEND]);
    setActiveSelection({ backendId: LOCAL_BACKEND.id, orgId: null });

    vi.spyOn(SettingsService, "getSettings").mockImplementation(async () => ({
      ...DEFAULT_SETTINGS,
      getting_started_checklist_dismissed: serverState.dismissed,
    }));
    vi.spyOn(SettingsService, "saveSettings").mockImplementation(
      async (patch: Record<string, unknown>) => {
        if ("getting_started_checklist_dismissed" in patch) {
          serverState.dismissed =
            patch.getting_started_checklist_dismissed as boolean;
        }
        return true;
      },
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("persists a dismissal to the agent server so a newly opened window reflects it", async () => {
    const user = userEvent.setup();
    const firstWindow = renderSwitch();

    const toggle = await findEnabledSwitch();
    expect(toggle).toBeChecked();

    await user.click(toggle);

    await waitFor(() => expect(toggle).not.toBeChecked());
    expect(SettingsService.saveSettings).toHaveBeenCalledWith({
      getting_started_checklist_dismissed: true,
    });
    firstWindow.unmount();

    renderSwitch();

    const reopenedToggle = await screen.findByTestId(SWITCH_TEST_ID);
    await waitFor(() => expect(reopenedToggle).not.toBeChecked());
  });

  it("round-trips to the original visible state when re-enabled after dismissing", async () => {
    const user = userEvent.setup();
    const firstWindow = renderSwitch();

    const toggle = await findEnabledSwitch();
    await user.click(toggle);
    await waitFor(() => expect(toggle).not.toBeChecked());

    await waitFor(() => expect(toggle).toBeEnabled());
    await user.click(toggle);
    await waitFor(() => expect(toggle).toBeChecked());

    expect(serverState.dismissed).toBe(false);
    expect(SettingsService.saveSettings).toHaveBeenNthCalledWith(1, {
      getting_started_checklist_dismissed: true,
    });
    expect(SettingsService.saveSettings).toHaveBeenNthCalledWith(2, {
      getting_started_checklist_dismissed: false,
    });
    firstWindow.unmount();

    renderSwitch();

    const reopenedToggle = await screen.findByTestId(SWITCH_TEST_ID);
    await waitFor(() => expect(reopenedToggle).toBeChecked());
  });

  it("keeps the previously persisted state and surfaces an error when the save fails", async () => {
    vi.mocked(SettingsService.saveSettings).mockRejectedValueOnce(
      new Error("save failed"),
    );
    const user = userEvent.setup();
    renderSwitch();

    const toggle = await findEnabledSwitch();
    expect(toggle).toBeChecked();

    await user.click(toggle);

    await waitFor(() => expect(displayErrorToast).toHaveBeenCalled());
    expect(toggle).toBeChecked();
    expect(serverState.dismissed).toBe(false);
  });

  it("ignores a legacy browser-stored dismissal instead of migrating it to the server", async () => {
    window.localStorage.setItem(
      SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
      "true",
    );
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      ...DEFAULT_SETTINGS,
      getting_started_checklist_dismissed: undefined,
    });
    renderSwitch();

    const toggle = await findEnabledSwitch();

    expect(toggle).toBeChecked();
    expect(SettingsService.saveSettings).not.toHaveBeenCalled();
  });

  it("keeps the preference in localStorage when no backend is registered", async () => {
    setRegisteredBackends([]);
    const user = userEvent.setup();
    renderSwitch();

    await user.click(await findEnabledSwitch());

    expect(readSidebarOnboardingChecklistDismissed()).toBe(true);
    expect(SettingsService.saveSettings).not.toHaveBeenCalled();
  });
});
