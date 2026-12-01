import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { __resetActiveStoreForTests } from "#/api/backend-registry/active-store";
import SettingsService from "#/api/settings-service/settings-service.api";
import { GettingStartedChecklistSwitch } from "#/components/features/settings/app-settings/getting-started-checklist-switch";
import { SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY } from "#/components/features/sidebar/sidebar-onboarding-checklist.constants";
import { DEFAULT_SETTINGS } from "#/services/settings";
import type { Settings } from "#/types/settings";

function renderSwitch(
  initialServerDismissed: boolean | undefined = undefined,
  options: { failSave?: boolean } = {},
) {
  let serverDismissed = initialServerDismissed;
  const getSettingsSpy = vi
    .spyOn(SettingsService, "getSettings")
    .mockImplementation(async () => ({
      ...DEFAULT_SETTINGS,
      ...(serverDismissed !== undefined
        ? { sidebar_onboarding_checklist_dismissed: serverDismissed }
        : {}),
    }));
  const saveSettingsSpy = vi
    .spyOn(SettingsService, "saveSettings")
    .mockImplementation(async (update: Partial<Settings>) => {
      if (options.failSave) {
        throw new Error("save failed");
      }
      if ("sidebar_onboarding_checklist_dismissed" in update) {
        serverDismissed = update.sidebar_onboarding_checklist_dismissed;
      }
      return true;
    });

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });

  const view = render(
    <QueryClientProvider client={queryClient}>
      <GettingStartedChecklistSwitch />
    </QueryClientProvider>,
  );

  return { ...view, queryClient, getSettingsSpy, saveSettingsSpy };
}

describe("GettingStartedChecklistSwitch", () => {
  beforeEach(() => {
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("shows the checklist by default and persists dismissed=true when toggled off", async () => {
    const user = userEvent.setup();
    const { saveSettingsSpy } = renderSwitch(undefined);

    const toggle = screen.getByTestId("show-getting-started-checklist-switch");
    await waitFor(() => expect(toggle).toBeChecked());

    await user.click(toggle);

    await waitFor(() => expect(toggle).not.toBeChecked());
    expect(saveSettingsSpy).toHaveBeenCalledWith({
      sidebar_onboarding_checklist_dismissed: true,
    });
  });

  it("reads persisted dismissed=true from server settings and re-enables when toggled on", async () => {
    const user = userEvent.setup();
    const { saveSettingsSpy } = renderSwitch(true);

    const toggle = screen.getByTestId("show-getting-started-checklist-switch");
    await waitFor(() => expect(toggle).not.toBeChecked());

    await user.click(toggle);

    await waitFor(() => expect(toggle).toBeChecked());
    expect(saveSettingsSpy).toHaveBeenCalledWith({
      sidebar_onboarding_checklist_dismissed: false,
    });
  });

  it("rolls back to the persisted state when saving the preference fails", async () => {
    const user = userEvent.setup();
    const { saveSettingsSpy } = renderSwitch(false, { failSave: true });

    const toggle = screen.getByTestId("show-getting-started-checklist-switch");
    await waitFor(() => expect(toggle).toBeChecked());

    await user.click(toggle);

    await waitFor(() => expect(saveSettingsSpy).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(toggle).toBeChecked());
  });

  it("hydrates server preference from legacy localStorage when server has no value and lets server win once set", async () => {
    window.localStorage.setItem(
      SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
      "true",
    );

    const { saveSettingsSpy, unmount } = renderSwitch(undefined);
    const toggle = screen.getByTestId("show-getting-started-checklist-switch");

    await waitFor(() =>
      expect(saveSettingsSpy).toHaveBeenCalledWith({
        sidebar_onboarding_checklist_dismissed: true,
      }),
    );
    await waitFor(() => expect(toggle).not.toBeChecked());
    await waitFor(() =>
      expect(
        window.localStorage.getItem(
          SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
        ),
      ).toBeNull(),
    );

    unmount();
    vi.restoreAllMocks();

    // When the server already has an explicit value, it takes precedence over localStorage.
    window.localStorage.setItem(
      SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
      "true",
    );
    const second = renderSwitch(false);
    const secondToggle = screen.getByTestId(
      "show-getting-started-checklist-switch",
    );
    await waitFor(() => expect(secondToggle).toBeChecked());
    expect(second.saveSettingsSpy).not.toHaveBeenCalled();
  });
});
