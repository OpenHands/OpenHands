import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import AppSettingsScreen from "#/routes/app-settings";
import SettingsService from "#/api/settings-service/settings-service.api";
import AutomationService from "#/api/automation-service/automation-service.api";
import RunningVersionsService from "#/api/running-versions-service";
import { AGENT_CANVAS_CLIENT_VERSION } from "#/api/client-source";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import { Settings } from "#/types/settings";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import { setTelemetryConsent } from "#/services/telemetry";
import {
  displayErrorToast,
  displaySuccessToast,
} from "#/utils/custom-toast-handlers";
import {
  TRANSCRIPTION_API_KEY_STORAGE_KEY,
  TRANSCRIPTION_ENDPOINT_STORAGE_KEY,
} from "#/utils/transcription-endpoint-storage";

vi.mock("#/utils/custom-toast-handlers", () => ({
  displayErrorToast: vi.fn(),
  displaySuccessToast: vi.fn(),
}));

vi.mock("#/services/telemetry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("#/services/telemetry")>();
  return {
    ...actual,
    setTelemetryConsent: vi.fn(),
  };
});

const activeBackendState = vi.hoisted(() => ({
  id: "local",
  kind: "local" as "local" | "cloud",
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: {
      id: activeBackendState.id,
      kind: activeBackendState.kind,
      host: "http://localhost:8000",
      apiKey: "session-key",
      connectionRevision: 0,
    },
    orgId: null,
  }),
}));

function buildSettings(overrides: Partial<Settings> = {}): Settings {
  return {
    ...MOCK_DEFAULT_USER_SETTINGS,
    ...overrides,
    agent_settings: {
      ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
      ...overrides.agent_settings,
    },
    conversation_settings: {
      ...MOCK_DEFAULT_USER_SETTINGS.conversation_settings,
      ...overrides.conversation_settings,
    },
  };
}

function renderAppSettingsScreen() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(<AppSettingsScreen />, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    ),
  });
}

/** Serves each backend's own Git identity, as two agent servers would. */
function mockSettingsPerBackend() {
  const gitUserNames: Record<string, string> = {
    local: "openhands",
    "qa-second": "QA Second Git",
  };
  vi.spyOn(SettingsService, "getSettings").mockImplementation(async () =>
    buildSettings({ git_user_name: gitUserNames[activeBackendState.id] }),
  );
}

/** Makes `backendId` active the way the backend selector does: in place. */
function switchBackend(
  rerender: (ui: React.ReactElement) => void,
  backendId: string,
) {
  activeBackendState.id = backendId;
  rerender(<AppSettingsScreen />);
}

describe("AppSettingsScreen", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    activeBackendState.id = "local";
    activeBackendState.kind = "local";
  });

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("keeps edits after a failed save and lets the user retry successfully", async () => {
    // Arrange: a real save mutation remains pending until the service rejects.
    const user = userEvent.setup();
    let storedSettings = buildSettings({ enable_sound_notifications: false });
    vi.spyOn(SettingsService, "getSettings").mockImplementation(
      async () => storedSettings,
    );
    let rejectSave!: (error: Error) => void;
    const save = vi
      .spyOn(SettingsService, "saveSettings")
      .mockImplementationOnce(
        () =>
          new Promise((_resolve, reject) => {
            rejectSave = reject;
          }),
      );
    renderAppSettingsScreen();
    const sound = await screen.findByTestId(
      "enable-sound-notifications-switch",
    );
    const name = screen.getByTestId("git-user-name-input");

    // Act: edit both a switch and an uncontrolled text input, then save.
    await user.click(sound);
    await user.clear(name);
    await user.type(name, "QA Tester");
    await user.click(screen.getByTestId("submit-button"));

    // Assert: inputs remain mounted during the request, with a pending button.
    expect(sound).toBeInTheDocument();
    expect(screen.getByTestId("submit-button")).toHaveTextContent(
      "SETTINGS$SAVING",
    );
    expect(screen.getByTestId("submit-button")).toBeDisabled();
    rejectSave(new Error("Save failed"));
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith("Save failed"),
    );
    expect(sound).toBeChecked();
    expect(name).toHaveValue("QA Tester");
    expect(screen.getByTestId("submit-button")).toBeEnabled();

    // Act: retry; the service persists the submitted values and refetches them.
    save.mockImplementationOnce(async (settings) => {
      storedSettings = buildSettings(settings);
      return true;
    });
    await user.click(screen.getByTestId("submit-button"));

    // Assert: the retry sends the same edit, then the form is clean.
    await waitFor(() =>
      expect(displaySuccessToast).toHaveBeenCalledWith("SETTINGS$SAVED"),
    );
    expect(save).toHaveBeenLastCalledWith(
      expect.objectContaining({
        enable_sound_notifications: true,
        git_user_name: "QA Tester",
      }),
    );
    expect(screen.getByTestId("submit-button")).toBeDisabled();
    expect(sound).toBeChecked();
  });

  it("renders the OSS application settings form", async () => {
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
      buildSettings({
        git_user_name: "octocat",
        git_user_email: "octocat@example.com",
      }),
    );

    renderAppSettingsScreen();

    const analyticsSwitch = await screen.findByTestId(
      "enable-analytics-switch",
    );

    expect(analyticsSwitch).toBeInTheDocument();
    expect(screen.getByTestId("git-user-name-input")).toHaveValue("octocat");
    expect(screen.getByTestId("git-user-email-input")).toHaveValue(
      "octocat@example.com",
    );
    expect(
      screen.getByText("SETTINGS$CONVERSATION_TITLES"),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("combobox", {
        name: "SETTINGS$TITLE_GENERATION_MODEL",
      }),
    ).toHaveValue("SETTINGS$TITLE_GENERATION_AUTOMATIC");
  });

  it("shows and refreshes current service versions in Application settings", async () => {
    const user = userEvent.setup();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());
    const getBackendVersions = vi
      .spyOn(RunningVersionsService, "getBackendVersions")
      .mockResolvedValue({
        serviceVersion: "1.94.0",
        sdkVersion: "1.62.0",
        toolsVersion: null,
        workspaceVersion: null,
      });
    const getAutomationVersionInfo = vi
      .spyOn(AutomationService, "getVersionInfo")
      .mockResolvedValue({ packageVersion: "1.32.1", sdkVersion: "1.62.1" });

    renderAppSettingsScreen();

    await screen.findByText("1.94.0");
    const versions = screen.getByTestId("running-versions");
    expect(versions).toHaveTextContent("SETTINGS$RUNNING_VERSIONS_TITLE");
    expect(versions).toHaveTextContent(AGENT_CANVAS_CLIENT_VERSION);
    expect(versions).toHaveTextContent("@openhands/typescript-client");
    expect(versions).toHaveTextContent("@openhands/extensions");
    expect(versions).toHaveTextContent("1.94.0");
    expect(versions).toHaveTextContent("1.32.1");
    expect(versions).toHaveTextContent(
      "SETTINGS$RUNNING_VERSIONS_NOT_REPORTED",
    );

    await user.click(screen.getByRole("button", { name: "BUTTON$REFRESH" }));

    await waitFor(() => {
      expect(getBackendVersions).toHaveBeenCalledTimes(2);
      expect(getAutomationVersionInfo).toHaveBeenCalledTimes(2);
    });
  });

  it("keeps voice input auto-save separate from the application form after reload", async () => {
    const user = userEvent.setup();
    window.localStorage.clear();
    window.sessionStorage.clear();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);

    const { unmount } = renderAppSettingsScreen();
    const baseUrlInput = await screen.findByTestId(
      "transcription-base-url-input",
    );
    const apiKeyInput = screen.getByTestId("transcription-api-key-input");
    const modelInput = screen.getByTestId("transcription-model-input");

    expect(screen.getByTestId("voice-input-autosave-notice")).toHaveTextContent(
      "SETTINGS$VOICE_INPUT_AUTOSAVE_NOTICE",
    );
    expect(baseUrlInput).toHaveAccessibleDescription(
      "SETTINGS$VOICE_INPUT_AUTOSAVE_NOTICE",
    );

    await user.type(baseUrlInput, "http://127.0.0.1:9/v1");
    await user.type(apiKeyInput, "fake-whisper-key");
    await user.type(modelInput, "fake-whisper-model");

    expect(screen.getByTestId("submit-button")).toBeDisabled();
    expect(saveSettingsSpy).not.toHaveBeenCalled();
    expect(
      JSON.parse(
        window.localStorage.getItem(TRANSCRIPTION_ENDPOINT_STORAGE_KEY) ?? "{}",
      ),
    ).toEqual({
      baseUrl: "http://127.0.0.1:9/v1",
      model: "fake-whisper-model",
    });
    expect(
      window.sessionStorage.getItem(TRANSCRIPTION_API_KEY_STORAGE_KEY),
    ).toBe("fake-whisper-key");

    unmount();
    renderAppSettingsScreen();

    expect(
      await screen.findByTestId("transcription-base-url-input"),
    ).toHaveValue("http://127.0.0.1:9/v1");
    expect(screen.getByTestId("transcription-api-key-input")).toHaveValue(
      "fake-whisper-key",
    );
    expect(screen.getByTestId("transcription-model-input")).toHaveValue(
      "fake-whisper-model",
    );
    expect(screen.getByTestId("submit-button")).toBeDisabled();
  });

  it("renders the analytics toggle as checked and disabled for cloud backends", async () => {
    activeBackendState.kind = "cloud";
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
      buildSettings({ user_consents_to_analytics: false }),
    );

    renderAppSettingsScreen();

    const analyticsSwitch = await screen.findByTestId(
      "enable-analytics-switch",
    );
    const submitButton = screen.getByTestId("submit-button");

    expect(
      screen.getByText("SETTINGS$RUNNING_VERSIONS_CLOUD_SERVICE"),
    ).toBeInTheDocument();
    expect(analyticsSwitch).toBeChecked();
    expect(analyticsSwitch).toBeDisabled();

    await userEvent.click(analyticsSwitch);
    expect(submitButton).toBeDisabled();
  });

  it("hides the Getting Started checklist switch on a canvas locked to its Cloud host", async () => {
    vi.stubEnv("VITE_LOCK_TO_CLOUD", "https://app.all-hands.dev");
    activeBackendState.kind = "cloud";
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());

    renderAppSettingsScreen();

    expect(
      await screen.findByTestId("enable-sound-notifications-switch"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("show-getting-started-checklist-switch"),
    ).not.toBeInTheDocument();
  });

  it("does not submit analytics consent for cloud backends", async () => {
    activeBackendState.kind = "cloud";
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
      buildSettings({ user_consents_to_analytics: false }),
    );

    renderAppSettingsScreen();

    const user = userEvent.setup();
    await user.click(
      await screen.findByTestId("enable-sound-notifications-switch"),
    );
    await user.click(screen.getByTestId("submit-button"));

    await waitFor(() => {
      expect(saveSettingsSpy).toHaveBeenCalledWith(
        expect.not.objectContaining({
          user_consents_to_analytics: expect.anything(),
        }),
      );
    });
  });

  it("saves updated git author details in OSS mode", async () => {
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);

    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
      buildSettings({
        git_user_name: "octocat",
        git_user_email: "octocat@example.com",
      }),
    );

    renderAppSettingsScreen();

    const user = userEvent.setup();
    const nameInput = await screen.findByTestId("git-user-name-input");
    const emailInput = screen.getByTestId("git-user-email-input");

    await user.clear(nameInput);
    await user.type(nameInput, "monalisa");
    await user.clear(emailInput);
    await user.type(emailInput, "monalisa@example.com");
    await user.click(screen.getByTestId("submit-button"));

    await waitFor(() => {
      expect(saveSettingsSpy).toHaveBeenCalledWith({
        git_user_name: "monalisa",
        git_user_email: "monalisa@example.com",
      });
    });
  });

  it("saves a dedicated title generation profile", async () => {
    vi.spyOn(ProfilesService, "listProfiles").mockResolvedValue({
      profiles: [
        {
          name: "Titles",
          model: "anthropic/claude-haiku-3-5",
          base_url: null,
          api_key_set: true,
        },
      ],
      active_profile: null,
    });
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);

    renderAppSettingsScreen();

    const user = userEvent.setup();
    const input = await screen.findByRole("combobox", {
      name: "SETTINGS$TITLE_GENERATION_MODEL",
    });
    await user.click(input);
    await user.click(
      await screen.findByText("SETTINGS$TITLE_GENERATION_PROFILE_OPTION"),
    );
    await user.click(screen.getByTestId("submit-button"));

    await waitFor(() => {
      expect(saveSettingsSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title_llm_profile: "Titles",
        }),
      );
    });
  });

  it("shows the active backend's values after switching back to a backend with cached settings", async () => {
    mockSettingsPerBackend();
    const { rerender } = renderAppSettingsScreen();
    expect(await screen.findByTestId("git-user-name-input")).toHaveValue(
      "openhands",
    );
    switchBackend(rerender, "qa-second");
    await waitFor(() =>
      expect(screen.getByTestId("git-user-name-input")).toHaveValue(
        "QA Second Git",
      ),
    );

    switchBackend(rerender, "local");

    await waitFor(() =>
      expect(screen.getByTestId("git-user-name-input")).toHaveValue(
        "openhands",
      ),
    );
  });

  it("drops unsaved edits on a backend switch and saves only the active backend's values", async () => {
    mockSettingsPerBackend();
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);
    const user = userEvent.setup();
    const { rerender } = renderAppSettingsScreen();
    await screen.findByTestId("git-user-name-input");
    switchBackend(rerender, "qa-second");
    await waitFor(() =>
      expect(screen.getByTestId("git-user-name-input")).toHaveValue(
        "QA Second Git",
      ),
    );
    await user.type(screen.getByTestId("git-user-name-input"), " edited");

    switchBackend(rerender, "local");
    await waitFor(() =>
      expect(screen.getByTestId("git-user-name-input")).toHaveValue(
        "openhands",
      ),
    );
    expect(screen.getByTestId("submit-button")).toBeDisabled();
    await user.click(screen.getByTestId("enable-sound-notifications-switch"));
    await user.click(screen.getByTestId("submit-button"));

    await waitFor(() =>
      expect(saveSettingsSpy).toHaveBeenCalledWith({
        enable_sound_notifications: true,
      }),
    );
  });

  it("does not overwrite newer Git identity when saving an unrelated preference from a stale tab", async () => {
    // Arrange: two independent tabs load the same initial server settings.
    const user = userEvent.setup();
    let serverSettings = buildSettings({
      language: "en",
      user_consents_to_analytics: false,
      enable_sound_notifications: false,
      git_user_name: "openhands",
      git_user_email: "openhands@all-hands.dev",
      title_llm_profile: null,
    });
    vi.spyOn(SettingsService, "getSettings").mockImplementation(async () =>
      buildSettings(serverSettings),
    );
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockImplementation(async (patch) => {
        serverSettings = buildSettings({ ...serverSettings, ...patch });
        return true;
      });

    const tabA = renderAppSettingsScreen();
    const tabB = renderAppSettingsScreen();

    const tabAName = await within(tabA.container).findByTestId(
      "git-user-name-input",
    );
    const tabAEmail = within(tabA.container).getByTestId(
      "git-user-email-input",
    );
    const tabBSound = await within(tabB.container).findByTestId(
      "enable-sound-notifications-switch",
    );

    // Act: Tab A saves updated Git identity.
    await user.clear(tabAName);
    await user.type(tabAName, "Sample Tester");
    await user.clear(tabAEmail);
    await user.type(tabAEmail, "sample@example.com");
    await user.click(within(tabA.container).getByTestId("submit-button"));

    await waitFor(() => expect(saveSettingsSpy).toHaveBeenCalledTimes(1));
    expect(saveSettingsSpy).toHaveBeenNthCalledWith(1, {
      git_user_name: "Sample Tester",
      git_user_email: "sample@example.com",
    });

    // Act: Stale Tab B toggles only Sound Notifications and saves.
    await user.click(tabBSound);
    await user.click(within(tabB.container).getByTestId("submit-button"));

    await waitFor(() => expect(saveSettingsSpy).toHaveBeenCalledTimes(2));
    expect(saveSettingsSpy).toHaveBeenNthCalledWith(2, {
      enable_sound_notifications: true,
    });

    // Assert: a fresh tab sees both Tab A's Git identity and Tab B's sound setting.
    tabA.unmount();
    tabB.unmount();
    const freshTab = renderAppSettingsScreen();
    expect(
      await within(freshTab.container).findByTestId("git-user-name-input"),
    ).toHaveValue("Sample Tester");
    expect(
      within(freshTab.container).getByTestId("git-user-email-input"),
    ).toHaveValue("sample@example.com");
    expect(
      within(freshTab.container).getByTestId(
        "enable-sound-notifications-switch",
      ),
    ).toBeChecked();
  });

  it("updates telemetry consent only when analytics consent changed", async () => {
    const user = userEvent.setup();
    vi.mocked(setTelemetryConsent).mockClear();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
      buildSettings({
        user_consents_to_analytics: true,
        enable_sound_notifications: false,
      }),
    );
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);

    renderAppSettingsScreen();

    // Unrelated preference save must not rewrite telemetry consent.
    await user.click(
      await screen.findByTestId("enable-sound-notifications-switch"),
    );
    await user.click(screen.getByTestId("submit-button"));
    await waitFor(() => expect(saveSettingsSpy).toHaveBeenCalledTimes(1));
    expect(saveSettingsSpy).toHaveBeenLastCalledWith({
      enable_sound_notifications: true,
    });
    expect(setTelemetryConsent).not.toHaveBeenCalled();

    // Explicitly toggling analytics consent updates telemetry consent on save.
    await user.click(screen.getByTestId("enable-analytics-switch"));
    await user.click(screen.getByTestId("submit-button"));
    await waitFor(() => expect(saveSettingsSpy).toHaveBeenCalledTimes(2));
    expect(saveSettingsSpy).toHaveBeenLastCalledWith({
      user_consents_to_analytics: false,
    });
    expect(setTelemetryConsent).toHaveBeenCalledWith("denied");
  });
});
