import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import SettingsService from "#/api/settings-service/settings-service.api";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import ConversationLimitsSettingsScreen from "#/routes/conversation-limits-settings";
import type { SettingsSchema, SettingsValue } from "#/types/settings";

function buildLiveLikeConversationSchema(): SettingsSchema {
  // Mirrors the live Agent Server schema where fields with defaults (such as
  // `max_iterations: int = Field(default=500, gt=0)`) come back with
  // `required: false` even though the backend rejects `null`.
  const baseSchema = MOCK_DEFAULT_USER_SETTINGS.conversation_settings_schema!;
  return {
    ...baseSchema,
    sections: baseSchema.sections.map((section) => ({
      ...section,
      fields: section.fields.map((field) =>
        field.key === "max_iterations" ? { ...field, required: false } : field,
      ),
    })),
  };
}

function renderScreen(
  conversationSettings: Record<string, SettingsValue>,
  conversationSettingsSchema?: SettingsSchema,
) {
  vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
    ...MOCK_DEFAULT_USER_SETTINGS,
    conversation_settings: conversationSettings,
    conversation_settings_schema:
      conversationSettingsSchema ??
      MOCK_DEFAULT_USER_SETTINGS.conversation_settings_schema,
  });
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(<ConversationLimitsSettingsScreen />, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    ),
  });
}

beforeEach(() => {
  vi.restoreAllMocks();
});

describe("ConversationLimitsSettingsScreen", () => {
  it("shows the conversation limits and none of the runtime fields", async () => {
    renderScreen({ max_iterations: 500, default_runtime: "docker" });

    await screen.findByTestId("conversation-limits-settings-screen");

    expect(screen.getByTestId("sdk-settings-max_iterations")).toBeVisible();
    expect(screen.getByTestId("sdk-settings-max_budget_per_run")).toBeVisible();
    expect(
      screen.queryByTestId("sdk-settings-default_runtime"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("sdk-settings-container_memory"),
    ).not.toBeInTheDocument();
  });

  it("labels the budget as the default for new conversations", async () => {
    renderScreen({ max_iterations: 500 });

    await screen.findByTestId("conversation-limits-settings-screen");

    expect(
      screen.getByText("SCHEMA$MAX_BUDGET_PER_RUN$LABEL"),
    ).toBeInTheDocument();
  });

  it("saves the budget as a conversation_settings_diff", async () => {
    const user = userEvent.setup();
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);
    renderScreen({ max_iterations: 500 });

    await screen.findByTestId("conversation-limits-settings-screen");
    await user.type(
      screen.getByTestId("sdk-settings-max_budget_per_run"),
      "2.5",
    );
    await user.click(screen.getByTestId("save-button"));

    expect(saveSettingsSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        conversation_settings_diff: { max_budget_per_run: 2.5 },
      }),
    );
  });

  it("does not label Max Iterations as Optional even when the backend schema marks required false, while keeping budget Optional", async () => {
    renderScreen({ max_iterations: 500 }, buildLiveLikeConversationSchema());

    await screen.findByTestId("conversation-limits-settings-screen");

    const maxIterationsInput = screen.getByTestId(
      "sdk-settings-max_iterations",
    );
    const budgetInput = screen.getByTestId("sdk-settings-max_budget_per_run");

    expect(maxIterationsInput).toBeRequired();
    expect(maxIterationsInput).toHaveAttribute("min", "1");
    expect(maxIterationsInput).toHaveAttribute("step", "1");
    expect(
      within(maxIterationsInput.closest("label")!).queryByText(
        "COMMON$OPTIONAL",
      ),
    ).not.toBeInTheDocument();

    expect(budgetInput).not.toBeRequired();
    expect(
      within(budgetInput.closest("label")!).getByText("COMMON$OPTIONAL"),
    ).toBeInTheDocument();
  });

  it("shows a field-level validation error without saving when Max Iterations is cleared, then saves a valid positive value", async () => {
    const user = userEvent.setup();
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);
    renderScreen({ max_iterations: 500 }, buildLiveLikeConversationSchema());

    await screen.findByTestId("conversation-limits-settings-screen");

    const maxIterationsInput = screen.getByTestId(
      "sdk-settings-max_iterations",
    );
    await user.clear(maxIterationsInput);
    await user.click(screen.getByTestId("save-button"));

    expect(saveSettingsSpy).not.toHaveBeenCalled();
    const errorMessage = screen.getByTestId(
      "sdk-settings-max_iterations-error",
    );
    expect(errorMessage).toHaveRole("alert");
    expect(errorMessage).toHaveTextContent("ERROR$REQUIRED_FIELD");
    expect(maxIterationsInput).toHaveAttribute("aria-invalid", "true");

    await user.type(maxIterationsInput, "250");
    expect(
      screen.queryByTestId("sdk-settings-max_iterations-error"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("save-button"));
    expect(saveSettingsSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        conversation_settings_diff: { max_iterations: 250 },
      }),
    );
  });

  it("allows clearing the optional budget field and saves null", async () => {
    const user = userEvent.setup();
    const saveSettingsSpy = vi
      .spyOn(SettingsService, "saveSettings")
      .mockResolvedValue(true);
    renderScreen(
      { max_iterations: 500, max_budget_per_run: 2.5 },
      buildLiveLikeConversationSchema(),
    );

    await screen.findByTestId("conversation-limits-settings-screen");

    await user.clear(screen.getByTestId("sdk-settings-max_budget_per_run"));
    await user.click(screen.getByTestId("save-button"));

    expect(
      screen.queryByTestId("sdk-settings-max_budget_per_run-error"),
    ).not.toBeInTheDocument();
    expect(saveSettingsSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        conversation_settings_diff: { max_budget_per_run: null },
      }),
    );
  });
});
