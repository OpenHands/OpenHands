import { afterEach, describe, expect, it, vi } from "vitest";
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import ExperimentalSettingsScreen from "#/routes/experimental-settings";
import { SuggestedReplies } from "#/components/features/intelligent-ui/suggested-replies";
import { CustomChatInput } from "#/components/features/chat/custom-chat-input";
import { useComposerSuggestionStore } from "#/stores/composer-suggestion-store";
import { useConversationStore } from "#/stores/conversation-store";
import { ProjectBoard } from "#/components/features/projects/project-board";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import {
  IntelligentUIRequestError,
  intelligentUiService,
  type HelperInfo,
  type IntelligentUISettings,
} from "#/api/intelligent-ui-service/intelligent-ui-service.api";
import { PROJECT_ID, RETRY, member } from "../projects/project-fixtures";

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: { id: "local-1", kind: "local" },
    orgId: null,
  }),
}));

const PLACEHOLDER = "What next?";

const feature = (enabled: boolean) => ({
  key: "intelligent_ui",
  label: "Intelligent interface",
  description: "A small helper model does little things for you.",
  enabled,
});

const settings = (
  helper: Partial<HelperInfo> = {},
  spend: Partial<IntelligentUISettings["spend"]> = {},
): IntelligentUISettings => ({
  helper: {
    profile: null,
    model: null,
    status: "off",
    cost_per_use: null,
    ...helper,
  },
  daily_limit: 0.25,
  spend: {
    today_cost: 0,
    today_uses: 0,
    week_cost: 0,
    week_uses: 0,
    last_ok_at: null,
    last_error: null,
    last_error_at: null,
    ...spend,
  },
  choices: [
    { profile: "small", model: "deepseek/deepseek-chat", cost_per_use: 0.0003 },
    { profile: "big", model: "anthropic/claude-opus-4-5", cost_per_use: 0.02 },
  ],
});

const turnOn = (enabled = true) =>
  vi
    .spyOn(experimentalFeaturesService, "listExperimentalFeatures")
    .mockResolvedValue([feature(enabled)]);

const readyHelper = () => {
  vi.spyOn(intelligentUiService, "getSettings").mockResolvedValue(
    settings({ profile: "small", status: "ready" }),
  );
  return vi.spyOn(intelligentUiService, "suggestedReplies").mockResolvedValue({
    replies: ["Ship it", "Show me the diff"],
    for_event_id: "e1",
    profile: "small",
    model: "deepseek/deepseek-chat",
    cost_per_use: 0.0002,
  });
};

describe("Intelligent interface", () => {
  afterEach(() => vi.restoreAllMocks());

  it("shows the helper's fields under the switch once on, cheapest first, and saves them", async () => {
    turnOn();
    vi.spyOn(intelligentUiService, "getSettings").mockResolvedValue(settings());
    const update = vi
      .spyOn(intelligentUiService, "updateSettings")
      .mockResolvedValue(
        settings({
          profile: "big",
          model: "anthropic/claude-opus-4-5",
          status: "ready",
        }),
      );
    const user = userEvent.setup();

    renderWithProviders(<ExperimentalSettingsScreen />);

    await user.click(await screen.findByTestId("helper-profile"));
    const options = await screen.findAllByRole("option");
    expect(options.map((o) => o.textContent)).toEqual([
      "INTELLIGENT_UI$OPTION_OFF",
      expect.stringMatching(/^small · /),
      expect.stringMatching(/^big · /),
    ]);
    await user.click(options[2]);
    expect(update).toHaveBeenCalledWith({ helper_profile: "big" });

    await user.clear(screen.getByTestId("helper-daily-limit"));
    await user.type(screen.getByTestId("helper-daily-limit"), "0.5");
    await user.tab();
    expect(update).toHaveBeenLastCalledWith({ daily_limit: 0.5 });
    expect(await screen.findByTestId("helper-spend")).toBeInTheDocument();
  });

  it("turns the helper off with the Off option and offers no clear button", async () => {
    turnOn();
    vi.spyOn(intelligentUiService, "getSettings").mockResolvedValue(
      settings({ profile: "small", status: "ready" }),
    );
    const update = vi
      .spyOn(intelligentUiService, "updateSettings")
      .mockResolvedValue(settings());
    const user = userEvent.setup();

    renderWithProviders(<ExperimentalSettingsScreen />);

    const picker = await screen.findByTestId("helper-settings");
    expect(
      within(picker).queryByRole("button", { name: /clear/i }),
    ).not.toBeInTheDocument();
    await user.click(screen.getByTestId("helper-profile"));
    await user.click(
      await screen.findByRole("option", { name: "INTELLIGENT_UI$OPTION_OFF" }),
    );
    expect(update).toHaveBeenCalledWith({ helper_profile: null });
    await waitFor(() =>
      expect(screen.getByTestId("helper-status")).toHaveAttribute(
        "data-status",
        "off",
      ),
    );
  });

  it("says the server needs an update when it lists the switch but not the settings", async () => {
    turnOn();
    const get = vi
      .spyOn(intelligentUiService, "getSettings")
      .mockRejectedValue(new IntelligentUIRequestError(404, "Not Found"));

    renderWithProviders(<ExperimentalSettingsScreen />);

    expect(
      await screen.findByTestId("helper-settings-unsupported"),
    ).toHaveTextContent("INTELLIGENT_UI$SERVER_UNSUPPORTED");
    expect(screen.queryByTestId("helper-profile")).not.toBeInTheDocument();
    expect(get).toHaveBeenCalledTimes(1);
  });

  it("reads no helper settings while the feature is off", async () => {
    turnOn(false);
    const get = vi.spyOn(intelligentUiService, "getSettings");

    renderWithProviders(<ExperimentalSettingsScreen />);

    await screen.findByTestId("experimental-switch-intelligent_ui");
    expect(screen.queryByTestId("helper-settings")).not.toBeInTheDocument();
    expect(get).not.toHaveBeenCalled();
  });

  it("says when the niceties are paused for the day", async () => {
    turnOn();
    vi.spyOn(intelligentUiService, "getSettings").mockResolvedValue(
      settings(
        { profile: "small", model: "deepseek/deepseek-chat", status: "paused" },
        { today_cost: 0.25 },
      ),
    );

    renderWithProviders(<ExperimentalSettingsScreen />);

    expect(await screen.findByTestId("helper-paused")).toBeInTheDocument();
    expect(screen.queryByTestId("helper-failing")).not.toBeInTheDocument();
  });

  it("shows why the helper fails and tests it again", async () => {
    turnOn();
    const failing = settings(
      { profile: "small", model: "deepseek/deepseek-chat", status: "failing" },
      { last_error: "AuthenticationError: 401 invalid key" },
    );
    vi.spyOn(intelligentUiService, "getSettings").mockResolvedValue(failing);
    const test = vi
      .spyOn(intelligentUiService, "testHelper")
      .mockResolvedValue({
        ok: true,
        settings: settings({ profile: "small", status: "ready" }),
      });
    const user = userEvent.setup();

    renderWithProviders(<ExperimentalSettingsScreen />);

    await user.click(await screen.findByTestId("helper-test-again"));

    expect(test).toHaveBeenCalled();
    await waitFor(() =>
      expect(screen.queryByTestId("helper-failing")).not.toBeInTheDocument(),
    );
  });

  it("shows the suggested reply as ghost text that Tab takes into the empty input", async () => {
    turnOn();
    const suggest = readyHelper();
    const onSubmit = vi.fn();
    const user = userEvent.setup();
    const view = (waiting: boolean) => (
      <>
        <SuggestedReplies
          conversationId="c1"
          lastEventId="e1"
          waiting={waiting}
        />
        <CustomChatInput onSubmit={onSubmit} placeholder={PLACEHOLDER} />
      </>
    );

    const { rerender } = renderWithProviders(view(false));
    const input = screen.getByTestId("chat-input");
    expect(suggest).not.toHaveBeenCalled();
    expect(input).toHaveAttribute("data-placeholder", PLACEHOLDER);

    rerender(view(true));
    // Only the first reply shows, then a ⇥ key; the words stay for screen
    // readers (the key stands for "Tab to use" here).
    await waitFor(() =>
      expect(input).toHaveAttribute("data-placeholder", "✦ Ship it"),
    );
    expect(input).toHaveAttribute("data-tab-hint", "⇥");
    expect(input).toHaveAttribute(
      "aria-label",
      "✦ Ship it. INTELLIGENT_UI$TAB_TO_USE",
    );

    input.focus();
    await user.keyboard("{Tab}");
    expect(input.textContent).toBe("Ship it");
    expect(onSubmit).not.toHaveBeenCalled();

    // Typed text is never replaced: Tab only takes the suggestion when empty.
    await user.keyboard(" now");
    await user.keyboard("{Tab}");
    expect(input.textContent).toBe("Ship it now");

    rerender(view(false));
    await waitFor(() =>
      expect(input).toHaveAttribute("data-placeholder", PLACEHOLDER),
    );
    expect(input).not.toHaveAttribute("data-tab-hint");
  });

  it("leaves an input holding other nodes alone on Tab", async () => {
    turnOn();
    readyHelper();
    const user = userEvent.setup();
    renderWithProviders(
      <>
        <SuggestedReplies conversationId="c1" lastEventId="e1" waiting />
        <CustomChatInput onSubmit={vi.fn()} placeholder={PLACEHOLDER} />
      </>,
    );
    const input = screen.getByTestId("chat-input");
    await waitFor(() =>
      expect(input).toHaveAttribute("data-placeholder", "✦ Ship it"),
    );
    // No text, but not empty either: an inline node Tab must not wipe.
    const chip = document.createElement("img");
    input.appendChild(chip);

    input.focus();
    await user.keyboard("{Tab}");

    // Tab moves on instead of writing the suggestion over it (the composer's
    // own blur cleanup may then clear a text-less input, as it always has).
    expect(input.textContent).not.toContain("Ship it");
  });

  it("asks again for a reply after the helper settings change", async () => {
    turnOn();
    const suggest = readyHelper();
    vi.spyOn(intelligentUiService, "updateSettings").mockResolvedValue(
      settings({
        profile: "small",
        model: "deepseek/deepseek-chat",
        status: "ready",
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <>
        <ExperimentalSettingsScreen />
        <SuggestedReplies conversationId="c1" lastEventId="e1" waiting />
        <CustomChatInput onSubmit={vi.fn()} placeholder={PLACEHOLDER} />
      </>,
    );
    await waitFor(() => expect(suggest).toHaveBeenCalledTimes(1));

    const limit = await screen.findByTestId("helper-daily-limit");
    await user.clear(limit);
    await user.type(limit, "0.5");
    await user.tab();

    await waitFor(() => expect(suggest).toHaveBeenCalledTimes(2));
  });

  it("keeps the Plan prompt and tabs past the empty composer with a Helper reply available", async () => {
    useComposerSuggestionStore.getState().setSuggestion("Use ISO format.");
    useConversationStore.getState().setConversationMode("plan");
    const user = userEvent.setup();
    const onSubmit = vi.fn();
    renderWithProviders(<CustomChatInput onSubmit={onSubmit} />);
    const input = screen.getByRole("textbox", {
      name: "COMMON$LET_S_WORK_ON_A_PLAN",
    });

    await user.click(input);
    await user.tab();

    expect(input).toBeEmptyDOMElement();
    expect(screen.getByTestId("chat-plus-button")).toHaveFocus();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it.each(["Intelligent interface", "Helper"])(
    "stops showing and accepting a cached reply when %s is turned off",
    async (setting) => {
      const listFeatures = turnOn();
      readyHelper();
      const user = userEvent.setup();
      const onSubmit = vi.fn();
      renderWithProviders(
        <>
          <SuggestedReplies conversationId="c1" lastEventId="e1" waiting />
          <CustomChatInput onSubmit={onSubmit} placeholder={PLACEHOLDER} />
          <ExperimentalSettingsScreen />
        </>,
      );
      const input = await screen.findByRole("textbox", { name: /Ship it/ });

      if (setting === "Intelligent interface") {
        listFeatures.mockResolvedValue([feature(false)]);
        vi.spyOn(
          experimentalFeaturesService,
          "updateExperimentalFeature",
        ).mockResolvedValue(feature(false));
        await user.click(
          screen.getByTestId("experimental-switch-intelligent_ui"),
        );
      } else {
        vi.spyOn(intelligentUiService, "updateSettings").mockResolvedValue(
          settings(),
        );
        await user.click(await screen.findByTestId("helper-profile"));
        await user.click(
          await screen.findByRole("option", {
            name: "INTELLIGENT_UI$OPTION_OFF",
          }),
        );
      }

      await waitFor(() =>
        expect(input).toHaveAttribute("data-placeholder", PLACEHOLDER),
      );
      await user.click(input);
      await user.tab();
      expect(input).toBeEmptyDOMElement();
      expect(screen.getByTestId("chat-plus-button")).toHaveFocus();
      expect(onSubmit).not.toHaveBeenCalled();
    },
  );

  it("shows the helper's summary on a board card only while the helper is ready", async () => {
    turnOn(false);
    const card = {
      ...member(RETRY, "Retry flaky upload"),
      summary: "PR #12 is green and waits for your review",
    };

    const { unmount } = renderWithProviders(
      <ProjectBoard projectId={PROJECT_ID} conversations={[card]} />,
    );
    await screen.findByText("Retry flaky upload");
    expect(
      screen.queryByTestId("project-card-summary"),
    ).not.toBeInTheDocument();
    unmount();

    // On, but the helper is paused for the day: still hidden.
    vi.restoreAllMocks();
    turnOn();
    const paused = vi
      .spyOn(intelligentUiService, "getSettings")
      .mockResolvedValue(settings({ status: "paused", profile: "small" }));
    const { unmount: unmountPaused } = renderWithProviders(
      <ProjectBoard projectId={PROJECT_ID} conversations={[card]} />,
    );
    await waitFor(() => expect(paused).toHaveBeenCalled());
    await screen.findByText("Retry flaky upload");
    expect(
      screen.queryByTestId("project-card-summary"),
    ).not.toBeInTheDocument();
    unmountPaused();

    vi.restoreAllMocks();
    turnOn();
    vi.spyOn(intelligentUiService, "getSettings").mockResolvedValue(
      settings({ status: "ready", profile: "small" }),
    );
    renderWithProviders(
      <ProjectBoard projectId={PROJECT_ID} conversations={[card]} />,
    );
    expect(await screen.findByTestId("project-card-summary")).toHaveTextContent(
      "PR #12 is green and waits for your review",
    );
  });
});
