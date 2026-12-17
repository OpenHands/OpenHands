import { afterEach, describe, expect, it, vi } from "vitest";
import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import ExperimentalSettingsScreen from "#/routes/experimental-settings";
import { HttpError } from "@openhands/typescript-client";
import { SettingsClient } from "@openhands/typescript-client/clients";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";

const activeBackend = vi.hoisted(() => ({
  id: "local-1",
  kind: "local" as "local" | "cloud",
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: activeBackend,
    orgId: null,
  }),
}));

const reactions = (enabled: boolean) => ({
  key: "conversation_reactions",
  label: "Conversation reactions",
  description: "The agent can put an emoji reaction on your messages.",
  enabled,
});

describe("Features settings", () => {
  afterEach(() => {
    activeBackend.kind = "local";
    vi.restoreAllMocks();
  });

  it("lists the server's experimental features and turns one on", async () => {
    const anotherFeature = {
      key: "future_experiment",
      label: "A server-defined experiment",
      description: "A feature Canvas does not know about.",
      enabled: true,
    };
    // The server's list before and after the switch (read again to reconcile).
    const list = vi
      .spyOn(experimentalFeaturesService, "listExperimentalFeatures")
      .mockResolvedValueOnce([reactions(false), anotherFeature])
      .mockResolvedValue([reactions(true), anotherFeature]);
    const update = vi
      .spyOn(experimentalFeaturesService, "updateExperimentalFeature")
      .mockResolvedValue(reactions(true));
    const user = userEvent.setup();

    renderWithProviders(<ExperimentalSettingsScreen />);

    const toggle = await screen.findByTestId(
      "experimental-switch-conversation_reactions",
    );
    expect(screen.getByText("Conversation reactions")).toBeInTheDocument();
    expect(
      screen.getByText("The agent can put an emoji reaction on your messages."),
    ).toBeInTheDocument();
    expect(toggle).not.toBeChecked();
    expect(
      screen.getByRole("checkbox", { name: anotherFeature.label }),
    ).toBeChecked();
    expect(screen.getByTestId("experimental-notice")).toHaveTextContent(
      "SETTINGS$EXPERIMENTAL_NOTICE",
    );

    await user.click(toggle);

    expect(update).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: expect.objectContaining({ id: "local-1" }),
        key: "conversation_reactions",
        enabled: true,
      }),
      expect.anything(),
    );
    await waitFor(() => expect(toggle).toBeChecked());
    expect(
      screen.getByRole("checkbox", { name: anotherFeature.label }),
    ).toBeChecked();

    list.mockResolvedValue([
      reactions(true),
      { ...anotherFeature, enabled: false },
    ]);
    update.mockResolvedValue({ ...anotherFeature, enabled: false });
    await user.click(
      screen.getByRole("checkbox", { name: anotherFeature.label }),
    );

    await waitFor(() =>
      expect(
        screen.getByRole("checkbox", { name: anotherFeature.label }),
      ).not.toBeChecked(),
    );
    expect(toggle).toBeChecked();
    expect(update).toHaveBeenLastCalledWith(
      expect.objectContaining({ key: anotherFeature.key, enabled: false }),
      expect.anything(),
    );
  });

  it("shows no Cloud features without contacting the local settings API", async () => {
    activeBackend.kind = "cloud";
    const list = vi.spyOn(SettingsClient.prototype, "listExperimentalFeatures");

    renderWithProviders(<ExperimentalSettingsScreen />);

    expect(
      await screen.findByText("SETTINGS$EXPERIMENTAL_EMPTY"),
    ).toBeInTheDocument();
    expect(list).not.toHaveBeenCalled();
  });

  it("says so when the server has no experimental features", async () => {
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockResolvedValue([]);

    renderWithProviders(<ExperimentalSettingsScreen />);

    expect(
      await screen.findByText("SETTINGS$EXPERIMENTAL_EMPTY"),
    ).toBeInTheDocument();
  });

  it("treats an agent server without experimental features as having none", async () => {
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockRejectedValue(new HttpError(404, "Not Found"));

    renderWithProviders(<ExperimentalSettingsScreen />);

    expect(
      await screen.findByText("SETTINGS$EXPERIMENTAL_EMPTY"),
    ).toBeInTheDocument();
  });

  it("shows an error, not an empty list, when the server fails", async () => {
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockRejectedValue(new HttpError(500, "Internal Server Error"));

    renderWithProviders(<ExperimentalSettingsScreen />);

    expect(
      await screen.findByText("SETTINGS$EXPERIMENTAL_LOAD_FAILED", undefined, {
        timeout: 10000,
      }),
    ).toBeInTheDocument();
  });

  describe("Projects", () => {
    const feature = (key: string, enabled: boolean) => ({
      key,
      label: key,
      description: `About ${key}.`,
      enabled,
    });

    /** A server that keeps its switches, so each read shows the writes. */
    const fakeServer = (initial: ReturnType<typeof feature>[]) => {
      let features = initial;
      vi.spyOn(
        experimentalFeaturesService,
        "listExperimentalFeatures",
      ).mockImplementation(async () => features);
      return vi
        .spyOn(experimentalFeaturesService, "updateExperimentalFeature")
        .mockImplementation(async ({ key, enabled }) => {
          features = features.map((f) =>
            f.key === key ? { ...f, enabled } : f,
          );
          return features.find((f) => f.key === key)!;
        });
    };

    it("turns on the related features the server lists when Projects is turned on", async () => {
      // Mentions graduated: leave an older server's legacy switch alone.
      const update = fakeServer([
        feature("conversation_mentions", false),
        feature("conversation_reactions", false),
        feature("ask_user", true),
        feature("message_edits", false),
        feature("factories", false),
        feature("projects", false),
      ]);
      const user = userEvent.setup();
      renderWithProviders(<ExperimentalSettingsScreen />);

      await user.click(
        await screen.findByTestId("experimental-switch-projects"),
      );

      await waitFor(() => {
        for (const key of [
          "projects",
          "conversation_reactions",
          "message_edits",
        ]) {
          expect(
            screen.getByTestId(`experimental-switch-${key}`),
          ).toBeChecked();
        }
      });
      expect(screen.getByTestId("experimental-switch-ask_user")).toBeChecked();
      expect(
        screen.getByTestId("experimental-switch-conversation_mentions"),
      ).not.toBeChecked();
      expect(
        screen.getByTestId("experimental-switch-factories"),
      ).not.toBeChecked();
      expect(update.mock.calls.map(([change]) => change.key).sort()).toEqual([
        "conversation_reactions",
        "message_edits",
        "projects",
      ]);
      expect(update.mock.calls.every(([change]) => change.enabled)).toBe(true);
    });

    it("leaves the related features alone when Projects is turned off", async () => {
      const update = fakeServer([
        feature("conversation_reactions", true),
        feature("message_edits", true),
        feature("projects", true),
      ]);
      const user = userEvent.setup();
      renderWithProviders(<ExperimentalSettingsScreen />);

      await user.click(
        await screen.findByTestId("experimental-switch-projects"),
      );

      await waitFor(() =>
        expect(
          screen.getByTestId("experimental-switch-projects"),
        ).not.toBeChecked(),
      );
      expect(update).toHaveBeenCalledTimes(1);
      expect(
        screen.getByTestId("experimental-switch-conversation_reactions"),
      ).toBeChecked();
      expect(
        screen.getByTestId("experimental-switch-message_edits"),
      ).toBeChecked();
    });
  });
});
