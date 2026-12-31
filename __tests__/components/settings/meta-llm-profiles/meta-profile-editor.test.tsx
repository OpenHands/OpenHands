import { describe, expect, it, vi } from "vitest";
import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import { MetaProfileEditor } from "#/components/features/settings/meta-llm-profiles";
import { type MetaProfile } from "#/api/meta-profiles-service/meta-profiles-service.api";
import {
  DEFAULT_ROUTER_PRO_META_PROFILE_DEFAULT,
  DEFAULT_ROUTER_PRO_META_PROFILE_NAME,
} from "#/components/features/settings/meta-llm-profiles/default-meta-profile";
import {
  buildRouterModel,
  collectRequiredRouterModelNames,
  parseModelTableNames,
} from "#/components/features/settings/meta-llm-profiles/router-profiles";

describe("meta-profile-editor", () => {
  const AVAILABLE = ["minimax", "minimax-m3", "gpt", "deepseek"];

  const CONNECTIONS = [
    {
      id: "conn-openhands",
      display_name: "OpenHands",
      provider: "openhands",
      base_url: null,
      created_at: 0,
      updated_at: 0,
      api_key_set: true,
    },
  ];

  const FILLED: MetaProfile = {
    classifier_model: "minimax",
    classes: [],
    prompt_template:
      "Return JSON with the best model.\n{{ model_table }}\nTask:\n{{ instance_text }}",
    model_table: "- GPT-5.4\n- MiniMax-M3",
  };

  describe("MetaProfileEditor", () => {
    it("prefills create mode with the OpenHands Router Pro router", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          providerConnections={CONNECTIONS}
          selectRouterConnectionByDefault
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      expect(screen.getByTestId("meta-profile-name-input")).toHaveValue(
        DEFAULT_ROUTER_PRO_META_PROFILE_NAME,
      );
      expect(screen.getByTestId("meta-profile-classifier-input")).toHaveValue(
        "minimax-m3",
      );
      expect(screen.getByTestId("meta-profile-prompt-template")).toHaveValue(
        DEFAULT_ROUTER_PRO_META_PROFILE_DEFAULT.prompt_template,
      );
      expect(screen.getByTestId("meta-profile-model-table")).toHaveValue(
        DEFAULT_ROUTER_PRO_META_PROFILE_DEFAULT.model_table,
      );
      expect(screen.getByTestId("meta-profile-router-connection")).toHaveValue(
        "OpenHands (openhands)",
      );

      await user.click(screen.getByTestId("meta-profile-save"));

      expect(onSave).toHaveBeenCalledWith(
        DEFAULT_ROUTER_PRO_META_PROFILE_NAME,
        DEFAULT_ROUTER_PRO_META_PROFILE_DEFAULT,
        "conn-openhands",
      );
    });

    it("enables Save in edit mode with a complete config and saves it", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="edit"
          initialName="balanced"
          initialConfig={FILLED}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      const save = screen.getByTestId("meta-profile-save");
      expect(save).toBeEnabled();

      await user.click(save);

      expect(onSave).toHaveBeenCalledWith("balanced", FILLED, null);
    });

    it("disables the name field in edit mode", () => {
      renderWithProviders(
        <MetaProfileEditor
          mode="edit"
          initialName="balanced"
          initialConfig={FILLED}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={vi.fn()}
          onCancel={vi.fn()}
        />,
      );

      expect(screen.getByTestId("meta-profile-name-input")).toBeDisabled();
    });

    it("requires the prompt template to include the instance_text placeholder", () => {
      renderWithProviders(
        <MetaProfileEditor
          mode="edit"
          initialName="balanced"
          initialConfig={{
            ...FILLED,
            prompt_template: "Return JSON with the best model.",
          }}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={vi.fn()}
          onCancel={vi.fn()}
        />,
      );

      expect(screen.getByTestId("meta-profile-save")).toBeDisabled();
    });

    it("rejects a duplicate name in create mode and blocks Save", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          initialConfig={FILLED}
          availableProfiles={AVAILABLE}
          existingNames={["balanced"]}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      await user.clear(screen.getByTestId("meta-profile-name-input"));
      await user.type(
        screen.getByTestId("meta-profile-name-input"),
        "balanced",
      );

      expect(screen.getByTestId("meta-profile-name-taken")).toBeInTheDocument();
      const save = screen.getByTestId("meta-profile-save");
      expect(save).toBeDisabled();

      await user.click(save);
      expect(onSave).not.toHaveBeenCalled();
    });

    it("accepts a unique name in create mode", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          initialConfig={FILLED}
          providerConnections={CONNECTIONS}
          selectRouterConnectionByDefault
          availableProfiles={AVAILABLE}
          existingNames={["balanced"]}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      await user.clear(screen.getByTestId("meta-profile-name-input"));
      await user.type(screen.getByTestId("meta-profile-name-input"), "fast");

      expect(
        screen.queryByTestId("meta-profile-name-taken"),
      ).not.toBeInTheDocument();
      const save = screen.getByTestId("meta-profile-save");
      expect(save).toBeEnabled();

      await user.click(save);
      expect(onSave).toHaveBeenCalledWith("fast", FILLED, "conn-openhands");
    });

    it("shows provider connection controls even before connections exist", () => {
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={vi.fn()}
          onCancel={vi.fn()}
        />,
      );

      expect(
        screen.getByTestId("meta-profile-router-connection"),
      ).toBeInTheDocument();
      expect(
        screen.getByTestId("meta-profile-add-provider-connection"),
      ).toBeInTheDocument();
    });

    it("returns no connection when the picker is set to don't create", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          initialConfig={FILLED}
          providerConnections={CONNECTIONS}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      await user.clear(screen.getByTestId("meta-profile-name-input"));
      await user.type(screen.getByTestId("meta-profile-name-input"), "fast");
      // Without selectRouterConnectionByDefault the picker starts on "don't
      // create", so no provider connection is returned.
      await user.click(screen.getByTestId("meta-profile-save"));

      expect(onSave).toHaveBeenCalledWith("fast", FILLED, null);
    });

    it("keeps an explicit don't create choice over the template's default connection", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          initialConfig={FILLED}
          providerConnections={CONNECTIONS}
          selectRouterConnectionByDefault
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );
      const picker = screen.getByTestId("meta-profile-router-connection");

      await user.click(picker);
      await user.click(
        screen.getByRole("option", {
          name: "SETTINGS$META_PROFILE_ROUTER_CONNECTION_NONE",
        }),
      );

      expect(picker).toHaveValue(
        "SETTINGS$META_PROFILE_ROUTER_CONNECTION_NONE",
      );
      await user.click(screen.getByTestId("meta-profile-save"));
      expect(onSave).toHaveBeenCalledWith(
        DEFAULT_ROUTER_PRO_META_PROFILE_NAME,
        FILLED,
        null,
      );
    });

    it("preselects the first connection when connections load after the editor opens", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      const editor = (providerConnections: typeof CONNECTIONS) => (
        <MetaProfileEditor
          mode="create"
          initialConfig={FILLED}
          providerConnections={providerConnections}
          selectRouterConnectionByDefault
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />
      );
      const { rerender } = renderWithProviders(editor([]));
      const picker = screen.getByTestId("meta-profile-router-connection");
      expect(picker).toHaveValue(
        "SETTINGS$META_PROFILE_ROUTER_CONNECTION_NONE",
      );

      rerender(editor(CONNECTIONS));

      expect(picker).toHaveValue("OpenHands (openhands)");
      await user.click(screen.getByTestId("meta-profile-save"));
      expect(onSave).toHaveBeenCalledWith(
        DEFAULT_ROUTER_PRO_META_PROFILE_NAME,
        FILLED,
        "conn-openhands",
      );
    });

    it("allows the existing name in edit mode (no duplicate warning)", () => {
      renderWithProviders(
        <MetaProfileEditor
          mode="edit"
          initialName="balanced"
          initialConfig={FILLED}
          availableProfiles={AVAILABLE}
          existingNames={["balanced"]}
          isSaving={false}
          onSave={vi.fn()}
          onCancel={vi.fn()}
        />,
      );

      expect(
        screen.queryByTestId("meta-profile-name-taken"),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("meta-profile-save")).toBeEnabled();
    });

    it("keeps a typed classifier that is not a saved profile", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="edit"
          initialName="balanced"
          initialConfig={FILLED}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      const classifier = screen.getByTestId("meta-profile-classifier-input");
      await user.clear(classifier);
      await user.type(classifier, "qa-classifier");
      expect(classifier).toHaveValue("qa-classifier");
      expect(
        screen.queryByRole("option", { name: "qa-classifier" }),
      ).not.toBeInTheDocument();

      await user.click(screen.getByTestId("meta-profile-name-input"));
      expect(classifier).toHaveValue("qa-classifier");

      const save = screen.getByTestId("meta-profile-save");
      expect(save).toBeEnabled();
      await user.click(save);

      expect(onSave).toHaveBeenCalledWith(
        "balanced",
        { ...FILLED, classifier_model: "qa-classifier" },
        null,
      );
    });

    it("selects a saved profile picked from the classifier list", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="edit"
          initialName="balanced"
          initialConfig={FILLED}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      const classifier = screen.getByTestId("meta-profile-classifier-input");
      await user.clear(classifier);
      await user.type(classifier, "deep");
      await user.click(await screen.findByRole("option", { name: "deepseek" }));
      expect(classifier).toHaveValue("deepseek");

      await user.click(screen.getByTestId("meta-profile-save"));
      expect(onSave).toHaveBeenCalledWith(
        "balanced",
        { ...FILLED, classifier_model: "deepseek" },
        null,
      );
    });

    it("calls onCancel when Cancel is clicked", async () => {
      const user = userEvent.setup();
      const onCancel = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={vi.fn()}
          onCancel={onCancel}
        />,
      );

      await user.click(screen.getByTestId("meta-profile-cancel"));
      expect(onCancel).toHaveBeenCalled();
    });

    it("preselects the template classifier when no LLM profiles exist yet", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          providerConnections={CONNECTIONS}
          selectRouterConnectionByDefault
          availableProfiles={[]}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      // The classifier named by the template must be shown even before any LLM
      // profile exists, so it survives into the saved config and gets created.
      expect(screen.getByTestId("meta-profile-classifier-input")).toHaveValue(
        DEFAULT_ROUTER_PRO_META_PROFILE_DEFAULT.classifier_model,
      );
      expect(screen.getByTestId("meta-profile-save")).toBeEnabled();

      await user.click(screen.getByTestId("meta-profile-save"));
      expect(onSave).toHaveBeenCalledWith(
        DEFAULT_ROUTER_PRO_META_PROFILE_NAME,
        expect.objectContaining({
          classifier_model:
            DEFAULT_ROUTER_PRO_META_PROFILE_DEFAULT.classifier_model,
        }),
        "conn-openhands",
      );
    });

    it("keeps a typed custom classifier in create mode and allows saving it", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="create"
          initialConfig={FILLED}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      const input = screen.getByTestId("meta-profile-classifier-input");
      await user.clear(input);
      await user.type(input, "qa-classifier");

      expect(input).toHaveValue("qa-classifier");

      // Click outside to verify value persists on blur
      await user.click(screen.getByTestId("meta-profile-name-input"));
      expect(input).toHaveValue("qa-classifier");

      const save = screen.getByTestId("meta-profile-save");
      expect(save).toBeEnabled();

      await user.click(save);
      expect(onSave).toHaveBeenCalledWith(
        DEFAULT_ROUTER_PRO_META_PROFILE_NAME,
        expect.objectContaining({
          classifier_model: "qa-classifier",
        }),
        null,
      );
    });

    it("keeps a typed custom classifier in edit mode without reverting to previous profile", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="edit"
          initialName="balanced"
          initialConfig={FILLED}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      const input = screen.getByTestId("meta-profile-classifier-input");
      expect(input).toHaveValue("minimax");

      await user.clear(input);
      await user.type(input, "qa-classifier");

      expect(input).toHaveValue("qa-classifier");

      // Click outside to verify value persists on blur and does not snap back
      await user.click(screen.getByTestId("meta-profile-prompt-template"));
      expect(input).toHaveValue("qa-classifier");

      const save = screen.getByTestId("meta-profile-save");
      expect(save).toBeEnabled();

      await user.click(save);
      expect(onSave).toHaveBeenCalledWith(
        "balanced",
        expect.objectContaining({
          classifier_model: "qa-classifier",
        }),
        null,
      );
    });

    it("sets classifier when selecting a listed profile from the dropdown", async () => {
      const user = userEvent.setup();
      const onSave = vi.fn();
      renderWithProviders(
        <MetaProfileEditor
          mode="edit"
          initialName="balanced"
          initialConfig={{
            ...FILLED,
            classifier_model: "",
          }}
          availableProfiles={AVAILABLE}
          isSaving={false}
          onSave={onSave}
          onCancel={vi.fn()}
        />,
      );

      const input = screen.getByTestId("meta-profile-classifier-input");
      await user.click(input);
      await user.click(screen.getByRole("option", { name: "deepseek" }));

      expect(input).toHaveValue("deepseek");

      const save = screen.getByTestId("meta-profile-save");
      expect(save).toBeEnabled();

      await user.click(save);
      expect(onSave).toHaveBeenCalledWith(
        "balanced",
        expect.objectContaining({
          classifier_model: "deepseek",
        }),
        null,
      );
    });
  });
});

describe("router-profiles", () => {
  describe("parseModelTableNames", () => {
    it("extracts the leading token of each list row and ignores descriptions", () => {
      const table = [
        "- GPT-5.4: swe-bench: 75.60%/$0.63; gaia: 82.40%",
        "- MiniMax-M3 efficient fallback",
        "not a list line",
        "- claude-opus-4-8",
      ].join("\n");
      expect(parseModelTableNames(table)).toEqual([
        "GPT-5.4",
        "MiniMax-M3",
        "claude-opus-4-8",
      ]);
    });

    it("de-duplicates while preserving first-seen order", () => {
      expect(parseModelTableNames("- a x\n- b y\n- a z")).toEqual(["a", "b"]);
    });

    it("de-duplicates case-insensitively while preserving the first spelling", () => {
      expect(parseModelTableNames("- MiniMax-M3 x\n- minimax-m3 y")).toEqual([
        "MiniMax-M3",
      ]);
    });

    it("returns an empty list for empty or missing tables", () => {
      expect(parseModelTableNames("")).toEqual([]);
      expect(parseModelTableNames(null)).toEqual([]);
      expect(parseModelTableNames(undefined)).toEqual([]);
    });
  });

  describe("buildRouterModel", () => {
    it("lower-cases the provider and prefixes the model name", () => {
      expect(buildRouterModel("OpenHands", "GPT-5.4")).toBe(
        "openhands/GPT-5.4",
      );
      expect(buildRouterModel("anthropic", "claude-opus-4-8")).toBe(
        "anthropic/claude-opus-4-8",
      );
    });
  });

  describe("collectRequiredRouterModelNames", () => {
    it("combines table names with the classifier, de-duplicated", () => {
      expect(
        collectRequiredRouterModelNames({
          classifier_model: "MiniMax-M3",
          model_table: "- GPT-5.4 stats\n- MiniMax-M3 stats",
        }),
      ).toEqual(["GPT-5.4", "MiniMax-M3"]);
    });

    it("de-duplicates the classifier against table names case-insensitively", () => {
      expect(
        collectRequiredRouterModelNames({
          classifier_model: "minimax-m3",
          model_table: "- MiniMax-M3 stats",
        }),
      ).toEqual(["MiniMax-M3"]);
    });

    it("ignores a blank classifier and empty tables", () => {
      expect(
        collectRequiredRouterModelNames({
          classifier_model: "",
          model_table: null,
        }),
      ).toEqual([]);
    });
  });
});
