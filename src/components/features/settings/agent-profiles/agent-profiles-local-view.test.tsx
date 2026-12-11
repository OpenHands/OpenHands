import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import { I18nKey } from "#/i18n/declaration";
import { AgentProfilesLocalView } from "./agent-profiles-local-view";

const mocks = vi.hoisted(() => ({
  saveProfile: vi.fn(),
  renameProfile: vi.fn(),
}));

vi.mock("#/hooks/mutation/use-save-agent-profile", () => ({
  useSaveAgentProfile: () => ({ mutateAsync: mocks.saveProfile }),
}));

vi.mock("#/hooks/mutation/use-rename-agent-profile", () => ({
  useRenameAgentProfile: () => ({ mutateAsync: mocks.renameProfile }),
}));

vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => ({ data: { profiles: [] } }),
}));

vi.mock("#/hooks/query/use-llm-profiles", () => ({
  useLlmProfiles: () => ({
    data: {
      profiles: [{ name: "quality", model: "gpt-test" }],
      active_profile: "quality",
    },
    isLoading: false,
  }),
}));

vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => ({
    data: {
      // No schema keeps the editor on its basic view; the selects under
      // test render regardless of schema.
      agent_settings_schema: null,
    },
    isLoading: false,
  }),
}));

vi.mock("#/hooks/query/use-tool-catalog", () => ({
  useToolCatalog: () => ({
    data: [
      {
        name: "bash",
        user_selectable: true,
        usable: true,
        in_default_set: true,
        description: "Run commands",
      },
    ],
    isError: false,
    refetch: vi.fn(),
  }),
}));

vi.mock("#/hooks/query/use-meta-profiles", () => ({
  useMetaProfiles: () => ({
    data: {
      meta_profiles: [{ name: "QA_router", revision: 1 } as never],
    },
  }),
}));

vi.mock("#/hooks/query/use-skill-catalog", () => ({
  useSkillCatalog: () => ({ data: [] }),
}));

vi.mock("#/hooks/query/use-get-secrets", () => ({
  useSearchSecrets: () => ({ data: [] }),
}));

vi.mock("#/hooks/query/use-acp-model-discovery", () => ({
  useAcpModelDiscovery: () => ({
    discovery: null,
    models: [],
    source: null,
    defaultModelId: null,
    defaultEffort: null,
    effortsFor: () => [],
    isDiscovering: false,
  }),
}));

vi.mock("#/hooks/use-migrate-default-agent-profile", () => ({
  ensureDefaultAgentProfileMigrated: () => Promise.resolve(true),
}));

vi.mock("react-router", async () => {
  const actual =
    await vi.importActual<typeof import("react-router")>("react-router");
  return { ...actual, useNavigate: () => vi.fn() };
});

vi.mock("react-i18next", async (importOriginal) => ({
  ...(await importOriginal<typeof import("react-i18next")>()),
  useTranslation: () => ({
    t: (key: string, args?: { name?: string }) =>
      args?.name ? `${key}:${args.name}` : key,
  }),
}));

async function openNewProfileEditor() {
  renderWithProviders(<AgentProfilesLocalView />);

  fireEvent.click(await screen.findByTestId("add-agent-profile"));

  // The editor's selects render once the agent settings form has its data.
  await screen.findByTestId("agent-settings-router-select");
  await screen.findByTestId("agent-settings-tools-mode");
}

describe("AgentProfilesLocalView profile selects", () => {
  it("offers no Clear selection button on selects that have an Off or fixed value", async () => {
    await openNewProfileEditor();

    expect(
      screen.getByTestId("agent-profile-llm-selector"),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: I18nKey.COMMON$CLEAR_SELECTION }),
    ).not.toBeInTheDocument();
    // Guard against the assertion above passing only because the editor
    // failed to render: the selects under test are still on screen.
    expect(screen.getByTestId("agent-settings-router-select")).toBeVisible();
    expect(screen.getByTestId("agent-settings-tools-mode")).toBeVisible();
    expect(
      screen.getByRole("combobox", { name: I18nKey.SETTINGS$NAV_META_LLM }),
    ).toBeInTheDocument();
  });

  it("saves the router and LLM profile the user selected", async () => {
    await openNewProfileEditor();

    fireEvent.click(screen.getByTestId("agent-settings-router-select"));
    fireEvent.click(await screen.findByRole("option", { name: "QA_router" }));
    fireEvent.click(screen.getByTestId("agent-profile-llm-selector"));
    fireEvent.click(
      await screen.findByRole("option", { name: "quality (gpt-test)" }),
    );
    fireEvent.change(screen.getByTestId("agent-profile-name-input"), {
      target: { value: "QA_oh" },
    });

    const saveButton = screen.getByTestId("save-agent-profile-btn");
    await waitFor(() => expect(saveButton).toBeEnabled());
    fireEvent.click(saveButton);

    await waitFor(() => expect(mocks.saveProfile).toHaveBeenCalledTimes(1));
    expect(mocks.saveProfile).toHaveBeenCalledWith({
      name: "QA_oh",
      profile: expect.objectContaining({
        agent_kind: "openhands",
        llm_profile_ref: "quality",
        enable_classify_and_switch_llm_tool: true,
        meta_profile_ref: "QA_router",
      }),
    });
  });
});
