import { useState } from "react";
import { useTranslation } from "react-i18next";
import {
  INTEGRATION_CATALOG as MCP_MARKETPLACE,
  type IntegrationCatalogEntry,
} from "@openhands/extensions/integrations";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsInput } from "#/components/features/settings/settings-input";
import { SettingsSwitch } from "#/components/features/settings/settings-switch";
import {
  CustomServerEditor,
  InstallServerModal,
  MarketplaceSection,
  McpServerHealthSection,
} from "#/components/features/mcp-page";
import type { ProfileScopeMode } from "#/constants/profile-scope";
import { useUpdateMcpServer } from "#/hooks/mutation/use-update-mcp-server";
import { I18nKey } from "#/i18n/declaration";
import type { MCPServerConfig } from "#/types/mcp-server";
import { Typography } from "#/ui/typography";
import {
  findCatalogEntryForServer,
  getMcpMarketplaceCatalog,
} from "#/utils/mcp-marketplace-utils";
import { AffectedAgentsNote } from "./affected-agents-note";
import { AgentChoiceCards } from "./agent-choice-cards";
import { AgentItemList, type AgentListItem } from "./agent-item-list";
import { AgentItemPopup } from "./agent-item-popup";

const NEW_SERVER: MCPServerConfig = { id: "", type: "sse" };

interface AgentMcpSectionProps {
  /** Everything this agent can pick, stored names of removed servers included. */
  items: AgentListItem[];
  /** The servers whose configuration this user can open. */
  servers: MCPServerConfig[];
  mode: ProfileScopeMode;
  selected: string[];
  danglingRefs: string[];
  /** `default` shares the MCP page's switches. */
  isSharedDefault: boolean;
  isDisabled: boolean;
  onModeChange: (mode: ProfileScopeMode) => void;
  onToggle: (name: string, checked: boolean) => void;
  onServerEnabled: (name: string) => void;
  onServerDeleted: (name: string) => void;
  onServerRenamed: (from: string, to: string) => void;
}

/** The MCP servers one agent may use, and the popups that manage them. */
export function AgentMcpSection({
  items,
  servers,
  mode,
  selected,
  danglingRefs,
  isSharedDefault,
  isDisabled,
  onModeChange,
  onToggle,
  onServerEnabled,
  onServerDeleted,
  onServerRenamed,
}: AgentMcpSectionProps) {
  const { t } = useTranslation("openhands");
  const { mutate: updateServer } = useUpdateMcpServer();
  const [editorId, setEditorId] = useState<string | null>(null);
  const [isLibraryOpen, setIsLibraryOpen] = useState(false);
  const [libraryQuery, setLibraryQuery] = useState("");
  const [installEntry, setInstallEntry] =
    useState<IntegrationCatalogEntry | null>(null);
  // Read live, so the popup's form saves the switch above it as it is now.
  const editedServer =
    editorId === NEW_SERVER.id
      ? NEW_SERVER
      : servers.find(({ id }) => id === editorId);
  const isEditing = !!editedServer?.id;

  return (
    <div data-testid="agent-mcp-setup" className="flex flex-col gap-4">
      {isSharedDefault ? (
        <Typography.Text
          testId="agent-settings-mcp-default-note"
          size="sm"
          className="text-tertiary-alt"
        >
          {t(I18nKey.SETTINGS$AGENT_PROFILE_DEFAULT_MCP_NOTE)}
        </Typography.Text>
      ) : null}
      <AgentChoiceCards
        testId="agent-settings-mcp-mode"
        label={t(I18nKey.SETTINGS$AGENT_PROFILE_MCP)}
        value={mode}
        isDisabled={isDisabled}
        onChange={onModeChange}
        choices={[
          {
            value: "standard",
            label: t(I18nKey.SETTINGS$AGENT_PROFILE_MCP_ALL),
            description: t(I18nKey.SETTINGS$AGENT_PROFILE_MCP_ALL_HINT),
          },
          {
            value: "custom",
            label: t(I18nKey.SETTINGS$AGENT_PROFILE_MCP_CHOOSE),
            description: t(I18nKey.SETTINGS$AGENT_PROFILE_MCP_CHOOSE_HINT),
          },
        ]}
      />
      {danglingRefs.length > 0 ? (
        <Typography.Text
          testId="agent-settings-mcp-dangling"
          size="sm"
          className="text-feedback-error"
        >
          {t(I18nKey.SETTINGS$AGENT_PROFILE_MCP_DANGLING, {
            names: danglingRefs.join(", "),
          })}
        </Typography.Text>
      ) : null}
      {items.length > 0 ? (
        <AgentItemList
          testId="agent-settings-mcp"
          searchLabel={t(I18nKey.MCP$SEARCH_PLACEHOLDER)}
          items={items}
          selected={selected}
          isDisabled={isDisabled}
          onToggle={onToggle}
          onEdit={(name) =>
            servers.some(({ id }) => id === name)
              ? () => setEditorId(name)
              : undefined
          }
        />
      ) : (
        <Typography.Text size="sm" className="text-tertiary-alt">
          {t(I18nKey.SETTINGS$AGENT_PROFILE_MCP_NONE)}
        </Typography.Text>
      )}
      <div className="flex flex-wrap gap-2">
        <BrandButton
          type="button"
          variant="secondary"
          testId="agent-mcp-browse"
          onClick={() => setIsLibraryOpen(true)}
        >
          {t(I18nKey.SETTINGS$AGENT_EDITOR_BROWSE_SERVERS)}
        </BrandButton>
        <BrandButton
          type="button"
          variant="secondary"
          testId="agent-mcp-add-custom"
          onClick={() => setEditorId(NEW_SERVER.id)}
        >
          {t(I18nKey.MCP$ADD_CUSTOM)}
        </BrandButton>
      </div>

      {isLibraryOpen && !installEntry ? (
        <AgentItemPopup
          testId="agent-mcp-library"
          width="xl"
          title={t(I18nKey.SETTINGS$AGENT_EDITOR_BROWSE_SERVERS)}
          onClose={() => setIsLibraryOpen(false)}
          footer={
            <BrandButton
              type="button"
              variant="secondary"
              testId="agent-mcp-library-close"
              onClick={() => setIsLibraryOpen(false)}
            >
              {t(I18nKey.BUTTON$CLOSE)}
            </BrandButton>
          }
        >
          <div className="flex flex-col gap-4">
            <SettingsInput
              testId="agent-mcp-library-search"
              label=""
              ariaLabel={t(I18nKey.MCP$SEARCH_PLACEHOLDER)}
              type="search"
              className="w-full"
              value={libraryQuery}
              placeholder={t(I18nKey.MCP$SEARCH_PLACEHOLDER)}
              onChange={setLibraryQuery}
            />
            <MarketplaceSection
              query={libraryQuery}
              onSelect={setInstallEntry}
              onAdd={setInstallEntry}
            />
          </div>
        </AgentItemPopup>
      ) : null}
      {installEntry ? (
        <InstallServerModal
          entry={installEntry}
          existingServers={servers}
          mcpOnly
          onSuccess={() => setIsLibraryOpen(false)}
          onClose={() => setInstallEntry(null)}
        />
      ) : null}
      {editedServer ? (
        <CustomServerEditor
          server={editedServer}
          existingServers={servers}
          onClose={() => setEditorId(null)}
          onDeleted={onServerDeleted}
          onSaved={({ name }) => {
            if (isEditing && name && name !== editedServer.id)
              onServerRenamed(editedServer.id, name);
          }}
          deleteDetails={
            isEditing ? (
              <AffectedAgentsNote kind="mcp" name={editedServer.id} />
            ) : null
          }
        >
          <div className="mb-5 flex flex-col gap-4">
            <p className="text-sm text-tertiary-light">
              {t(I18nKey.SETTINGS$AGENT_EDITOR_SHARED_ITEM_NOTE)}
            </p>
            {isEditing ? (
              <div className="flex flex-col gap-3 rounded-lg border border-border p-3">
                <SettingsSwitch
                  testId="agent-mcp-server-enabled"
                  togglePosition="right"
                  isToggled={editedServer.enabled !== false}
                  onToggle={(enabled) =>
                    updateServer(
                      {
                        serverId: editedServer.id,
                        server: { ...editedServer, enabled },
                      },
                      {
                        onSuccess: () => {
                          if (enabled && mode === "custom")
                            onServerEnabled(editedServer.id);
                        },
                      },
                    )
                  }
                >
                  {t(I18nKey.SETTINGS$AGENT_EDITOR_SERVER_ENABLED)}
                </SettingsSwitch>
                <McpServerHealthSection
                  server={editedServer}
                  catalog={findCatalogEntryForServer(
                    editedServer,
                    getMcpMarketplaceCatalog(MCP_MARKETPLACE),
                  )}
                />
              </div>
            ) : null}
          </div>
        </CustomServerEditor>
      ) : null}
    </div>
  );
}
