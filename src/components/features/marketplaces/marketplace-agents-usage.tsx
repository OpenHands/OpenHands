import { useState } from "react";
import { useQueries, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import AgentProfilesService, {
  WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME,
} from "#/api/agent-profiles-service/agent-profiles-service.api";
import { CustomServerEditor } from "#/components/features/mcp-page";
import { BrandButton } from "#/components/features/settings/brand-button";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useSettings } from "#/hooks/query/use-settings";
import { useSkillCatalog } from "#/hooks/query/use-skill-catalog";
import {
  AGENT_PROFILES_QUERY_KEYS,
  CONFIG_CACHE_OPTIONS,
  MARKETPLACES_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";
import { I18nKey } from "#/i18n/declaration";
import type { MarketplaceCardEntry } from "#/types/marketplaces";
import type { MCPServerConfig } from "#/types/mcp-server";
import {
  buildSkillEnablementFilter,
  profileSkillEnablement,
  publicSkillTest,
} from "#/utils/skill-enablement";
import { LoadError } from "./catalog-errors";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useDeleteMcpServer } from "#/hooks/mutation/use-delete-mcp-server";
import { displayApiErrorToast } from "#/utils/custom-toast-handlers";
import { Trash2 } from "lucide-react";

function ProfileChips({ names }: { names: string[] }) {
  const { t } = useTranslation("openhands");
  if (!names.length)
    return (
      <span className="text-tertiary-light">
        {t(I18nKey.MARKETPLACES$NO_AGENTS)}
      </span>
    );
  return (
    <ul className="flex flex-col items-start gap-1.5">
      {names.map((name) => (
        <li
          key={name}
          className="max-w-full rounded-full border border-border-subtle bg-surface-raised px-2 py-1 break-all text-foreground"
        >
          {name}
        </li>
      ))}
    </ul>
  );
}

interface McpUsageProps {
  servers: MCPServerConfig[];
  matches: MCPServerConfig[];
  canEdit: boolean;
}

export function McpUsage({ servers, matches, canEdit }: McpUsageProps) {
  const { t } = useTranslation("openhands");
  const { backend, orgId } = useActiveBackend();
  const client = useQueryClient();
  const settings = useSettings();
  const available = useAgentProfileAvailability();
  const profiles = useAgentProfiles({
    enabled: available && matches.length > 0,
  });
  const remove = useDeleteMcpServer();
  const [removing, setRemoving] = useState<MCPServerConfig | null>(null);
  const refresh = () =>
    client.invalidateQueries({
      queryKey: MARKETPLACES_QUERY_KEYS.catalog(backend.id, orgId),
    });
  const [editing, setEditing] = useState<MCPServerConfig | null>(null);
  if (settings.isError)
    return (
      <LoadError
        error={settings.error}
        onRetry={() => settings.refetch()}
        testId="mcp-settings-error"
      />
    );
  if (settings.isLoading)
    return <p className="p-4">{t(I18nKey.HOME$LOADING)}</p>;
  if (!matches.length)
    return (
      <p className="p-4 text-tertiary-light">
        {t(I18nKey.MCP$INSTALLED_EMPTY_TITLE)}
      </p>
    );

  function namesFor(server: MCPServerConfig) {
    return (profiles.data?.profiles ?? [])
      .filter((profile) => {
        // The local OpenHands default shares the global MCP switches.
        if (
          backend.kind === "local" &&
          profile.agent_kind === "openhands" &&
          profile.name === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME
        )
          return server.enabled !== false;
        return (
          profile.mcp_server_refs == null ||
          profile.mcp_server_refs.includes(server.id)
        );
      })
      .map((profile) => profile.name);
  }

  return (
    <>
      <table className="w-full text-left">
        <caption className="p-4 text-left text-sm font-semibold text-foreground">
          {t(I18nKey.MCP$INSTALLED_TITLE)} ({matches.length})
        </caption>
        <thead className="bg-surface-raised text-tertiary-light">
          <tr>
            <th scope="col" className="px-4 py-2 font-medium">
              {t(I18nKey.SETTINGS$MCP_SERVER_NAME)}
            </th>
            {available && (
              <th scope="col" className="px-4 py-2 font-medium">
                {t(I18nKey.MARKETPLACES$AGENT_PROFILES)}
              </th>
            )}
            {canEdit && (
              <th scope="col" className="px-4 py-2 text-right font-medium">
                {t(I18nKey.SETTINGS$ACTIONS)}
              </th>
            )}
          </tr>
        </thead>
        <tbody className="divide-y divide-border-subtle">
          {matches.map((server) => (
            <tr key={server.id} className="align-top">
              <th
                scope="row"
                className="min-w-28 px-4 py-3 font-mono font-medium break-all text-foreground"
              >
                {server.id}
              </th>
              {available && (
                <td className="min-w-32 px-4 py-3">
                  {profiles.isError ? (
                    t(I18nKey.SETTINGS$PROFILES_LOAD_ERROR)
                  ) : profiles.isPending ? (
                    t(I18nKey.HOME$LOADING)
                  ) : (
                    <ProfileChips names={namesFor(server)} />
                  )}
                </td>
              )}
              {canEdit && (
                <td className="px-4 py-3">
                  <div className="flex justify-end gap-2 whitespace-nowrap">
                    <BrandButton
                      type="button"
                      variant="secondary"
                      onClick={() => setEditing(server)}
                    >
                      {t(I18nKey.BUTTON$EDIT)}
                    </BrandButton>
                    <BrandButton
                      type="button"
                      variant="secondary"
                      startContent={<Trash2 className="size-4" aria-hidden />}
                      onClick={() => setRemoving(server)}
                    >
                      {t(I18nKey.SETTINGS$PLUGINS_UNINSTALL)}
                    </BrandButton>
                  </div>
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
      {canEdit && removing && (
        <ConfirmationModal
          text={t(I18nKey.SETTINGS$APPS_UNINSTALL_CONFIRM, {
            name: removing.id,
          })}
          confirmText={t(I18nKey.SETTINGS$PLUGINS_UNINSTALL)}
          isDestructive
          isConfirming={remove.isPending}
          onCancel={() => setRemoving(null)}
          onConfirm={() =>
            remove.mutate(removing, {
              onSuccess: () => {
                setRemoving(null);
                void refresh();
              },
              onError: (error) =>
                displayApiErrorToast(error, t(I18nKey.ERROR$GENERIC)),
            })
          }
        >
          {available && (
            <div className="max-h-56 overflow-y-auto text-sm">
              <p className="mb-2 font-medium">
                {t(I18nKey.MARKETPLACES$AGENT_PROFILES)}
              </p>
              {profiles.isError ? (
                t(I18nKey.SETTINGS$PROFILES_LOAD_ERROR)
              ) : profiles.isPending ? (
                t(I18nKey.HOME$LOADING)
              ) : (
                <ProfileChips names={namesFor(removing)} />
              )}
            </div>
          )}
        </ConfirmationModal>
      )}
      {canEdit && editing && (
        <CustomServerEditor
          server={editing}
          existingServers={servers}
          onClose={() => {
            setEditing(null);
            void refresh();
          }}
        />
      )}
    </>
  );
}

export function SkillUsage({ entry }: { entry: MarketplaceCardEntry }) {
  const { t } = useTranslation("openhands");
  const { backend, orgId } = useActiveBackend();
  const catalog = useSkillCatalog();
  const installed =
    entry.installed !== false &&
    catalog.data?.some((skill) => skill.name === entry.name);
  const profiles = useAgentProfiles({ enabled: !!installed });
  // Profile summaries include MCP keys, but skill allow/deny lists live on the full profile.
  const details = useQueries({
    queries: (installed ? (profiles.data?.profiles ?? []) : [])
      .filter((profile) => profile.agent_kind === "openhands")
      .map(({ name }) => ({
        queryKey: AGENT_PROFILES_QUERY_KEYS.detail(backend.id, orgId, name),
        queryFn: () => AgentProfilesService.getProfile(name),
        ...CONFIG_CACHE_OPTIONS,
        meta: { disableToast: true },
      })),
  });
  const failed = catalog.isError
    ? catalog
    : installed && profiles.isError
      ? profiles
      : details.find((query) => query.isError);
  if (failed)
    return (
      <LoadError
        error={failed.error}
        onRetry={() => failed.refetch()}
        testId="skill-usage-error"
      />
    );
  if (
    catalog.isPending ||
    (installed &&
      (profiles.isPending || details.some((query) => query.isPending)))
  )
    return <p className="p-4">{t(I18nKey.HOME$LOADING)}</p>;
  if (!installed)
    return (
      <p className="p-4">{t(I18nKey.MARKETPLACES$STATUS_NOT_INSTALLED)}</p>
    );
  const isPublic = publicSkillTest(catalog.data);
  const publicNames = catalog.data
    ?.filter((skill) => skill.origin === "public")
    .map((skill) => skill.name);
  const names = details.flatMap(({ data }) => {
    const profile = data?.profile;
    return profile?.agent_kind === "openhands" &&
      buildSkillEnablementFilter(
        profileSkillEnablement(profile, publicNames),
        isPublic,
      )(entry.name)
      ? [profile.name]
      : [];
  });
  return (
    <div className="space-y-3 p-4">
      <h2 className="text-sm font-semibold text-foreground">
        {t(I18nKey.MARKETPLACES$AGENT_PROFILES)}
      </h2>
      <ProfileChips names={names} />
    </div>
  );
}
