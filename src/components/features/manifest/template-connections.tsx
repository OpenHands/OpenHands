import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry as MarketplaceEntry } from "@openhands/extensions/integrations";
import { Check, Plug } from "lucide-react";
import { SectionCard } from "#/components/features/automations/detail/section-card";
import { McpLogoBadge } from "#/components/features/mcp-logo-badge";
import { InstallServerModal } from "#/components/features/mcp-page/install-server-modal";
import { NavigationLink } from "#/components/shared/navigation-link";
import {
  useSetupPrerequisites,
  type SetupPrerequisitesResult,
} from "#/hooks/query/use-manifest-prerequisites";
import { I18nKey } from "#/i18n/declaration";
import { SETUP_REGISTRY } from "#/manifests/manifest-sources";
import type { SetupEntry } from "#/manifests/types";
import { BUILT_IN_INTEGRATION_NAMES } from "#/utils/automation-catalog";
import { isMcpInstallableEntry } from "#/utils/mcp-marketplace-utils";

/** Where the user goes to connect an integration. */
const INTEGRATIONS_PATH = "/agents";

const connectButtonClassName =
  "inline-flex h-7 items-center rounded-md bg-surface-raised px-2.5 text-xs text-content hover:bg-interactive-hover";

/**
 * The integrations a template's manifest names, each connected in place: the
 * install modal sets up an MCP server, or offers the cloud instance's native
 * integration when that is the only option. Anything neither covers (an
 * externally configured integration) links to the MCP page.
 */
export function TemplateConnections({
  prerequisites,
}: {
  prerequisites: SetupPrerequisitesResult;
}) {
  const { t } = useTranslation("openhands");
  const { integrations, installedServers, isBlocked } = prerequisites;
  const [installing, setInstalling] = useState<MarketplaceEntry | null>(null);
  if (integrations.length === 0) return null;

  return (
    <SectionCard
      testId="setup-prerequisites"
      icon={<Plug className="size-4" aria-hidden />}
      title={t(I18nKey.TEMPLATE_SETUP$CONNECTIONS)}
    >
      <div className="flex flex-col divide-y divide-border">
        {integrations.map(
          ({
            id,
            requirement,
            entry,
            isConnected,
            isTokenSecretUnknown,
            hasNativeOption,
            derivedFromField,
            tokenSecret,
            tokenSecretDefault,
          }) => {
            const name = entry?.name ?? BUILT_IN_INTEGRATION_NAMES[id] ?? id;
            const manifestNamesDefaultSecret =
              tokenSecret &&
              tokenSecret === tokenSecretDefault &&
              !derivedFromField &&
              requirement.message.match(/\w+/g)?.includes(tokenSecret);
            return (
              <div
                key={id}
                data-testid={`setup-prerequisite-${id}`}
                data-connected={isConnected}
                className="flex flex-wrap items-center gap-3 py-3 first:pt-0 last:pb-0"
              >
                <McpLogoBadge entry={entry} size="base" />
                <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                  <span className="flex items-center gap-2 text-sm text-content">
                    {isConnected || isTokenSecretUnknown
                      ? name
                      : t(I18nKey.TEMPLATE_SETUP$INTEGRATION_NOT_CONNECTED, {
                          name,
                        })}
                    {requirement.required === false ? (
                      <span className="text-xs text-muted">
                        {t(I18nKey.COMMON$OPTIONAL)}
                      </span>
                    ) : null}
                  </span>
                  {derivedFromField ? (
                    // The manifest does not name this one, so say why it is here.
                    <span
                      data-testid={`setup-prerequisite-reason-${id}`}
                      className="text-xs text-muted"
                    >
                      {t(I18nKey.TEMPLATE_SETUP$DERIVED_CONNECTION, {
                        field: derivedFromField,
                        name,
                      })}
                    </span>
                  ) : (
                    <span className="text-xs text-muted">
                      {requirement.message}
                    </span>
                  )}
                  {tokenSecret && !manifestNamesDefaultSecret ? (
                    <span className="text-xs text-muted">
                      {t(I18nKey.TEMPLATE_SETUP$TOKEN_SECRET, {
                        secret: tokenSecret,
                      })}
                    </span>
                  ) : null}
                </div>
                {isTokenSecretUnknown ? (
                  <span role="status" className="text-xs text-muted">
                    {t(I18nKey.COMMON$FAILED_TO_LOAD)}
                  </span>
                ) : isConnected ? (
                  <span className="inline-flex items-center gap-1 text-xs text-muted">
                    <Check className="size-3.5" aria-hidden />
                    {t(I18nKey.RECOMMENDED_AUTOMATIONS$CONNECTED)}
                  </span>
                ) : entry &&
                  (hasNativeOption || isMcpInstallableEntry(entry)) ? (
                  <button
                    type="button"
                    data-testid={`setup-prerequisite-connect-${id}`}
                    onClick={() => setInstalling(entry)}
                    className={connectButtonClassName}
                  >
                    {t(I18nKey.TEMPLATE_SETUP$CONNECT)}
                  </button>
                ) : (
                  <NavigationLink
                    to={INTEGRATIONS_PATH}
                    className={connectButtonClassName}
                  >
                    {t(I18nKey.TEMPLATE_SETUP$CONNECT)}
                  </NavigationLink>
                )}
              </div>
            );
          },
        )}
      </div>
      {isBlocked ? (
        <p
          data-testid="template-setup-blocked-hint"
          className="pt-3 text-xs text-muted"
        >
          {t(I18nKey.TEMPLATE_SETUP$BLOCKED_HINT)}
        </p>
      ) : null}
      {installing ? (
        <InstallServerModal
          key={installing.id}
          entry={installing}
          existingServers={installedServers}
          onClose={() => setInstalling(null)}
          onSuccess={() => setInstalling(null)}
          mcpOnly
        />
      ) : null}
    </SectionCard>
  );
}

function EntryConnections({ entry }: { entry: SetupEntry }) {
  const prerequisites = useSetupPrerequisites(entry);
  if (prerequisites.isLoading) return null;
  return <TemplateConnections prerequisites={prerequisites} />;
}

/**
 * The same connections for a setup conversation a template started, so the
 * conversation view shows what the template page did.
 */
export function TemplateConnectionsById({
  templateId,
}: {
  templateId: string | undefined;
}) {
  const entry = templateId ? SETUP_REGISTRY.findById(templateId) : null;
  return entry ? <EntryConnections entry={entry} /> : null;
}
