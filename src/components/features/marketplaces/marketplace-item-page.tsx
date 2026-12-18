import { agentProfileSupportsSkills } from "#/api/agent-profiles-service/profile-field-support";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import {
  findInstalledEntryMatch,
  isIntegrationCatalogEntry,
} from "#/utils/mcp-marketplace-utils";
import { McpUsage, SkillUsage } from "./marketplace-agents-usage";
import { MarketplaceAppActions } from "./marketplace-app-actions";
import { MarketplaceUninstall } from "./marketplace-uninstall";
import type { MCPServerConfig } from "#/types/mcp-server";
import { LOCAL_MARKETPLACE } from "#/types/marketplaces";
import React, { type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import {
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  ExternalLink,
  FileCode2,
  Plus,
  ShieldAlert,
  ShieldCheck,
  TerminalSquare,
} from "lucide-react";
import { TabButton } from "#/components/features/conversation-panel/system-message-modal/tab-button";
import { ThemedSyntaxHighlighter } from "#/components/features/markdown/themed-syntax-highlighter";
import { BrandButton } from "#/components/features/settings/brand-button";
import { BackNavButton } from "#/components/shared/buttons/back-nav-button";
import { CopyableContentWrapper } from "#/components/shared/buttons/copyable-content-wrapper";
import { NavigationLink } from "#/components/shared/navigation-link";
import { useNavigation } from "#/context/navigation-context";
import { I18nKey } from "#/i18n/declaration";
import {
  statusToneBadgeClassName,
  statusToneBannerClassName,
} from "#/utils/status-tone-classes";
import { DEFAULT_MARKETPLACE_NAME } from "#/utils/default-marketplace-catalog";
import { cn } from "#/utils/utils";
import type {
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import { CatalogEntryBadge } from "./catalog-entry-badge";
import {
  CATALOG_KIND_LABEL_KEYS,
  CATALOG_KIND_SINGULAR_KEYS,
  MARKETPLACE_SCOPE_LABEL_KEYS,
  marketplaceSourceLabel,
} from "./catalog-kinds";
import {
  useEntryFiles,
  buildEntryPermissions,
  formatByteSize,
  getEntryAccentColor,
  getEntryExternalDocsUrl,
  resolveGitProvenance,
  type EntryPermissionItem,
} from "./marketplace-entry-metadata";
import {
  buildMarketplaceCatalogPath,
  isMarketplaceDetailTab,
  MARKETPLACE_URL_PARAMS,
  type MarketplaceDetailTab,
} from "./marketplace-url-state";

interface MarketplaceItemPageProps {
  entry: MarketplaceCardEntry;
  sourceRecord?: MarketplaceSource | null;
  servers?: MCPServerConfig[];
  actionLabel: string;
  isBusy: boolean;
  blockedReason?: string;
  onAction: () => void;
}

const PERMISSION_SCOPE_LABEL_KEYS: Record<
  EntryPermissionItem["scopeKey"],
  I18nKey
> = {
  execution: I18nKey.MARKETPLACES$PERM_SCOPE_EXECUTION,
  trust: I18nKey.MARKETPLACES$PERM_SCOPE_TRUST,
  requirements: I18nKey.MARKETPLACES$PERM_SCOPE_REQUIREMENTS,
  transport: I18nKey.MARKETPLACES$PERM_SCOPE_TRANSPORT,
  token: I18nKey.MARKETPLACES$PERM_SCOPE_TOKEN,
};

function languageForFile(filePath: string): string {
  const lower = filePath.toLowerCase();
  if (lower.endsWith(".json")) return "json";
  if (lower.endsWith(".md")) return "markdown";
  if (lower.endsWith(".yaml") || lower.endsWith(".yml")) return "yaml";
  if (lower.endsWith(".ts") || lower.endsWith(".tsx")) return "typescript";
  if (lower.endsWith(".js") || lower.endsWith(".jsx")) return "javascript";
  if (lower.endsWith(".py")) return "python";
  return "text";
}

/**
 * Unified Full-Page Item View (`/marketplace/:source/:kind/:name`).
 * Uses native OpenHands primitives: BackNavButton, NavigationLink, TabButton,
 * BrandButton, ThemedSyntaxHighlighter, and status tones.
 */
export function MarketplaceItemPage({
  entry,
  sourceRecord,
  servers = [],
  actionLabel,
  isBusy,
  blockedReason,
  onAction,
}: MarketplaceItemPageProps) {
  const { t } = useTranslation("openhands");
  const { currentSearch } = useNavigation();

  const isLocal = entry.marketplace === LOCAL_MARKETPLACE;
  const sourceLabel = marketplaceSourceLabel(entry.marketplace, t);
  const initialParams = React.useMemo(
    () => new URLSearchParams(currentSearch ?? ""),
    [currentSearch],
  );
  const returnSearch = initialParams.get(MARKETPLACE_URL_PARAMS.FROM);

  const orgMcp = useCloudMcpSettingsUrl();
  const isMcp = entry.kind === "mcp";
  const manifest = entry.manifest;
  const matches = React.useMemo(
    () =>
      isMcp && isIntegrationCatalogEntry(manifest)
        ? servers.filter((server) =>
            findInstalledEntryMatch(manifest, [server]),
          )
        : [],
    [isMcp, manifest, servers],
  );
  const installed = matches.length > 0 || entry.installed === true;
  const canShowAction = isMcp
    ? !orgMcp.url && isIntegrationCatalogEntry(manifest)
    : entry.kind === "automation" || entry.installed === false;
  const hasUsage =
    isMcp || (entry.kind === "skill" && agentProfileSupportsSkills());
  const [selectedTab, setActiveTab] =
    React.useState<MarketplaceDetailTab | null>(() => {
      const raw = initialParams.get(MARKETPLACE_URL_PARAMS.TAB);
      return isMarketplaceDetailTab(raw) ? raw : null;
    });
  const activeTab =
    selectedTab === "usage" && !hasUsage
      ? "files"
      : (selectedTab ?? (isMcp && installed ? "usage" : "files"));

  const provenance = React.useMemo(
    () => resolveGitProvenance(entry, sourceRecord),
    [entry, sourceRecord],
  );
  const files = useEntryFiles(entry, sourceRecord);
  const permissions = React.useMemo(
    () => buildEntryPermissions(entry, sourceRecord),
    [entry, sourceRecord],
  );
  const accentColor = React.useMemo(() => getEntryAccentColor(entry), [entry]);
  const externalDocsUrl = React.useMemo(
    () => getEntryExternalDocsUrl(entry),
    [entry],
  );

  const [selectedFilePath, setSelectedFilePath] = React.useState<string>(() => {
    const requested = initialParams.get(MARKETPLACE_URL_PARAMS.FILE);
    return requested ?? "";
  });

  const activeFile =
    files.find((f) => f.path === selectedFilePath) ?? files[0] ?? null;

  const updateUrlParams = React.useCallback(
    (nextTab: MarketplaceDetailTab, nextFile?: string) => {
      if (typeof window === "undefined") return;
      const params = new URLSearchParams(window.location.search);
      params.set(MARKETPLACE_URL_PARAMS.TAB, nextTab);
      if (nextTab === "files" && nextFile) {
        params.set(MARKETPLACE_URL_PARAMS.FILE, nextFile);
      } else {
        params.delete(MARKETPLACE_URL_PARAMS.FILE);
      }
      const qs = params.toString();
      const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ""}`;
      window.history.replaceState(window.history.state, "", nextUrl);
    },
    [],
  );

  const selectTab = (tab: MarketplaceDetailTab) => {
    setActiveTab(tab);
    updateUrlParams(tab, activeFile?.path);
  };

  const selectFile = (filePath: string) => {
    setSelectedFilePath(filePath);
    updateUrlParams("files", filePath);
  };

  const backToCatalogPath = buildMarketplaceCatalogPath(returnSearch);
  const sourceCatalogPath = `/marketplace?${new URLSearchParams({
    [MARKETPLACE_URL_PARAMS.SOURCE]: entry.marketplace,
  }).toString()}`;
  const kindCatalogPath = `/marketplace?${new URLSearchParams({
    [MARKETPLACE_URL_PARAMS.KIND]: entry.kind,
  }).toString()}`;

  const permissionDescription = (perm: EntryPermissionItem): string => {
    switch (perm.scopeKey) {
      case "execution":
        return perm.detail === "runs_code"
          ? t(I18nKey.MARKETPLACES$RUNS_CODE_HELP)
          : t(I18nKey.MARKETPLACES$STATIC_EXECUTION_HELP);
      case "trust":
        return perm.detail === "trusted"
          ? t(I18nKey.MARKETPLACES$PERM_SOURCE_TRUSTED)
          : t(I18nKey.MARKETPLACES$TRUST_REQUIRED);
      case "requirements":
        return t(I18nKey.MARKETPLACES$REQUIRES, { items: perm.detail });
      case "transport":
        return t(I18nKey.MARKETPLACES$PERM_TRANSPORT_DETAIL, {
          transports: perm.detail,
        });
      case "token":
        return t(I18nKey.MARKETPLACES$TOKEN_BADGE, { secret: perm.detail });
      default:
        return perm.detail;
    }
  };

  return (
    <div
      data-testid="marketplace-item-page"
      className="flex flex-col gap-6 pb-8"
    >
      {/* Hero Banner with subtle icon-color radial glow */}
      <section
        className="marketplace-hero-glow overflow-hidden rounded-2xl border border-border-subtle bg-base-secondary p-5 sm:p-6"
        style={{ "--marketplace-accent": accentColor } as CSSProperties}
      >
        {/* Breadcrumb + External GitHub Link */}
        <div className="mb-5 flex flex-wrap items-center justify-between gap-2 text-xs text-tertiary-alt">
          <nav
            aria-label={t(I18nKey.MARKETPLACES$BREADCRUMB_LABEL)}
            className="flex flex-wrap items-center gap-2"
          >
            <BackNavButton
              to={backToCatalogPath}
              testId="marketplace-item-back"
              className="h-7 min-h-7 px-2 text-xs"
            >
              {t(I18nKey.MARKETPLACES$TITLE)}
            </BackNavButton>
            <span aria-hidden>{"/"}</span>
            <NavigationLink
              to={sourceCatalogPath}
              data-testid="marketplace-breadcrumb-source"
              className="transition-colors hover:text-contrast"
            >
              {sourceLabel}
            </NavigationLink>
            <span aria-hidden>{"/"}</span>
            <NavigationLink
              to={kindCatalogPath}
              data-testid="marketplace-breadcrumb-kind"
              className="transition-colors hover:text-contrast"
            >
              {t(CATALOG_KIND_LABEL_KEYS[entry.kind])}
            </NavigationLink>
            <span aria-hidden>{"/"}</span>
            <span className="font-mono text-foreground">{entry.name}</span>
          </nav>

          <div className="flex flex-wrap gap-2">
            {externalDocsUrl ? (
              <a
                href={externalDocsUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded-md border border-border bg-canvas-base px-2.5 py-1 text-xs text-foreground transition-colors hover:bg-surface-raised"
              >
                <span>{t(I18nKey.MARKETPLACES$EXTERNAL_DOCS)}</span>
                <ExternalLink className="size-3.5" aria-hidden />
              </a>
            ) : null}
            {provenance.browseUrl ? (
              <a
                href={provenance.browseUrl}
                target="_blank"
                rel="noopener noreferrer"
                data-testid="marketplace-item-github-link"
                className="inline-flex items-center gap-1 rounded-md border border-border bg-canvas-base px-2.5 py-1 text-xs text-foreground transition-colors hover:bg-surface-raised"
              >
                <span>{t(I18nKey.MARKETPLACES$VIEW_ON_GITHUB)}</span>
                <ArrowUpRight className="size-3.5" aria-hidden />
              </a>
            ) : null}
          </div>
        </div>

        {/* Hero Row */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex min-w-0 grow basis-80 items-start gap-4">
            <CatalogEntryBadge entry={entry} size="lg" />
            <div className="min-w-0 space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-xl font-semibold text-foreground">
                  {entry.title}
                </h1>
                <span className="rounded-md border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light">
                  {t(CATALOG_KIND_SINGULAR_KEYS[entry.kind])}
                </span>
                <span
                  className={cn(
                    "inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-2xs font-medium",
                    entry.runs_code
                      ? statusToneBadgeClassName.warning
                      : statusToneBadgeClassName.success,
                  )}
                >
                  {entry.runs_code ? (
                    <TerminalSquare className="size-3" aria-hidden />
                  ) : (
                    <ShieldCheck className="size-3" aria-hidden />
                  )}
                  {t(
                    entry.runs_code
                      ? I18nKey.MARKETPLACES$RUNS_CODE
                      : I18nKey.MARKETPLACES$CONTENT_NO_CODE,
                  )}
                </span>
                {entry.version ? (
                  <span className="rounded-md border border-border-subtle bg-canvas-base px-2 py-0.5 font-mono text-2xs text-tertiary-alt">
                    {`v${entry.version}`}
                  </span>
                ) : null}
              </div>
              {entry.description ? (
                <p className="max-w-2xl text-sm leading-relaxed text-tertiary-light">
                  {entry.description}
                </p>
              ) : null}
            </div>
          </div>

          <div className="flex max-w-full flex-wrap items-center gap-2">
            {installed ? (
              <span
                data-testid="marketplace-item-installed-badge"
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium",
                  statusToneBadgeClassName.success,
                )}
              >
                <CheckCircle2 className="size-3.5" aria-hidden />
                {t(I18nKey.MARKETPLACES$STATUS_INSTALLED)}
              </span>
            ) : null}
            {installed && entry.kind === "app" ? (
              <MarketplaceAppActions
                key={entry.id}
                entry={entry}
                backTo={backToCatalogPath}
              />
            ) : installed && !isMcp ? (
              <MarketplaceUninstall
                key={entry.id}
                entry={entry}
                backTo={backToCatalogPath}
              />
            ) : canShowAction ? (
              <BrandButton
                type="button"
                variant="primary"
                testId="marketplace-item-primary-action"
                startContent={
                  isMcp && installed ? (
                    <Plus className="size-4" aria-hidden />
                  ) : undefined
                }
                isDisabled={
                  isBusy ||
                  blockedReason !== undefined ||
                  (isMcp && orgMcp.isLoading)
                }
                onClick={onAction}
              >
                {isMcp && installed
                  ? t(I18nKey.MARKETPLACES$INSTALL_ANOTHER)
                  : actionLabel}
              </BrandButton>
            ) : null}
          </div>
        </div>

        {blockedReason ? (
          <p
            data-testid="marketplace-item-blocked"
            className={cn(
              "mt-4 rounded-lg px-3 py-2 text-xs",
              statusToneBannerClassName.warning,
            )}
          >
            {blockedReason}
          </p>
        ) : null}

        {entry.install_state === "other_source" ? (
          <p
            data-testid="marketplace-item-other-source"
            className={cn(
              "mt-4 rounded-lg px-3 py-2 text-xs",
              statusToneBannerClassName.warning,
            )}
          >
            {t(I18nKey.MARKETPLACES$INSTALLED_FROM_OTHER, {
              source: entry.installed_from,
            })}
          </p>
        ) : null}
      </section>

      {/* Main Content + Persistent Right Rail */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="flex min-w-0 flex-col gap-4 lg:col-span-8">
          <div
            role="tablist"
            aria-label={t(I18nKey.MARKETPLACES$ITEM_SECTIONS_LABEL)}
            data-testid="marketplace-item-tabs"
            className="flex min-w-0 overflow-x-auto border-b border-border-subtle text-sm"
          >
            <TabButton
              isActive={activeTab === "files"}
              onClick={() => selectTab("files")}
              className="shrink-0"
            >
              <span data-testid="marketplace-item-tab-files">
                {t(I18nKey.MARKETPLACES$TAB_FILES, { count: files.length })}
              </span>
            </TabButton>
            <TabButton
              isActive={activeTab === "security"}
              onClick={() => selectTab("security")}
              className="shrink-0"
            >
              <span data-testid="marketplace-item-tab-security">
                {t(I18nKey.MARKETPLACES$TAB_SECURITY)}
              </span>
            </TabButton>
            {hasUsage && (
              <TabButton
                isActive={activeTab === "usage"}
                onClick={() => selectTab("usage")}
                className="shrink-0"
              >
                <span data-testid="marketplace-item-tab-usage">
                  {t(I18nKey.MARKETPLACES$TAB_USAGE)}
                </span>
              </TabButton>
            )}
          </div>

          {activeTab === "files" ? (
            <div
              role="tabpanel"
              data-testid="marketplace-item-panel-files"
              className="grid grid-cols-1 gap-4 md:grid-cols-12"
            >
              {!files.length ? (
                <p className="col-span-full">
                  {t(I18nKey.FILES$LOADING_FILES)}
                </p>
              ) : null}
              {activeFile?.synthetic ? (
                <p className="col-span-full text-sm text-tertiary-light">
                  {t(I18nKey.MARKETPLACES$CATALOG_PREVIEW)}
                </p>
              ) : null}
              <div className="overflow-hidden rounded-xl border border-border-subtle bg-base-secondary md:col-span-4">
                <div className="flex items-center justify-between gap-2 border-b border-border-subtle bg-surface-deep px-3 py-2 text-xs">
                  <span className="truncate font-mono text-tertiary-light">
                    {provenance.relativePath ?? entry.name}
                  </span>
                  <span className="shrink-0 text-tertiary-alt">
                    {t(I18nKey.MARKETPLACES$FILE_COUNT, {
                      count: files.length,
                    })}
                  </span>
                </div>
                <div className="flex flex-col gap-1 p-1.5">
                  {files.map((file) => {
                    const isSelected = activeFile?.path === file.path;
                    return (
                      <button
                        key={file.path}
                        type="button"
                        data-testid={`marketplace-file-tree-${file.path}`}
                        title={file.path}
                        onClick={() => selectFile(file.path)}
                        className={cn(
                          "flex w-full cursor-pointer items-center gap-1.5 rounded-md px-2.5 py-2 text-left font-mono text-xs transition-colors",
                          isSelected
                            ? "border border-border bg-surface-raised font-medium text-foreground"
                            : "border border-transparent text-tertiary-light hover:text-contrast",
                        )}
                      >
                        <FileCode2
                          className="size-3.5 shrink-0 text-tertiary-alt"
                          aria-hidden
                        />
                        <span className="truncate">{file.path}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="min-w-0 overflow-hidden rounded-xl border border-border-subtle bg-base-secondary md:col-span-8">
                {activeFile ? (
                  <>
                    <div className="flex items-center justify-between gap-2 border-b border-border-subtle bg-surface-deep px-3.5 py-2 text-xs">
                      <span
                        data-testid="marketplace-file-viewer-name"
                        className="flex min-w-0 items-center gap-2"
                      >
                        <span className="truncate font-mono font-medium text-foreground">
                          {activeFile.path}
                        </span>
                        <span className="shrink-0 rounded-full border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light">
                          {formatByteSize(activeFile.sizeBytes)}
                        </span>
                      </span>
                      {activeFile.githubUrl ? (
                        <a
                          href={activeFile.githubUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex shrink-0 items-center gap-1 text-tertiary-light transition-colors hover:text-contrast hover:underline"
                        >
                          <span>{t(I18nKey.MARKETPLACES$VIEW_ON_GITHUB)}</span>
                          <ArrowUpRight className="size-3" aria-hidden />
                        </a>
                      ) : null}
                    </div>
                    <div
                      data-testid="marketplace-file-viewer-content"
                      className="max-h-120 overflow-auto custom-scrollbar"
                    >
                      {activeFile.content === null ? (
                        <p className="p-3 text-sm text-tertiary-light">
                          {t(
                            activeFile.built
                              ? I18nKey.MARKETPLACES$BUILT_APP_FILE
                              : I18nKey.PROJECTS$FILE_NO_PREVIEW,
                          )}
                        </p>
                      ) : (
                        <CopyableContentWrapper text={activeFile.content}>
                          <ThemedSyntaxHighlighter
                            language={languageForFile(activeFile.path)}
                            showLineNumbers
                            PreTag="div"
                            className="text-xs"
                            customStyle={{
                              margin: 0,
                              padding: "0.75rem",
                              fontSize: "0.75rem",
                              lineHeight: "1.25rem",
                              background: "transparent",
                            }}
                          >
                            {activeFile.content}
                          </ThemedSyntaxHighlighter>
                        </CopyableContentWrapper>
                      )}
                    </div>
                  </>
                ) : null}
              </div>
            </div>
          ) : null}

          {activeTab === "security" ? (
            <div
              role="tabpanel"
              data-testid="marketplace-item-panel-security"
              className="flex flex-col gap-3"
            >
              <div className="divide-y divide-border-subtle overflow-hidden rounded-xl border border-border-subtle bg-base-secondary">
                {permissions.map((perm) => (
                  <div
                    key={perm.id}
                    className="flex items-center justify-between gap-3 p-3.5 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="font-semibold text-foreground">
                        {t(PERMISSION_SCOPE_LABEL_KEYS[perm.scopeKey])}
                      </div>
                      <div className="mt-0.5 text-tertiary-light">
                        {permissionDescription(perm)}
                      </div>
                    </div>
                    <span
                      className={cn(
                        "shrink-0 rounded-full px-2 py-0.5 text-2xs font-medium",
                        perm.level === "safe"
                          ? statusToneBadgeClassName.success
                          : perm.level === "warn"
                            ? statusToneBadgeClassName.warning
                            : statusToneBadgeClassName.info,
                      )}
                    >
                      {t(
                        perm.level === "safe"
                          ? I18nKey.MARKETPLACES$PERM_LEVEL_SAFE
                          : perm.level === "warn"
                            ? I18nKey.MARKETPLACES$PERM_LEVEL_REVIEW
                            : I18nKey.MARKETPLACES$PERM_LEVEL_INFO,
                      )}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          {activeTab === "usage" && (
            <div
              role="tabpanel"
              data-testid="marketplace-item-panel-usage"
              className="overflow-x-auto rounded-xl border border-border-subtle bg-base-secondary text-xs"
            >
              {isMcp ? (
                <McpUsage
                  key={entry.id}
                  servers={servers}
                  matches={matches}
                  canEdit={!orgMcp.url && !orgMcp.isLoading}
                />
              ) : (
                <SkillUsage entry={entry} />
              )}
            </div>
          )}
        </div>

        {/* Persistent Right Rail */}
        <aside className="flex flex-col gap-4 lg:col-span-4">
          <div
            data-testid="marketplace-item-source"
            className="flex flex-col gap-2.5 rounded-xl border border-border-subtle bg-base-secondary p-4"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-2xs font-semibold uppercase tracking-wider text-tertiary-alt">
                {t(I18nKey.MARKETPLACES$SOURCE_HEADING)}
              </span>
              <span className="rounded-full border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light">
                {isLocal
                  ? t(I18nKey.MARKETPLACES$SCOPE_PERSONAL)
                  : sourceRecord?.is_default ||
                      entry.marketplace === DEFAULT_MARKETPLACE_NAME
                    ? t(I18nKey.MARKETPLACES$DEFAULT_BADGE)
                    : sourceRecord
                      ? t(MARKETPLACE_SCOPE_LABEL_KEYS[sourceRecord.scope])
                      : t(I18nKey.MARKETPLACES$SCOPE_INSTANCE)}
              </span>
            </div>
            <div className="text-sm font-semibold text-foreground">
              {sourceLabel}
            </div>
            {sourceRecord ? (
              <div className="flex items-center gap-1.5 text-xs text-tertiary-light">
                {sourceRecord.trusted ? (
                  <>
                    <ShieldCheck
                      className="size-3.5 text-success"
                      aria-hidden
                    />
                    <span>{t(I18nKey.MARKETPLACES$TRUSTED_BADGE)}</span>
                  </>
                ) : (
                  <>
                    <ShieldAlert
                      className="size-3.5 text-warning"
                      aria-hidden
                    />
                    <span>{t(I18nKey.MARKETPLACES$UNTRUSTED_BADGE)}</span>
                  </>
                )}
              </div>
            ) : null}
            {!isLocal && (
              <div className="flex flex-col gap-2 border-t border-border-subtle pt-2.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-tertiary-alt">
                    {t(I18nKey.MARKETPLACES$GIT_REPO_LABEL)}
                  </span>
                  {provenance.repoUrl ? (
                    <a
                      href={provenance.repoUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="min-w-0 break-all text-right font-mono text-foreground hover:underline"
                    >
                      {provenance.repoLabel}
                    </a>
                  ) : (
                    <span className="min-w-0 break-all text-right font-mono text-foreground">
                      {provenance.repoLabel}
                    </span>
                  )}
                </div>
                {provenance.relativePath ? (
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-tertiary-alt">
                      {t(I18nKey.MARKETPLACES$GIT_PATH_LABEL)}
                    </span>
                    <span className="min-w-0 break-all text-right font-mono text-foreground">
                      {provenance.relativePath}
                    </span>
                  </div>
                ) : null}
                <div className="flex items-center justify-between gap-2">
                  <span className="text-tertiary-alt">
                    {t(I18nKey.MARKETPLACES$GIT_REF_LABEL)}
                  </span>
                  <span className="min-w-0 break-all text-right font-mono text-foreground">
                    {[provenance.ref, provenance.shortCommit]
                      .filter(Boolean)
                      .join(" · ")}
                  </span>
                </div>
              </div>
            )}
            <NavigationLink
              to={sourceCatalogPath}
              data-testid="marketplace-item-browse-source"
              className="mt-1 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-border bg-canvas-base px-3 py-1.5 text-xs font-medium text-foreground transition-colors hover:bg-surface-raised"
            >
              <span className="truncate">
                {t(I18nKey.MARKETPLACES$BROWSE_ALL_FROM_SOURCE)}
              </span>
              <ArrowRight className="size-3.5 shrink-0" aria-hidden />
            </NavigationLink>
          </div>

          {entry.tags.length > 0 ? (
            <div
              data-testid="marketplace-item-tags-rail"
              className="flex flex-col gap-2.5 rounded-xl border border-border-subtle bg-base-secondary p-4 text-xs"
            >
              <div className="text-2xs font-semibold uppercase tracking-wider text-tertiary-alt">
                {t(I18nKey.MARKETPLACES$TAGS)}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {entry.tags.map((tag) => (
                  <span
                    key={tag}
                    className="rounded-md border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light"
                  >
                    {tag}
                  </span>
                ))}
              </div>
            </div>
          ) : null}
        </aside>
      </div>
    </div>
  );
}
