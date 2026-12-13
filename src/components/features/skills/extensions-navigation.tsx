import { useTranslation } from "react-i18next";
import { Blocks, ExternalLink, Store } from "lucide-react";
import { CompactSectionNavigation } from "#/components/shared/compact-section-navigation";
import { useNavigation } from "#/contexts/navigation-context";
import { NavigationLink } from "#/components/shared/navigation-link";
import { cn } from "#/utils/utils";
import SkillsIcon from "#/icons/skills.svg?react";
import ServerProcessIcon from "#/icons/server-process.svg?react";
import { BackendSyncedSettingsBadge } from "#/components/features/settings/backend-synced-settings-badge";
import {
  SIDEBAR_ROW_INTERACTIVE_CLASS,
  sidebarNavRowClassName,
} from "#/components/features/sidebar/sidebar-layout";
import { I18nKey } from "#/i18n/declaration";
import { useActiveBackendContext } from "#/contexts/active-backend-context";
import { isNoBackend } from "#/api/backend-registry/active-store";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import { useCanvasExtensionsSupported } from "#/hooks/query/use-canvas-extensions";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";

/**
 * The Skills item points to a cloud-hosted page; so does the MCP Servers item
 * on an OpenHands Enterprise instance with organization MCP servers on.
 */
const CLOUD_LINKED_EXTENSION_PATH = "/skills";
/**
 * Backend-installed artifacts are not available on Cloud backends yet. Apps
 * are, on an instance that serves organization-approved Apps.
 */
const CLOUD_HIDDEN_EXTENSION_PATHS = new Set(["/plugins", "/apps"]);
const UNIFIED_AGENT_EXTENSION_PATHS = new Set(["/mcp", "/skills"]);

interface ExtensionPathVisibility {
  isCloudBackend: boolean;
  areAppsSupported: boolean;
  isMarketplaceEnabled: boolean;
}

/** Whether Customize offers the section at `to` on the active backend. */
export function isExtensionPathVisible(
  to: string,
  {
    isCloudBackend,
    areAppsSupported,
    isMarketplaceEnabled,
  }: ExtensionPathVisibility,
): boolean {
  if (to === "/marketplace") return isMarketplaceEnabled;
  if (!isCloudBackend || !CLOUD_HIDDEN_EXTENSION_PATHS.has(to)) return true;
  return to === "/apps" && areAppsSupported;
}

/**
 * Where the section at `to` is managed: Agents, once unified agent profiles
 * manage MCP servers and skills, else the section's own page.
 */
export function extensionManagementPath(
  to: string,
  unifiedAgentProfilesAvailable: boolean,
): string {
  return unifiedAgentProfilesAvailable && UNIFIED_AGENT_EXTENSION_PATHS.has(to)
    ? "/agents"
    : to;
}

interface ExtensionNavItem {
  to: string;
  label: string;
  icon: React.ReactElement;
  end?: boolean;
  comingSoon?: boolean;
}

interface VisibleExtensionNavItem extends ExtensionNavItem {
  externalUrl: string | null;
  isCloudSkillsLink: boolean;
}

export const EXTENSIONS_NAV_ITEMS: ExtensionNavItem[] = [
  {
    to: "/marketplace",
    label: "Marketplace",
    icon: <Store width={16} height={16} aria-hidden="true" />,
    end: true,
  },
  {
    to: "/mcp",
    label: "MCP Servers",
    icon: <ServerProcessIcon width={16} height={16} />,
    end: true,
  },
  {
    to: "/skills",
    label: "Skills",
    icon: <SkillsIcon width={16} height={16} aria-hidden="true" />,
    end: true,
  },
  {
    to: "/plugins",
    label: "Plugins",
    icon: (
      <svg
        xmlns="http://www.w3.org/2000/svg"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        width={16}
        height={16}
        aria-hidden="true"
      >
        <path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z" />
        <path d="m3.3 7 8.7 5 8.7-5" />
        <path d="M12 22V12" />
      </svg>
    ),
    end: true,
  },
  {
    to: "/apps",
    label: "Apps",
    icon: <Blocks width={16} height={16} aria-hidden="true" />,
    end: true,
  },
];

export function useVisibleExtensionNavItems(): VisibleExtensionNavItem[] {
  const { active } = useActiveBackendContext();
  const { backend } = active;
  const isCloudBackend = !isNoBackend(backend) && backend.kind === "cloud";
  const { isSupported: areAppsSupported } = useCanvasExtensionsSupported();
  const { url: cloudMcpSettingsUrl } = useCloudMcpSettingsUrl();
  const unifiedAgentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  const { isEnabled: isMarketplaceEnabled } = useMarketplaceEnabled();

  return EXTENSIONS_NAV_ITEMS.filter((item) => {
    if (
      unifiedAgentProfilesAvailable &&
      UNIFIED_AGENT_EXTENSION_PATHS.has(item.to)
    ) {
      return false;
    }
    return isExtensionPathVisible(item.to, {
      isCloudBackend,
      areAppsSupported,
      isMarketplaceEnabled,
    });
  }).map((item) => {
    const isCloudSkillsLink =
      !unifiedAgentProfilesAvailable &&
      item.to === CLOUD_LINKED_EXTENSION_PATH &&
      isCloudBackend;
    let externalUrl: string | null = null;
    if (isCloudSkillsLink) {
      externalUrl = `${backend.host.replace(/\/+$/, "")}/settings/skills`;
    } else if (!unifiedAgentProfilesAvailable && item.to === "/mcp") {
      externalUrl = cloudMcpSettingsUrl;
    }
    return { ...item, externalUrl, isCloudSkillsLink };
  });
}

export function ExtensionsNavigation() {
  const { t } = useTranslation("openhands");

  return (
    <aside
      data-testid="extensions-navbar-desktop"
      className="hidden lg:flex lg:w-65 lg:shrink-0 lg:flex-col lg:gap-2 lg:sticky lg:top-8 lg:self-start"
    >
      <span className="px-2 text-sm font-normal text-contrast">
        {t(I18nKey.NAV$CUSTOMIZE)}
      </span>
      <ExtensionsNavigationLinks />
      <div className="px-2 pt-3">
        <BackendSyncedSettingsBadge />
      </div>
    </aside>
  );
}

function ExtensionsNavigationLinks() {
  const { t } = useTranslation("openhands");
  const items = useVisibleExtensionNavItems();
  return (
    <div className="flex flex-col gap-0.5 pt-0.5">
      {items.map((item) => {
        const baseRow = (
          <span className="shrink-0 flex items-center justify-center">
            {item.icon}
          </span>
        );
        const label = (
          <span className="truncate">
            {item.isCloudSkillsLink
              ? t(I18nKey.SIDEBAR$SKILLS_AND_PLUGINS_CLOUD_LINK)
              : item.label}
          </span>
        );
        const comingSoonBadge = item.comingSoon && (
          <span className="ml-auto shrink-0 rounded-full border border-contrast/20 bg-contrast/5 px-1.5 py-0.5 text-3xs font-medium text-text-dim">
            {t(I18nKey.NAV$COMING_SOON)}
          </span>
        );

        if (item.externalUrl) {
          return (
            <a
              key={item.to}
              data-testid={`sidebar-extensions-${item.to}`}
              href={item.externalUrl}
              target="_blank"
              rel="noopener noreferrer"
              className={cn(
                sidebarNavRowClassName(),
                "truncate",
                SIDEBAR_ROW_INTERACTIVE_CLASS.idle,
              )}
            >
              {baseRow}
              {label}
              <ExternalLink
                className="ml-auto size-4 shrink-0 text-muted"
                aria-hidden
              />
            </a>
          );
        }

        return (
          <NavigationLink
            key={item.to}
            to={item.to}
            end={item.end}
            data-testid={`sidebar-extensions-${item.to}`}
            className={({ isActive }) =>
              cn(
                sidebarNavRowClassName(),
                "truncate",
                isActive
                  ? SIDEBAR_ROW_INTERACTIVE_CLASS.active
                  : SIDEBAR_ROW_INTERACTIVE_CLASS.idle,
              )
            }
          >
            {baseRow}
            {label}
            {comingSoonBadge}
          </NavigationLink>
        );
      })}
    </div>
  );
}

export function ExtensionsCompactNavigation() {
  const { t } = useTranslation("openhands");
  const { currentPath } = useNavigation();
  const currentItem = EXTENSIONS_NAV_ITEMS.find(
    (item) => currentPath === item.to || currentPath.startsWith(`${item.to}/`),
  );

  return (
    <CompactSectionNavigation
      label={t(I18nKey.NAV$CUSTOMIZE)}
      currentLabel={currentItem?.label}
      testId="extensions-compact-navigation"
    >
      <ExtensionsNavigationLinks />
    </CompactSectionNavigation>
  );
}
