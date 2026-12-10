import { Navigate } from "react-router";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import {
  SETTINGS_COMPACT_MAX_WIDTH,
  useBreakpoint,
} from "#/hooks/use-breakpoint";
import { ExtensionsMobileHub } from "#/components/features/skills/extensions-mobile-hub";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";

export default function ExtensionsHub() {
  const isMobile = useBreakpoint(SETTINGS_COMPACT_MAX_WIDTH);
  const marketplace = useMarketplaceEnabled();
  const unifiedAgentProfilesAvailable = useUnifiedAgentProfilesAvailability();

  if (marketplace.isLoading) return null;
  // With the Marketplace on, Customize is just the Marketplace, on phones too.
  if (marketplace.isEnabled) return <Navigate to="/marketplace" replace />;
  if (isMobile) return <ExtensionsMobileHub />;
  return (
    <Navigate to={unifiedAgentProfilesAvailable ? "/apps" : "/mcp"} replace />
  );
}
