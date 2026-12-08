import { Navigate } from "react-router";
import {
  SETTINGS_COMPACT_MAX_WIDTH,
  useBreakpoint,
} from "#/hooks/use-breakpoint";
import { ExtensionsMobileHub } from "#/components/features/skills/extensions-mobile-hub";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";

export default function ExtensionsHub() {
  const isMobile = useBreakpoint(SETTINGS_COMPACT_MAX_WIDTH);
  const unifiedAgentProfilesAvailable = useAgentProfileAvailability();

  if (isMobile) {
    return <ExtensionsMobileHub />;
  }

  return (
    <Navigate to={unifiedAgentProfilesAvailable ? "/apps" : "/mcp"} replace />
  );
}
