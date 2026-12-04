import { Navigate } from "react-router";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  SETTINGS_COMPACT_MAX_WIDTH,
  useBreakpoint,
} from "#/hooks/use-breakpoint";
import { ExtensionsMobileHub } from "#/components/features/skills/extensions-mobile-hub";

export default function ExtensionsHub() {
  const isMobile = useBreakpoint(SETTINGS_COMPACT_MAX_WIDTH);
  const { backend } = useActiveBackend();

  if (isMobile) {
    return <ExtensionsMobileHub />;
  }

  // Only a local agent-server serves the Marketplace for now.
  return (
    <Navigate to={backend.kind === "local" ? "/marketplace" : "/mcp"} replace />
  );
}
