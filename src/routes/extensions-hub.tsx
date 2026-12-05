import { Navigate } from "react-router";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import {
  SETTINGS_COMPACT_MAX_WIDTH,
  useBreakpoint,
} from "#/hooks/use-breakpoint";
import { ExtensionsMobileHub } from "#/components/features/skills/extensions-mobile-hub";

export default function ExtensionsHub() {
  const isMobile = useBreakpoint(SETTINGS_COMPACT_MAX_WIDTH);
  const marketplace = useMarketplaceEnabled();

  if (isMobile) {
    return <ExtensionsMobileHub />;
  }

  if (marketplace.isLoading) return null;
  return (
    <Navigate to={marketplace.isEnabled ? "/marketplace" : "/mcp"} replace />
  );
}
