import { MARKETPLACE_EXPERIMENTAL_FEATURE } from "#/constants/marketplace";
import { useDeploymentSwitch } from "./use-deployment-switch";

/**
 * Whether Customize shows the Marketplace. Like Factories, each deployment has
 * one switch: on a cloud backend it is the instance's `enable_marketplace`
 * flag, and on a local backend the agent server's `marketplace` experimental
 * feature. A deployment that does not report it counts as off.
 */
export function useMarketplaceEnabled() {
  const { isOn, isLoading } = useDeploymentSwitch(
    "isMarketplaceEnabled",
    MARKETPLACE_EXPERIMENTAL_FEATURE,
  );
  return { isEnabled: isOn, isLoading };
}
