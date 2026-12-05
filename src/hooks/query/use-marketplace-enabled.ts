import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCloudIntegrationsConfig } from "./use-cloud-integrations-config";
import { useExperimentalFeatures } from "./use-experimental-features";

/** The agent server's experimental feature that turns the Marketplace on locally. */
export const MARKETPLACE_EXPERIMENTAL_FEATURE = "marketplace";

/**
 * Whether Customize shows the Marketplace. Like Factories, each deployment has
 * one switch: on a cloud backend it is the instance's `enable_marketplace`
 * flag, and on a local backend the agent server's `marketplace` experimental
 * feature. A deployment that does not report it counts as off.
 */
export function useMarketplaceEnabled() {
  const { backend } = useActiveBackend();
  const isCloud = backend.kind === "cloud";
  const cloudConfig = useCloudIntegrationsConfig();
  const features = useExperimentalFeatures();
  const isEnabled = isCloud
    ? cloudConfig.data?.isMarketplaceEnabled === true
    : (features.data?.some(
        (feature) =>
          feature.key === MARKETPLACE_EXPERIMENTAL_FEATURE && feature.enabled,
      ) ?? false);
  return {
    isEnabled,
    isLoading: isCloud ? cloudConfig.isLoading : features.isLoading,
  };
}
