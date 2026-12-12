import type { CloudIntegrationsConfig } from "#/api/cloud/settings-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCloudIntegrationsConfig } from "./use-cloud-integrations-config";
import { useExperimentalFeatures } from "./use-experimental-features";

/** The boolean feature flags a cloud instance reports in its web-client config. */
type CloudFlag = {
  [K in keyof CloudIntegrationsConfig]-?: NonNullable<
    CloudIntegrationsConfig[K]
  > extends boolean
    ? K
    : never;
}[keyof CloudIntegrationsConfig];

/**
 * A feature each deployment turns on with one switch: on a cloud backend the
 * instance's `cloudFlag`, and on a local backend the agent server's
 * `experimentalFeature`. The other switch is never read, and a deployment that
 * does not report its switch counts as off. `isLoading` is true until the
 * switch that applies has answered.
 */
export function useDeploymentSwitch(
  cloudFlag: CloudFlag,
  experimentalFeature: string,
) {
  const { backend } = useActiveBackend();
  const isCloud = backend.kind === "cloud";
  const cloudConfig = useCloudIntegrationsConfig();
  const features = useExperimentalFeatures();
  const isOn = isCloud
    ? cloudConfig.data?.[cloudFlag] === true
    : (features.data?.some(
        (feature) => feature.key === experimentalFeature && feature.enabled,
      ) ?? false);
  return {
    isOn,
    isLoading: isCloud ? cloudConfig.isLoading : features.isLoading,
  };
}
