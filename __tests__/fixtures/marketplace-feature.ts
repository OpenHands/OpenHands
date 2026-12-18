import { vi } from "vitest";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";

export function mockMarketplaceFeature(enabled: boolean) {
  return vi
    .spyOn(experimentalFeaturesService, "listExperimentalFeatures")
    .mockResolvedValue([
      {
        key: "marketplace",
        label: "Marketplace",
        description: "Show Marketplace in Customize",
        enabled,
      },
    ]);
}
