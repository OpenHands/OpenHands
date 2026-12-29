import React from "react";
import {
  type FeatureId,
  type FeaturePolicy,
  getDisabledFeatures,
} from "./feature-policy";

export interface FeaturePolicyChecker {
  isEnabled: (id: FeatureId) => boolean;
}

const FeaturePolicyContext = React.createContext<FeaturePolicy | undefined>(
  undefined,
);

export function FeaturePolicyProvider({
  policy,
  children,
}: {
  policy?: FeaturePolicy;
  children: React.ReactNode;
}) {
  const parentPolicy = React.useContext(FeaturePolicyContext);
  return (
    <FeaturePolicyContext.Provider
      value={policy === undefined ? parentPolicy : policy}
    >
      {children}
    </FeaturePolicyContext.Provider>
  );
}

/**
 * Which features the operator left on. Pass IDs as string literals so a
 * search for an ID finds every place it is gated:
 *
 *   const featurePolicy = useFeaturePolicy();
 *   if (!featurePolicy.isEnabled("backends.add")) …
 */
export function useFeaturePolicy(): FeaturePolicyChecker {
  const policy = React.useContext(FeaturePolicyContext);
  return React.useMemo(() => {
    const disabled = getDisabledFeatures(policy);
    return { isEnabled: (id: FeatureId) => !disabled.includes(id) };
  }, [policy]);
}
