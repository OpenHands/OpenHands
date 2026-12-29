/**
 * Feature IDs an operator may turn off. Must match `config/features.json`,
 * which the launcher validates a policy against.
 */
export const FEATURE_IDS = ["backends.add"] as const;

export type FeatureId = (typeof FEATURE_IDS)[number];

export interface FeaturePolicy {
  version: 1;
  disabled?: readonly FeatureId[];
}

const FEATURE_POLICY_WINDOW_KEY = "__AGENT_CANVAS_FEATURE_POLICY__";

function readInjectedFeaturePolicy(): unknown {
  if (typeof window !== "undefined") {
    const policy = (window as unknown as Record<string, unknown>)[
      FEATURE_POLICY_WINDOW_KEY
    ];
    if (policy !== undefined) return policy;
  }
  return __AGENT_CANVAS_DEV_FEATURE_POLICY__ ?? { version: 1 };
}

/** A malformed page or host policy hides every catalogued control. */
export function getDisabledFeatures(
  policy: unknown = readInjectedFeaturePolicy(),
): readonly FeatureId[] {
  if (!policy || typeof policy !== "object" || Array.isArray(policy)) {
    return FEATURE_IDS;
  }
  const { version, disabled = [] } = policy as Record<string, unknown>;
  if (
    version !== 1 ||
    Object.keys(policy).some(
      (key) => key !== "version" && key !== "disabled",
    ) ||
    !Array.isArray(disabled) ||
    !disabled.every((id) => FEATURE_IDS.includes(id))
  ) {
    return FEATURE_IDS;
  }
  return disabled;
}
