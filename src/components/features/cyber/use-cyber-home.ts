import React from "react";
import type { CyberDomain } from "#/api/cloud/cyber-service.api";
import { getActiveFlavor } from "#/flavors/registry";
import { useCyberDomains } from "#/hooks/query/use-cyber-domains";

/** The domain a link to the home asked for, such as "Start a test" on Domains. */
function requestedDomainId(): string | null {
  return new URLSearchParams(window.location.search).get("domain");
}

/**
 * What Cyber's home needs to know: which verified domains a security test can
 * be started for, and which one is chosen. Outside Cyber it asks nothing and
 * knows nothing.
 */
export function useCyberHome() {
  const isCyber = getActiveFlavor()?.id === "cyber";
  const { data } = useCyberDomains();
  const [pickedId, setPickedId] = React.useState(requestedDomainId);

  const verifiedDomains = React.useMemo(
    () => (data?.items ?? []).filter((domain) => domain.status === "verified"),
    [data],
  );
  const selectedDomain: CyberDomain | null =
    verifiedDomains.find((domain) => domain.id === pickedId) ??
    verifiedDomains[0] ??
    null;

  return {
    isCyber,
    verifiedDomains,
    selectedDomain,
    selectDomain: setPickedId,
    authorizationTextVersion: data?.authorization_text_version ?? null,
  };
}
