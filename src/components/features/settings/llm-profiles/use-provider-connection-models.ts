import { useMemo, useState } from "react";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import type { ProviderConnection } from "#/api/provider-connections-service/provider-connections-service.api";

export function useProviderConnectionModels(profiles: ProfileInfo[]) {
  // Closed, chooser, and preselected row are mutually exclusive states.
  const [selection, setSelection] = useState<string | null>();
  const linkedCountById = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const profile of profiles) {
      const id = profile.provider_connection_id;
      if (id) counts[id] = (counts[id] ?? 0) + 1;
    }
    return counts;
  }, [profiles]);
  return {
    linkedCountById,
    openAddModels: (connection?: ProviderConnection) =>
      setSelection(connection?.id ?? null),
    addModelsProps: {
      isOpen: selection !== undefined,
      initialConnectionId: selection ?? null,
      existingNames: profiles.map((profile) => profile.name),
      onClose: () => setSelection(undefined),
    },
  };
}
