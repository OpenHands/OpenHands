import { useMemo, useState } from "react";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import type { ProviderConnection } from "#/api/provider-connections-service/provider-connections-service.api";
import { useProviderConnections } from "#/hooks/query/use-provider-connections";

export function useConnectionManagement(profiles: ProfileInfo[]) {
  const { data, isLoading, error } = useProviderConnections();
  const connections = useMemo(() => data ?? [], [data]);
  const [modal, setModal] = useState<{ connectionId: string | null } | null>(
    null,
  );
  const linkedCountById = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const profile of profiles) {
      const id = profile.provider_connection_id;
      if (id) counts[id] = (counts[id] ?? 0) + 1;
    }
    return counts;
  }, [profiles]);

  return {
    openChooser: () => setModal({ connectionId: null }),
    managerProps: {
      connections,
      linkedCountById,
      isLoading,
      loadError: error ?? null,
      onAddModels: (connection: ProviderConnection) =>
        setModal({ connectionId: connection.id }),
    },
    modalProps: {
      isOpen: modal !== null,
      connections,
      initialConnectionId: modal?.connectionId ?? null,
      existingNames: profiles.map((profile) => profile.name),
      onClose: () => setModal(null),
    },
  };
}
