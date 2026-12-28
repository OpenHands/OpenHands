import { useMemo, useState } from "react";
import { ProviderConnectionsManager } from "#/components/features/settings/llm-profiles/provider-connections-manager";
import { AddModelsModal } from "#/components/features/settings/llm-profiles/add-models-modal";
import { useProviderConnections } from "#/hooks/query/use-provider-connections";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import { useCanManageOrgProfiles } from "#/hooks/use-can-manage-org-profiles";
import { useActiveBackend } from "#/contexts/active-backend-context";

/**
 * The provider connections section on the Agent profiles page
 * (`/settings/agents`), below the agent profile list. A provider connection is
 * a shared API key (+ optional base URL) that LLM profiles link to by id; it
 * was previously only reachable from the retired `/settings/llm` list view, so
 * connections could be created and picked but not listed, edited, re-keyed or
 * deleted (OpenHands #20493). This mounts the existing
 * {@link ProviderConnectionsManager} with its own row/edit/delete modals and
 * the one shared add-models modal, preserving its gating:
 *
 * - local agent-server: always;
 * - cloud: only with an org bound (the org-scoped CRUD routes) and for a
 *   member allowed to manage profiles.
 *
 * Connections referenced by LLM profiles are counted with the same profiles
 * list the section's "Add models" modal seeds from.
 */
export function ProviderConnectionsSection() {
  const canManage = useCanManageOrgProfiles();
  // A cloud backend without an org (legacy API keys) cannot address the
  // org-scoped connection routes, so the section stays hidden there.
  const { backend, orgId } = useActiveBackend();
  const supportsConnections =
    backend.kind === "local" || (backend.kind === "cloud" && !!orgId);
  const { data: connections, isLoading, error } = useProviderConnections();
  const { data: profilesData } = useLlmProfiles();
  const [showAddModels, setShowAddModels] = useState(false);
  const [addModelsConnectionId, setAddModelsConnectionId] = useState<
    string | null
  >(null);

  const connectionList = useMemo(() => connections ?? [], [connections]);
  const profiles = useMemo(
    () => profilesData?.profiles ?? [],
    [profilesData?.profiles],
  );
  const linkedCountById = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const profile of profiles) {
      const id = profile.provider_connection_id;
      if (id) counts[id] = (counts[id] ?? 0) + 1;
    }
    return counts;
  }, [profiles]);

  if (!supportsConnections || !canManage) return null;

  return (
    <div data-testid="provider-connections-management">
      <ProviderConnectionsManager
        connections={connectionList}
        linkedCountById={linkedCountById}
        isLoading={isLoading}
        loadError={error ?? null}
        onAddModels={(connection) => {
          setAddModelsConnectionId(connection.id);
          setShowAddModels(true);
        }}
      />
      <AddModelsModal
        isOpen={showAddModels}
        connections={connectionList}
        initialConnectionId={addModelsConnectionId}
        existingNames={profiles.map((p) => p.name)}
        onClose={() => setShowAddModels(false)}
      />
    </div>
  );
}
