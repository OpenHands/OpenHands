import { useEffect, useRef } from "react";
import { ProviderConnectionsManager } from "#/components/features/settings/llm-profiles/provider-connections-manager";
import { AddModelsModal } from "#/components/features/settings/llm-profiles/add-models-modal";
import { useProviderConnectionModels } from "#/components/features/settings/llm-profiles/use-provider-connection-models";
import { useProviderConnections } from "#/hooks/query/use-provider-connections";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import { useProviderConnectionAvailability } from "#/hooks/use-provider-connection-availability";
import { useNavigation } from "#/context/navigation-context";
import { PROVIDER_CONNECTIONS_SEARCH } from "#/constants/settings-nav";

interface ProviderConnectionsSectionProps {
  profilesLoading: boolean;
}

export function ProviderConnectionsSection(
  props: ProviderConnectionsSectionProps,
) {
  const { canManageConnections } = useProviderConnectionAvailability();
  // Mount neither query until this backend can manage connections. Other
  // consumers can still fetch these lists independently for read-only use.
  return canManageConnections ? <ConnectionsContent {...props} /> : null;
}

function ConnectionsContent({
  profilesLoading,
}: ProviderConnectionsSectionProps) {
  const { data: connections = [], isLoading, error } = useProviderConnections();
  const { data: profilesData } = useLlmProfiles();
  const { linkedCountById, openAddModels, addModelsProps } =
    useProviderConnectionModels(profilesData?.profiles ?? []);
  const { currentSearch } = useNavigation();
  const section = useRef<HTMLDivElement>(null);

  // The route remounts the list for every navigation, even from /agents.
  // Wait for the list above us to settle before scrolling within the page.
  useEffect(() => {
    if (
      currentSearch === PROVIDER_CONNECTIONS_SEARCH &&
      !profilesLoading &&
      !isLoading
    ) {
      section.current?.scrollIntoView({ block: "start" });
    }
  }, [currentSearch, profilesLoading, isLoading]);

  return (
    <div ref={section} data-testid="provider-connections-management">
      <ProviderConnectionsManager
        connections={connections}
        linkedCountById={linkedCountById}
        isLoading={isLoading}
        loadError={error ?? null}
        onAddModels={openAddModels}
      />
      <AddModelsModal connections={connections} {...addModelsProps} />
    </div>
  );
}
