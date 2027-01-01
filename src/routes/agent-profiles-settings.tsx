import { PROVIDER_CONNECTIONS_HASH } from "#/constants/settings-nav";
import { Navigate, useLocation } from "react-router";
import { AgentProfilesLocalView } from "#/components/features/settings/agent-profiles";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";

export default function AgentsRoute() {
  const agentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  const location = useLocation();
  if (!agentProfilesAvailable) return <Navigate to="/settings" replace />;

  return (
    <main
      data-testid="agents-page"
      className={`${settingsLikeMainScrollClassName} h-full`}
    >
      <div className="mx-auto flex w-full min-w-0 max-w-200 flex-col gap-6">
        <AgentProfilesLocalView
          key={location.key}
          scrollToConnections={location.hash === PROVIDER_CONNECTIONS_HASH}
        />
      </div>
    </main>
  );
}
