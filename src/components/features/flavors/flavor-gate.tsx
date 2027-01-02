import type { ReactNode } from "react";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { getActiveFlavor } from "#/flavors/registry";
import type { FlavorDefinition } from "#/flavors/types";
import { useEnabledFlavors } from "#/hooks/query/use-enabled-flavors";
import { FlavorNotAvailable } from "./flavor-not-available";

/**
 * Lets the app render under a flavor's mount only when the server says the
 * signed-in user may open that flavor. At the build's own path there is no
 * flavor, and the app renders exactly as it does without this gate.
 */
export function FlavorGate({ children }: { children: ReactNode }) {
  const flavor = getActiveFlavor();
  if (!flavor) return children;

  return <FlavorAvailability flavor={flavor}>{children}</FlavorAvailability>;
}

function FlavorAvailability({
  flavor,
  children,
}: {
  flavor: FlavorDefinition;
  children: ReactNode;
}) {
  const { backend } = useActiveBackend();
  const enabledFlavors = useEnabledFlavors();

  // Flavors exist on Cloud only. Anything but a clear yes is a no.
  if (backend.kind !== "cloud") return <FlavorNotAvailable flavor={flavor} />;

  if (enabledFlavors.isLoading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-canvas-base">
        <LoadingSpinner size="large" />
      </div>
    );
  }

  return enabledFlavors.data?.includes(flavor.id) ? (
    children
  ) : (
    <FlavorNotAvailable flavor={flavor} />
  );
}
