import { useActiveBackend } from "#/contexts/active-backend-context";
import { useModelStore } from "#/stores/model-store";
import { isHomePickFor } from "#/stores/home-model-pick";

/** The pending Home model pick for the active backend/org, if any. */
export function useHomeModelPick(): string | null {
  const { backend, orgId } = useActiveBackend();
  return useModelStore((s) =>
    isHomePickFor(s.homeModelPick, backend.id, orgId)
      ? s.homeModelPick.profileName
      : null,
  );
}
