import { type HomeModelPick, useModelStore } from "#/stores/model-store";

// The Home model pick for the next launch from one (backendId, orgId). The
// model store owns it; only composers that opt in through
// `HomeModelPickOwnerProvider` (the Home launcher) write it, and only
// `HomeChatLauncher` consumes it, so other launches (`/new`, child
// conversations, onboarding, automation setup) neither set nor use it, and a
// pick on one environment never carries over to another.

export const isHomePickFor = (
  pick: HomeModelPick | null | undefined,
  backendId: string,
  orgId: string | null | undefined,
): pick is HomeModelPick =>
  !!pick && pick.backendId === backendId && pick.orgId === (orgId ?? null);

export function markHomeModelPick(
  backendId: string,
  orgId: string | null | undefined,
  profileName: string,
): void {
  useModelStore.getState().setHomeModelPick({
    backendId,
    orgId: orgId ?? null,
    profileName,
  });
}

/** The LLM profile picked on Home for this backend/org's next launch. */
export function getPendingHomeModelPick(
  backendId: string,
  orgId?: string | null,
): string | null {
  const pick = useModelStore.getState().homeModelPick;
  return isHomePickFor(pick, backendId, orgId) ? pick.profileName : null;
}

export function hasPendingHomeModelPick(
  backendId: string,
  orgId?: string | null,
): boolean {
  return getPendingHomeModelPick(backendId, orgId) !== null;
}

/**
 * Clear the pick. With a backend it clears only that backend/org's pick, and
 * with a profile name only while that same pick is still pending, so a newer
 * pick made while a launch was in flight survives that launch.
 */
export function clearPendingHomeModelPick(
  backendId?: string,
  orgId?: string | null,
  profileName?: string,
): void {
  const { homeModelPick, setHomeModelPick } = useModelStore.getState();
  if (
    backendId === undefined ||
    (isHomePickFor(homeModelPick, backendId, orgId) &&
      (profileName === undefined || homeModelPick.profileName === profileName))
  ) {
    setHomeModelPick(null);
  }
}

/**
 * Move this backend/org's pending pick onto an accepted Cloud start task
 * (`task-{id}`). The next unrelated Home launch then runs the saved model,
 * while the task can still hand its pick back to a retry of itself.
 */
export function reserveHomeModelPickForTask(
  taskConversationId: string,
  backendId: string,
  orgId: string | null | undefined,
  profileName: string,
): void {
  useModelStore.getState().setHomeModelPickForTask(taskConversationId, {
    backendId,
    orgId: orgId ?? null,
    profileName,
  });
  clearPendingHomeModelPick(backendId, orgId, profileName);
}

/** The task started (READY): its pick has been used. */
export function releaseHomeModelPickForTask(taskConversationId: string): void {
  const state = useModelStore.getState();
  if (taskConversationId in state.homeModelPickByTask) {
    state.setHomeModelPickForTask(taskConversationId, null);
  }
}

/**
 * The failed task is being edited for a retry from Home: make its pick the
 * pending Home pick again for the backend/org it was made on.
 */
export function restoreHomeModelPickForTask(taskConversationId: string): void {
  const state = useModelStore.getState();
  const pick = state.homeModelPickByTask[taskConversationId];
  if (!pick) return;
  state.setHomeModelPickForTask(taskConversationId, null);
  state.setHomeModelPick(pick);
}
