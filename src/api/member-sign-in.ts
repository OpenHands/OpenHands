import {
  getRegisteredBackends,
  setActiveSelection,
  setRegisteredBackends,
} from "./backend-registry/active-store";
import {
  MEMBER_BACKEND_ID,
  SEEDED_DEFAULT_BACKEND_ID,
  makeMemberLocalBackend,
} from "./backend-registry/default-backend";
import type { Backend } from "./backend-registry/types";
import { membersService } from "./members-service/members-service.api";
import type { MemberSession } from "./members-service/members-service.types";

/**
 * Member sign-in on this Canvas host (auth/index.mjs, served by the front).
 * A signed-in member holds only the
 * host's session cookie. The host checks it on every request it forwards to
 * the agent-server and sends a short-lived token in its place, so the page
 * needs no API key: none is typed, stored or sent.
 *
 * Asks the host through the Members page's service (`/auth/me`).
 */

export const MEMBER_SIGN_IN_PATH = "/auth/sign-in";

/**
 * - `writer` / `reader`: a member is signed in with that role (Guest is a
 *   reader); backend calls carry it.
 * - `signed_out`: this host has member sign-in and nobody is signed in.
 * - `unavailable`: no member sign-in here (key-only or local mode).
 */
export type MemberSignIn = "writer" | "reader" | "signed_out" | "unavailable";

export async function getMemberSignIn(): Promise<MemberSignIn> {
  let session: MemberSession;
  try {
    session = await membersService.getMemberSession();
  } catch {
    // The host's answer says nothing either way: keep the key screen.
    return "unavailable";
  }
  if (!session.signInAvailable) return "unavailable";
  if (!session.member) return "signed_out";
  registerMemberBackend();
  return session.member.role === "write" ? "writer" : "reader";
}

/**
 * Point the page at the member backend: this origin's agent-server, keyless.
 * Without a baked key the launcher seeds no backend, so a member's first
 * visit adds it. A key saved before member sign-in is dropped from it (the
 * host would forward a stale or shared key as it is, instead of the
 * member's token); backends on other hosts are left as they are.
 */
function registerMemberBackend(): void {
  const backends = getRegisteredBackends();
  const origin = typeof window === "undefined" ? null : window.location.origin;
  const isThisHost = (b: Backend) =>
    b.kind === "local" && !b.marsSessionId && b.host === origin;
  if (backends.some(isThisHost)) {
    if (backends.some((b) => isThisHost(b) && b.apiKey)) {
      setRegisteredBackends(
        backends.map((b) => (isThisHost(b) ? { ...b, apiKey: "" } : b)),
      );
    }
    return;
  }
  const taken = new Set(backends.map((b) => b.id));
  let id = SEEDED_DEFAULT_BACKEND_ID;
  for (let n = 1; taken.has(id); n += 1) {
    id = n === 1 ? MEMBER_BACKEND_ID : `${MEMBER_BACKEND_ID}-${n}`;
  }
  const backend = makeMemberLocalBackend(id);
  if (!backend) return;
  setRegisteredBackends([...backends, backend]);
  if (backends.length === 0) {
    setActiveSelection({ backendId: backend.id, orgId: null });
  }
}

/** The active backend is this page's own agent-server, reached keylessly. */
export function isMemberHostBackend(backend: Backend): boolean {
  return (
    typeof window !== "undefined" &&
    backend.kind === "local" &&
    !backend.marsSessionId &&
    !backend.apiKey &&
    backend.host === window.location.origin
  );
}

export function buildMemberSignInRedirect(
  returnTo = typeof window === "undefined"
    ? "/"
    : `${window.location.pathname}${window.location.search}${window.location.hash}`,
): string {
  return `${MEMBER_SIGN_IN_PATH}?${new URLSearchParams({ return_to: returnTo }).toString()}`;
}

export function redirectToMemberSignIn(): void {
  if (typeof window === "undefined") return;
  window.location.assign(buildMemberSignInRedirect());
}
