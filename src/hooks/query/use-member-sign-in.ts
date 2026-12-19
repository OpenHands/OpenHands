import { useQuery } from "@tanstack/react-query";
import { getMemberSignIn, isMemberHostBackend } from "#/api/member-sign-in";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { QUERY_KEYS } from "./query-keys";

/**
 * Who is signed in to this Canvas host, as the app's root gate sees it.
 * The root asks (`enabled`); other components read its answer.
 */
export const memberSignInQueryOptions = {
  queryKey: QUERY_KEYS.MEMBER_SIGN_IN,
  queryFn: getMemberSignIn,
  retry: false,
  staleTime: 1000 * 60 * 5,
  meta: { disableToast: true },
};

/** Who is signed in to this host, as the app's root gate sees it. */
export const useMemberSignIn = (enabled = false) =>
  useQuery({ ...memberSignInQueryOptions, enabled });

/**
 * A read member (Guest included) on this host's own agent-server. They
 * cannot change settings, so first-run setup (onboarding, the getting
 * started checklist) is not for them.
 */
export function useIsReadMember(): boolean {
  const { data } = useMemberSignIn();
  const { backend } = useActiveBackend();
  return data === "reader" && isMemberHostBackend(backend);
}
