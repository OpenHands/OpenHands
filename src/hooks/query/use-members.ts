import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  isAuthRefusal,
  membersService,
} from "#/api/members-service/members-service.api";
import { MEMBERS_QUERY_KEYS } from "./query-keys";

const memberSessionQuery = {
  queryKey: MEMBERS_QUERY_KEYS.currentMember,
  queryFn: () => membersService.getMemberSession(),
  staleTime: 1000 * 60,
  retry: false,
  // Read on every settings page for the nav; the Members page says so in
  // place, and a failed refresh keeps the cached session.
  meta: { disableToast: true },
};

/**
 * Whether this Canvas host has member sign-in, and who is signed in. The
 * Members page tells "signed out" apart from "no member sign-in here".
 */
export const useMemberSession = ({
  refetchInterval,
}: { refetchInterval?: number } = {}) =>
  useQuery({ ...memberSessionQuery, refetchInterval });

/**
 * The member signed in to this Canvas host, or null when the host has no
 * member sign-in (key-only or local mode) or nobody is signed in. Gates the
 * Members page's nav and command-menu entries.
 */
export const useCurrentMember = () =>
  useQuery({ ...memberSessionQuery, select: (session) => session.member });

/**
 * A member-data query that, when the host refuses it (the session ended, or
 * the role was lowered elsewhere), asks who is signed in again, so the page
 * drops to what the member may see now instead of showing what it loaded
 * under the old session.
 */
function useRecheckSessionOnRefusal() {
  const queryClient = useQueryClient();
  return async <T>(load: () => Promise<T>): Promise<T> => {
    try {
      return await load();
    } catch (error) {
      if (isAuthRefusal(error)) {
        void queryClient.invalidateQueries({
          queryKey: MEMBERS_QUERY_KEYS.currentMember,
        });
      }
      throw error;
    }
  };
}

export const useMembers = (enabled = true) => {
  const recheck = useRecheckSessionOnRefusal();
  return useQuery({
    queryKey: MEMBERS_QUERY_KEYS.list,
    queryFn: () => recheck(() => membersService.listMembers()),
    enabled,
    // The page says so in place.
    meta: { disableToast: true },
    // "Signed in now" goes stale as sessions start and end elsewhere.
    refetchInterval: 1000 * 30,
  });
};

/** Pending invites; only write members may list them. */
export const useMemberInvites = (enabled: boolean) => {
  const recheck = useRecheckSessionOnRefusal();
  return useQuery({
    queryKey: MEMBERS_QUERY_KEYS.invites,
    queryFn: () => recheck(() => membersService.listInvites()),
    enabled,
    meta: { disableToast: true },
  });
};

/** A GitHub account by login, to confirm before inviting it; null if none. */
export const useGitHubUserLookup = (login: string | null) =>
  useQuery({
    queryKey: MEMBERS_QUERY_KEYS.githubUser(login ?? ""),
    queryFn: () => membersService.lookupGitHubUser(login ?? ""),
    enabled: !!login,
    staleTime: 1000 * 60 * 5,
    retry: false,
    // The invite form says so in place.
    meta: { disableToast: true },
  });
