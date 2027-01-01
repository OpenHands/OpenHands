import { useMutation, useQueryClient } from "@tanstack/react-query";
import { membersService } from "#/api/members-service/members-service.api";
import type {
  CreateInviteRequest,
  MemberRole,
  MemberUpdate,
} from "#/api/members-service/members-service.types";
import { MEMBERS_QUERY_KEYS } from "#/hooks/query/query-keys";

/**
 * Changes to members and invites. Each reads the list again when it settles,
 * whether the host took the change or refused it, so the page always shows
 * the host's state rather than a guess. A refusal is toasted with the host's
 * own reason by the query client, unless the form shows it in place.
 */
function useInvalidateMembers() {
  const queryClient = useQueryClient();
  return () =>
    queryClient.invalidateQueries({ queryKey: MEMBERS_QUERY_KEYS.all });
}

export const useUpdateMember = () => {
  const invalidate = useInvalidateMembers();
  return useMutation({
    mutationFn: ({ id, update }: { id: string; update: MemberUpdate }) =>
      membersService.updateMember(id, update),
    onSettled: invalidate,
  });
};

export const useRevokeMemberSessions = () => {
  const invalidate = useInvalidateMembers();
  return useMutation({
    mutationFn: (id: string) => membersService.revokeMemberSessions(id),
    onSettled: invalidate,
  });
};

export const useCreateInvite = () => {
  const invalidate = useInvalidateMembers();
  return useMutation({
    mutationFn: (invite: CreateInviteRequest) =>
      membersService.createInvite(invite),
    onSettled: invalidate,
    // The invite form says why in place.
    meta: { disableToast: true },
  });
};

export const useRevokeInvite = () => {
  const invalidate = useInvalidateMembers();
  return useMutation({
    mutationFn: (id: string) => membersService.revokeInvite(id),
    onSettled: invalidate,
  });
};

export const useCreateAgent = () => {
  const invalidate = useInvalidateMembers();
  return useMutation({
    mutationFn: (agent: { name: string; role: MemberRole }) =>
      membersService.createAgent(agent),
    onSettled: invalidate,
  });
};
