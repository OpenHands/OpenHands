import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  addCyberDomain,
  checkCyberDomain,
  confirmCyberAuthorization,
  removeCyberDomain,
} from "#/api/cloud/cyber-service.api";
import { CYBER_DOMAINS_QUERY_KEY } from "#/hooks/query/use-cyber-domains";

/**
 * Changes to the organization's domains. Each one reloads the list, whatever
 * its outcome: a check that failed still changed what the list shows.
 * Callers show their own error, in place.
 */
function useCyberDomainMutation<TVariables, TData>(
  mutationFn: (variables: TVariables) => Promise<TData>,
) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn,
    onSettled: () =>
      queryClient.invalidateQueries({ queryKey: [CYBER_DOMAINS_QUERY_KEY] }),
    meta: { disableToast: true },
  });
}

export const useAddCyberDomain = () => useCyberDomainMutation(addCyberDomain);

export const useCheckCyberDomain = () =>
  useCyberDomainMutation(checkCyberDomain);

export const useRemoveCyberDomain = () =>
  useCyberDomainMutation(removeCyberDomain);

export const useConfirmCyberAuthorization = () =>
  useCyberDomainMutation(
    ({ domainId, textVersion }: { domainId: string; textVersion: string }) =>
      confirmCyberAuthorization(domainId, textVersion),
  );
