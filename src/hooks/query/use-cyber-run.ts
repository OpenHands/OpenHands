import { useQuery } from "@tanstack/react-query";
import {
  getCyberRunForConversation,
  listCyberFindings,
  listCyberRunFindings,
  type CyberRun,
} from "#/api/cloud/cyber-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { getActiveFlavor } from "#/flavors/registry";
import { getErrorStatus } from "#/hooks/query/use-settings";

export const CYBER_RUN_QUERY_KEY = "cyber-run";
export const CYBER_FINDINGS_QUERY_KEY = "cyber-findings";

/** How often a running test is asked about, so new findings show up by themselves. */
const RUNNING_INTERVAL_MS = 4000;
/** How often a test with a fix in progress is asked about. */
const FIXING_INTERVAL_MS = 15000;

const isCyber = () => getActiveFlavor()?.id === "cyber";

export const isCyberRunActive = (run: CyberRun | null | undefined) =>
  run?.status === "starting" || run?.status === "running";

/**
 * The security test of a conversation, or null for a Cyber conversation that
 * is not a test (an agent fixing a finding). Idle outside Cyber. While the
 * test runs the answer is refreshed, so a stop or an end shows by itself.
 */
export function useCyberRun(conversationId: string | null | undefined) {
  const { backend, orgId } = useActiveBackend();

  return useQuery({
    queryKey: [CYBER_RUN_QUERY_KEY, backend.id, orgId, conversationId],
    queryFn: async () => {
      try {
        return await getCyberRunForConversation(conversationId!);
      } catch (error) {
        if (getErrorStatus(error) === 404) return null;
        throw error;
      }
    },
    enabled:
      isCyber() &&
      backend.kind === "cloud" &&
      Boolean(conversationId) &&
      !conversationId?.startsWith("task-"),
    refetchInterval: (query) =>
      isCyberRunActive(query.state.data) ? RUNNING_INTERVAL_MS : false,
    meta: { disableToast: true },
  });
}

/** A test's findings, most serious first. Refreshed while the test or a fix runs. */
export function useCyberRunFindings(run: CyberRun | null | undefined) {
  const { backend, orgId } = useActiveBackend();
  const active = isCyberRunActive(run);

  return useQuery({
    queryKey: [CYBER_FINDINGS_QUERY_KEY, backend.id, orgId, run?.id],
    queryFn: () => listCyberRunFindings(run!.id),
    enabled: isCyber() && backend.kind === "cloud" && Boolean(run?.id),
    refetchInterval: (query) => {
      if (active) return RUNNING_INTERVAL_MS;
      const fixing = query.state.data?.items.some(
        (finding) => finding.fix?.status === "working",
      );
      return fixing ? FIXING_INTERVAL_MS : false;
    },
    meta: { disableToast: true },
  });
}

/** Every finding of the organization's security tests. */
export function useCyberFindings() {
  const { backend, orgId } = useActiveBackend();

  return useQuery({
    queryKey: [CYBER_FINDINGS_QUERY_KEY, backend.id, orgId, "all"],
    queryFn: listCyberFindings,
    enabled: isCyber() && backend.kind === "cloud",
    meta: { disableToast: true },
  });
}
