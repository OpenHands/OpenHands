import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  downloadCyberRunReport,
  setCyberFindingStatus,
  stopCyberRun,
  type CyberFinding,
  type CyberRun,
} from "#/api/cloud/cyber-service.api";
import {
  CYBER_FINDINGS_QUERY_KEY,
  CYBER_RUN_QUERY_KEY,
} from "#/hooks/query/use-cyber-run";
import { downloadBlob } from "#/utils/utils";

/** Stop a security test. The test's state is reloaded whatever the answer. */
export function useStopCyberRun() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (run: CyberRun) => stopCyberRun(run.id),
    onSettled: () =>
      Promise.all([
        queryClient.invalidateQueries({ queryKey: [CYBER_RUN_QUERY_KEY] }),
        queryClient.invalidateQueries({ queryKey: [CYBER_FINDINGS_QUERY_KEY] }),
      ]),
  });
}

/** Dismiss a finding, or open it again. */
export function useSetCyberFindingStatus() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({
      finding,
      status,
    }: {
      finding: CyberFinding;
      status: CyberFinding["status"];
    }) => setCyberFindingStatus(finding.id, status),
    onSettled: () =>
      queryClient.invalidateQueries({ queryKey: [CYBER_FINDINGS_QUERY_KEY] }),
  });
}

/** Save a test's findings as a Markdown file. */
export function useDownloadCyberReport() {
  return useMutation({
    mutationFn: async (run: CyberRun) => {
      const report = await downloadCyberRunReport(run.id);
      downloadBlob(report, `security-test-${run.hostname}.md`);
    },
  });
}
