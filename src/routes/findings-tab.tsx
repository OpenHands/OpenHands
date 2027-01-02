import React from "react";
import { useTranslation } from "react-i18next";
import { List, ShieldCheck } from "lucide-react";
import type { CyberFinding } from "#/api/cloud/cyber-service.api";
import { ErrorState } from "#/components/features/automations/error-state";
import { ConversationTabEmptyState } from "#/components/features/conversation/conversation-tab-empty-state";
import { FindingsList } from "#/components/features/cyber/findings-list";
import {
  FixFindingsDialog,
  type FixTarget,
} from "#/components/features/cyber/fix-findings-dialog";
import { useNavigation } from "#/context/navigation-context";
import { useCreateConversation } from "#/hooks/mutation/use-create-conversation";
import { useSetCyberFindingStatus } from "#/hooks/mutation/use-cyber-run-mutations";
import {
  CYBER_FINDINGS_QUERY_KEY,
  isCyberRunActive,
  useCyberRun,
  useCyberRunFindings,
} from "#/hooks/query/use-cyber-run";
import { useConversationId } from "#/hooks/use-conversation-id";
import { I18nKey } from "#/i18n/declaration";
import { useConversationStore } from "#/stores/conversation-store";
import { useQueryClient } from "@tanstack/react-query";
import { displayErrorToast } from "#/utils/custom-toast-handlers";

/**
 * The right panel of a security test: its findings, most serious first, as
 * they are found. From here a finding can be asked about, dismissed, or
 * handed to an agent that fixes it in a repository.
 */
function FindingsTab() {
  const { t } = useTranslation("openhands");
  const { conversationId } = useConversationId();
  const { navigate } = useNavigation();
  const queryClient = useQueryClient();
  const runQuery = useCyberRun(conversationId);
  const run = runQuery.data;
  const findingsQuery = useCyberRunFindings(run);
  const setStatus = useSetCyberFindingStatus();
  const { mutateAsync: createConversation } = useCreateConversation({
    disableToast: true,
  });
  // A Cyber conversation that is not a security test is an agent fixing a
  // finding. It has no findings of its own: its work is in the files.
  const isNotATest = runQuery.isSuccess && !run;
  const setSelectedTab = useConversationStore((state) => state.setSelectedTab);
  React.useEffect(() => {
    if (isNotATest) setSelectedTab("files");
  }, [isNotATest, setSelectedTab]);
  const [toFix, setToFix] = React.useState<CyberFinding[] | null>(null);
  const [queuedIds, setQueuedIds] = React.useState<ReadonlySet<string>>(
    new Set(),
  );

  // One agent per finding, one after another, so a repository is not hit by
  // several clones at once. Each start is approved by the server.
  const startFixes = async (findings: CyberFinding[], target: FixTarget) => {
    setToFix(null);
    setQueuedIds(new Set(findings.map((finding) => finding.id)));
    for (const finding of findings) {
      try {
        await createConversation({
          query: t(I18nKey.CYBER$FIX_PROMPT),
          cyberFixFindingId: finding.id,
          repository: {
            name: target.repository.full_name,
            gitProvider: target.provider ?? target.repository.git_provider,
            branch: target.branch.name,
          },
          entryPoint: "cyber_fix_findings",
        });
      } catch {
        displayErrorToast(t(I18nKey.CYBER$FIX_START_FAILED));
      }
      setQueuedIds((current) => {
        const next = new Set(current);
        next.delete(finding.id);
        return next;
      });
      await queryClient.invalidateQueries({
        queryKey: [CYBER_FINDINGS_QUERY_KEY],
      });
    }
  };

  if (runQuery.isLoading || (run && findingsQuery.isLoading))
    return (
      <div
        data-testid="cyber-findings-loading"
        className="skeleton-stagger flex flex-col gap-3 p-4"
        aria-busy
      >
        {[0, 1, 2, 3].map((row) => (
          <div key={row} className="skeleton h-12 rounded-xl" />
        ))}
      </div>
    );

  if (runQuery.isError || findingsQuery.isError)
    return (
      <ErrorState
        title={`${t(I18nKey.CYBER$FINDINGS_LOAD_ERROR_TITLE)}. ${t(I18nKey.CYBER$FINDINGS_LOAD_ERROR_BODY)}`}
        onRetry={() => {
          runQuery.refetch();
          findingsQuery.refetch();
        }}
      />
    );

  const findings = findingsQuery.data?.items ?? [];
  const isActive = isCyberRunActive(run);

  if (!run) return null;

  if (findings.length === 0 && isActive)
    return (
      <ConversationTabEmptyState icon={<List aria-hidden />}>
        <span className="text-base font-semibold text-foreground">
          {t(I18nKey.CYBER$FINDINGS_EMPTY_TITLE)}
        </span>
        <span className="text-sm text-muted">
          {t(I18nKey.CYBER$FINDINGS_EMPTY_BODY)}
        </span>
      </ConversationTabEmptyState>
    );

  if (findings.length === 0)
    return (
      <ConversationTabEmptyState icon={<ShieldCheck aria-hidden />}>
        <span className="text-base font-semibold text-foreground">
          {t(I18nKey.CYBER$NO_ISSUES_TITLE)}
        </span>
        <span className="text-sm text-muted">
          {t(I18nKey.CYBER$NO_ISSUES_BODY, { hostname: run.hostname })}
        </span>
      </ConversationTabEmptyState>
    );

  return (
    <div
      data-testid="cyber-findings-tab"
      className="custom-scrollbar-always flex h-full flex-col overflow-y-auto"
    >
      <FindingsList
        findings={findings}
        queuedIds={queuedIds}
        onFix={setToFix}
        canFixSeveral={run.status === "finished"}
        onAsk={(finding) =>
          useConversationStore
            .getState()
            .setMessageToSend(
              t(I18nKey.CYBER$ASK_PROMPT, { title: finding.title }),
            )
        }
        onSetStatus={(finding, status) => setStatus.mutate({ finding, status })}
        onOpenFix={(finding) =>
          finding.fix?.conversation_id &&
          navigate(`/conversations/${finding.fix.conversation_id}`)
        }
      />
      {isActive ? (
        <div role="status" className="flex flex-col gap-3 px-4 py-4">
          <div className="skeleton h-10 rounded-xl" aria-hidden />
          <p className="text-xs text-muted">
            {t(I18nKey.CYBER$STILL_CHECKING)}
          </p>
        </div>
      ) : null}
      {toFix ? (
        <FixFindingsDialog
          hostname={run.hostname}
          findings={toFix}
          onCancel={() => setToFix(null)}
          onStart={(target) => startFixes(toFix, target)}
        />
      ) : null}
    </div>
  );
}

export default FindingsTab;
