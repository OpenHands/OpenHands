import { useTranslation } from "react-i18next";
import { Check, Download, LoaderCircle, Lock, Square } from "lucide-react";
import type { CyberRun } from "#/api/cloud/cyber-service.api";
import { BrandButton } from "#/components/features/settings/brand-button";
import {
  useDownloadCyberReport,
  useStopCyberRun,
} from "#/hooks/mutation/use-cyber-run-mutations";
import { isCyberRunActive, useCyberRun } from "#/hooks/query/use-cyber-run";
import { useConversationId } from "#/hooks/use-conversation-id";
import { I18nKey } from "#/i18n/declaration";
import {
  statusToneBadgeClassName,
  statusToneBannerClassName,
  type StatusTone,
} from "#/utils/status-tone-classes";
import { useConversationStore } from "#/stores/conversation-store";
import { cn } from "#/utils/utils";

// On a narrow screen the header has room for the title and Stop only: the
// test's progress and its limits are in the chat right below.
const PILL =
  "hidden shrink-0 items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs whitespace-nowrap md:inline-flex";

/** The words and tone of a test's status. Unknown to this build: nothing. */
function describeStatus(
  run: CyberRun,
): { labelKey: I18nKey; tone: StatusTone | null } | null {
  switch (run.status) {
    case "starting":
      return { labelKey: I18nKey.CYBER$RUN_STARTING, tone: "info" };
    case "running":
      return { labelKey: I18nKey.CYBER$RUN_TESTING, tone: "info" };
    case "finished":
      return { labelKey: I18nKey.CYBER$RUN_FINISHED, tone: "success" };
    case "stopped":
      // The person's own stop is ordinary; any other stop needs attention.
      return run.stop_reason === "user"
        ? { labelKey: I18nKey.CYBER$RUN_STOPPED_BY_YOU, tone: null }
        : { labelKey: I18nKey.CYBER$RUN_STOPPED, tone: "danger" };
    case "failed":
      return { labelKey: I18nKey.CYBER$RUN_FAILED, tone: "danger" };
    default:
      // A newer server's status shows nothing rather than breaking the page.
      return null;
  }
}

// Always in view during a test, and unmistakably the way to end it.
const STOP_BUTTON_CLASS = cn(
  "h-8 hover:bg-danger-soft dark:border-danger/40",
  statusToneBannerClassName.danger,
);

/**
 * Beside a security test's title: the only hostname it can reach, and where
 * the test stands. Shown for the whole test, so its limits are always in view.
 */
export function CyberRunChips() {
  const { t } = useTranslation("openhands");
  const { conversationId } = useConversationId();
  const { data: run } = useCyberRun(conversationId);
  // Beside an open right panel the header is half as wide: the chip then
  // shows the hostname alone, and says the rest to a screen reader.
  const isCompact = useConversationStore((state) => state.isRightPanelShown);
  const status = run ? describeStatus(run) : null;
  if (!run || !status) return null;

  const { labelKey, tone } = status;
  const isActive = isCyberRunActive(run);
  const scope = t(I18nKey.CYBER$SCOPE_CHIP, { hostname: run.hostname });

  return (
    <>
      <span
        data-testid="cyber-run-scope"
        title={t(I18nKey.CYBER$SCOPE_HINT)}
        aria-label={scope}
        className={cn(PILL, "border border-border text-muted")}
      >
        <Lock className="size-3" aria-hidden />
        {isCompact ? run.hostname : scope}
      </span>
      <span
        role="status"
        data-testid="cyber-run-status"
        className={cn(
          PILL,
          tone ? statusToneBadgeClassName[tone] : "bg-tertiary text-muted",
        )}
      >
        {isActive ? (
          <LoaderCircle
            className="size-3 animate-spin motion-reduce:animate-none"
            aria-hidden
          />
        ) : null}
        {run.status === "finished" ? (
          <Check className="size-3" aria-hidden />
        ) : null}
        {t(labelKey)}
      </span>
    </>
  );
}

/** Stop test while it runs; afterwards, its report. */
export function CyberRunActions() {
  const { t } = useTranslation("openhands");
  const { conversationId } = useConversationId();
  const { data: run } = useCyberRun(conversationId);
  const stop = useStopCyberRun();
  const download = useDownloadCyberReport();
  const isCompact = useConversationStore((state) => state.isRightPanelShown);
  if (!run) return null;

  if (isCyberRunActive(run))
    return (
      <BrandButton
        type="button"
        variant="secondary"
        className={STOP_BUTTON_CLASS}
        testId="cyber-stop-test"
        isDisabled={stop.isPending}
        aria-busy={stop.isPending}
        startContent={<Square className="size-3.5" aria-hidden />}
        onClick={() => stop.mutate(run)}
      >
        {t(I18nKey.CYBER$STOP_TEST)}
      </BrandButton>
    );

  return (
    <BrandButton
      type="button"
      variant="secondary"
      testId="cyber-download-report"
      isDisabled={download.isPending}
      // Beside an open right panel there is room for the icon only.
      ariaLabel={t(I18nKey.CYBER$DOWNLOAD_REPORT)}
      className={cn("h-8", isCompact && "px-2")}
      startContent={<Download className="size-3.5" aria-hidden />}
      onClick={() => download.mutate(run)}
    >
      {isCompact ? null : t(I18nKey.CYBER$DOWNLOAD_REPORT)}
    </BrandButton>
  );
}
