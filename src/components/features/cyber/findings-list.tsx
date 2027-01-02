import React from "react";
import { motion, useReducedMotion } from "framer-motion";
import { useTranslation } from "react-i18next";
import { ChevronDown, ChevronRight, GitPullRequest } from "lucide-react";
import type {
  CyberFinding,
  CyberSeverity,
} from "#/api/cloud/cyber-service.api";
import { AccordionPanel } from "#/components/features/diff-viewer/accordion-panel";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import {
  composerChipSelectedClassName,
  composerChipUnselectedClassName,
} from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";
import {
  ConfidenceBadge,
  FixStatusBadge,
  SEVERITY_LABEL_KEYS,
  SeverityBadge,
} from "./finding-badges";

const SEVERITIES: CyberSeverity[] = [
  "critical",
  "high",
  "medium",
  "low",
  "info",
];
const SELECTED_COUNT_KEY = "CYBER$SELECTED_COUNT";
const FADE_IN = { duration: 0.2, ease: "easeInOut" as const };

interface FindingsListProps {
  findings: CyberFinding[];
  /** Ids of findings whose fix was asked for and has not started yet. */
  queuedIds?: ReadonlySet<string>;
  /** Offered when fixes can be started from here. */
  onFix?: (findings: CyberFinding[]) => void;
  /**
   * Whether several findings can be chosen and fixed together. A test that
   * has not finished offers a fix for one finding at a time.
   */
  canFixSeveral?: boolean;
  onAsk?: (finding: CyberFinding) => void;
  onSetStatus: (finding: CyberFinding, status: CyberFinding["status"]) => void;
  /** Where the agent fixing a finding is working, to open it. */
  onOpenFix?: (finding: CyberFinding) => void;
}

/**
 * A security test's findings, most serious first. A finding opens in place
 * and answers four questions: what was found, why it matters, how to fix it,
 * and how sure the test is. Every text is shown as plain text: it came from a
 * site that was tested.
 */
export function FindingsList({
  findings,
  queuedIds,
  onFix,
  canFixSeveral = true,
  onAsk,
  onSetStatus,
  onOpenFix,
}: FindingsListProps) {
  const { t } = useTranslation("openhands");
  const reduceMotion = useReducedMotion();
  const [filter, setFilter] = React.useState<CyberSeverity | null>(null);
  const [openId, setOpenId] = React.useState<string | null>(null);
  // Null while findings are only read; a set while some are being chosen to fix.
  const [selected, setSelected] = React.useState<ReadonlySet<string> | null>(
    null,
  );

  const present = SEVERITIES.filter((severity) =>
    findings.some((finding) => finding.severity === severity),
  );
  const shown = filter
    ? findings.filter((finding) => finding.severity === filter)
    : findings;
  const canFix = (finding: CyberFinding) =>
    finding.status === "open" && !finding.fix && !queuedIds?.has(finding.id);

  const toggle = (finding: CyberFinding) =>
    setSelected((current) => {
      const next = new Set(current);
      if (!next.delete(finding.id)) next.add(finding.id);
      return next;
    });

  return (
    <div
      data-testid="cyber-findings-list"
      // Rows stack their title under the badges where the list is narrow.
      className="@container flex min-h-0 flex-col"
    >
      <div className="flex flex-wrap items-center gap-2 px-4 py-3">
        <div
          role="group"
          aria-label={t(I18nKey.CYBER$FILTER_FINDINGS)}
          className="flex flex-wrap items-center gap-2"
        >
          <button
            type="button"
            aria-pressed={filter === null}
            className={cn(
              filter === null
                ? composerChipSelectedClassName
                : composerChipUnselectedClassName,
              "h-7",
            )}
            onClick={() => setFilter(null)}
          >
            {t(I18nKey.CYBER$FILTER_ALL)}
            <span className="text-muted">{findings.length}</span>
          </button>
          {present.map((severity) => (
            <button
              key={severity}
              type="button"
              aria-pressed={filter === severity}
              data-testid={`cyber-findings-filter-${severity}`}
              className={cn(
                filter === severity
                  ? composerChipSelectedClassName
                  : composerChipUnselectedClassName,
                "h-7",
              )}
              onClick={() => setFilter(severity)}
            >
              {t(SEVERITY_LABEL_KEYS[severity])}
              <span className="text-muted">
                {
                  findings.filter((finding) => finding.severity === severity)
                    .length
                }
              </span>
            </button>
          ))}
        </div>
        {onFix && canFixSeveral && findings.some(canFix) ? (
          <div className="ml-auto flex items-center gap-3">
            {selected ? (
              <span role="status" className="text-xs text-muted">
                {t(SELECTED_COUNT_KEY, { count: selected.size })}
              </span>
            ) : null}
            {selected ? (
              <BrandButton
                type="button"
                variant="secondary"
                onClick={() => setSelected(null)}
              >
                {t(I18nKey.BUTTON$CANCEL)}
              </BrandButton>
            ) : null}
            <BrandButton
              type="button"
              variant="primary"
              testId="cyber-fix-findings"
              isDisabled={selected !== null && selected.size === 0}
              startContent={<GitPullRequest className="size-3.5" aria-hidden />}
              onClick={() => {
                if (!selected) {
                  setSelected(new Set());
                  return;
                }
                onFix(findings.filter((finding) => selected.has(finding.id)));
                setSelected(null);
              }}
            >
              {t(I18nKey.CYBER$FIX_FINDINGS)}
            </BrandButton>
          </div>
        ) : null}
      </div>

      <ul className="divide-y divide-border border-y border-border">
        {shown.map((finding) => {
          const isOpen = openId === finding.id;
          const Chevron = isOpen ? ChevronDown : ChevronRight;
          return (
            <motion.li
              key={finding.id}
              data-testid="cyber-finding"
              // A finding that arrives during a test fades in where it
              // belongs; the list does not jump.
              initial={reduceMotion ? false : { opacity: 0 }}
              animate={{ opacity: finding.status === "dismissed" ? 0.6 : 1 }}
              transition={FADE_IN}
            >
              <div
                className={cn(
                  "flex items-start gap-3 px-4 py-3 @md:items-center",
                  isOpen && "bg-base-secondary",
                )}
              >
                {selected ? (
                  <input
                    type="checkbox"
                    data-testid="cyber-finding-select"
                    aria-label={`${t(I18nKey.CYBER$SELECT_FINDING)}: ${finding.title}`}
                    className="size-4 shrink-0 accent-primary"
                    disabled={!canFix(finding)}
                    checked={selected.has(finding.id)}
                    onChange={() => toggle(finding)}
                  />
                ) : null}
                <button
                  type="button"
                  data-testid="cyber-finding-toggle"
                  aria-expanded={isOpen}
                  className="flex min-w-0 flex-1 cursor-pointer flex-wrap items-center gap-x-3 gap-y-1 text-left @md:flex-nowrap focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60"
                  onClick={() => setOpenId(isOpen ? null : finding.id)}
                >
                  {selected ? null : (
                    <Chevron
                      className="size-4 shrink-0 text-muted"
                      aria-hidden
                    />
                  )}
                  <SeverityBadge severity={finding.severity} />
                  <span className="flex min-w-0 basis-full flex-col @md:flex-1 @md:basis-0">
                    <span className="text-sm font-medium break-words text-foreground @md:truncate">
                      {finding.title}
                    </span>
                    <span className="truncate text-xs text-muted">
                      {finding.location}
                    </span>
                  </span>
                </button>
                {finding.status === "dismissed" ? (
                  <span
                    className="shrink-0 text-xs text-muted"
                    data-testid="cyber-finding-dismissed"
                  >
                    {t(I18nKey.CYBER$DISMISSED)}
                  </span>
                ) : null}
                {finding.fix || queuedIds?.has(finding.id) ? (
                  <button
                    type="button"
                    className="shrink-0 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60"
                    disabled={!finding.fix?.conversation_id || !onOpenFix}
                    onClick={() => onOpenFix?.(finding)}
                  >
                    <FixStatusBadge
                      fix={finding.fix}
                      isQueued={Boolean(queuedIds?.has(finding.id))}
                    />
                  </button>
                ) : (
                  <ConfidenceBadge confidence={finding.confidence} />
                )}
              </div>
              <AccordionPanel open={isOpen} testId="cyber-finding-details">
                <div className="flex flex-col gap-4 bg-base-secondary px-4 pb-4 pl-11">
                  <p className="whitespace-pre-wrap text-sm text-foreground">
                    {finding.summary}
                  </p>
                  {finding.evidence ? (
                    <pre className="overflow-x-auto rounded-lg border border-border bg-surface p-3 font-mono text-xs whitespace-pre-wrap text-foreground">
                      {finding.evidence}
                    </pre>
                  ) : null}
                  <dl className="grid grid-cols-4 gap-x-4 gap-y-2 text-sm">
                    {(
                      [
                        [I18nKey.CYBER$WHY_IT_MATTERS, finding.impact],
                        [I18nKey.CYBER$HOW_TO_FIX, finding.remediation],
                        [I18nKey.CYBER$HOW_SURE, finding.confidence_note],
                      ] as const
                    )
                      .filter(([, text]) => text)
                      .map(([labelKey, text]) => (
                        <div key={labelKey} className="contents">
                          <dt className="text-muted">{t(labelKey)}</dt>
                          <dd className="col-span-3 whitespace-pre-wrap text-foreground">
                            {text}
                          </dd>
                        </div>
                      ))}
                  </dl>
                  <div className="flex flex-wrap items-center gap-2">
                    {onFix && canFix(finding) ? (
                      <BrandButton
                        type="button"
                        variant="primary"
                        testId="cyber-finding-fix"
                        startContent={
                          <GitPullRequest className="size-3.5" aria-hidden />
                        }
                        onClick={() => onFix([finding])}
                      >
                        {t(I18nKey.CYBER$FIX_WITH_AGENT)}
                      </BrandButton>
                    ) : null}
                    {onAsk ? (
                      <BrandButton
                        type="button"
                        variant="secondary"
                        testId="cyber-finding-ask"
                        onClick={() => onAsk(finding)}
                      >
                        {t(I18nKey.CYBER$ASK_ABOUT_THIS)}
                      </BrandButton>
                    ) : null}
                    <BrandButton
                      type="button"
                      variant="tertiary"
                      className="bg-transparent text-muted hover:text-contrast"
                      testId="cyber-finding-dismiss"
                      onClick={() =>
                        onSetStatus(
                          finding,
                          finding.status === "open" ? "dismissed" : "open",
                        )
                      }
                    >
                      {t(
                        finding.status === "open"
                          ? I18nKey.CYBER$DISMISS
                          : I18nKey.CYBER$REOPEN,
                      )}
                    </BrandButton>
                  </div>
                </div>
              </AccordionPanel>
            </motion.li>
          );
        })}
      </ul>
    </div>
  );
}
