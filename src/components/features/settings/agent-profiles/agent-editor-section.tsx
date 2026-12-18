import { useId, type ReactNode } from "react";
import { ChevronDown, type LucideIcon } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

interface AgentEditorSectionProps {
  testId: string;
  title: string;
  icon: LucideIcon;
  /** What the section holds now, shown while it is closed. */
  summary: ReactNode;
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  isDirty?: boolean;
  isOptional?: boolean;
  /** For content that owns form state, which closing must not throw away. */
  keepMounted?: boolean;
  children: ReactNode;
}

/** One row of the agent editor. The chevron row expands it in place. */
export function AgentEditorSection({
  testId,
  title,
  icon: Icon,
  summary,
  isOpen,
  onOpenChange,
  isDirty = false,
  isOptional = false,
  keepMounted = false,
  children,
}: AgentEditorSectionProps) {
  const { t } = useTranslation("openhands");
  const id = useId();
  return (
    <section data-testid={testId} aria-labelledby={`${id}-title`}>
      <h3>
        <button
          type="button"
          data-testid={`${testId}-toggle`}
          aria-expanded={isOpen}
          aria-controls={`${id}-panel`}
          aria-labelledby={`${id}-title`}
          aria-describedby={
            [isOptional && `${id}-optional`, !isOpen && `${id}-summary`]
              .filter(Boolean)
              .join(" ") || undefined
          }
          onClick={() => onOpenChange(!isOpen)}
          className={cn(
            "group flex w-full cursor-pointer items-start gap-4 px-4 py-4 text-left focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-focus",
            !isOpen && "hover:bg-interactive-hover-low",
          )}
        >
          <span className="grid min-w-0 flex-1 gap-2 @2xl:grid-cols-4 @2xl:gap-4">
            <span
              className={cn(
                "flex min-w-0 items-start gap-2.5 self-start text-sm",
                isOpen ? "font-medium text-contrast" : "text-text-secondary",
              )}
            >
              <Icon className="mt-0.5 size-4 shrink-0" aria-hidden />
              <span className="flex min-w-0 flex-col">
                <span className="flex min-w-0 items-center gap-2.5">
                  <span id={`${id}-title`} className="min-w-0">
                    {title}
                  </span>
                  {isDirty ? (
                    <span
                      role="img"
                      data-testid={`${testId}-dirty`}
                      aria-label={t(I18nKey.AUTOMATION_SETUP$UNSAVED_CHANGES)}
                      className="size-1.5 shrink-0 rounded-full bg-contrast"
                    />
                  ) : null}
                </span>
                {isOptional ? (
                  <span
                    id={`${id}-optional`}
                    className="font-normal text-sm text-tertiary-alt"
                  >
                    {t(I18nKey.COMMON$OPTIONAL)}
                  </span>
                ) : null}
              </span>
            </span>
            {isOpen ? null : (
              <span
                id={`${id}-summary`}
                data-testid={`${testId}-summary`}
                className="min-w-0 @2xl:col-span-3"
              >
                {summary}
              </span>
            )}
          </span>
          <ChevronDown
            aria-hidden
            className={cn(
              "size-5 shrink-0 text-muted transition-transform duration-150 group-hover:text-contrast motion-reduce:transition-none",
              isOpen && "rotate-180",
            )}
          />
        </button>
      </h3>
      <div
        id={`${id}-panel`}
        hidden={!isOpen}
        className={isOpen ? "flex flex-col gap-4 px-4 pb-5 pt-1" : undefined}
      >
        {isOpen || keepMounted ? children : null}
      </div>
    </section>
  );
}

const MAX_SUMMARY_NAMES = 8;

export function SectionSummary({
  text,
  detail,
  names = [],
}: {
  text?: string;
  detail?: string | null;
  names?: string[];
}) {
  const { t } = useTranslation("openhands");
  const hiddenCount = names.length - MAX_SUMMARY_NAMES;
  return (
    <span className="flex flex-col gap-2 text-sm">
      {text ? (
        <span className="flex flex-col gap-0.5">
          <span className="break-words text-contrast">{text}</span>
          {detail ? (
            <span className="line-clamp-2 break-words text-text-secondary">
              {detail}
            </span>
          ) : null}
        </span>
      ) : null}
      {names.length > 0 ? (
        <span className="flex flex-wrap gap-1.5">
          {names.slice(0, MAX_SUMMARY_NAMES).map((name) => (
            <span
              key={name}
              className="max-w-56 truncate rounded-md border border-border bg-surface-raised px-2 py-1 text-xs text-foreground"
            >
              {name}
            </span>
          ))}
          {hiddenCount > 0 ? (
            <span className="px-1 py-1 text-xs text-muted">
              {`+${hiddenCount}`}
            </span>
          ) : null}
        </span>
      ) : null}
      {!text && names.length === 0 ? (
        <span className="text-muted">
          {t(I18nKey.CONVERSATION$OVERVIEW_NONE)}
        </span>
      ) : null}
    </span>
  );
}
