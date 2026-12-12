import { useTranslation } from "react-i18next";
import CheckIcon from "#/icons/checkmark.svg?react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

export interface ChatInputEffortOption {
  /** `null` selects the model / agent default. */
  value: string | null;
  label: string;
  testId: string;
}

const EFFORT_DESCRIPTION_KEYS: Record<string, I18nKey> = {
  none: I18nKey.CHAT$REASONING_EFFORT_NONE_DESCRIPTION,
  low: I18nKey.CHAT$REASONING_EFFORT_LOW_DESCRIPTION,
  medium: I18nKey.CHAT$REASONING_EFFORT_MEDIUM_DESCRIPTION,
  high: I18nKey.CHAT$REASONING_EFFORT_HIGH_DESCRIPTION,
  xhigh: I18nKey.CHAT$REASONING_EFFORT_XHIGH_DESCRIPTION,
  max: I18nKey.CHAT$REASONING_EFFORT_MAX_DESCRIPTION,
};

function getEffortDescriptionKey(
  value: string | null,
  isDefault: boolean,
): I18nKey | null {
  if (isDefault) return I18nKey.CHAT$REASONING_EFFORT_DEFAULT_DESCRIPTION;
  return value ? (EFFORT_DESCRIPTION_KEYS[value.toLowerCase()] ?? null) : null;
}

export interface ChatInputEffortOptionsProps {
  testId: string;
  /** The default option, listed first, followed by the explicit levels. */
  defaultOption: ChatInputEffortOption | null;
  options: ChatInputEffortOption[];
  selectedValue: string | null;
  disabled?: boolean;
  onSelect: (value: string | null) => void;
}

/**
 * The reasoning-effort choices for the active model: Default first, then each
 * level with a one-line description. Rendered inside the docked flyout on wide
 * layouts and inside the effort section of the compact (one-section) layout.
 */
export function ChatInputEffortOptions({
  testId,
  defaultOption,
  options,
  selectedValue,
  disabled = false,
  onSelect,
}: ChatInputEffortOptionsProps) {
  const { t } = useTranslation("openhands");
  const rows = defaultOption
    ? [
        { ...defaultOption, isDefault: true },
        ...options.map((o) => ({ ...o, isDefault: false })),
      ]
    : options.map((o) => ({ ...o, isDefault: false }));

  return (
    <div
      role="group"
      aria-label={t(I18nKey.SCHEMA$LLM$REASONING_EFFORT$LABEL)}
      data-testid={testId}
      className={cn("flex flex-col gap-0.5", disabled && "opacity-60")}
    >
      {rows.map((row) => {
        const isSelected = row.value === selectedValue;
        const descriptionKey = getEffortDescriptionKey(
          row.value,
          row.isDefault,
        );
        return (
          <button
            key={row.value ?? "default"}
            type="button"
            title={row.label}
            data-testid={row.testId}
            aria-pressed={isSelected}
            disabled={disabled}
            onClick={(event) => {
              event.preventDefault();
              event.stopPropagation();
              if (!isSelected) onSelect(row.value);
            }}
            className={cn(
              "flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left transition-colors",
              disabled
                ? "cursor-not-allowed"
                : "cursor-pointer hover:bg-interactive-hover-low",
              isSelected && "bg-interactive-selected text-contrast",
            )}
          >
            <span className="min-w-0">
              <span className="block truncate font-medium">{row.label}</span>
              {descriptionKey && (
                <span className="block truncate text-2xs leading-4 text-muted">
                  {t(descriptionKey)}
                </span>
              )}
            </span>
            {isSelected && (
              <CheckIcon
                width={14}
                height={14}
                className="shrink-0"
                aria-hidden
              />
            )}
          </button>
        );
      })}
    </div>
  );
}

interface ChatInputEffortFlyoutProps extends ChatInputEffortOptionsProps {
  modelLabel: string | null;
  align: "top" | "bottom";
}

/**
 * Focus-Forward "3rd flyout" reasoning-effort panel docked beside the combined
 * Agent + Model popover on wide layouts.
 */
export function ChatInputEffortFlyout({
  modelLabel,
  align,
  ...optionsProps
}: ChatInputEffortFlyoutProps) {
  const { t } = useTranslation("openhands");

  return (
    <div
      className={cn(
        "absolute left-full ml-1.5 w-48 rounded-xl border border-border bg-overlay p-1.5 text-xs text-foreground shadow-lg",
        align === "bottom"
          ? "bottom-0 agent-model-popover-max-height overflow-y-auto"
          : "top-0",
      )}
    >
      <div className="mb-1 border-b border-divider px-2 pt-1 pb-1.5">
        <div className="menu-caption-text font-semibold uppercase tracking-wide text-muted leading-4">
          {t(I18nKey.SCHEMA$LLM$REASONING_EFFORT$LABEL)}
        </div>
        {modelLabel && (
          <div
            className="mt-0.5 truncate font-mono text-2xs text-contrast"
            title={modelLabel}
          >
            {modelLabel}
          </div>
        )}
      </div>
      <ChatInputEffortOptions {...optionsProps} />
    </div>
  );
}
