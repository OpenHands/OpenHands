import type { ReactNode } from "react";
import { formControlTransitionClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

export const streamingFieldHighlightClassName =
  "rounded-xl ring-2 ring-[#D5C76B]/80 ring-offset-2 ring-offset-base shadow-[0_0_24px_rgba(213,199,107,0.24)]";

/** The ring a field wears while the setup agent is typing into it. */
export function streamingHighlightClassName(isStreaming: boolean) {
  return isStreaming ? streamingFieldHighlightClassName : undefined;
}

/**
 * A labelled setup-form control: the label, an optional suffix such as who
 * last changed it, the control, and any error under it. Shared by the
 * automation create/edit form and the template setup page.
 */
export function Field({
  label,
  showLabel = true,
  labelClassName,
  suffix,
  horizontal = false,
  isStreaming = false,
  errorText,
  children,
}: {
  label: string;
  showLabel?: boolean;
  labelClassName?: string;
  suffix?: string;
  horizontal?: boolean;
  isStreaming?: boolean;
  errorText?: string;
  children: ReactNode;
}) {
  return (
    <label
      data-streaming-active={isStreaming ? "true" : undefined}
      className={cn(
        "flex gap-2",
        horizontal ? "items-center" : "flex-col",
        streamingHighlightClassName(isStreaming),
      )}
    >
      {showLabel ? (
        <span
          className={cn(
            "flex shrink-0 items-center gap-2 text-sm",
            labelClassName,
          )}
        >
          <span>{label}</span>
          {suffix && (
            <span
              data-testid="automation-setup-field-suffix"
              className="font-normal text-muted"
            >
              {suffix}
            </span>
          )}
        </span>
      ) : null}
      <div className="min-w-0 flex-1">{children}</div>
      {errorText ? (
        <span role="alert" className="text-xs leading-5 text-warning">
          {errorText}
        </span>
      ) : null}
    </label>
  );
}

/** One selectable trigger kind (Schedule or Event). */
export function TriggerCard({
  icon,
  title,
  description,
  selected,
  onClick,
}: {
  icon: ReactNode;
  title: string;
  description: string;
  selected: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={selected}
      onClick={onClick}
      className={cn(
        "rounded-lg border px-3 py-2.5 text-left",
        formControlTransitionClassName,
        selected
          ? "border-interactive-hover bg-surface-raised text-content"
          : "border-border bg-transparent text-content hover:border-interactive-hover hover:bg-surface-raised",
      )}
    >
      <span className="flex items-start gap-2">
        <span className="mt-0.5 text-muted">{icon}</span>
        <span className="min-w-0">
          <span className="block text-sm font-medium">{title}</span>
          <span className="mt-1 block text-xs text-text-tertiary">
            {description}
          </span>
        </span>
      </span>
    </button>
  );
}
