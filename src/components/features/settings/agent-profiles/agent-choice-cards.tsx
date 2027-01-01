import type { KeyboardEvent } from "react";
import { cn } from "#/utils/utils";

export interface AgentChoice<T extends string> {
  value: T;
  label: string;
  description?: string;
}

interface AgentChoiceCardsProps<T extends string> {
  /** The group's test id; each card's is `<optionTestId>-<value>`. */
  testId: string;
  optionTestId?: string;
  label: string;
  choices: AgentChoice<T>[];
  value: T;
  onChange: (value: T) => void;
  isDisabled?: boolean;
}

const STEP_BY_KEY: Record<string, number> = {
  ArrowDown: 1,
  ArrowRight: 1,
  ArrowUp: -1,
  ArrowLeft: -1,
};

/** A short, always-answered choice, such as "everything" or "only these". */
export function AgentChoiceCards<T extends string>({
  testId,
  optionTestId = testId,
  label,
  choices,
  value,
  onChange,
  isDisabled = false,
}: AgentChoiceCardsProps<T>) {
  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = STEP_BY_KEY[event.key];
    if (!step || isDisabled) return;
    event.preventDefault();
    const index = choices.findIndex((choice) => choice.value === value);
    const next = (index + step + choices.length) % choices.length;
    onChange(choices[next].value);
    event.currentTarget
      .querySelectorAll<HTMLButtonElement>("button")
      [next]?.focus();
  };

  return (
    <div
      role="radiogroup"
      tabIndex={-1}
      aria-label={label}
      data-testid={testId}
      onKeyDown={handleKeyDown}
      className="grid gap-2 outline-none @lg:auto-cols-fr @lg:grid-flow-col"
    >
      {choices.map((choice) => {
        const isSelected = choice.value === value;
        return (
          <button
            key={choice.value}
            type="button"
            role="radio"
            aria-checked={isSelected}
            tabIndex={isSelected ? 0 : -1}
            disabled={isDisabled}
            data-testid={`${optionTestId}-${choice.value}`}
            onClick={() => {
              if (!isSelected) onChange(choice.value);
            }}
            className={cn(
              "flex cursor-pointer items-start gap-2.5 rounded-lg border px-3 py-2.5 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus disabled:cursor-not-allowed disabled:opacity-50",
              isSelected
                ? "border-contrast bg-interactive-hover-low"
                : "border-border hover:border-contrast/40",
            )}
          >
            <span
              aria-hidden
              className={cn(
                "mt-0.5 size-4 shrink-0 rounded-full",
                isSelected
                  ? "border-5 border-contrast bg-contrast-foreground"
                  : "border border-muted",
              )}
            />
            <span className="flex min-w-0 flex-col gap-0.5">
              <span className="text-sm text-contrast">{choice.label}</span>
              {choice.description ? (
                <span className="text-xs leading-4 text-muted">
                  {choice.description}
                </span>
              ) : null}
            </span>
          </button>
        );
      })}
    </div>
  );
}
