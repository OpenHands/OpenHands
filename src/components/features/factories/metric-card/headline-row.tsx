import type { ReactNode } from "react";
import { cn } from "#/utils/utils";

/** The big number at the top of a card, with its unit or period beside it. */
export function HeadlineRow({
  value,
  unit,
  testId,
  unitTestId,
  valueClassName = "text-content",
  children,
}: {
  value: ReactNode;
  unit?: ReactNode;
  testId?: string;
  unitTestId?: string;
  valueClassName?: string;
  /** Trailing content, for example a link arrow. */
  children?: ReactNode;
}) {
  return (
    <div className="mt-1 flex min-w-0 items-baseline gap-2">
      <span
        data-testid={testId}
        className={cn("shrink-0 text-3xl font-semibold", valueClassName)}
      >
        {value}
      </span>
      {unit ? (
        <span
          data-testid={unitTestId}
          className="min-w-0 truncate text-sm text-muted"
        >
          {unit}
        </span>
      ) : null}
      {children}
    </div>
  );
}

/** What a card shows in place of its headline while the numbers load. */
export function HeadlineLoading({ testId }: { testId?: string }) {
  return (
    <p
      data-testid={testId}
      className="mt-auto text-3xl font-semibold text-content"
    >
      …
    </p>
  );
}
