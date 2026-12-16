import type { ReactNode } from "react";
import { ArrowUpRight, ChevronRight } from "lucide-react";
import type { MetricCardSize } from "#/types/factory-metrics";
import { cn } from "#/utils/utils";

const SIZE_CLASS: Record<MetricCardSize, string> = {
  small: "metric-card-small",
  tall: "metric-card-tall",
  large: "metric-card-large",
};

function isExternal(url: string) {
  return /^https?:\/\//.test(url);
}

/**
 * Card chrome from the design sheet: padding 16, radius 12, a title row and a
 * body slot. The size fixes the height, so a row of cards never has ragged edges.
 */
export function MetricCardFrame({
  cardId,
  title,
  size,
  link,
  children,
}: {
  cardId: string;
  title: string;
  size: MetricCardSize;
  link?: { url: string };
  children: ReactNode;
}) {
  const titleId = `metric-card-${cardId}-title`;
  const className = cn(
    "flex min-w-0 flex-col overflow-hidden rounded-xl border border-border bg-base-secondary p-4",
    SIZE_CLASS[size],
    link &&
      "transition-colors hover:border-contrast/30 hover:bg-surface-raised/40",
  );
  const header = (
    <div className="flex items-center justify-between gap-2">
      <h3
        id={titleId}
        title={title}
        className="truncate text-xs font-medium text-muted"
      >
        {title}
      </h3>
      {link &&
        (isExternal(link.url) ? (
          <ArrowUpRight
            aria-hidden
            size={16}
            className="shrink-0 text-text-dim"
          />
        ) : (
          <ChevronRight
            aria-hidden
            size={16}
            className="shrink-0 text-text-dim"
          />
        ))}
    </div>
  );

  if (link) {
    return (
      <a
        href={link.url}
        target={isExternal(link.url) ? "_blank" : undefined}
        rel={isExternal(link.url) ? "noreferrer" : undefined}
        aria-labelledby={titleId}
        data-testid={`metric-card-${cardId}`}
        data-size={size}
        className={className}
      >
        {header}
        {children}
      </a>
    );
  }
  return (
    <section
      aria-labelledby={titleId}
      data-testid={`metric-card-${cardId}`}
      data-size={size}
      className={className}
    >
      {header}
      {children}
    </section>
  );
}
