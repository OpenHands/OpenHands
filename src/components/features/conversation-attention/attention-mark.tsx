import { cn } from "#/utils/utils";

/** Where a conversation stands: the group it sits in, on a board or in the inbox. */
export type AttentionMarkKind = "needs_you" | "working" | "idle" | "resolved";

/** How much of the circle is filled: none, half, three quarters, or all. */
const MARK_FILL: Record<AttentionMarkKind, string | null> = {
  idle: null,
  needs_you: "M8 2a6 6 0 0 0 0 12z",
  working: "M8 2a6 6 0 1 1-6 6h6z",
  resolved: "M8 2a6 6 0 1 1 0 12A6 6 0 0 1 8 2z",
};

const MARK_COLOR: Record<AttentionMarkKind, string> = {
  needs_you: "text-warning",
  working: "text-success",
  idle: "text-foreground",
  resolved: "text-muted",
};

/** A small circle whose fill says where the conversation stands. */
export function AttentionMark({ mark }: { mark: AttentionMarkKind }) {
  const fill = MARK_FILL[mark];
  return (
    <svg
      aria-hidden
      data-mark={mark}
      viewBox="0 0 16 16"
      className={cn("mt-0.5 size-4 shrink-0", MARK_COLOR[mark])}
    >
      <circle
        cx="8"
        cy="8"
        r="6.5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
      />
      {fill ? <path d={fill} fill="currentColor" /> : null}
    </svg>
  );
}
