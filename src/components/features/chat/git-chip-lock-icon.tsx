import { Lock } from "lucide-react";
import { cn } from "#/utils/utils";

interface GitChipLockIconProps {
  /**
   * Fade the lock out on chip hover so a linked chip's external-link icon,
   * which appears in the same spot, can take its place.
   */
  hideOnHover?: boolean;
}

/** Trailing lock for a Focus-Forward "locked" chip in an active conversation. */
export function GitChipLockIcon({ hideOnHover = false }: GitChipLockIconProps) {
  return (
    <Lock
      className={cn(
        "size-3 shrink-0 opacity-65",
        hideOnHover && "transition-opacity group-hover:opacity-0",
      )}
      strokeWidth={2}
      aria-hidden
      data-testid="git-chip-lock-icon"
    />
  );
}
