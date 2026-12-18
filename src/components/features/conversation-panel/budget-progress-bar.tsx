import type { CSSProperties } from "react";
import { cn } from "#/utils/utils";

interface BudgetProgressBarProps {
  currentCost: number;
  maxBudget: number;
}

export function BudgetProgressBar({
  currentCost,
  maxBudget,
}: BudgetProgressBarProps) {
  const usagePercentage = (currentCost / maxBudget) * 100;
  const isNearLimit = usagePercentage > 80;

  return (
    <div className="relative mt-1 h-1.5 w-full rounded-full bg-tertiary">
      <div
        className={cn(
          "absolute inset-y-0 left-0 w-(--budget-progress-width) rounded-full transition-all duration-300",
          isNearLimit ? "bg-status-error" : "bg-foreground",
        )}
        style={
          {
            "--budget-progress-width": `${Math.min(100, usagePercentage)}%`,
          } as CSSProperties
        }
      />
    </div>
  );
}
