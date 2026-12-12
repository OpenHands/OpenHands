import React, { useMemo } from "react";
import { useReducedMotion } from "framer-motion";
import { cn } from "#/utils/utils";

/** One 8% gradient period on a 200%-wide background travels 16%. */
const SHIMMER_PERIOD = 8;

export type TextShimmerProps = {
  children: string;
  as?: React.ElementType;
  className?: string;
  duration?: number;
  spread?: number;
} & Omit<React.HTMLAttributes<HTMLElement>, "children" | "className">;

function TextShimmerComponent({
  children,
  as: Component = "p",
  className,
  duration = 2,
  spread = 2,
  style,
  ...rest
}: TextShimmerProps) {
  const reduceMotion = useReducedMotion();

  // Wider spread => wider bright band within each repeating period.
  const bandHalfWidth = useMemo(
    () => Math.min(SHIMMER_PERIOD / 2 - 1, 1 + spread / 2),
    [spread],
  );

  if (reduceMotion) {
    return (
      <Component
        className={cn("text-muted", className)}
        style={style}
        {...rest}
      >
        {children}
      </Component>
    );
  }

  return (
    <Component
      className={cn("relative inline-block text-shimmer!", className)}
      style={
        {
          ...style,
          "--text-shimmer-start": `${SHIMMER_PERIOD / 2 - bandHalfWidth}%`,
          "--text-shimmer-center": `${SHIMMER_PERIOD / 2}%`,
          "--text-shimmer-end": `${SHIMMER_PERIOD / 2 + bandHalfWidth}%`,
          "--text-shimmer-period": `${SHIMMER_PERIOD}%`,
          "--text-shimmer-duration": `${duration}s`,
        } as React.CSSProperties
      }
      {...rest}
    >
      {children}
    </Component>
  );
}

export const TextShimmer = React.memo(TextShimmerComponent);
