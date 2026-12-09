import React from "react";
import { cn } from "#/utils/utils";

/** Shared modal content widths (sm / md / lg / xl). */
export type ModalWidth = "sm" | "md" | "lg" | "xl";

export const MODAL_WIDTH_CLASS: Record<ModalWidth, string> = {
  sm: "w-96",
  md: "w-130",
  lg: "w-160",
  xl: "w-180",
};

export const MODAL_MAX_WIDTH_VIEWPORT = "dialog-viewport-width";

/** Caps a modal to the viewport height and scrolls its content when taller. */
export const MODAL_MAX_HEIGHT_VIEWPORT =
  "dialog-viewport-height overflow-y-auto custom-scrollbar";

export function modalWidthClassName(width: ModalWidth): string {
  return MODAL_WIDTH_CLASS[width];
}

interface ModalBodyProps {
  testID?: string;
  children: React.ReactNode;
  className?: React.HTMLProps<HTMLDivElement>["className"];
  width?: ModalWidth;
}

export function ModalBody({
  testID,
  children,
  className,
  width = "sm",
}: ModalBodyProps) {
  return (
    <div
      data-testid={testID}
      className={cn(
        "bg-base-secondary flex flex-col gap-6 items-center p-6 rounded-xl",
        modalWidthClassName(width),
        className,
      )}
    >
      {children}
    </div>
  );
}
