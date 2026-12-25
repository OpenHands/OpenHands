import { Tooltip as HeroTooltip } from "@heroui/react";
import React, { type ReactElement, type ReactNode } from "react";
import { mergeProps, mergeRefs } from "react-aria";
import { Focusable } from "react-aria-components";
import { cn } from "#/utils/utils";

export interface TooltipProps {
  children: ReactNode;
  content: ReactNode;
  placement?:
    | React.ComponentProps<typeof HeroTooltip.Content>["placement"]
    | "top-start"
    | "top-end"
    | "bottom-start"
    | "bottom-end"
    | "left-start"
    | "left-end"
    | "right-start"
    | "right-end";
  offset?: number;
  shouldFlip?: boolean;
  showArrow?: boolean;
  delay?: number;
  closeDelay?: number;
  isOpen?: boolean;
  isDisabled?: boolean;
  disableAnimation?: boolean;
  className?: string;
  classNames?: { content?: string };
}

export function Tooltip({
  children,
  content,
  placement,
  offset,
  shouldFlip,
  showArrow,
  delay = 0,
  closeDelay,
  isOpen,
  isDisabled,
  disableAnimation,
  className,
  classNames,
}: TooltipProps) {
  const child = (
    React.isValidElement(children) ? children : <span>{children}</span>
  ) as ReactElement<
    React.HTMLAttributes<HTMLElement> & { ref?: React.Ref<HTMLElement> }
  >;

  return (
    <HeroTooltip
      delay={delay}
      closeDelay={closeDelay}
      isOpen={isOpen}
      isDisabled={isDisabled}
      shouldSkipAnimation={disableAnimation}
    >
      {/* RAC's nested react-aria has a different focus context from HeroUI's hook. */}
      <Focusable>
        <HeroTooltip.Trigger
          render={({
            ref,
            role: _role,
            tabIndex: _tabIndex,
            className: _className,
            ...triggerProps
          }) =>
            // Keep the child's semantics, tab order and layout; only compose tooltip events.
            React.cloneElement(child, {
              ...mergeProps(triggerProps, child.props),
              ref: mergeRefs(ref, child.props.ref),
            })
          }
        />
      </Focusable>
      <HeroTooltip.Content
        placement={
          placement?.replace("-", " ") as React.ComponentProps<
            typeof HeroTooltip.Content
          >["placement"]
        }
        offset={offset}
        shouldFlip={shouldFlip}
        showArrow={showArrow}
        // HeroUI's tooltip style sets `word-break: break-all`, which splits
        // ordinary words at the line end ("anal / ytics"). Wrap at spaces and
        // break only a token too long for the line, such as a path or an ID.
        className={cn(
          "break-normal wrap-break-word",
          className,
          classNames?.content,
        )}
      >
        {showArrow && <HeroTooltip.Arrow />}
        {content}
      </HeroTooltip.Content>
    </HeroTooltip>
  );
}
