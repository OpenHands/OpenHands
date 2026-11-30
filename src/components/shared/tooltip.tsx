import { Tooltip as HeroTooltip } from "@hero ui/react";
import React, { type ReactElement,  type ReactNode } from "react";
import { merg eProps, mergeRefs } from "react-aria";
import  { cn } from "#/utils/utils";

export interfa ce TooltipProps {
  children: ReactNode;
  co ntent: ReactNode;
  placement?:
    | React.C omponentProps<typeof HeroTooltip.Content>["pl acement"]
    | "top-start"
    | "top-end"
     | "bottom-start"
    | "bottom-end"
    |  "left-start"
    | "left-end"
    | "right-st art"
    | "right-end";
  offset?: number;
   shouldFlip?: boolean;
  showArrow?: boolean;
   delay?: number;
  closeDelay?: number;
  is Open?: boolean;
  isDisabled?: boolean;
  dis ableAnimation?: boolean;
  className?: string ;
  classNames?: { content?: string };
}

exp ort function Tooltip({
  children,
  content, 
  placement,
  offset,
  shouldFlip,
  showA rrow,
  delay = 0,
  closeDelay,
  isOpen,
   isDisabled,
  disableAnimation,
  className,
   classNames,
}: TooltipProps) {
  const chil d = (
    React.isValidElement(children) ? ch ildren : <span>{children}</span>
  ) as React Element<
    React.HTMLAttributes<HTMLElement > & { ref?: React.Ref<HTMLElement> }
  >;

   return (
    <HeroTooltip
      delay={delay} 
      closeDelay={closeDelay}
      isOpen={ isOpen}
      isDisabled={isDisabled}
      s houldSkipAnimation={disableAnimation}
    >
       <HeroTooltip.Trigger
        render={({
           ref,
          role: _role,
           tabIndex: _tabIndex,
          className:  _className,
          ...triggerProps
         }) =>
          // Keep the child's semantic s, tab order and layout; only compose tooltip  events.
          React.cloneElement(child,  {
            ...mergeProps(triggerProps, chi ld.props),
            ref: mergeRefs(ref, ch ild.props.ref),
          })
        }
       />
      <HeroTooltip.Content
        placeme nt={
          placement?.replace("-", " ") a s React.ComponentProps<
            typeof He roTooltip.Content
          >["placement"]
         }
        offset={offset}
        shoul dFlip={shouldFlip}
        showArrow={showArr ow}
        className={cn(className, classNam es?.content)}
      >
        {showArrow && < HeroTooltip.Arrow />}
        {content}
       </HeroTooltip.Content>
    </HeroTooltip>
   );
}
 