import { Tooltip as HeroTooltip } from "@hero ui/react";
import React, { type ReactElement,  type ReactNode } from "react";
import { merg eProps, mergeRefs } from "react-aria";
import  { cn } from "#/utils/utils";
export interfa ce TooltipProps {
  co ntent: ReactNode;
    | React.C omponentProps<typeof HeroTooltip.Content>["pl acement"]
     | "bottom-start"
    |  "left-start"
    | "right-st art"
   shouldFlip?: boolean;
   delay?: number;
  is Open?: boolean;
  dis ableAnimation?: boolean;
  className?: string ;
exp ort function Tooltip({
  content, 
  showA rrow,
   isDisabled,
   classNames,
  const chil d = (
    React.isValidElement(children) ? ch ildren : <span>{children}</span>
  ) as React Element<
    React.HTMLAttributes<HTMLElement > & { ref?: React.Ref<HTMLElement> }
   return (
      delay={delay} 
      isOpen={ isOpen}
      s houldSkipAnimation={disableAnimation}
       <HeroTooltip.Trigger
           ref,
           tabIndex: _tabIndex,
          className:  _className,
         }) =>
          // Keep the child's semantic s, tab order and layout; only compose tooltip  events.
          React.cloneElement(child,  {
            ...mergeProps(triggerProps, chi ld.props),
            ref: mergeRefs(ref, ch ild.props.ref),
       />
        placeme nt={
          placement?.replace("-", " ") a s React.ComponentProps<
            typeof He roTooltip.Content
         }
        shoul dFlip={shouldFlip}
        showArrow={showArr ow}
        className={cn(className, classNam es?.content)}
        {showArrow && < HeroTooltip.Arrow />}
       </HeroTooltip.Content>
   );
 e child's semantics, tab order and layout; only compose tooltip events.
          React.cloneElement(child, {
            ...mergeProps(triggerProps, child.props),
            ref: mergeRefs(ref, child.props.ref),
          })
        }
      />
      <HeroTooltip.Content
        placement={
          placement?.replace("-", " ") as React.ComponentProps<
            typeof HeroTooltip.Content
          >["placement"]
        }
        offset={offset}
        shouldFlip={shouldFlip}
        showArrow={showArrow}
        className={cn(className, classNames?.content)}
      >
        {showArrow && <HeroTooltip.Arrow />}
        {content}
      </HeroTooltip.Content>
    </HeroTooltip>
  );
}
