import { cn } from "#/utils/utils";
import { dropdownMenuRowForegroundClassName } from "#/utils/dropdown-classes";

interface ContextMenuListItemProps {
  testId?: string;
  onClick: (event: React.MouseEvent<HTMLButtonElement>) => void;
  isDisabled?: boolean;
  className?: string;
  role?: React.AriaRole;
  ref?: React.Ref<HTMLButtonElement>;
}

export function ContextMenuListItem({
  children,
  testId,
  onClick,
  isDisabled,
  className,
  role,
  ref,
}: React.PropsWithChildren<ContextMenuListItemProps>) {
  return (
    <button
      ref={ref}
      data-testid={testId || "context-menu-list-item"}
      type="button"
      role={role}
      onClick={onClick}
      disabled={isDisabled}
      className={cn(
        dropdownMenuRowForegroundClassName,
        "text-nowrap",
        className,
      )}
    >
      {children}
    </button>
  );
}
