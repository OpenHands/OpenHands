import { useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import { useTranslation } from "react-i18next";
import { ContextMenuListItem } from "#/components/features/context-menu/context-menu-list-item";
import { formatTriggerSourceLabel } from "#/components/features/home/featured-automations/automation-run-health";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { Divider } from "#/ui/divider";
import { I18nKey } from "#/i18n/declaration";
import { formControlFieldClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

function eventSourceInputValue(
  value: string,
  knownSources: string[],
  canType: boolean,
) {
  const match = knownSources.find(
    (source) => source.toLowerCase() === value.trim().toLowerCase(),
  );
  if (match) return formatTriggerSourceLabel(match);
  // A closed list shows no answer it does not offer.
  return canType ? value : "";
}

function commitEventSourceInput(typed: string, knownSources: string[]) {
  const normalized = typed.trim().toLowerCase();
  const match = knownSources.find((source) => {
    return (
      source.toLowerCase() === normalized ||
      formatTriggerSourceLabel(source).toLowerCase() === normalized
    );
  });
  return match ?? typed;
}

export function EventSourceControl({
  value,
  options,
  onChange,
  onSelectCustom,
  id = "automation-setup-event-source",
  disabled,
  placeholder,
  label,
  errorId,
  onBlur,
}: {
  value: string;
  options: string[];
  onChange: (value: string) => void;
  onSelectCustom?: () => void;
  id?: string;
  disabled?: boolean;
  placeholder?: string;
  label?: string;
  errorId?: string;
  onBlur?: () => void;
}) {
  const { t } = useTranslation("openhands");
  const canType = !!onSelectCustom || options.length === 0;
  const knownSources = options;
  const [isMenuOpen, setIsMenuOpen] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useClickOutsideElement<HTMLDivElement>(
    () => setIsMenuOpen(false),
    triggerRef,
  );
  useCloseOnEscape(isMenuOpen, () => setIsMenuOpen(false), triggerRef);

  return (
    <div className="relative">
      <input
        ref={inputRef}
        id={id}
        data-testid={id}
        aria-invalid={errorId ? true : undefined}
        aria-describedby={errorId}
        disabled={disabled}
        readOnly={!canType}
        onClick={canType ? undefined : () => setIsMenuOpen(true)}
        onBlur={onBlur}
        value={eventSourceInputValue(value, knownSources, canType)}
        placeholder={
          placeholder ??
          (canType
            ? t(I18nKey.AUTOMATION_SETUP$EVENT_SOURCE_CUSTOM_PLACEHOLDER)
            : undefined)
        }
        onChange={(event) =>
          onChange(commitEventSourceInput(event.target.value, knownSources))
        }
        className={cn(formControlFieldClassName, "pr-9")}
      />
      {options.length > 0 ? (
        <button
          ref={triggerRef}
          disabled={disabled}
          type="button"
          data-testid="automation-setup-event-source-toggle"
          aria-label={label ?? t(I18nKey.AUTOMATION_SETUP$EVENT_SOURCE)}
          aria-haspopup="menu"
          aria-expanded={isMenuOpen}
          className="absolute top-1/2 right-2 inline-flex size-6 -translate-y-1/2 items-center justify-center rounded-md text-muted hover:bg-white/10 hover:text-white"
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => setIsMenuOpen((open) => !open)}
        >
          <ChevronDown className="size-4 shrink-0" aria-hidden />
        </button>
      ) : null}
      {isMenuOpen && !disabled ? (
        <div
          ref={menuRef}
          role="menu"
          data-testid="automation-setup-event-source-menu"
          className="absolute top-full left-0 z-60 mt-1 flex max-h-72 w-full flex-col overflow-hidden rounded-md border border-border-subtle bg-tertiary py-1 shadow-lg"
        >
          <div className="min-h-0 flex-1 overflow-y-auto px-1">
            {knownSources.map((source) => (
              <ContextMenuListItem
                key={source}
                testId={`automation-setup-event-source-option-${source}`}
                onClick={(event) => {
                  event.preventDefault();
                  event.stopPropagation();
                  onChange(source);
                  onBlur?.();
                  setIsMenuOpen(false);
                }}
                className="flex w-full items-center"
              >
                <span className="truncate">
                  {formatTriggerSourceLabel(source)}
                </span>
              </ContextMenuListItem>
            ))}
          </div>
          {onSelectCustom ? (
            <>
              <Divider inset="menu" />
              <div className="shrink-0 px-1">
                <ContextMenuListItem
                  testId="automation-setup-event-source-custom"
                  onClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    onSelectCustom();
                    setIsMenuOpen(false);
                    queueMicrotask(() => inputRef.current?.focus());
                  }}
                  className="flex w-full items-center"
                >
                  <span className="truncate">
                    {t(I18nKey.AUTOMATION_SETUP$TYPE_CUSTOM)}
                  </span>
                </ContextMenuListItem>
              </div>
            </>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
