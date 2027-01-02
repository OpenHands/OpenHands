import React from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { Check, ChevronDown } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { getFlavorEntryPath } from "#/flavors/last-location";
import { FLAVORS, getActiveFlavor } from "#/flavors/registry";
import type { FlavorDefinition } from "#/flavors/types";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useEnabledFlavors } from "#/hooks/query/use-enabled-flavors";
import { cn } from "#/utils/utils";

const FOCUS_RING_CLASS =
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus";

/**
 * Names the flavor the user is in and moves them to another one. It sits
 * beside the logo in Cyber, Finance and later domains. Code must look exactly
 * like the build's own path, so it has no switcher, and neither does that path.
 */
export function FlavorSwitcher() {
  const flavor = getActiveFlavor();
  if (!flavor || flavor.conversationFlavor === null) return null;

  return <FlavorSwitcherMenu current={flavor} />;
}

function FlavorSwitcherMenu({ current }: { current: FlavorDefinition }) {
  const { t } = useTranslation();
  const [open, setOpen] = React.useState(false);
  const reduceMotion = useReducedMotion();
  const enabledFlavors = useEnabledFlavors();
  const buttonRef = React.useRef<HTMLButtonElement>(null);
  const menuRef = React.useRef<HTMLDivElement>(null);
  const containerRef = useClickOutsideElement<HTMLDivElement>(() =>
    setOpen(false),
  );

  const options = FLAVORS.filter(
    (flavor) =>
      flavor.id === current.id || enabledFlavors.data?.includes(flavor.id),
  );
  const CurrentIcon = current.icon;

  const close = () => {
    setOpen(false);
    buttonRef.current?.focus();
  };

  const moveFocus = (step: 1 | -1) => {
    const items = Array.from(
      menuRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [],
    );
    if (items.length === 0) return;
    const index = items.indexOf(document.activeElement as HTMLElement);
    items[(index + step + items.length) % items.length].focus();
  };

  const handleKeyDown = (event: React.KeyboardEvent) => {
    if (!open) return;
    if (event.key === "Escape") {
      event.preventDefault();
      close();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      moveFocus(event.key === "ArrowDown" ? 1 : -1);
    }
  };

  return (
    <div
      ref={containerRef}
      // The logo is drawn wider than its layout slot, so without this margin
      // the button's hover background would touch it.
      className="relative ml-2 min-w-0"
      onKeyDown={handleKeyDown}
    >
      <button
        ref={buttonRef}
        type="button"
        data-testid="flavor-switcher"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        className={cn(
          "flex h-8 min-w-0 cursor-pointer items-center gap-2 rounded-lg border border-transparent pl-1.5 pr-2 text-sm font-semibold text-contrast",
          "hover:border-border hover:bg-tertiary",
          open && "border-border bg-tertiary",
          FOCUS_RING_CLASS,
        )}
      >
        <span
          className="flex size-5.5 shrink-0 items-center justify-center rounded-md bg-surface-raised"
          aria-hidden
        >
          <CurrentIcon className="size-3.5" strokeWidth={1.75} />
        </span>
        <span className="truncate">{t(current.nameKey)}</span>
        <ChevronDown className="size-3.5 shrink-0 text-muted" aria-hidden />
      </button>

      <AnimatePresence>
        {open ? (
          <motion.div
            ref={menuRef}
            role="menu"
            aria-label={t(I18nKey.FLAVOR$SWITCHER_LABEL)}
            data-testid="flavor-switcher-menu"
            initial={reduceMotion ? false : { opacity: 0, scale: 0.98 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={reduceMotion ? undefined : { opacity: 0, scale: 0.98 }}
            transition={{ duration: 0.2, ease: "easeInOut" }}
            className="absolute left-0 top-full z-50 mt-2 flex w-72 origin-top-left flex-col gap-0.5 rounded-xl border border-border bg-surface-deep p-1.5 shadow-lg"
          >
            <p className="px-2 pb-1 pt-1.5 text-2xs text-muted">
              {t(I18nKey.FLAVOR$SWITCH_TO)}
            </p>
            {options.map((flavor) => {
              const Icon = flavor.icon;
              const isCurrent = flavor.id === current.id;
              return (
                <a
                  key={flavor.id}
                  role="menuitem"
                  href={getFlavorEntryPath(flavor)}
                  aria-current={isCurrent ? "true" : undefined}
                  className={cn(
                    "flex items-center gap-2.5 rounded-lg p-2 hover:bg-tertiary",
                    isCurrent && "bg-tertiary",
                    FOCUS_RING_CLASS,
                  )}
                >
                  <span
                    className="flex size-5.5 shrink-0 items-center justify-center rounded-md bg-surface-raised text-contrast"
                    aria-hidden
                  >
                    <Icon className="size-3.5" strokeWidth={1.75} />
                  </span>
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="text-xs-plus font-semibold text-contrast">
                      {t(flavor.nameKey)}
                    </span>
                    <span className="text-xs text-muted">
                      {t(flavor.descriptionKey)}
                    </span>
                  </span>
                  {isCurrent ? (
                    <Check
                      className="size-4 shrink-0 text-contrast"
                      aria-hidden
                    />
                  ) : null}
                </a>
              );
            })}
          </motion.div>
        ) : null}
      </AnimatePresence>
    </div>
  );
}
