import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { Check } from "lucide-react";
import type { BackendKind } from "#/api/backend-registry/types";
import type { WorkspaceMode } from "#/api/conversation-metadata-store";
import { I18nKey } from "#/i18n/declaration";
import {
  getWorkspaceModeI18nKey,
  type EnvironmentChipDisplay,
  type WorkspaceModeChoice,
} from "#/utils/workspace-mode";
import { cn } from "#/utils/utils";
import { clampLeftToViewport } from "#/hooks/use-popover-fixed-placement";
import { ComboboxCaretInline } from "#/ui/combobox-caret";
import { Divider } from "#/ui/divider";
import {
  composerChipDisabledClassName,
  composerChipOpenClassName,
  composerChipSelectedClassName,
} from "#/utils/form-control-classes";
import { WorkspaceModeIcon } from "./workspace-mode-icon";

interface WorkspaceModeSelectorProps {
  value: WorkspaceMode;
  options: WorkspaceMode[];
  /**
   * Optional rich list of all environment strategies (including disabled ones
   * with explanatory helper text). Falls back to `options` when omitted.
   */
  choices?: WorkspaceModeChoice[];
  backendKind: BackendKind;
  onChange: (value: WorkspaceMode) => void;
  /**
   * Chip display form factor:
   * - `"chip"` (default): Icon + label + chevron (Focus-Forward tinted chip)
   * - `"icon-only"`: Compact icon + chevron with accessible label & tooltip
   */
  displayMode?: EnvironmentChipDisplay;
  onDisplayModeChange?: (mode: EnvironmentChipDisplay) => void;
  disabled?: boolean;
  testId?: string;
}

export function WorkspaceModeSelector({
  value,
  options,
  choices,
  backendKind,
  onChange,
  displayMode = "chip",
  onDisplayModeChange,
  disabled = false,
  testId = "workspace-mode-selector",
}: WorkspaceModeSelectorProps) {
  const { t } = useTranslation("openhands");
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const [menuOffset, setMenuOffset] = useState(0);
  const label = t(getWorkspaceModeI18nKey(value, backendKind));
  const isIconOnly = displayMode === "icon-only";

  const resolvedChoices: WorkspaceModeChoice[] =
    choices ??
    options.map((mode) => ({
      mode,
      disabled: false,
      descriptionKey:
        mode === "new_worktree"
          ? I18nKey.CHAT$ENVIRONMENT_WORKTREE_DESCRIPTION
          : mode === "docker_container"
            ? I18nKey.CHAT$ENVIRONMENT_DOCKER_DESCRIPTION
            : I18nKey.CHAT$ENVIRONMENT_LOCAL_DESCRIPTION,
    }));

  useEffect(() => {
    if (!open) return undefined;

    const onMouseDown = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setOpen(false);
      }
    };

    document.addEventListener("mousedown", onMouseDown);
    return () => document.removeEventListener("mousedown", onMouseDown);
  }, [open]);

  // The menu opens from the chip's left edge. When the chip sits far enough
  // right (next to the workspace chip at phone width), shift the menu left so
  // it stays inside the viewport. Measured from the anchor, not the menu, so
  // the shift does not feed back into the next measurement.
  useLayoutEffect(() => {
    if (!open) {
      setMenuOffset(0);
      return undefined;
    }

    const measure = () => {
      const container = containerRef.current;
      const menu = menuRef.current;
      if (!container || !menu) return;
      const anchorLeft = container.getBoundingClientRect().left;
      const menuWidth = menu.getBoundingClientRect().width;
      setMenuOffset(clampLeftToViewport(anchorLeft, menuWidth) - anchorLeft);
    };

    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [open]);

  useEffect(() => {
    if (!open) return undefined;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  return (
    <div ref={containerRef} className="relative inline-flex">
      <button
        type="button"
        data-testid={testId}
        data-display-mode={displayMode}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={label}
        title={label}
        disabled={disabled}
        onClick={() => setOpen((next) => !next)}
        className={cn(
          disabled
            ? composerChipDisabledClassName
            : composerChipSelectedClassName,
          isIconOnly ? "gap-1 px-2" : "gap-1.5 pl-2.5 pr-2",
          open && !disabled && composerChipOpenClassName,
        )}
      >
        <span className="flex size-3.5 shrink-0 items-center justify-center">
          <WorkspaceModeIcon mode={value} />
        </span>
        <span className={cn("min-w-0 truncate", isIconOnly && "sr-only")}>
          {label}
        </span>
        <ComboboxCaretInline isOpen={open} />
      </button>

      {open ? (
        <div
          ref={menuRef}
          role="menu"
          data-testid={`${testId}-menu`}
          style={
            {
              "--workspace-mode-menu-left": `${menuOffset}px`,
            } as CSSProperties
          }
          className="absolute bottom-full left-(--workspace-mode-menu-left) z-50 mb-1.5 w-64 rounded-xl border border-border bg-overlay p-1.5 text-xs text-foreground shadow-lg"
        >
          <div className="px-2 py-1 menu-caption-text font-semibold uppercase tracking-wide text-muted">
            {t(I18nKey.CHAT$ENVIRONMENT_LABEL)}
          </div>
          <div className="flex flex-col gap-0.5">
            {resolvedChoices.map((choice) => {
              const optionLabel = t(
                getWorkspaceModeI18nKey(choice.mode, backendKind),
              );
              const isSelected = choice.mode === value;
              const helperText = choice.disabledReasonKey
                ? t(choice.disabledReasonKey)
                : t(choice.descriptionKey);

              return (
                <button
                  key={choice.mode}
                  type="button"
                  role="menuitemradio"
                  aria-checked={isSelected}
                  disabled={choice.disabled}
                  data-testid={`${testId}-option-${choice.mode}`}
                  onClick={() => {
                    if (choice.disabled) return;
                    onChange(choice.mode);
                    setOpen(false);
                  }}
                  className={cn(
                    "flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left transition-colors",
                    choice.disabled
                      ? "cursor-not-allowed opacity-50"
                      : "cursor-pointer hover:bg-interactive-hover-low",
                    isSelected &&
                      !choice.disabled &&
                      "bg-interactive-selected text-contrast",
                  )}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 font-medium">
                      <WorkspaceModeIcon mode={choice.mode} />
                      <span className="truncate">{optionLabel}</span>
                    </div>
                    <div
                      className={cn(
                        "truncate text-2xs leading-4",
                        choice.disabled
                          ? "text-feedback-warning"
                          : "text-muted",
                      )}
                    >
                      {helperText}
                    </div>
                  </div>
                  {isSelected && (
                    <Check
                      className="size-3.5 shrink-0 text-contrast"
                      strokeWidth={2.2}
                      aria-hidden
                    />
                  )}
                </button>
              );
            })}
          </div>

          {onDisplayModeChange ? (
            <div className="mt-1.5 pt-1">
              <Divider />
              <button
                type="button"
                role="menuitemcheckbox"
                aria-checked={isIconOnly}
                data-testid={`${testId}-icon-only-toggle`}
                onClick={() => {
                  onDisplayModeChange(isIconOnly ? "chip" : "icon-only");
                }}
                className="mt-1 flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2 py-1 text-left text-2xs text-muted transition-colors hover:bg-interactive-hover-low hover:text-contrast"
              >
                <span className="truncate">
                  {t(I18nKey.CHAT$ENVIRONMENT_ICON_ONLY_TOGGLE)}
                </span>
                {isIconOnly ? (
                  <Check
                    className="size-3 shrink-0 text-contrast"
                    strokeWidth={2.2}
                    aria-hidden
                  />
                ) : null}
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
