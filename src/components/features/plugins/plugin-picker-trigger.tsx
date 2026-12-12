import { Puzzle } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import {
  composerChipDisabledClassName,
  composerChipSelectedClassName,
  composerChipUnselectedClassName,
} from "#/utils/form-control-classes";

interface PluginPickerTriggerProps {
  /** Number of currently-attached plugins, shown as a badge when > 0. */
  count: number;
  onClick: () => void;
  disabled?: boolean;
}

/** Focus-Forward below-composer chip that opens the plugin picker. */
export function PluginPickerTrigger({
  count,
  onClick,
  disabled = false,
}: PluginPickerTriggerProps) {
  const { t } = useTranslation("openhands");
  const hasPlugins = count > 0;

  return (
    <button
      type="button"
      data-testid="open-plugin-picker"
      onClick={onClick}
      disabled={disabled}
      className={cn(
        disabled
          ? composerChipDisabledClassName
          : hasPlugins
            ? composerChipSelectedClassName
            : composerChipUnselectedClassName,
      )}
    >
      <Puzzle className="size-3.5 shrink-0" strokeWidth={1.85} aria-hidden />
      <span>{t(I18nKey.PLUGINS$PICKER_TRIGGER)}</span>
      {hasPlugins ? (
        <span
          data-testid="plugin-picker-count"
          className="inline-flex h-4 min-w-4 items-center justify-center rounded-full bg-contrast px-1 text-2xs font-semibold leading-none text-contrast-foreground"
        >
          {count}
        </span>
      ) : null}
    </button>
  );
}
