import { Lock } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { FlavorDefinition } from "#/flavors/types";
import { buildAgentCanvasBuildPath } from "#/utils/base-path";
import { formControlButtonClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

/** Shown in place of the app when a flavor is not turned on for the user. */
export function FlavorNotAvailable({ flavor }: { flavor: FlavorDefinition }) {
  const { t } = useTranslation();

  return (
    <main
      data-testid="flavor-not-available"
      className="flex min-h-dvh flex-col items-center justify-center gap-3 bg-canvas-base p-10 text-center"
    >
      <div
        className="flex size-10 items-center justify-center rounded-lg bg-surface-raised text-text-secondary"
        aria-hidden
      >
        <Lock className="size-5" strokeWidth={1.75} />
      </div>
      <h1 className="text-base font-semibold text-contrast">
        {t(I18nKey.FLAVOR$NOT_AVAILABLE_TITLE, { name: t(flavor.nameKey) })}
      </h1>
      <p className="max-w-sm text-sm text-muted">
        {t(I18nKey.FLAVOR$NOT_AVAILABLE_BODY)}
      </p>
      <a
        href={buildAgentCanvasBuildPath("/")}
        className={cn(
          formControlButtonClassName,
          "mt-1 inline-flex items-center border border-border-input bg-base-secondary text-contrast hover:bg-surface-raised dark:border-border",
        )}
      >
        {t(I18nKey.FLAVOR$GO_TO_OPENHANDS)}
      </a>
    </main>
  );
}
