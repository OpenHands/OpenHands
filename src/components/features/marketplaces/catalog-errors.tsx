import { useTranslation } from "react-i18next";
import { AlertTriangle } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { extensionModuleEmptyStateClassName } from "#/utils/extension-module-card-classes";
import { type CatalogError, isCatalogKind } from "#/types/marketplaces";
import { CATALOG_KIND_LABEL_KEYS } from "./catalog-kinds";

interface CatalogErrorsProps {
  errors: CatalogError[];
}

/** Entries the marketplace lists but Canvas could not read. The rest still loads. */
export function CatalogErrors({ errors }: CatalogErrorsProps) {
  const { t } = useTranslation("openhands");
  if (errors.length === 0) return null;

  return (
    <section
      data-testid="marketplace-catalog-errors"
      className="rounded-xl border border-warning/40 bg-base-secondary p-4"
    >
      <h3 className="flex items-center gap-2 text-sm font-semibold text-warning">
        <AlertTriangle className="h-4 w-4" aria-hidden />
        {t(I18nKey.MARKETPLACES$ERRORS_TITLE, { count: errors.length })}
      </h3>
      <ul className="mt-2 flex flex-col gap-1 text-xs text-tertiary-light">
        {errors.map((error, index) => (
          <li key={`${error.marketplace}:${error.entry}:${index}`}>
            <span className="text-contrast">
              {error.entry ?? error.marketplace}
            </span>
            {error.kind
              ? ` (${isCatalogKind(error.kind) ? t(CATALOG_KIND_LABEL_KEYS[error.kind]) : error.kind})`
              : ""}
            {": "}
            {error.message}
          </li>
        ))}
      </ul>
    </section>
  );
}

interface LoadErrorProps {
  error: unknown;
  onRetry: () => void;
  testId: string;
}

/** A request the Marketplace needs failed: what went wrong, and a retry. */
export function LoadError({ error, onRetry, testId }: LoadErrorProps) {
  const { t } = useTranslation("openhands");
  return (
    <div data-testid={testId} className={extensionModuleEmptyStateClassName}>
      <p className="text-sm text-tertiary-light">
        {error instanceof Error ? error.message : t(I18nKey.ERROR$GENERIC)}
      </p>
      <BrandButton
        type="button"
        variant="secondary"
        className="mt-3"
        onClick={onRetry}
      >
        {t(I18nKey.BUTTON$REFRESH)}
      </BrandButton>
    </div>
  );
}
