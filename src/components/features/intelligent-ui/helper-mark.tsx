import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { formatCost } from "#/api/intelligent-ui-service/intelligent-ui-service.api";

/**
 * The ✦ on anything the helper model made. Its tooltip says which model made
 * it and what a use costs, so the niceties never look free or anonymous.
 */
export const HELPER_MARK = "✦";

export function HelperMark({
  model,
  costPerUse,
}: {
  model: string | null | undefined;
  costPerUse: number | null | undefined;
}) {
  const { t } = useTranslation("openhands");
  const cost = formatCost(costPerUse ?? null);
  const title = t(I18nKey.INTELLIGENT_UI$MADE_BY, {
    model: model ?? t(I18nKey.INTELLIGENT_UI$HELPER),
    cost: cost ? ` · ${t(I18nKey.INTELLIGENT_UI$PER_USE, { cost })}` : "",
  });
  return (
    <span
      data-testid="helper-mark"
      title={title}
      aria-label={title}
      className="mr-1 select-none text-accent"
    >
      {HELPER_MARK}
    </span>
  );
}
