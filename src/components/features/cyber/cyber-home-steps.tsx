import { useTranslation } from "react-i18next";
import { Plus } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

const STEPS = [
  {
    titleKey: I18nKey.FLAVOR$CYBER_STEP_VERIFY_TITLE,
    bodyKey: I18nKey.FLAVOR$CYBER_STEP_VERIFY_BODY,
  },
  {
    titleKey: I18nKey.FLAVOR$CYBER_STEP_TEST_TITLE,
    bodyKey: I18nKey.FLAVOR$CYBER_STEP_TEST_BODY,
  },
  {
    titleKey: I18nKey.FLAVOR$CYBER_STEP_REVIEW_TITLE,
    bodyKey: I18nKey.FLAVOR$CYBER_STEP_REVIEW_BODY,
  },
  {
    titleKey: I18nKey.FLAVOR$CYBER_STEP_FIX_TITLE,
    bodyKey: I18nKey.FLAVOR$CYBER_STEP_FIX_BODY,
  },
] as const;

/**
 * What a first-time user sees on Cyber's home: the four steps in order, with
 * the only thing they can do now on the first one. The order matters for
 * safety: nothing can be tested before a domain is verified.
 */
export function CyberHomeSteps({ onAddDomain }: { onAddDomain: () => void }) {
  const { t } = useTranslation("openhands");

  return (
    <ol
      data-testid="cyber-home-steps"
      className="grid w-full grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4"
    >
      {STEPS.map((step, index) => (
        <li
          key={step.titleKey}
          className={cn(
            "flex flex-col gap-2 rounded-xl border border-border p-4",
            index === 0 ? "bg-surface-raised" : "bg-surface",
          )}
        >
          <span
            aria-hidden
            className={cn(
              "flex size-6 items-center justify-center rounded-full text-xs font-semibold",
              index === 0
                ? "bg-primary text-on-primary"
                : "bg-tertiary text-muted",
            )}
          >
            {index + 1}
          </span>
          <h2 className="text-sm font-semibold text-foreground">
            {t(step.titleKey)}
          </h2>
          <p className="text-xs text-muted">{t(step.bodyKey)}</p>
          {index === 0 ? (
            <BrandButton
              type="button"
              variant="primary"
              testId="cyber-home-add-domain"
              className="mt-1 self-start"
              startContent={<Plus className="size-4" aria-hidden />}
              onClick={onAddDomain}
            >
              {t(I18nKey.FLAVOR$CYBER_ADD_DOMAIN)}
            </BrandButton>
          ) : null}
        </li>
      ))}
    </ol>
  );
}
