import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import type { CyberRunRefusal } from "#/utils/cyber-run-refusal";

/** Why a security test did not start, in the reader's language. */
export function cyberRunRefusalText(
  t: TFunction<"openhands">,
  refusal: CyberRunRefusal,
): string {
  const hostname = refusal.hostname ?? "";
  let reason = t(I18nKey.CYBER$REFUSED_OTHER);
  if (refusal.reason === "not_verified" && hostname)
    reason = t(I18nKey.CYBER$REFUSED_NOT_VERIFIED, { hostname });
  else if (refusal.reason === "verification_unavailable" && hostname)
    reason = t(I18nKey.CYBER$REFUSED_UNAVAILABLE, { hostname });
  return `${t(I18nKey.CYBER$REFUSED_TITLE)} ${reason}`;
}

/** What to do after a refused security test: finish verifying, and why. */
export function CyberRunRefusedNextStep({
  onFinishVerifying,
}: {
  onFinishVerifying: () => void;
}) {
  const { t } = useTranslation("openhands");

  return (
    <div
      data-testid="cyber-run-refused"
      className="flex flex-col items-start gap-3"
    >
      <BrandButton
        type="button"
        variant="secondary"
        testId="cyber-run-refused-verify"
        onClick={onFinishVerifying}
      >
        {t(I18nKey.CYBER$FINISH_VERIFYING)}
      </BrandButton>
      <p className="text-xs text-muted">{t(I18nKey.CYBER$REFUSED_NOTE)}</p>
    </div>
  );
}
