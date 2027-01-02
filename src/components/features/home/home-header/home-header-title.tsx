import { useTranslation } from "react-i18next";
import { Typography } from "#/ui/typography";
import { I18nKey } from "#/i18n/declaration";
import { getActiveFlavor } from "#/flavors/registry";

export function HomeHeaderTitle() {
  const { t } = useTranslation("openhands");
  // A flavor greets the user in its own words; the general app keeps its own.
  const flavorHome = getActiveFlavor()?.home;

  return (
    <div className="flex w-full flex-col items-center gap-2 py-2">
      <Typography.H1 leading="normal" className="w-full text-center">
        {t(flavorHome?.titleKey ?? I18nKey.HOME$WHAT_TO_WORK_ON)}
      </Typography.H1>
      <p
        data-testid="home-header-subtitle"
        className="text-center text-text-tertiary"
      >
        {t(flavorHome?.subtitleKey ?? I18nKey.HOME$ENGINEERING_TASKS_SUBHEADER)}
      </p>
    </div>
  );
}
