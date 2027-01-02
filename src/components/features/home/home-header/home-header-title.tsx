import { useTranslation } from "react-i18next";
import { Typography } from "#/ui/typography";
import { I18nKey } from "#/i18n/declaration";
import { getActiveFlavor } from "#/flavors/registry";

interface HomeHeaderTitleProps {
  /** Replace the title and subtitle for a state the home is in. */
  titleKey?: I18nKey;
  subtitleKey?: I18nKey;
}

export function HomeHeaderTitle({
  titleKey,
  subtitleKey,
}: HomeHeaderTitleProps) {
  const { t } = useTranslation("openhands");
  // A flavor greets the user in its own words; the general app keeps its own.
  const flavorHome = getActiveFlavor()?.home;

  return (
    <div className="flex w-full flex-col items-center gap-2 py-2">
      <Typography.H1 leading="normal" className="w-full text-center">
        {t(titleKey ?? flavorHome?.titleKey ?? I18nKey.HOME$WHAT_TO_WORK_ON)}
      </Typography.H1>
      <p
        data-testid="home-header-subtitle"
        className="text-center text-text-tertiary"
      >
        {t(
          subtitleKey ??
            flavorHome?.subtitleKey ??
            I18nKey.HOME$ENGINEERING_TASKS_SUBHEADER,
        )}
      </p>
    </div>
  );
}
