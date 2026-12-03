import React from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";

export function SkipToContent() {
  const { t } = useTranslation("openhands");

  const handleClick = React.useCallback(
    (e: React.MouseEvent<HTMLAnchorElement>) => {
      e.preventDefault();
      const main = document.querySelector("main");
      if (main) {
        main.setAttribute("tabindex", "-1");
        main.focus();
        main.addEventListener("blur", () => main.removeAttribute("tabindex"), {
          once: true,
        });
      }
    },
    [],
  );

  return (
    <a
      href="#main-content"
      onClick={handleClick}
      className="sr-only focus:not-sr-only focus:absolute focus:top-1 focus:left-1 focus:z-[9999] focus:rounded focus:bg-canvas-base focus:px-4 focus:py-2 focus:text-contrast focus:outline-2 focus:outline-offset-2 focus:outline-current"
    >
      {t(I18nKey.NAV$SKIP_TO_CONTENT)}
    </a>
  );
}
