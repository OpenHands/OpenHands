import { I18nKey } from "#/i18n/declaration";

const SETTINGS_PREFIX = "/settings";
const CUSTOMIZE_HUB = "/customize";
// Customize redirects here when the Marketplace is on, so it is a root: a back
// link to Customize would land on it again.
const MARKETPLACE_PATH = "/marketplace";
const EXTENSIONS_DETAIL_PATHS = ["/plugins"] as const;
// Exact match only: /extensions/:name/* routes are extension pages, which are
// rail-level destinations rather than Customize details.
const APPS_MANAGEMENT_PATH = "/apps";

export type MobileTopBarMode = "menu" | "back";

export interface MobileTopBarState {
  mode: MobileTopBarMode;
  backTo?: string;
  backLabelKey?: I18nKey;
}

export function getMobileTopBarState(pathname: string): MobileTopBarState {
  if (pathname === SETTINGS_PREFIX) {
    return { mode: "menu" };
  }

  if (
    pathname.startsWith(`${SETTINGS_PREFIX}/`) &&
    pathname.length > SETTINGS_PREFIX.length
  ) {
    return {
      mode: "back",
      backTo: SETTINGS_PREFIX,
      backLabelKey: I18nKey.SETTINGS$TITLE,
    };
  }

  if (pathname === CUSTOMIZE_HUB || pathname === MARKETPLACE_PATH) {
    return { mode: "menu" };
  }

  if (
    pathname === APPS_MANAGEMENT_PATH ||
    EXTENSIONS_DETAIL_PATHS.some(
      (path) => pathname === path || pathname.startsWith(`${path}/`),
    )
  ) {
    return {
      mode: "back",
      backTo: CUSTOMIZE_HUB,
      backLabelKey: I18nKey.NAV$CUSTOMIZE,
    };
  }

  return { mode: "menu" };
}
