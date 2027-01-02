import type { LucideIcon } from "lucide-react";
import type { I18nKey } from "#/i18n/declaration";

/** A tab a flavor adds to a conversation's right panel. */
export type FlavorPanel = "spreadsheet";

/**
 * A domain flavor of OpenHands: the same app at its own path, with its own
 * customizations. This is the presentation half of a flavor; the server holds
 * the other half (who may use it, and how its agent is set up).
 *
 * Adding a flavor means adding one definition under `./definitions` and
 * listing it in `./registry`.
 */
export interface FlavorDefinition {
  /** The id the server uses for this flavor (`GET /api/v1/flavors`). */
  id: string;
  /** The path this flavor is served at, such as "/cyber". */
  mount: string;
  nameKey: I18nKey;
  descriptionKey: I18nKey;
  icon: LucideIcon;
  /**
   * The flavor recorded on conversations started here. Null for Code: the
   * general app at another path, whose conversations are ordinary ones.
   */
  conversationFlavor: string | null;
  /** The flavor's own home screen text. Absent keeps the general home. */
  home?: {
    titleKey: I18nKey;
    subtitleKey: I18nKey;
    /** The message box's hint. Absent keeps the general one. */
    placeholderKey?: I18nKey;
    /** Why a conversation cannot be started yet, when it cannot. */
    lockedKey?: I18nKey;
    lockedHintKey?: I18nKey;
  };
  /** Tabs this flavor adds to a conversation's right panel, first in the strip. */
  panels?: readonly FlavorPanel[];
  /**
   * The largest spreadsheet (.xlsx, .csv) that can be attached here. Absent
   * keeps the general attachment limit for spreadsheets too.
   */
  spreadsheetUploadBytes?: number;
}
