import type { LucideIcon } from "lucide-react";
import type { I18nKey } from "#/i18n/declaration";

/** A tab a flavor adds to a conversation's right panel. */
export type FlavorPanel = "spreadsheet" | "findings";

/** A task a flavor's home offers under the message box. */
export interface FlavorStarter {
  id: string;
  titleKey: I18nKey;
  /** One line under the title. A starter without it is shown as a pill. */
  descriptionKey?: I18nKey;
  /** What a click puts in the message box. */
  promptKey: I18nKey;
}

/** A connector a flavor recommends. */
export interface FlavorConnector {
  /** The connector's id in the integration catalog. */
  id: string;
  /** Why this flavor recommends it, in one line. */
  descriptionKey: I18nKey;
}

/** The one kind of file a flavor's home asks for. */
export interface FlavorHomeAttachment {
  labelKey: I18nKey;
  hintKey: I18nKey;
  /** Shown over the message box while a file is dragged across the page. */
  dropTitleKey: I18nKey;
  rejectedTitleKey: I18nKey;
  rejectedBodyKey: I18nKey;
  /** The `accept` value of the file picker, such as ".xlsx,.csv". */
  accept: string;
  /** Whether a file is of that kind and small enough to add. */
  accepts: (file: File) => boolean;
}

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
    starters?: readonly FlavorStarter[];
    attachment?: FlavorHomeAttachment;
  };
  /** The message box's hint inside a conversation. Absent keeps the general one. */
  conversationPlaceholderKey?: I18nKey;
  /** The flavor's own words in the sidebar. Absent keeps the general ones. */
  sidebar?: {
    newConversationKey: I18nKey;
    conversationsHeadingKey?: I18nKey;
    /** The flavor's own pages, listed between "new" and Connectors. */
    links?: readonly {
      id: string;
      to: string;
      labelKey: I18nKey;
      icon: LucideIcon;
    }[];
  };
  /** Shown on the flavor's home and first on its connectors page. */
  recommendedConnectors?: readonly FlavorConnector[];
  /** Tabs this flavor adds to a conversation's right panel, first in the strip. */
  panels?: readonly FlavorPanel[];
  /**
   * The server picks the model of this flavor's conversations and refuses a
   * change, so the message box offers no model to choose.
   */
  serverSetsModel?: boolean;
  /**
   * The largest spreadsheet (.xlsx, .csv) that can be attached here. Absent
   * keeps the general attachment limit for spreadsheets too.
   */
  spreadsheetUploadBytes?: number;
}
