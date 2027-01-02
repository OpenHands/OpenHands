import { Code2 } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import type { FlavorDefinition } from "../types";

/** The general coding experience: the same app as the build's own path. */
export const codeFlavor: FlavorDefinition = {
  id: "code",
  mount: "/code",
  nameKey: I18nKey.FLAVOR$CODE_NAME,
  descriptionKey: I18nKey.FLAVOR$CODE_DESCRIPTION,
  icon: Code2,
  conversationFlavor: null,
};
