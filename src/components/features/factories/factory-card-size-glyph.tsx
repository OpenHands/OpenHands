import type { CardSize } from "#/components/features/factories/factory-cards";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

export const CARD_SIZE_LABEL: Record<CardSize, I18nKey> = {
  small: I18nKey.FACTORIES$CARD_SIZE_SMALL,
  tall: I18nKey.FACTORIES$CARD_SIZE_TALL,
  large: I18nKey.FACTORIES$CARD_SIZE_LARGE,
  full: I18nKey.FACTORIES$CARD_SIZE_FULL,
};

const GLYPH_CLASS: Record<CardSize, string> = {
  small: "size-1.25",
  tall: "h-2.5 w-1.25",
  large: "size-2.5",
  full: "h-2.5 w-5",
};

/** The card's shape in miniature. */
export function FactoryCardSizeGlyph({ size }: { size: CardSize }) {
  return (
    <span
      aria-hidden="true"
      className={cn("block rounded-xs bg-current", GLYPH_CLASS[size])}
    />
  );
}
