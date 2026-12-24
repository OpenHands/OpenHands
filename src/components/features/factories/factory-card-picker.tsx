import { Plus } from "lucide-react";
import { isSampleCardId } from "#/api/factory-cards/fixtures";
import { useTranslation } from "react-i18next";
import {
  CARD_SIZE_LABEL,
  FactoryCardSizeGlyph,
} from "#/components/features/factories/factory-card-size-glyph";
import {
  defaultCardSize,
  type FactoryCard,
} from "#/components/features/factories/factory-cards";
import type { FactoryLayout } from "#/hooks/use-factory-layout";
import { useFactoryPageCardDisplaySupported } from "#/hooks/query/use-factories";
import { I18nKey } from "#/i18n/declaration";
import { extensionModuleCardSurfaceClassName } from "#/utils/extension-module-card-classes";
import { cn } from "#/utils/utils";

const GROUPS: { source: FactoryCard["source"]; label: I18nKey }[] = [
  { source: "builtin", label: I18nKey.FACTORIES$CARDS_BUILT_IN },
  { source: "automation", label: I18nKey.FACTORIES$CARDS_FROM_AUTOMATIONS },
];

/**
 * The cards to add, with a button or by dragging them onto the page. A service
 * that lists `factoryPageCardDisplay` takes the same card more than once, so
 * every card stays listed. An older one does not know `placement_id` and
 * refuses the page, so only the cards that are not on it are listed.
 */
export function FactoryCardPicker({
  cardsCatalog,
  layout,
}: {
  cardsCatalog: readonly FactoryCard[];
  layout: FactoryLayout;
}) {
  const { t } = useTranslation("openhands");
  const allowsRepeats = useFactoryPageCardDisplaySupported();
  const available = allowsRepeats
    ? cardsCatalog
    : cardsCatalog.filter(
        (card) => !layout.cards.some(({ id }) => id === card.id),
      );

  return (
    <section
      data-testid="factory-card-picker"
      className="flex flex-col gap-4 text-sm"
    >
      <div className="px-2">
        <h2 className="font-medium text-contrast">
          {t(I18nKey.FACTORIES$ADD_CARDS)}
        </h2>
        <p className="mt-1 text-xs text-muted">
          {t(
            allowsRepeats
              ? I18nKey.FACTORIES$ADD_CARDS_HINT_REPEAT
              : I18nKey.FACTORIES$ADD_CARDS_HINT,
          )}
        </p>
      </div>
      {GROUPS.map(({ source, label }) => {
        const cards = available.filter((card) => card.source === source);
        if (cards.length === 0 && allowsRepeats) return null;
        return (
          <div key={source} className="flex flex-col gap-2">
            <h3 className="px-2 text-xs text-muted">{t(label)}</h3>
            {cards.length === 0 && (
              <p className="px-2 text-xs text-text-dim">
                {t(I18nKey.FACTORIES$ALL_CARDS_ADDED)}
              </p>
            )}
            <ul className="flex flex-col gap-2">
              {cards.map((card) => {
                const name =
                  "key" in card.title ? t(card.title.key) : card.title.text;
                const size = defaultCardSize(card);
                return (
                  <li
                    key={card.id}
                    draggable
                    data-testid={`factory-card-option-${card.id}`}
                    onDragStart={(event) => {
                      const { dataTransfer } = event;
                      dataTransfer.effectAllowed = "move";
                      dataTransfer.setData("text/plain", card.id);
                      layout.setDragged({ kind: "card", cardId: card.id });
                    }}
                    onDragEnd={() => layout.setDragged(null)}
                    className={cn(
                      extensionModuleCardSurfaceClassName,
                      "flex cursor-grab items-center gap-3 p-2 active:cursor-grabbing",
                    )}
                  >
                    <span className="flex w-6 shrink-0 justify-center text-muted">
                      <FactoryCardSizeGlyph size={size} />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-content">
                        {name}
                      </span>
                      <span className="block truncate text-xs text-muted">
                        {t(CARD_SIZE_LABEL[size])}
                        {isSampleCardId(card.id) &&
                          ` · ${t(I18nKey.FACTORIES$CARD_SAMPLE)}`}
                      </span>
                    </span>
                    <button
                      type="button"
                      aria-label={t(I18nKey.FACTORIES$ADD_CARD, { name })}
                      onClick={() => layout.add(card.id, null)}
                      className="flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-md bg-surface-raised text-content hover:bg-interactive-hover focus:outline-none focus-visible:ring-1 focus-visible:ring-focus"
                    >
                      <Plus className="size-4" aria-hidden />
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        );
      })}
    </section>
  );
}
