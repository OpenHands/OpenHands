import { useState, type CSSProperties } from "react";
import { ChevronDown, Plus } from "lucide-react";
import { isSampleCardId } from "#/api/factory-cards/fixtures";
import { useTranslation } from "react-i18next";
import { AccordionPanel } from "#/components/features/diff-viewer/accordion-panel";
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

type GroupId = "factory" | "builtin" | "sample";

/** In the order shown, which is also the order the one that opens first is chosen in. */
const GROUPS: {
  id: GroupId;
  label: I18nKey;
  has: (card: FactoryCard) => boolean;
}[] = [
  {
    id: "factory",
    label: I18nKey.FACTORIES$CARDS_FROM_FACTORY,
    has: (card) => card.source === "automation" && !isSampleCardId(card.id),
  },
  {
    id: "builtin",
    label: I18nKey.FACTORIES$CARDS_BUILT_IN,
    has: (card) => card.source === "builtin",
  },
  {
    id: "sample",
    label: I18nKey.FACTORIES$CARDS_SAMPLE,
    has: (card) => isSampleCardId(card.id),
  },
];

/**
 * In the sticky desktop column the picker is at most a screen tall, less the
 * column's top offset and as much again below it, and scrolls as a whole past
 * that. An open group's list is as long as its cards.
 */
const PICKER_MAX_HEIGHT = {
  "--factory-card-picker-max-height": "calc(100dvh - 4rem)",
} as CSSProperties;

/**
 * The cards to add, with a button or by dragging them onto the page, in three
 * groups of which one is open at a time: the picker sits in a narrow column
 * and the groups together are taller than a screen. The first group with a
 * card to add opens first.
 *
 * A service that lists `factoryPageCardDisplay` takes the same card more than
 * once, so every card stays listed. An older one does not know `placement_id`
 * and refuses the page, so only the cards that are not on it are listed.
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
  const [openGroup, setOpenGroup] = useState<GroupId | null>(
    () => GROUPS.find(({ has }) => available.some(has))?.id ?? null,
  );

  return (
    <section
      data-testid="factory-card-picker"
      className="custom-scrollbar flex flex-col gap-4 text-sm lg:max-h-(--factory-card-picker-max-height) lg:overflow-y-auto"
      style={PICKER_MAX_HEIGHT}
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
      {GROUPS.map(({ id, label, has }) => {
        if (!cardsCatalog.some(has)) return null;
        const cards = available.filter(has);
        const isOpen = openGroup === id;
        return (
          <div key={id} className="flex flex-col gap-2">
            <button
              type="button"
              aria-expanded={isOpen}
              data-testid={`factory-card-group-${id}`}
              onClick={() => setOpenGroup(isOpen ? null : id)}
              className="flex cursor-pointer items-center justify-between px-2 text-xs text-muted hover:text-content focus:outline-none focus-visible:ring-1 focus-visible:ring-focus"
            >
              {t(label)}
              <ChevronDown
                className={cn("size-4 transition-transform", {
                  "rotate-180": isOpen,
                })}
                aria-hidden
              />
            </button>
            <AccordionPanel open={isOpen}>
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
            </AccordionPanel>
          </div>
        );
      })}
    </section>
  );
}
