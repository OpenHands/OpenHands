import { useLocalStorage } from "@uidotdev/usehooks";
import { useMemo, useState } from "react";
import {
  defaultLayoutFor,
  placeCard,
  sanitizeLayout,
  type CardSize,
  type FactoryCard,
  type DropPlace,
  type PlacedCard,
} from "#/components/features/factories/factory-cards";
import type { MetricCardView } from "#/types/factory-cards";
import { useActiveBackend } from "#/contexts/active-backend-context";

interface Draft {
  factoryId: string;
  /** Null stands for the default layout, which is not the same as an empty page. */
  cards: PlacedCard[] | null;
}

/**
 * The cards on a factory's Overview, and the changes to them until they are saved.
 *
 * Preview only: the layout is saved in this browser. The shared layout needs the
 * automation service API of OHE-4444.
 */
export function useFactoryLayout(
  factoryId: string,
  cardsCatalog: readonly FactoryCard[],
) {
  const active = useActiveBackend();
  // No initial value: it would be written to storage and look like a saved layout.
  const [stored, setStored] = useLocalStorage<PlacedCard[] | undefined>(
    `oh:factory-overview-layout:${active.backend.id}:${active.orgId ?? "-"}:${factoryId}`,
  );
  const saved = useMemo(() => {
    const layout = sanitizeLayout(stored, cardsCatalog);
    return layout?.length || !stored?.length ? layout : null;
  }, [cardsCatalog, stored]);
  const [anyDraft, setDraft] = useState<Draft | null>(null);
  const [draggedId, setDraggedId] = useState<string | null>(null);
  const draft = anyDraft?.factoryId === factoryId ? anyDraft : null;
  const cards = (draft ? draft.cards : saved) ?? defaultLayoutFor(cardsCatalog);

  const change = (next: PlacedCard[] | null) =>
    setDraft({ factoryId, cards: next });

  return {
    cards,
    isEditing: draft !== null,
    draggedId,
    setDraggedId,
    edit: () => change(saved),
    cancel: () => setDraft(null),
    save: () => {
      setStored(draft?.cards ?? undefined);
      setDraft(null);
    },
    reset: () => change(null),
    place: (id: string, place: DropPlace | null) =>
      change(placeCard(cards, id, place, cardsCatalog)),
    /** One place earlier (-1) or later (1). */
    move: (id: string, step: -1 | 1) => {
      const neighbour = cards[cards.findIndex((card) => card.id === id) + step];
      if (!neighbour) return;
      change(
        placeCard(
          cards,
          id,
          {
            id: neighbour.id,
            position: step < 0 ? "before" : "after",
          },
          cardsCatalog,
        ),
      );
    },
    remove: (id: string) => change(cards.filter((card) => card.id !== id)),
    resize: (id: string, size: CardSize) =>
      change(cards.map((card) => (card.id === id ? { ...card, size } : card))),
    resetView: (id: string) =>
      change(
        cards.map((card) =>
          card.id === id ? { id: card.id, size: card.size } : card,
        ),
      ),
    /** Saves one view option. Undefined goes back to the declared default. */
    setView: <K extends keyof NonNullable<PlacedCard["view"]>>(
      id: string,
      option: K,
      value: MetricCardView[K] | undefined,
    ) =>
      change(
        cards.map((card) => {
          if (card.id !== id) return card;
          const { [option]: _, ...rest } = card.view ?? {};
          const view =
            value === undefined ? rest : { ...rest, [option]: value };
          return Object.keys(view).length
            ? { ...card, view }
            : { id: card.id, size: card.size };
        }),
      ),
  };
}

export type FactoryLayout = ReturnType<typeof useFactoryLayout>;
