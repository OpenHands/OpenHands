import { GripVertical, X } from "lucide-react";
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import {
  CARD_SIZE_LABEL,
  FactoryCardSizeGlyph,
} from "#/components/features/factories/factory-card-size-glyph";
import {
  FactoryCardLink,
  type CardLink,
} from "#/components/features/factories/factory-card-link";
import { FactoryCardOptionsPopover } from "#/components/features/factories/factory-card-options-popover";
import {
  sizesInOrder,
  type CardSize,
  type FactoryCard,
  type PlacedCard,
} from "#/components/features/factories/factory-cards";
import type { FactoryLayout } from "#/hooks/use-factory-layout";
import { I18nKey } from "#/i18n/declaration";
import { getApiErrorMessage } from "#/utils/api-error-message";
import { extensionModuleCardSurfaceClassName } from "#/utils/extension-module-card-classes";
import { cn } from "#/utils/utils";

const SIZE_CLASS: Record<CardSize, string> = {
  small: "",
  tall: "row-span-2",
  large: "row-span-2 @sm:col-span-2",
  full: "row-span-3 @sm:col-span-2 @2xl:col-span-4",
};

const CONTROL_CLASS =
  "flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-md text-muted hover:bg-interactive-hover hover:text-content focus:outline-none focus-visible:ring-1 focus-visible:ring-focus";

const STEP_BY_KEY: Record<string, -1 | 1 | undefined> = {
  ArrowLeft: -1,
  ArrowUp: -1,
  ArrowRight: 1,
  ArrowDown: 1,
};

/** One card on the page: its size, its title and, while editing, the controls that move, resize and remove it. */
export function FactoryCardFrame({
  card,
  placed,
  title,
  layout,
  link,
  onMoveWithKeyboard,
  dropLine,
  children,
}: {
  card: FactoryCard;
  placed: PlacedCard;
  /** The saved title override, else the card's own. */
  title: string;
  layout: FactoryLayout;
  /** Makes the whole card a link. Null: the card is not clickable. */
  link: CardLink | null;
  onMoveWithKeyboard: (placementId: string, step: -1 | 1) => void;
  /** Where the dragged card would land, drawn on this edge. */
  dropLine: "left" | "right" | "top" | "bottom" | null;
  children: ReactNode;
}) {
  const { t } = useTranslation("openhands");
  const { size } = placed;
  const name = title;
  const optionError = layout.optionErrors.get(placed.placementId);

  return (
    <li
      data-card={placed.placementId}
      data-size={size}
      data-testid={`factory-card-${placed.placementId}`}
      className={cn(
        extensionModuleCardSurfaceClassName,
        "relative flex min-w-0 flex-col p-4",
        SIZE_CLASS[size],
        layout.isEditing && "inset-ring inset-ring-border",
        link && "isolate hover:bg-interactive-hover-low",
        layout.dragged?.kind === "placement" &&
          layout.dragged.placementId === placed.placementId &&
          "opacity-40",
      )}
    >
      {dropLine ? (
        <span
          aria-hidden="true"
          data-testid="factory-card-drop-line"
          className={cn(
            "absolute rounded-full bg-focus",
            dropLine === "left" && "inset-y-3 left-0 w-1",
            dropLine === "right" && "inset-y-3 right-0 w-1",
            dropLine === "top" && "inset-x-3 top-0 h-1",
            dropLine === "bottom" && "inset-x-3 bottom-0 h-1",
          )}
        />
      ) : null}
      {layout.isEditing ? (
        // A row too narrow for every control (a table card at Small or Tall)
        // wraps Options and Remove, together, onto a line of their own at the
        // right, so none of them leaves the card.
        <div className="-mx-1 -mt-1 mb-1 flex flex-wrap items-center justify-end gap-y-1">
          {/* Not a <button>: Firefox does not start a drag on one. */}
          <div
            role="button"
            tabIndex={0}
            draggable
            data-card-handle={placed.placementId}
            aria-label={t(I18nKey.FACTORIES$MOVE_CARD, { name })}
            onDragStart={(event) => {
              const { dataTransfer, currentTarget } = event;
              dataTransfer.effectAllowed = "move";
              dataTransfer.setData("text/plain", placed.placementId);
              const frame = currentTarget.closest("li");
              if (frame) dataTransfer.setDragImage(frame, 24, 24);
              layout.setDragged({
                kind: "placement",
                placementId: placed.placementId,
              });
            }}
            onDragEnd={() => layout.setDragged(null)}
            onKeyDown={(event) => {
              const step = STEP_BY_KEY[event.key];
              if (!step) return;
              event.preventDefault();
              onMoveWithKeyboard(placed.placementId, step);
            }}
            className={cn(
              CONTROL_CLASS,
              "mr-auto cursor-grab active:cursor-grabbing",
            )}
          >
            <GripVertical className="size-4" aria-hidden />
          </div>
          {sizesInOrder(card).map((option) => (
            <button
              key={option}
              type="button"
              aria-label={`${name}: ${t(CARD_SIZE_LABEL[option])}`}
              title={t(CARD_SIZE_LABEL[option])}
              aria-pressed={option === size}
              onClick={() => layout.resize(placed.placementId, option)}
              className={cn(
                CONTROL_CLASS,
                option === size && "bg-surface-raised text-content",
              )}
            >
              <FactoryCardSizeGlyph size={option} />
            </button>
          ))}
          <div className="flex items-center">
            {card.kind === "metric" || card.kind === "table" ? (
              <FactoryCardOptionsPopover
                card={card}
                placed={placed}
                name={name}
                layout={layout}
                controlClassName={cn(CONTROL_CLASS, "ml-1")}
              />
            ) : null}
            <button
              type="button"
              aria-label={t(I18nKey.FACTORIES$REMOVE_CARD, { name })}
              onClick={() => layout.remove(placed.placementId)}
              className={cn(CONTROL_CLASS, "ml-1")}
            >
              <X className="size-4" aria-hidden />
            </button>
          </div>
        </div>
      ) : null}
      {optionError !== undefined ? (
        <p
          role="alert"
          data-testid={`factory-card-options-error-${placed.placementId}`}
          className="mb-1 text-xs text-status-error"
        >
          {t(I18nKey.FACTORY_CARDS$OPTIONS_SAVE_ERROR)}{" "}
          {getApiErrorMessage(optionError, "")}
        </p>
      ) : null}
      <h3 className="truncate text-sm text-muted">
        {link ? <FactoryCardLink link={link}>{name}</FactoryCardLink> : name}
      </h3>
      <div
        className={cn(
          "flex min-h-0 flex-1 flex-col",
          layout.isEditing && "pointer-events-none",
        )}
      >
        {children}
      </div>
    </li>
  );
}
