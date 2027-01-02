import { useTranslation } from "react-i18next";
import type { FlavorStarter } from "#/flavors/types";
import { useConversationStore } from "#/stores/conversation-store";
import { composerChipUnselectedClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

interface FlavorHomeStartersProps {
  starters: readonly FlavorStarter[];
  /** Values a starter's text refers to, such as the domain to test. */
  values?: Record<string, string>;
  disabled?: boolean;
}

/**
 * The tasks a flavor's home offers. A click puts the task in the message box,
 * where it can still be changed before it is sent. Starters with a
 * description are cards, in two columns; the others are pills in a row.
 */
export function FlavorHomeStarters({
  starters,
  values,
  disabled = false,
}: FlavorHomeStartersProps) {
  const { t } = useTranslation("openhands");
  const asCards = starters.some((starter) => starter.descriptionKey);

  return (
    <ul
      data-testid="flavor-home-starters"
      className={
        asCards
          ? "grid w-full grid-cols-1 gap-3 sm:grid-cols-2"
          : "flex w-full flex-wrap justify-center gap-2"
      }
    >
      {starters.map((starter) => (
        <li key={starter.id} className={asCards ? "flex" : undefined}>
          <button
            type="button"
            data-testid={`flavor-starter-${starter.id}`}
            disabled={disabled}
            className={
              asCards
                ? "flex w-full flex-col gap-1 rounded-xl border border-border bg-base-secondary p-4 text-left transition-colors hover:bg-interactive-hover-low focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60 disabled:opacity-50"
                : cn(composerChipUnselectedClassName, "h-7")
            }
            onClick={() =>
              useConversationStore
                .getState()
                .setMessageToSend(t(starter.promptKey, values), "home")
            }
          >
            {asCards ? (
              <>
                <span className="text-sm font-medium text-foreground">
                  {t(starter.titleKey)}
                </span>
                {starter.descriptionKey ? (
                  <span className="text-xs text-muted">
                    {t(starter.descriptionKey)}
                  </span>
                ) : null}
              </>
            ) : (
              t(starter.titleKey)
            )}
          </button>
        </li>
      ))}
    </ul>
  );
}
