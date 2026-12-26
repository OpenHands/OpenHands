import { useEffect, useRef } from "react";
import { AgentState } from "#/types/agent-state";
import { useSettings } from "#/hooks/query/use-settings";
import notificationSound from "#/assets/notification.mp3";
import { I18nKey } from "#/i18n/declaration";
import { useDesktopNotificationsStore } from "#/stores/desktop-notifications-store";
import { useTranslation } from "react-i18next";

const NOTIFICATION_MESSAGES: Partial<Record<AgentState, I18nKey>> = {
  [AgentState.AWAITING_USER_INPUT]: I18nKey.AGENT_STATUS$WAITING_FOR_TASK,
  [AgentState.FINISHED]: I18nKey.AGENT_STATUS$AGENT_STOPPED,
  [AgentState.AWAITING_USER_CONFIRMATION]:
    I18nKey.AGENT_STATUS$WAITING_FOR_USER_CONFIRMATION,
};

/**
 * Hook that plays a notification sound and, when enabled, raises a desktop
 * notification when the agent transitions into a state that requires user
 * attention. The browser tab title itself is
 * managed by `useAppTitle`, which prefixes the title with an emoji that
 * reflects the current agent state.
 */
export interface AgentNotificationTarget {
  id?: string | null;
  title?: string | null;
}

export function useAgentNotification(
  curAgentState: AgentState,
  target: AgentNotificationTarget = {},
) {
  const { data: settings } = useSettings();
  const audioRef = useRef<HTMLAudioElement | undefined>(undefined);
  const prevStateRef = useRef<AgentState | undefined>(undefined);

  // Initialize audio only in browser environment, inside useEffect to
  // avoid side effects during render (React 18 strict mode, SSR safety).
  useEffect(() => {
    if (typeof window !== "undefined" && !audioRef.current) {
      audioRef.current = new Audio(notificationSound);
      audioRef.current.volume = 0.5;
    }
  }, []);

  const isSoundEnabled = settings?.enable_sound_notifications ?? false;
  const isDesktopNotificationsEnabled = useDesktopNotificationsStore(
    (state) => state.enabled,
  );
  const { t } = useTranslation();

  // Trigger notification only on actual state transitions into a
  // notification-worthy state — not when unrelated deps (e.g. settings) change.
  useEffect(() => {
    if (prevStateRef.current === curAgentState) return;
    prevStateRef.current = curAgentState;

    const messageKey = NOTIFICATION_MESSAGES[curAgentState];
    if (!messageKey) return;

    if (isSoundEnabled && audioRef.current) {
      audioRef.current.currentTime = 0;
      audioRef.current.play().catch(() => {
        // Ignore autoplay errors (browsers may block autoplay)
      });
    }

    // Opt-in and additive: the sound above is unchanged. A notification is
    // only raised while the tab is in the background, which is when the user
    // would otherwise miss the handoff.
    if (
      isDesktopNotificationsEnabled &&
      typeof window !== "undefined" &&
      typeof Notification !== "undefined" &&
      Notification.permission === "granted" &&
      document.visibilityState === "hidden"
    ) {
      try {
        const notification = new Notification(t(messageKey), {
          body: target.title || target.id || document.title,
          tag: target.id ?? undefined,
        });
        notification.onclick = () => {
          window.focus();
          notification.close();
        };
      } catch {
        // A platform may reject constructing a notification; the chat and the
        // sound path must keep working.
      }
    }
  }, [
    curAgentState,
    isSoundEnabled,
    isDesktopNotificationsEnabled,
    t,
    target.id,
    target.title,
  ]);
}
