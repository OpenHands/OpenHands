import { useCallback } from "react";
import { useTranslation } from "react-i18next";
import { useQueryClient } from "@tanstack/react-query";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import { useSwitchLlmProfileAndLog } from "#/hooks/mutation/use-switch-llm-profile-and-log";
import { getLastRenderableEventId } from "#/hooks/chat/model-command-event-anchor";
import { LLM_PROFILES_QUERY_KEYS } from "#/hooks/query/query-keys";
import { I18nKey } from "#/i18n/declaration";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useModelStore } from "#/stores/model-store";
import { markHomeModelPick } from "#/stores/home-model-pick";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { MODEL_COMMAND } from "#/utils/constants";

const MODEL_PREFIX = `${MODEL_COMMAND} `;

/**
 * Intercepts "/model" submissions (both local and cloud backends manage the
 * LLM through saved profiles):
 *   - "/model"        → render an inline list of saved profiles in the chat
 *   - "/model <name>" → switch the running conversation's LLM profile; in
 *                       the Home launcher (`ownsHomeModelPick`), run the next
 *                       home launch on it only. Another composer without a
 *                       conversation reports that it cannot switch there.
 * Anything that isn't a "/model" command falls through to `onSubmit`.
 */
export const useModelInterceptor = (
  conversationId: string | null | undefined,
  onSubmit: (message: string) => void,
  { ownsHomeModelPick = false }: { ownsHomeModelPick?: boolean } = {},
) => {
  const showProfiles = useModelStore((s) => s.show);
  const queryClient = useQueryClient();
  const { switchAndLog } = useSwitchLlmProfileAndLog();
  const { backend, orgId } = useActiveBackend();
  const { t } = useTranslation();

  return useCallback(
    (message: string) => {
      const trimmed = message.trim();
      const isModel =
        trimmed === MODEL_COMMAND || trimmed.startsWith(MODEL_PREFIX);
      if (!isModel) {
        onSubmit(message);
        return;
      }

      const arg = trimmed.slice(MODEL_COMMAND.length).trim();

      if (arg && conversationId) {
        switchAndLog(conversationId, arg);
        return;
      }

      // No conversation and not the Home launcher (e.g. the new-automation
      // form): its launch takes no one-time LLM, so say the switch did not
      // apply instead of queueing a pick for an unrelated Home launch.
      if (arg && !ownsHomeModelPick) {
        displayErrorToast(t(I18nKey.MODEL$SWITCH_FAILED, { name: arg }));
        return;
      }

      // Bare `/model` lists profiles inline, which needs a conversation to
      // anchor the entry to; swallow it silently on the home page.
      if (!arg && !conversationId) return;

      const anchorEventId = conversationId ? getLastRenderableEventId() : null;

      // Imperative fetch through the query cache so the result lands on the
      // same key `useLlmProfiles` reads. `staleTime: 0` forces a fresh fetch
      // each time the user types /model.
      // Multiple rapid /model submissions intentionally append multiple chat
      // entries, matching normal command history behavior rather than replacing
      // earlier results.

      queryClient
        .fetchQuery({
          queryKey: [...LLM_PROFILES_QUERY_KEYS.all, backend.id, orgId],
          queryFn: ProfilesService.listProfiles,
          staleTime: 0,
        })
        .then(({ profiles }) => {
          if (conversationId) {
            showProfiles(conversationId, anchorEventId, profiles);
            return;
          }
          // Home `/model NAME` is the same one-time pick as the home picker:
          // the next home launch runs on it, and nothing is saved/activated.
          if (profiles.some((profile) => profile.name === arg)) {
            markHomeModelPick(backend.id, orgId, arg);
          } else {
            displayErrorToast(t(I18nKey.MODEL$SWITCH_FAILED, { name: arg }));
          }
        })
        .catch((err: unknown) => {
          const fallback = t(I18nKey.MODEL$LIST_FAILED);
          const messageText =
            err instanceof Error && err.message ? err.message : fallback;
          displayErrorToast(messageText);
        });
    },
    [
      conversationId,
      ownsHomeModelPick,
      onSubmit,
      showProfiles,
      queryClient,
      switchAndLog,
      backend.id,
      orgId,
      t,
    ],
  );
};
