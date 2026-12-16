import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  IntelligentUIRequestError,
  intelligentUiService,
  type IntelligentUISettings,
  type IntelligentUIUpdate,
} from "#/api/intelligent-ui-service/intelligent-ui-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useIsExperimentalFeatureEnabled } from "#/hooks/query/use-experimental-features";

export const INTELLIGENT_UI_FEATURE = "intelligent_ui";

export const useIntelligentUi = () =>
  useIsExperimentalFeatureEnabled(INTELLIGENT_UI_FEATURE);

const settingsKey = (backendId: string) =>
  ["intelligent-ui-settings", backendId] as const;

/** The helper, its daily limit and spend, while the feature is on. */
export const useIntelligentUiSettings = () => {
  const enabled = useIntelligentUi();
  const { backend } = useActiveBackend();
  return useQuery<IntelligentUISettings, Error>({
    queryKey: settingsKey(backend.id),
    queryFn: intelligentUiService.getSettings,
    enabled: enabled && backend.kind === "local",
    staleTime: 1000 * 30,
    // 404 with the switch on: the server predates these settings.
    retry: (count, error) =>
      !(error instanceof IntelligentUIRequestError && error.status === 404) &&
      count < 3,
  });
};

/**
 * Whether the helper may show its niceties: the feature is on and the
 * helper is ready (not off, paused for the day or failing).
 */
export const useHelperReady = () => {
  const enabled = useIntelligentUi();
  const { data } = useIntelligentUiSettings();
  return enabled && data?.helper.status === "ready";
};

export const useUpdateIntelligentUiSettings = () => {
  const queryClient = useQueryClient();
  const { backend } = useActiveBackend();
  return useMutation({
    mutationFn: (update: IntelligentUIUpdate) =>
      intelligentUiService.updateSettings(update),
    meta: { disableToast: true },
    onSuccess: (settings) => {
      queryClient.setQueryData(settingsKey(backend.id), settings);
      // A reply cached under the old helper settings must not come back.
      queryClient.removeQueries({
        queryKey: ["suggested-replies", backend.id],
      });
    },
  });
};

export const useTestHelper = () => {
  const queryClient = useQueryClient();
  const { backend } = useActiveBackend();
  return useMutation({
    mutationFn: intelligentUiService.testHelper,
    meta: { disableToast: true },
    onSuccess: ({ settings }) =>
      queryClient.setQueryData(settingsKey(backend.id), settings),
  });
};

/**
 * Replies the user might send next, for the agent's latest message
 * (`lastEventId` changes when a new one arrives). Off unless the feature is
 * on, the helper is ready, and the agent is waiting for the user.
 */
export const useSuggestedReplies = (
  conversationId: string | undefined,
  lastEventId: string | undefined,
  waiting: boolean,
) => {
  const { data: settings, isEnabled } = useIntelligentUiSettings();
  const { backend } = useActiveBackend();
  return useQuery({
    queryKey: ["suggested-replies", backend.id, conversationId, lastEventId],
    queryFn: () => intelligentUiService.suggestedReplies(conversationId!),
    enabled:
      isEnabled &&
      settings?.helper.status === "ready" &&
      waiting &&
      Boolean(conversationId && lastEventId),
    staleTime: Infinity,
    retry: false,
  });
};
