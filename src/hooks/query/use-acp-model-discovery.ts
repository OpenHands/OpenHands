import { useEffect, useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import type { ACPModelDiscovery } from "@openhands/typescript-client";
import AcpService from "#/api/acp-service/acp-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useSearchSecrets } from "#/hooks/query/use-get-secrets";
import { ACP_MODEL_DISCOVERY_QUERY_KEYS } from "#/hooks/query/query-keys";
import {
  ACP_CUSTOM_PRESET_KEY,
  toAcpEffortChoices,
  toAcpModelOptions,
  type ACPEffortChoice,
  type ACPModelOption,
} from "#/constants/acp-providers";
import { useRememberedAcpModels } from "#/hooks/use-remembered-acp-models";
import {
  acpModelScope,
  rememberAcpModels,
} from "#/utils/remembered-acp-models";

async function discover(
  providerKey: string,
  secretNames: string[],
  command?: readonly string[],
  args?: readonly string[],
): Promise<ACPModelDiscovery | null> {
  try {
    if (command?.length || args?.length) {
      return await AcpService.discoverModels(providerKey, secretNames, {
        command,
        args,
      });
    }
    return await AcpService.discoverModels(providerKey, secretNames);
  } catch {
    // Older agent-servers lack the endpoint.
    return null;
  }
}

/** Where {@link useAcpModelDiscovery}'s ``models`` came from. */
export type AcpModelSource = "live" | "remembered" | "none";

/**
 * The models an ACP server offers on the active backend, and the one it uses
 * by default, as its own server reports them for the saved credentials. Only
 * local backends can ask before a conversation starts; otherwise ``models`` is
 * the list the agent last reported with the same secrets (and launch argv when
 * a custom command is used). ``secretRefs`` limits the lookup to the secrets a
 * launch would receive; null means every saved secret.
 */
export function useAcpModelDiscovery(
  providerKey: string | null | undefined,
  {
    enabled = true,
    secretRefs = null,
    command,
    args,
  }: {
    enabled?: boolean;
    secretRefs?: readonly string[] | null;
    command?: readonly string[] | null;
    args?: readonly string[] | null;
  } = {},
) {
  const { backend } = useActiveBackend();
  const isLocal = backend.kind === "local";
  const normalizedCommand = command?.length ? command : undefined;
  const normalizedArgs = args?.length ? args : undefined;
  const isMissingCustomCommand =
    providerKey === ACP_CUSTOM_PRESET_KEY && !normalizedCommand;
  const effectiveProviderKey = isMissingCustomCommand ? null : providerKey;
  const secrets = useSearchSecrets({
    enabled: enabled && isLocal && !isMissingCustomCommand,
  });
  const secretNames = secrets.data
    .map(({ name }) => name)
    .filter((name) => !secretRefs || secretRefs.includes(name))
    .sort();
  const queryEnabled =
    enabled && isLocal && !!effectiveProviderKey && !secrets.isLoading;

  const launchTokens =
    normalizedCommand || normalizedArgs
      ? [...(normalizedCommand ?? []), ...(normalizedArgs ?? [])]
      : undefined;

  const query = useQuery<ACPModelDiscovery | null, Error>({
    queryKey: [
      ...ACP_MODEL_DISCOVERY_QUERY_KEYS.all,
      backend.id,
      effectiveProviderKey,
      secretNames,
      normalizedCommand,
      normalizedArgs,
    ],
    queryFn: () =>
      discover(
        effectiveProviderKey as string,
        secretNames,
        normalizedCommand,
        normalizedArgs,
      ),
    enabled: queryEnabled,
    staleTime: 1000 * 60 * 5,
    gcTime: 1000 * 60 * 15,
    retry: false,
    refetchOnWindowFocus: false,
  });

  const scope = acpModelScope(secretRefs, launchTokens);
  const discovery = queryEnabled ? (query.data ?? null) : null;
  const liveModels = useMemo(
    () => toAcpModelOptions(discovery?.available_models),
    [discovery],
  );
  useEffect(() => {
    if (effectiveProviderKey) {
      rememberAcpModels(backend.id, effectiveProviderKey, scope, liveModels);
    }
  }, [backend.id, effectiveProviderKey, scope, liveModels]);

  const remembered = useRememberedAcpModels(
    enabled ? effectiveProviderKey : null,
    scope,
  );
  let models: ACPModelOption[] = [];
  let source: AcpModelSource = "none";
  if (liveModels.length) {
    models = liveModels;
    source = "live";
  } else if (remembered.length) {
    models = remembered;
    source = "remembered";
  }

  const effortsByModel = useMemo(() => {
    const byModel: Record<string, ACPEffortChoice[]> = {};
    for (const [modelId, options] of Object.entries(
      discovery?.efforts_by_model ?? {},
    )) {
      byModel[modelId] = toAcpEffortChoices(options);
    }
    return byModel;
  }, [discovery]);
  const defaultModelId = discovery?.current_model_id ?? null;

  return {
    discovery,
    models,
    source,
    defaultModelId,
    /** The agent's own effort for ``defaultModelId``. */
    defaultEffort: discovery?.current_effort ?? null,
    /** Effort levels ``modelId`` (null: the agent's default model) offers. */
    effortsFor: (modelId: string | null): ACPEffortChoice[] =>
      effortsByModel[modelId ?? defaultModelId ?? ""] ?? [],
    isDiscovering: queryEnabled && query.isFetching && !query.data,
  };
}
