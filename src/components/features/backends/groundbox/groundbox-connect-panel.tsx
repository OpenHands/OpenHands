import React from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Loader2 } from "lucide-react";

import { withBackendSelectionParams } from "#/api/backend-registry/url-selection";
import {
  buildGroundboxBackendInput,
  getGroundboxErrorMessage,
  requireGroundboxBridge,
} from "#/api/groundbox/groundbox-bridge";
import { NEW_CHAT_PATH } from "#/api/mars/mars-tunnel-backend";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ErrorAlert } from "#/components/shared/error-alert";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackendContext } from "#/contexts/active-backend-context";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

export const GROUNDBOX_AUTH_QUERY_KEY = ["groundbox", "auth"] as const;

const PANEL_CLASS =
  "flex backend-chooser-cloud-panel w-full flex-col items-center justify-center rounded-xl border border-border px-5";
const LINK_BUTTON_CLASS =
  "cursor-pointer text-xs text-muted hover:text-white disabled:cursor-not-allowed";

interface GroundboxConnectPanelProps {
  /** The sandbox is up and the user is now in a new conversation on it. */
  onConnected: () => void;
}

/**
 * The "Groundbox" option in the connect chooser: sign in once (the key stays
 * in the desktop app's main process), then start an agent-server in a new
 * sandbox. The sandbox is registered like any remote agent-server.
 */
export function GroundboxConnectPanel({
  onConnected,
}: GroundboxConnectPanelProps) {
  const { t } = useTranslation("openhands");
  const queryClient = useQueryClient();
  const { addBackend } = useActiveBackendContext();
  const { navigate } = useNavigation();
  const [error, setError] = React.useState<string | null>(null);

  const auth = useQuery({
    queryKey: GROUNDBOX_AUTH_QUERY_KEY,
    queryFn: () => requireGroundboxBridge().getAuthState(),
  });
  const onAuthChanged = (state: unknown) =>
    queryClient.setQueryData(GROUNDBOX_AUTH_QUERY_KEY, state);

  const signIn = useMutation({
    mutationFn: (signUp: boolean) =>
      requireGroundboxBridge().signIn({ signUp }),
    onMutate: () => setError(null),
    onSuccess: onAuthChanged,
    onError: (failure) =>
      setError(
        getGroundboxErrorMessage(failure) ??
          t(I18nKey.GROUNDBOX$SIGN_IN_FAILED),
      ),
  });

  const signOut = useMutation({
    mutationFn: () => requireGroundboxBridge().signOut(),
    onMutate: () => setError(null),
    onSuccess: onAuthChanged,
  });

  const launch = useMutation({
    mutationFn: () => requireGroundboxBridge().launchSandbox(),
    onMutate: () => setError(null),
    onSuccess: (sandbox) => {
      const backend = addBackend(buildGroundboxBackendInput(sandbox));
      navigate(
        withBackendSelectionParams(NEW_CHAT_PATH, { backend, orgId: null }),
      );
      onConnected();
    },
    onError: (failure) =>
      setError(
        getGroundboxErrorMessage(failure) ?? t(I18nKey.GROUNDBOX$LAUNCH_FAILED),
      ),
  });

  if (auth.isPending) {
    return (
      <div className={PANEL_CLASS}>
        <Loader2 className="size-5 animate-spin text-muted" aria-hidden />
      </div>
    );
  }

  const state = auth.data;
  const errorAlert = error ? (
    <ErrorAlert testId="groundbox-error" className="w-full">
      {error}
    </ErrorAlert>
  ) : null;

  if (!state?.signedIn) {
    return (
      <div
        data-testid="groundbox-connect-panel"
        className={cn(PANEL_CLASS, "gap-4 py-6")}
      >
        <div className="flex max-w-sm flex-col items-center gap-1.5 text-center">
          <h3 className="text-balance text-base font-medium text-white">
            {t(I18nKey.GROUNDBOX$SIGN_IN_TITLE)}
          </h3>
          <p className="text-pretty text-sm leading-relaxed text-muted">
            {t(I18nKey.GROUNDBOX$SIGN_IN_DESCRIPTION)}
          </p>
        </div>
        <BrandButton
          type="button"
          variant="primary"
          isDisabled={signIn.isPending}
          onClick={() => signIn.mutate(false)}
          testId="groundbox-sign-in"
          className="w-full max-w-sm"
          startContent={
            signIn.isPending ? (
              <Loader2 className="size-4 animate-spin" aria-hidden />
            ) : null
          }
        >
          {signIn.isPending
            ? t(I18nKey.GROUNDBOX$SIGNING_IN)
            : t(I18nKey.GROUNDBOX$SIGN_IN)}
        </BrandButton>
        <button
          type="button"
          onClick={() => signIn.mutate(true)}
          disabled={signIn.isPending}
          data-testid="groundbox-sign-up"
          className={LINK_BUTTON_CLASS}
        >
          {t(I18nKey.GROUNDBOX$CREATE_ACCOUNT)}
        </button>
        {errorAlert}
      </div>
    );
  }

  return (
    <div
      data-testid="groundbox-connect-panel"
      className={cn(PANEL_CLASS, "gap-4 py-6")}
    >
      <p className="max-w-sm text-pretty text-center text-sm leading-relaxed text-muted">
        {t(I18nKey.GROUNDBOX$LAUNCH_DESCRIPTION)}
      </p>
      <BrandButton
        type="button"
        variant="primary"
        isDisabled={launch.isPending}
        onClick={() => launch.mutate()}
        testId="groundbox-launch"
        className="w-full max-w-sm"
        startContent={
          launch.isPending ? (
            <Loader2 className="size-4 animate-spin" aria-hidden />
          ) : null
        }
      >
        {launch.isPending
          ? t(I18nKey.GROUNDBOX$LAUNCHING)
          : t(I18nKey.GROUNDBOX$LAUNCH)}
      </BrandButton>
      {errorAlert}
      <div className="flex w-full max-w-sm flex-wrap items-center gap-x-3 gap-y-0.5 border-t border-border pt-2.5 text-xs">
        <span
          aria-hidden
          className="size-1.5 shrink-0 rounded-full bg-status-success"
        />
        <span className="min-w-0 flex-1 truncate text-muted">
          {t(I18nKey.GROUNDBOX$SIGNED_IN)}
        </span>
        <button
          type="button"
          onClick={() => signOut.mutate()}
          disabled={signOut.isPending || launch.isPending}
          data-testid="groundbox-sign-out"
          className={LINK_BUTTON_CLASS}
        >
          {t(I18nKey.GROUNDBOX$SIGN_OUT)}
        </button>
        {state.isPersistent ? null : (
          <p className="w-full pl-4.5 text-muted">
            {t(I18nKey.GROUNDBOX$KEY_IN_MEMORY)}
          </p>
        )}
      </div>
    </div>
  );
}
