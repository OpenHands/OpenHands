import React from "react";
import { useTranslation } from "react-i18next";
import type {
  CreateInviteRequest,
  GitHubUser,
  IdentityProvider,
  MemberRole,
} from "#/api/members-service/members-service.types";
import { MembersServiceError } from "#/api/members-service/members-service.api";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsInput } from "#/components/features/settings/settings-input";
import { useCreateInvite } from "#/hooks/mutation/use-members-mutations";
import { useGitHubUserLookup } from "#/hooks/query/use-members";
import { I18nKey } from "#/i18n/declaration";
import { Typography } from "#/ui/typography";
import { formControlFieldClassName } from "#/utils/form-control-classes";
import { settingsListContainerClassName } from "#/utils/settings-list-classes";
import { cn } from "#/utils/utils";
import { ShownOnce } from "./shown-once";
import { MemberAvatar } from "./member-avatar";
import { MEMBER_ROLES, ROLE_LABEL_KEYS } from "./member-list-item";

const INVITE_PROVIDERS: readonly IdentityProvider[] = ["github", "google"];

const PROVIDER_LABEL_KEYS: Record<IdentityProvider, I18nKey> = {
  github: I18nKey.SETTINGS$GITHUB,
  google: I18nKey.MEMBERS$INVITE_GOOGLE,
};

/** GitHub's own login rule: 1-39 of letters, digits and single hyphens. */
const GITHUB_LOGIN_PATTERN =
  /^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$/;

function GitHubPersonCard({ user }: { user: GitHubUser }) {
  const { t } = useTranslation("openhands");
  return (
    <div
      data-testid="invite-github-person"
      className={cn(
        settingsListContainerClassName,
        "flex items-center gap-3 p-3",
      )}
    >
      <MemberAvatar src={user.avatar_url} size="large" />
      <div className="min-w-0 text-sm">
        <div className="truncate text-content-2">{user.name ?? user.login}</div>
        <a
          data-testid="invite-github-profile-link"
          href={user.html_url}
          target="_blank"
          rel="noreferrer noopener"
          className="truncate text-muted hover:underline"
        >
          {t(I18nKey.MEMBERS$VIEW_PROFILE, { login: user.login })}
        </a>
        <div className="text-xs text-muted">
          {t(I18nKey.MEMBERS$GITHUB_ID, { id: user.id })}
        </div>
      </div>
    </div>
  );
}

function inviteErrorMessage(
  error: unknown,
  t: (key: I18nKey) => string,
): string {
  if (error instanceof MembersServiceError && error.code === "conflict") {
    return t(I18nKey.MEMBERS$ALREADY_MEMBER);
  }
  return error instanceof Error ? error.message : t(I18nKey.STATUS$ERROR);
}

/**
 * Invite one person, named by who they are at the provider: a GitHub account
 * (looked up and confirmed, then stored by its numeric ID) or a Google email.
 * Only that person can redeem the link.
 */
export function InviteForm() {
  const { t } = useTranslation("openhands");
  const [provider, setProvider] = React.useState<IdentityProvider>("github");
  const [loginInput, setLoginInput] = React.useState("");
  const [lookedUpLogin, setLookedUpLogin] = React.useState<string | null>(null);
  const [email, setEmail] = React.useState("");
  const [role, setRole] = React.useState<MemberRole>("read");
  const [created, setCreated] = React.useState<{
    url: string;
    who: string;
  } | null>(null);

  const lookup = useGitHubUserLookup(
    provider === "github" ? lookedUpLogin : null,
  );
  const createInvite = useCreateInvite();

  const reset = () => {
    setLoginInput("");
    setLookedUpLogin(null);
    setEmail("");
    setRole("read");
    setCreated(null);
    createInvite.reset();
  };

  if (created) {
    return (
      <ShownOnce
        value={created.url}
        title={t(I18nKey.MEMBERS$INVITE_READY, { who: created.who })}
        copyLabel={t(I18nKey.MEMBERS$COPY_LINK)}
        shownOnceNote={t(I18nKey.MEMBERS$INVITE_SHOWN_ONCE)}
        testId="invite-link"
        valueTestId="invite-link-url"
        onDone={reset}
      />
    );
  }

  const trimmedLogin = loginInput.trim().replace(/^@/, "");
  const loginIsValid = GITHUB_LOGIN_PATTERN.test(trimmedLogin);
  const trimmedEmail = email.trim();
  const emailIsValid = /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmedEmail);
  const person = provider === "github" ? (lookup.data ?? null) : null;

  // Resetting the mutation while it runs would drop its answer, and with it
  // the once-only invite link, so nothing else starts until it settles.
  const isCreating = createInvite.isPending;

  const submitLookup = (event: React.FormEvent) => {
    event.preventDefault();
    if (!loginIsValid || isCreating) return;
    createInvite.reset();
    if (trimmedLogin === lookedUpLogin) {
      // Same name again, e.g. after a failed lookup: ask GitHub again.
      void lookup.refetch();
      return;
    }
    setLookedUpLogin(trimmedLogin);
  };

  const create = () => {
    let request: CreateInviteRequest;
    let who: string;
    if (provider === "github") {
      if (!person) return;
      request = {
        role,
        for_provider: "github",
        for_subject: String(person.id),
        display: {
          login: person.login,
          name: person.name,
          avatar_url: person.avatar_url,
        },
      };
      who = person.login;
    } else {
      if (!emailIsValid) return;
      request = { role, for_provider: "google", for_subject: trimmedEmail };
      who = trimmedEmail;
    }
    createInvite.mutate(request, {
      onSuccess: (answer) => setCreated({ url: answer.url, who }),
    });
  };

  const roleAndCreate = (
    <div className="flex flex-wrap items-end gap-3">
      <label className="flex flex-col gap-1.5 text-sm text-foreground">
        {t(I18nKey.MEMBERS$INVITE_ROLE)}
        <select
          data-testid="invite-role-select"
          className={cn(formControlFieldClassName, "w-28")}
          value={role}
          onChange={(event) => setRole(event.target.value as MemberRole)}
        >
          {MEMBER_ROLES.map((option) => (
            <option key={option} value={option}>
              {t(ROLE_LABEL_KEYS[option])}
            </option>
          ))}
        </select>
      </label>
      <BrandButton
        testId="invite-create-button"
        type="button"
        variant="primary"
        onClick={create}
        isDisabled={isCreating}
      >
        {t(I18nKey.MEMBERS$CREATE_INVITE)}
      </BrandButton>
    </div>
  );

  return (
    <section data-testid="invite-form" className="flex flex-col gap-3">
      <Typography.H3>{t(I18nKey.MEMBERS$INVITE_TITLE)}</Typography.H3>

      <div role="radiogroup" className="flex gap-4 text-sm">
        {INVITE_PROVIDERS.map((option) => (
          <label key={option} className="flex items-center gap-1.5">
            <input
              type="radio"
              name="invite-provider"
              data-testid={`invite-provider-${option}`}
              value={option}
              checked={provider === option}
              disabled={isCreating}
              onChange={() => {
                setProvider(option);
                createInvite.reset();
              }}
            />
            {t(PROVIDER_LABEL_KEYS[option])}
          </label>
        ))}
      </div>

      {provider === "github" ? (
        <>
          <form
            onSubmit={submitLookup}
            className="flex flex-wrap items-end gap-3"
          >
            <SettingsInput
              testId="invite-github-login"
              label={t(I18nKey.MEMBERS$GITHUB_LOGIN)}
              type="text"
              value={loginInput}
              onChange={(value) => {
                setLoginInput(value);
                setLookedUpLogin(null);
              }}
              className="w-64"
            />
            <BrandButton
              testId="invite-github-lookup"
              type="submit"
              variant="secondary"
              isDisabled={!loginIsValid || lookup.isFetching || isCreating}
            >
              {t(I18nKey.MEMBERS$LOOK_UP)}
            </BrandButton>
          </form>

          {lookedUpLogin && lookup.isSuccess && !person ? (
            <p
              data-testid="invite-github-not-found"
              className="text-sm text-muted"
            >
              {t(I18nKey.MEMBERS$GITHUB_NOT_FOUND, { login: lookedUpLogin })}
            </p>
          ) : null}
          {lookup.isError ? (
            <p role="alert" className="text-sm text-status-error">
              {lookup.error instanceof Error
                ? lookup.error.message
                : t(I18nKey.STATUS$ERROR)}
            </p>
          ) : null}

          {person ? (
            <div className="flex flex-col gap-3">
              <p className="text-sm text-content-2">
                {t(I18nKey.MEMBERS$CONFIRM_PERSON)}
              </p>
              <GitHubPersonCard user={person} />
              {roleAndCreate}
            </div>
          ) : null}
        </>
      ) : (
        <div className="flex flex-col gap-3">
          <SettingsInput
            testId="invite-google-email"
            label={t(I18nKey.MEMBERS$GOOGLE_EMAIL)}
            type="email"
            value={email}
            onChange={setEmail}
            className="w-64"
          />
          {emailIsValid ? roleAndCreate : null}
        </div>
      )}

      {createInvite.isError ? (
        <p
          role="alert"
          data-testid="invite-error"
          className="text-sm text-status-error"
        >
          {inviteErrorMessage(createInvite.error, t)}
        </p>
      ) : null}
    </section>
  );
}
