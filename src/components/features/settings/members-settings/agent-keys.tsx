import React from "react";
import { useTranslation } from "react-i18next";
import type { MemberRole } from "#/api/members-service/members-service.types";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsInput } from "#/components/features/settings/settings-input";
import { useCreateAgent } from "#/hooks/mutation/use-members-mutations";
import { I18nKey } from "#/i18n/declaration";
import { Typography } from "#/ui/typography";
import { formControlFieldClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";
import { MEMBER_ROLES, ROLE_LABEL_KEYS } from "./member-list-item";
import { ShownOnce } from "./shown-once";

/**
 * Agent keys: people sign in, agents use keys. A write member names an
 * agent and picks read or write; the agent joins the member list above and
 * its key is shown once. The agent uses the key on the API, or turns it into
 * a browser session (POST /auth/key-session). Disabling it revokes the key.
 */
export function AgentKeys() {
  const { t } = useTranslation("openhands");
  const [name, setName] = React.useState("");
  const [role, setRole] = React.useState<MemberRole>("read");
  const [created, setCreated] = React.useState<{
    name: string;
    secret: string;
  } | null>(null);
  const createAgent = useCreateAgent();

  const create = (event: React.FormEvent) => {
    event.preventDefault();
    const trimmed = name.trim();
    if (!trimmed || createAgent.isPending) return;
    createAgent.mutate(
      { name: trimmed, role },
      {
        onSuccess: (answer) => {
          setCreated({
            name: answer.member.display_name,
            secret: answer.secret,
          });
          setName("");
          setRole("read");
        },
      },
    );
  };

  return (
    <section data-testid="agent-keys" className="flex flex-col gap-3">
      <Typography.H3>{t(I18nKey.KEYS$TITLE)}</Typography.H3>
      <p data-testid="agent-keys-tagline" className="text-sm text-muted">
        {t(I18nKey.KEYS$TAGLINE)}
      </p>
      {created ? (
        <ShownOnce
          value={created.secret}
          title={t(I18nKey.KEYS$READY, { name: created.name })}
          copyLabel={t(I18nKey.KEYS$COPY)}
          shownOnceNote={t(I18nKey.KEYS$SHOWN_ONCE)}
          testId="agent-key"
          valueTestId="agent-key-secret"
          onDone={() => setCreated(null)}
        />
      ) : (
        <form onSubmit={create} className="flex flex-wrap items-end gap-3">
          <SettingsInput
            testId="agent-key-name"
            label={t(I18nKey.KEYS$NAME)}
            type="text"
            value={name}
            onChange={setName}
            className="w-64"
          />
          <label className="flex flex-col gap-1.5 text-sm text-foreground">
            {t(I18nKey.MEMBERS$INVITE_ROLE)}
            <select
              data-testid="agent-key-role"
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
            testId="agent-key-create"
            type="submit"
            variant="primary"
            isDisabled={!name.trim() || createAgent.isPending}
          >
            {t(I18nKey.KEYS$CREATE)}
          </BrandButton>
        </form>
      )}
    </section>
  );
}
