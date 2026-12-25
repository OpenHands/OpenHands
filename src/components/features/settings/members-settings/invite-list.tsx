import { useTranslation } from "react-i18next";
import { Trash2 } from "lucide-react";
import type { Invite } from "#/api/members-service/members-service.types";
import { I18nKey } from "#/i18n/declaration";
import { Typography } from "#/ui/typography";
import { formatDate } from "#/utils/format-relative-time";
import {
  settingsListContainerClassName,
  settingsListIconActionButtonClassName,
  settingsListTableCellClassName,
  settingsListTableRowClassName,
} from "#/utils/settings-list-classes";
import { ROLE_LABEL_KEYS } from "./member-list-item";
import { MemberAvatar } from "./member-avatar";

/** How an invite names its person: GitHub login when known, else the subject. */
export function inviteWho(invite: Invite): string {
  return invite.display?.login ?? invite.for_subject;
}

interface InviteListProps {
  invites: Invite[];
  onRevoke: (invite: Invite) => void;
}

export function InviteList({ invites, onRevoke }: InviteListProps) {
  const { t, i18n } = useTranslation("openhands");
  const pending = invites.filter((invite) => !invite.used_at);

  return (
    <section data-testid="pending-invites" className="flex flex-col gap-3">
      <Typography.H3>{t(I18nKey.MEMBERS$PENDING_INVITES)}</Typography.H3>
      {pending.length === 0 ? (
        <p data-testid="pending-invites-empty" className="text-sm text-muted">
          {t(I18nKey.MEMBERS$NO_PENDING_INVITES)}
        </p>
      ) : (
        <div className={settingsListContainerClassName}>
          <table className="w-full min-w-full table-fixed">
            <tbody>
              {pending.map((invite) => {
                const who = inviteWho(invite);
                return (
                  <tr
                    key={invite.id}
                    data-testid="invite-item"
                    data-invite-id={invite.id}
                    className={settingsListTableRowClassName}
                  >
                    <td className={settingsListTableCellClassName}>
                      <div className="flex min-w-0 items-center gap-2">
                        <MemberAvatar src={invite.display?.avatar_url} />
                        <span className="truncate text-content-2" title={who}>
                          {who}
                        </span>
                      </div>
                    </td>
                    <td className={settingsListTableCellClassName}>
                      <span className="text-content-2">
                        {t(ROLE_LABEL_KEYS[invite.role])}
                      </span>
                    </td>
                    <td className={settingsListTableCellClassName}>
                      <span className="text-muted">
                        {t(I18nKey.MEMBERS$EXPIRES, {
                          when: formatDate(invite.expires_at, i18n.language),
                        })}
                      </span>
                    </td>
                    <td className={settingsListTableCellClassName}>
                      <div className="flex justify-end">
                        <button
                          data-testid="invite-revoke-button"
                          type="button"
                          onClick={() => onRevoke(invite)}
                          aria-label={t(I18nKey.MEMBERS$REVOKE_INVITE_LABEL, {
                            who,
                          })}
                          title={t(I18nKey.MEMBERS$REVOKE)}
                          className={settingsListIconActionButtonClassName}
                        >
                          <Trash2
                            aria-hidden
                            className="size-4"
                            strokeWidth={2}
                          />
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
