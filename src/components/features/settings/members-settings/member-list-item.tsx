import { useTranslation } from "react-i18next";
import { LogOut, UserCheck, UserX } from "lucide-react";
import type {
  Member,
  MemberRole,
} from "#/api/members-service/members-service.types";
import { I18nKey } from "#/i18n/declaration";
import { formControlFieldClassName } from "#/utils/form-control-classes";
import { formatRelativeTime } from "#/utils/format-relative-time";
import {
  settingsListIconActionButtonClassName,
  settingsListTableCellClassName,
  settingsListTableRowClassName,
} from "#/utils/settings-list-classes";
import { cn } from "#/utils/utils";
import { MemberAvatar } from "./member-avatar";

export const MEMBER_ROLES: readonly MemberRole[] = ["read", "write"];

export const ROLE_LABEL_KEYS: Record<MemberRole, I18nKey> = {
  read: I18nKey.MEMBERS$ROLE_READ,
  write: I18nKey.MEMBERS$ROLE_WRITE,
};

interface MemberListItemProps {
  member: Member;
  isSelf: boolean;
  /** Write members get controls; read members see the row only. */
  canManage: boolean;
  isBusy: boolean;
  onChangeRole: (role: MemberRole) => void;
  onDisable: () => void;
  onEnable: () => void;
  onSignOutEverywhere: () => void;
}

function MemberStatus({ member }: { member: Member }) {
  const { t, i18n } = useTranslation("openhands");
  if (member.status === "disabled") {
    return (
      <span data-testid="member-status" className="text-muted">
        {t(I18nKey.MEMBERS$DISABLED)}
      </span>
    );
  }
  if (member.signed_in) {
    return (
      <span
        data-testid="member-status"
        className="inline-flex items-center gap-1.5 text-content-2"
      >
        <span aria-hidden className="size-2 rounded-full bg-status-success" />
        {t(I18nKey.MEMBERS$SIGNED_IN)}
      </span>
    );
  }
  return (
    <span data-testid="member-status" className="text-muted">
      {member.last_seen
        ? t(I18nKey.MEMBERS$LAST_SEEN, {
            when: formatRelativeTime(member.last_seen, i18n.language, t),
          })
        : t(I18nKey.MEMBERS$NEVER_SIGNED_IN)}
    </span>
  );
}

export function MemberListItem({
  member,
  isSelf,
  canManage,
  isBusy,
  onChangeRole,
  onDisable,
  onEnable,
  onSignOutEverywhere,
}: MemberListItemProps) {
  const { t } = useTranslation("openhands");
  const name = member.display_name;
  // Guest's access is fixed at read by the host.
  const canChangeRole = canManage && !member.is_guest;

  return (
    <tr
      data-testid="member-item"
      data-member-id={member.id}
      className={settingsListTableRowClassName}
    >
      <td className={settingsListTableCellClassName}>
        <div className="flex min-w-0 items-center gap-2">
          <MemberAvatar src={member.avatar_url} />
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span
                data-testid="member-name"
                className="truncate text-content-2"
                title={name}
              >
                {name}
              </span>
              {isSelf ? (
                <span className="shrink-0 text-xs text-muted">
                  {t(I18nKey.MEMBERS$YOU)}
                </span>
              ) : null}
              {member.is_agent ? (
                <span
                  data-testid="member-agent-tag"
                  className="shrink-0 text-xs text-muted"
                >
                  {t(I18nKey.KEYS$AGENT_TAG)}
                </span>
              ) : null}
            </div>
            {/* Logins and email are for write members; a page whose role
                was just lowered hides them before the list is read again. */}
            {canManage ? (
              <div className="flex min-w-0 gap-2 text-xs text-muted">
                {(member.identities ?? []).map((identity) =>
                  identity.profile_url ? (
                    <a
                      key={`${identity.provider}:${identity.display_login}`}
                      href={identity.profile_url}
                      target="_blank"
                      rel="noreferrer noopener"
                      className="truncate hover:underline"
                    >
                      {identity.display_login}
                    </a>
                  ) : (
                    <span
                      key={`${identity.provider}:${identity.display_login}`}
                      className="truncate"
                    >
                      {identity.display_login}
                    </span>
                  ),
                )}
                {member.email ? (
                  <span className="truncate">{member.email}</span>
                ) : null}
              </div>
            ) : null}
          </div>
        </div>
      </td>

      <td className={settingsListTableCellClassName}>
        {canChangeRole ? (
          <select
            data-testid="member-role-select"
            aria-label={t(I18nKey.MEMBERS$ROLE_LABEL, { name })}
            className={cn(formControlFieldClassName, "w-28")}
            value={member.role}
            disabled={isBusy}
            onChange={(event) => onChangeRole(event.target.value as MemberRole)}
          >
            {MEMBER_ROLES.map((role) => (
              <option key={role} value={role}>
                {t(ROLE_LABEL_KEYS[role])}
              </option>
            ))}
          </select>
        ) : (
          <span
            data-testid="member-role"
            className="text-content-2"
            title={
              member.is_guest ? t(I18nKey.MEMBERS$GUEST_ROLE_FIXED) : undefined
            }
          >
            {t(ROLE_LABEL_KEYS[member.role])}
          </span>
        )}
      </td>

      {canManage ? (
        <td className={settingsListTableCellClassName}>
          <MemberStatus member={member} />
        </td>
      ) : null}

      {canManage ? (
        <td className={settingsListTableCellClassName}>
          <div className="flex items-center justify-end gap-0.5">
            <button
              data-testid="member-sign-out-button"
              type="button"
              onClick={onSignOutEverywhere}
              disabled={isBusy || !member.signed_in}
              aria-label={t(I18nKey.MEMBERS$SIGN_OUT_EVERYWHERE_LABEL, {
                name,
              })}
              title={t(I18nKey.MEMBERS$SIGN_OUT_EVERYWHERE)}
              className={settingsListIconActionButtonClassName}
            >
              <LogOut aria-hidden className="size-4" strokeWidth={2} />
            </button>
            {member.status === "disabled" ? (
              <button
                data-testid="member-enable-button"
                type="button"
                onClick={onEnable}
                disabled={isBusy}
                aria-label={t(I18nKey.MEMBERS$ENABLE_LABEL, { name })}
                title={t(I18nKey.MEMBERS$ENABLE)}
                className={settingsListIconActionButtonClassName}
              >
                <UserCheck aria-hidden className="size-4" strokeWidth={2} />
              </button>
            ) : (
              <button
                data-testid="member-disable-button"
                type="button"
                onClick={onDisable}
                disabled={isBusy || isSelf}
                aria-label={t(I18nKey.MEMBERS$DISABLE_LABEL, { name })}
                title={t(I18nKey.MEMBERS$DISABLE)}
                className={settingsListIconActionButtonClassName}
              >
                <UserX aria-hidden className="size-4" strokeWidth={2} />
              </button>
            )}
          </div>
        </td>
      ) : null}
    </tr>
  );
}
