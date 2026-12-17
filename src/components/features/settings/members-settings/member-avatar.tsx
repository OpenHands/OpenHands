import { cn } from "#/utils/utils";
import ProfileIcon from "#/icons/profile.svg?react";

interface MemberAvatarProps {
  src: string | null | undefined;
  size?: "small" | "large";
}

const SIZE_CLASS_NAMES = { small: "size-6", large: "size-12" } as const;
const SIZE_PIXELS = { small: 24, large: 48 } as const;

/** A member's or invitee's picture; decorative, since the name sits beside it. */
export function MemberAvatar({ src, size = "small" }: MemberAvatarProps) {
  if (!src) {
    return (
      <ProfileIcon
        aria-hidden
        width={SIZE_PIXELS[size]}
        height={SIZE_PIXELS[size]}
        className={cn(SIZE_CLASS_NAMES[size], "shrink-0 text-muted")}
      />
    );
  }
  return (
    <img
      src={src}
      alt=""
      referrerPolicy="no-referrer"
      className={cn(SIZE_CLASS_NAMES[size], "shrink-0 rounded-full")}
    />
  );
}
