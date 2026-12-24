import React from "react";
import { ExtraProps } from "react-markdown";

// Custom component to render <h1> in markdown
export function h1({
  children,
  id,
}: React.ClassAttributes<HTMLHeadingElement> &
  React.HTMLAttributes<HTMLHeadingElement> &
  ExtraProps) {
  return (
    <h1
      id={id}
      className="text-xl text-contrast font-medium leading-7 mb-3 mt-4 first:mt-0"
    >
      {children}
    </h1>
  );
}

// Custom component to render <h2> in markdown
export function h2({
  children,
  id,
}: React.ClassAttributes<HTMLHeadingElement> &
  React.HTMLAttributes<HTMLHeadingElement> &
  ExtraProps) {
  return (
    <h2
      id={id}
      className="text-lg font-medium leading-6 tracking-title text-contrast mb-2.5 mt-4 first:mt-0"
    >
      {children}
    </h2>
  );
}

// Custom component to render <h3> in markdown
export function h3({
  children,
  id,
}: React.ClassAttributes<HTMLHeadingElement> &
  React.HTMLAttributes<HTMLHeadingElement> &
  ExtraProps) {
  return (
    <h3
      id={id}
      className="text-base font-medium text-contrast mb-2 mt-3 first:mt-0"
    >
      {children}
    </h3>
  );
}

// Custom component to render <h4> in markdown
export function h4({
  children,
  id,
}: React.ClassAttributes<HTMLHeadingElement> &
  React.HTMLAttributes<HTMLHeadingElement> &
  ExtraProps) {
  return (
    <h4
      id={id}
      className="text-sm font-medium text-contrast mb-1.5 mt-3 first:mt-0"
    >
      {children}
    </h4>
  );
}

// Custom component to render <h5> in markdown
export function h5({
  children,
  id,
}: React.ClassAttributes<HTMLHeadingElement> &
  React.HTMLAttributes<HTMLHeadingElement> &
  ExtraProps) {
  return (
    <h5
      id={id}
      className="text-sm font-normal text-text-tertiary mb-1.5 mt-2.5 first:mt-0"
    >
      {children}
    </h5>
  );
}

// Custom component to render <h6> in markdown
export function h6({
  children,
  id,
}: React.ClassAttributes<HTMLHeadingElement> &
  React.HTMLAttributes<HTMLHeadingElement> &
  ExtraProps) {
  return (
    <h6
      id={id}
      className="text-sm font-normal text-text-tertiary mb-1.5 mt-2.5 first:mt-0"
    >
      {children}
    </h6>
  );
}
