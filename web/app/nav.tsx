"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export function Nav() {
  const results = usePathname().startsWith("/results");
  return (
    <nav aria-label="Pages">
      <Link href="/" aria-current={results ? undefined : "page"}>Try it</Link>
      <Link href="/results/" aria-current={results ? "page" : undefined}>Results</Link>
      <a href="https://github.com/mayank-pillai-99/manga-sfx-reader">Code</a>
    </nav>
  );
}
