"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export function Nav() {
  const results = usePathname().startsWith("/results");
  return (
    <nav aria-label="Pages">
      <Link className="brand" href="/">
        <svg viewBox="0 0 32 32" aria-hidden="true"><path d="m16 1 3.4 7.2L26.600 5l-2.300 7.600L31 16l-6.700 3.400L26.600 27l-7.200-3.200L16 31l-3.400-7.200L5.400 27l2.300-7.600L1 16l6.700-3.400L5.400 5l7.200 3.200z" /></svg>
        SFX reader
      </Link>
      <Link href="/" aria-current={results ? undefined : "page"}>Try it</Link>
      <Link href="/results/" aria-current={results ? "page" : undefined}>Results</Link>
      <a href="https://github.com/mayank-pillai-99/manga-sfx-reader">Code</a>
    </nav>
  );
}
