import type { Metadata, Viewport } from "next";
import { Dela_Gothic_One, M_PLUS_2 } from "next/font/google";
import type { ReactNode } from "react";
import "./globals.css";
import { Nav } from "./nav";

// Both are downloaded when the site is built and served from it, so a visitor's browser asks no one else for them.
const display = Dela_Gothic_One({ weight: "400", subsets: ["latin"], variable: "--display" });
const text = M_PLUS_2({ subsets: ["latin"], variable: "--text" });

export const metadata: Metadata = {
  title: "Manga sound-effect reader",
  description: "Finds, reads and joins hand-drawn sound effects on a manga page, and measures how errors add up from step to step.",
};
export const viewport: Viewport = { themeColor: "#111319" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${text.variable}`}>
      <body>
        <Nav />
        {children}
      </body>
    </html>
  );
}
