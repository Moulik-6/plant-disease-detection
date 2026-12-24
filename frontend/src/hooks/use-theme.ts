import { useCallback, useEffect, useState } from "react";

export type ThemeMode = "dark" | "light";

export const THEME_STORAGE_KEY = "agriscan-theme";

function readStoredTheme(): ThemeMode {
  if (typeof window === "undefined") return "dark";
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // Ignore storage read errors in restricted contexts
  }
  return "dark";
}

export function applyThemeClass(theme: ThemeMode) {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  root.classList.add("theme-switching");
  root.classList.toggle("dark", theme === "dark");
  root.dataset["theme"] = theme;
  // Flush style resolution so Chromium commits updated oklch tokens without frozen CSS transitions
  void root.offsetHeight;
  root.classList.remove("theme-switching");
}

export function useTheme() {
  // Always initialize to "dark" to match SSR output and avoid hydration mismatch;
  // pre-paint inline <head> script prevents FOUC before mount syncs localStorage.
  const [theme, setTheme] = useState<ThemeMode>("dark");

  useEffect(() => {
    const stored = readStoredTheme();
    applyThemeClass(stored);
    if (stored !== "dark") {
      setTheme(stored);
    }
  }, []);

  const updateTheme = useCallback((next: ThemeMode | ((prev: ThemeMode) => ThemeMode)) => {
    setTheme((prev) => {
      const resolved = typeof next === "function" ? next(prev) : next;
      applyThemeClass(resolved);
      try {
        window.localStorage.setItem(THEME_STORAGE_KEY, resolved);
      } catch {
        // Ignore storage write errors
      }
      return resolved;
    });
  }, []);

  const toggleTheme = useCallback(() => {
    updateTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, [updateTheme]);

  return { theme, setTheme: updateTheme, toggleTheme };
}
