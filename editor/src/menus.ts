/** One open dropdown at a time (File, Add): clicking anywhere else closes it. */
let current: string | null = null;
let again: () => void = () => {};

export const isOpen = (name: string): boolean => current === name;

export function toggleMenu(name: string, rerender: () => void): void {
  current = current === name ? null : name;
  again = rerender;
  rerender();
}

export function closeMenus(): void {
  if (current !== null) {
    current = null;
    again();
  }
}

export function initMenus(): void {
  window.addEventListener("click", closeMenus);
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeMenus();
  });
}
