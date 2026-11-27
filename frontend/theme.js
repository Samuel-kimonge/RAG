(() => {
  const storageKey = 'nexusrag.theme';
  const choices = new Set(['dashboard', 'system', 'dark', 'light', 'ocean', 'ember']);
  const root = document.documentElement;
  const colorScheme = window.matchMedia('(prefers-color-scheme: dark)');

  function savedChoice() {
    try {
      const value = localStorage.getItem(storageKey);
      return choices.has(value) ? value : 'dashboard';
    } catch {
      return 'dashboard';
    }
  }

  function applyTheme(choice, persist = false) {
    const preference = choices.has(choice) ? choice : 'dashboard';
    const theme = preference;
    root.dataset.theme = theme;
    root.dataset.themePreference = preference;

    const metaThemeColor = document.querySelector('meta[name="theme-color"]');
    if (metaThemeColor) {
      metaThemeColor.content = getComputedStyle(root).getPropertyValue('--bg').trim();
    }

    if (persist) {
      try {
        localStorage.setItem(storageKey, preference);
      } catch {
        // Keep the selected appearance for this page when storage is unavailable.
      }
    }

    const selector = document.getElementById('theme-preference');
    if (selector && selector.value !== preference) selector.value = preference;
    const status = document.getElementById('theme-status');
    if (status) status.textContent = `Theme: ${preference === 'system' ? 'System default' : preference}`;
  }

  applyTheme(savedChoice());

  document.addEventListener('DOMContentLoaded', () => {
    applyTheme(savedChoice());
    const selector = document.getElementById('theme-preference');
    if (selector) {
      selector.value = savedChoice();
      selector.addEventListener('change', () => applyTheme(selector.value, true));
    }
  });

  colorScheme.addEventListener('change', () => {
    if (root.dataset.themePreference === 'system') applyTheme('system');
  });

  window.addEventListener('storage', event => {
    if (event.key === storageKey) applyTheme(savedChoice());
  });
})();