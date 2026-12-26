/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          50: "#EEF2F8",
          100: "#DCE4F0",
          200: "#B9C7DD",
          500: "#3A5578",
          700: "#1B3354",
          800: "#122847",
          900: "#0B1F3A",
          950: "#071429",
        },
        // Header and dark result card
        night: "#151329", // background
        line: "#45437A", // border and thin lines
        muted: "#BDB9E0", // small text
        gold: "#FFB224", // confidence
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        card: ["Instrument Sans", "Inter", "system-ui", "sans-serif"],
        display: ["Bricolage Grotesque", "Inter", "system-ui", "sans-serif"],
      },
      boxShadow: {
        card: "0 1px 2px rgba(11, 31, 58, 0.06), 0 8px 24px -12px rgba(11, 31, 58, 0.18)",
      },
    },
  },
  plugins: [],
};
