---
name: PhotoCOPY
description: Cinematic Brutalism x Xerox Editorial portrait-matching studio
colors:
  background: "#0B0B0B"
  surface: "#1C1C1C"
  plate: "#141414"
  foreground: "#F3F1E9"
  accent: "#D8FA42"
  muted: "#777777"
  bodyMuted: "#B0AFA7"
  border: "#303030"
typography:
  display:
    fontFamily: "Bricolage Grotesque, system-ui, sans-serif"
    fontSize: "clamp(3.3rem, 6.9vw, 6.8rem)"
    fontWeight: 800
    lineHeight: 0.87
  body:
    fontFamily: "Manrope, system-ui, sans-serif"
    fontSize: "1rem"
    lineHeight: 1.55
  technical:
    fontFamily: "IBM Plex Mono, monospace"
    fontSize: "0.78rem"
    lineHeight: 1.35
rounded:
  control: "0px"
spacing:
  sm: "8px"
  md: "16px"
  lg: "24px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.background}"
    rounded: "{rounded.control}"
---

# PhotoCOPY Design System (V3)

PhotoCOPY pairs a darkroom archival aesthetic (`#0B0B0B` canvas, `#1C1C1C` surface plates, `#F3F1E9` warm photographic paper, `#303030` 1px registration lines) with a high-contrast Xerox lime accent (`#D8FA42`) reserved strictly for primary CTAs, active search mode indicators, viewfinder reticles, and resemblance readout emphasis.

## Typography
- **Display:** `Bricolage Grotesque` (variable 200–800, self-hosted Latin & Latin-Extended subsets)
- **Body & UI Controls:** `Manrope` (400–800, self-hosted)
- **Technical Metadata:** `IBM Plex Mono` (400, self-hosted) — strictly for indices, file telemetry, frame labels, and score labels.

## State Flow & Accessibility
Single-stage workspace morphing through `idle -> selected -> loading -> result` with accessible `<dialog>` workflows for webcam capture, shareable poster canvas export, and calibrated `(i)` resemblance breakdown. All hover rules are capability-gated behind `@media (hover: hover) and (pointer: fine)` and all entrance/reveal choreography respects `prefers-reduced-motion: reduce`.

## Archival Credits
Hero publicity portraits of Montgomery Clift and James Dean plus the Mae Jemison sample portrait originate from public-domain / archival Wikimedia Commons sources linked directly on-screen.
