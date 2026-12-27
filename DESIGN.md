---
name: PhotoCopy
description: Cosmos Light editorial portrait experience fused with a bounded Three.js 3D Spiral Gallery
colors:
  background: "#F6F5F2"
  secondary: "#FFFFFF"
  surface: "#ECEAE4"
  textPrimary: "#111111"
  textSecondary: "#52514E"
  textMuted: "#6E6C68"
  border: "rgba(17, 17, 17, 0.10)"
  action: "#111111"
  actionText: "#FFFFFF"
typography:
  sans:
    fontFamily: "'Hanken Grotesk', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    bodySize: "1rem"
    lineHeight: 1.5
  mono:
    fontFamily: "'IBM Plex Mono', monospace"
    fontSize: "0.74rem"
rounded:
  media: "12px"
  surface: "18px"
  control: "9999px"
---

# PhotoCopy Design System — Cosmos Light × Bounded Spiral Gallery

PhotoCopy pairs a photography-first alabaster editorial composition inspired by [Cosmos](https://www.cosmos.so/) (`#F6F5F2` daylight canvas, `#FFFFFF` drop surfaces, `#111111` ink and primary actions, tilted orbital celebrity field curated at a `3:1` / `75%` Indian cinema ratio) with a Three.js 3D Spiral browsing stage inspired by [Spiral Gallery](https://memorabl.es/work/spiral-gallery-with-infinite-scroll).

## Typography
- **UI & Display:** Self-hosted `Hanken Grotesk` (Latin & Latin-Extended variable weights `300–800`, tight display tracking `-0.045em`).
- **Counters & File Meta:** Self-hosted `IBM Plex Mono` (`400`) used for archive totals, rank indices (`Match 01 / 10`), and upload dimensions.

## Single-Screen Workflow Architecture
1. **Orbital Home & In-Square Drop Stage (`/`):** Tilted perimeter portraits orbit a wide clear alabaster center containing the headline, a `1:1` white square portrait dropzone (`#chooseFileBtn`), side-by-side `Upload photo`, `Use camera`, and `Try sample` buttons, and a `Standard match | Cross-gender` toggle. Selected photos preview uncropped (`object-fit: contain`) inside the same center square without spawning an extra outer card.
2. **Bounded 10-Match Light Spiral (`#spiralStage`):** Transitions from a smooth archive search helix into a finite `<= 10` match helix starting strictly at Match `#1` (`Highest similarity`) at the apex with nothing above it. Celebrity captions sit above the active portrait frame while `Compare`, `Share`, `< / >` navigation, and `Similarity · Why we matched (i)` sit centered below it with clear bottom corners. Includes GSAP `Observer` scroll/drag physics, texture load fade-in (`uTexBlend`), and automatic 2D fallback when WebGL is unavailable.
3. **Side-by-Side Detail & Poster Export (`#detailStage`):** Two-column uncropped portrait comparison fitted within one screen on both desktop and mobile (`360px`–`1920px`), paired with plain-language physical feature breakdowns (`Eye & Brow Frame`, `Jaw & Face Contour`, `Nose & Mid-Face`, `Mouth & Lower Third`) and a `960×1080` downloadable JPG comparison poster.
4. **Global Attribution Bar:** Centered bottom pill linking to [S Murugan](https://murugnn.vercel.app/) and [Buy Me a Coffee](https://buymeacoffee.com/murugnn9d) across Home, Spiral, and Detail states.

## Camera

The viewfinder fills the phone screen and adapts to landscape. Safe-area padding keeps the close button and shutter reachable. The mirrored image fills the frame, with white corner guides to help center the face. After capture, the same viewfinder holds the still for review, with Retake and Use photo. The selected photo uses the framing shown in the live view.

## Match settings

After photo selection, the primary action sits below the match mode. The results control switches modes using the same portrait. If the app needs a clearer photo, the original preview stays visible and focus moves to Replace photo.

The score sheet leads with the normalized similarity, then shows how the cosine and the inputs used by that match mode produce the displayed score. Feature rows report the overlap of measured facial proportions when both portraits have landmarks.
