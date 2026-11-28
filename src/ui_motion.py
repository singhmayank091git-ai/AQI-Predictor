"""
src/ui_motion.py -- Calm, data-inspired CSS motion for Delhi AQI Predictor.

Provides MOTION_CSS with:
  - A slowly drifting warm-cream & soft-amber gradient haze (28s cycle).
  - One-shot fade-up reveal for sections and cards on load (0.6s, staggered).
  - One-shot pop-in for the category badge pill.
  - Full @media (prefers-reduced-motion: reduce) support.
"""

MOTION_CSS = """
<style>
@keyframes hazeDrift {
    0% {
        background-position: 0% 0%, 100% 20%, 50% 0%;
    }
    50% {
        background-position: 80% 40%, 15% 60%, 50% 0%;
    }
    100% {
        background-position: 20% 80%, 85% 10%, 50% 0%;
    }
}

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(14px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes badgePop {
    0% {
        opacity: 0;
        transform: scale(0.92) translateY(8px);
    }
    100% {
        opacity: 1;
        transform: scale(1) translateY(0);
    }
}

/* Slowly drifting warm haze background (CSS gradients only, 28s cycle) */
[data-testid="stAppViewContainer"],
.stApp {
    background-image:
        radial-gradient(circle at 20% 18%, rgba(232, 195, 130, 0.34) 0%, rgba(248, 235, 211, 0) 52%),
        radial-gradient(circle at 82% 12%, rgba(244, 214, 162, 0.38) 0%, rgba(255, 255, 255, 0) 48%),
        linear-gradient(180deg, #F8EBD3 0%, #FDF8EE 42%, #FFFFFF 85%) !important;
    background-size: 160% 160%, 150% 150%, 100% 100% !important;
    animation: hazeDrift 28s ease-in-out infinite alternate;
}

/* One-shot staggered fade-up reveal on load */
.editorial-hero {
    animation: fadeUp 0.6s ease-out 0.04s both;
}

.section-header {
    animation: fadeUp 0.6s ease-out 0.12s both;
}

.aqi-card {
    animation: fadeUp 0.6s ease-out 0.18s both;
}

.editorial-card {
    animation: fadeUp 0.6s ease-out 0.24s both;
}

[data-testid="stPlotlyChart"] {
    animation: fadeUp 0.6s ease-out 0.30s both;
}

/* Slight stagger across 3-column metric rows */
[data-testid="stHorizontalBlock"] > div:nth-child(1) .aqi-card {
    animation-delay: 0.14s;
}

[data-testid="stHorizontalBlock"] > div:nth-child(2) .aqi-card {
    animation-delay: 0.22s;
}

[data-testid="stHorizontalBlock"] > div:nth-child(3) .aqi-card {
    animation-delay: 0.30s;
}

/* Category badge pop-in once on load */
.category-badge-pill {
    animation: badgePop 0.55s cubic-bezier(0.22, 1, 0.36, 1) 0.2s both;
}

/* Respect reduced-motion preference */
@media (prefers-reduced-motion: reduce) {
    [data-testid="stAppViewContainer"],
    .stApp,
    .editorial-hero,
    .section-header,
    .aqi-card,
    .editorial-card,
    [data-testid="stPlotlyChart"],
    [data-testid="stHorizontalBlock"] > div .aqi-card,
    .category-badge-pill {
        animation: none !important;
        transition: none !important;
        opacity: 1 !important;
        transform: none !important;
    }
}
[data-testid="stPlotlyChart"] { overflow: hidden !important; padding: 8px 12px 4px 4px; }
</style>
"""
