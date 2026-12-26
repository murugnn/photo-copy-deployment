export const APP_CONFIG = {
    imageMaxDimension: 800,
    imageQuality: 0.91,
    requestTimeoutMs: 35000,
    topMatchesCount: 10,
    acceptedMimeTypes: new Set(['image/jpeg', 'image/png', 'image/webp']),
    galleryPageSize: 30,
};

export const SPIRAL_PROFILES = {
    desktop: {
        fov: 42,
        cameraZ: 10.9,
        cameraYOffset: 0.04,
        radius: 4.1,
        planeW: 1.44,
        planeH: 1.80,
        cornerRadius: 0.036,
        angularSpacing: 0.56,
        verticalSpacing: 0.84,
        visibleRadiusSlots: 10,
    },
    tablet: {
        fov: 44,
        cameraZ: 10.8,
        cameraYOffset: 0.04,
        radius: 3.55,
        planeW: 1.38,
        planeH: 1.72,
        cornerRadius: 0.038,
        angularSpacing: 0.60,
        verticalSpacing: 0.86,
        visibleRadiusSlots: 10,
    },
    mobile: {
        fov: 46,
        cameraZ: 10.9,
        cameraYOffset: 0.02,
        radius: 3.15,
        planeW: 1.32,
        planeH: 1.65,
        cornerRadius: 0.04,
        angularSpacing: 0.65,
        verticalSpacing: 0.86,
        visibleRadiusSlots: 10,
    },
};

export function getSpiralProfile(width) {
    if (width < 680) return SPIRAL_PROFILES.mobile;
    if (width < 1040) return SPIRAL_PROFILES.tablet;
    return SPIRAL_PROFILES.desktop;
}
