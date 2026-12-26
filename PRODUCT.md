# Product

<!-- impeccable:product-schema 1 -->

## Platform

Web

## Users

People with a selfie or portrait who want to see their closest public-figure lookalikes. They can use a camera, bring their own photo, or run a sample, then compare several people and save a portrait pair.

## Purpose

Make the first match easy to try and give each result a useful side-by-side comparison. Portrait sources, an optional score explanation, and an explicit fallback when Cross-gender matching is unavailable help put the result in context.

## Operating Context

Single-page Flask and Gunicorn app with custom HTML, CSS and JavaScript. It supports file upload, drag-and-drop, webcam capture, native sharing where available, JPEG download, and `/health` for deployment checks.

## Product Rules

- Show the upload action immediately and keep the portraits central.
- Compare distinct people and use the clearest suitable gallery reference for each match.
- Process uploads in memory. Match against already indexed features and fetch third-party result images separately.
- Present numeric scores as resemblance estimates. Explain score and mode behavior in plain language.
- Support keyboard operation, reduced motion, and readable layout at narrow widths.
- Credit Team WithoutCHAYA and link to S Murugan’s portfolio.
