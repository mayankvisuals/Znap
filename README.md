# 📸 Znap – Open Source Jetpack Compose Camera App

**Znap** is a **simple**, **fast**, and **lightweight open-source photo camera app** built with **Kotlin** and **Jetpack Compose** for Android.  
It focuses strictly on still photography with maximum sensor quality, minimal permissions, and a clean UI.

---

## 🚀 Features

- ⚡ **Photo-Only Architecture** — streamlined CameraX pipeline without video bloat
- 📷 **Maximum Still Quality** — `CAPTURE_MODE_MAXIMIZE_QUALITY`, JPEG quality `100`, highest available 4:3 sensor resolution, and automatic Ultra HDR (`JPEG/R`) when supported
- 🎯 **Essential Photo Controls** — tap-to-focus & metering, pinch-to-zoom with quick zoom pills, flash toggle (`Off` / `Auto` / `On`), and front/back lens switching
- 🔒 **Minimal Permissions** — camera access only on Android 10+ (with scoped-storage compatibility down to Android 7.0)

---

## 🛠 Tech Stack

- **Language**: Kotlin
- **UI Framework**: Jetpack Compose + Material 3
- **IDE**: Android Studio
- **Camera API**: Android `CameraX` (`camera-core`, `camera-camera2`, `camera-lifecycle`, `camera-view`)

---

## 🧪 Build & Run

1. Clone the repository:
   ```bash
   git clone https://github.com/mayankvisuals/Znap.git
   cd Znap
   ```
2. Build and run unit tests + lint:
   ```bash
   ./gradlew testDebugUnitTest lintDebug
   ```
3. Open in Android Studio and run on a physical device or emulator.
