# Seed-VC Native (Windows / iOS / Android 共通ネイティブアプリ)

Tauri v2 + Rust 共通エンジン (`vc-core`) で構築した、**Windows / iOS / Android 共通コードベース**のネイティブリアルタイム音声変換アプリです。

## アーキテクチャ
- `crates/vc-core/`: 全 OS 共通の純 Rust 音声変換コア
  - **推論 (`ort`)**: OS ごとに最適な GPU / NPU アクセラレータを自動利用（Windows: DirectML / iOS: CoreML・Neural Engine / Android: NNAPI / フォールバック: CPU）
  - **オーディオ I/O (`cpal`)**: OS ネイティブの低遅延マイク＆スピーカー（Windows WASAPI / iOS CoreAudio / Android AAudio・Oboe）
  - **DSP (`dsp.rs`)**: 本番 Seed-VC と同一アルゴリズム（疎メルフィルタバンク、16×25 Whisper FFT、FCPE/YIN、Soft Active-frame AdaIN、最密参照区間切り出し、SOLA 位相整合クロスフェード）
  - **自動モデル取得 (`models.rs`)**: ローカル `models/seedvc/` があればそのまま使用し、なければ Hugging Face Hub (`sakurailina/vc-web-models`) からアプリデータ領域へ自動ダウンロード＆キャッシュ
- `src-tauri/`: Tauri v2 デスクトップ＆モバイル共通シェル (`staticlib` / `cdylib` / `rlib`)
- `ui/`: Windows / iOS / Android 共通のレスポンシブ UI

## ビルド・実行方法

### Windows (ローカル PC)
```powershell
cd native-app
cargo test -p vc-core
cargo run -p vc-native --release
```
インストーラ (`.exe`) を作る場合:
```powershell
cargo install tauri-cli --version "^2" --locked
cd native-app/src-tauri
cargo tauri build
```

### iOS / Android
GitHub Actions ([.github/workflows/native-build.yml](../.github/workflows/native-build.yml)) を手動実行 (`workflow_dispatch`) または `native-app/**` へ push すると、以下が自動ビルドされ Artifacts からダウンロードできます：
- **Windows**: `seedvc-native-windows` (`.exe`)
- **Android**: `seedvc-native-android-apk` (`.apk`)
- **iOS**: `seedvc-native-ios-ipa` (unsigned `.ipa` — AltStore / SideStore 等で署名インストール可能)
