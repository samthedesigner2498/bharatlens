import { useState, useRef } from "react";
import {
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
  ScrollView,
  Alert,
} from "react-native";
import { CameraView, useCameraPermissions } from "expo-camera";
import * as ImagePicker from "expo-image-picker";
import { Audio } from "expo-av";
import { scanMedicineLabel } from "../services/api";
import ResultCard from "../components/ResultCard";

export default function ScanScreen() {
  const [cameraPermission, requestCameraPermission] = useCameraPermissions();
  const [mode, setMode] = useState("home"); // home | camera | loading | result
  const [result, setResult] = useState(null);
  const [playingLang, setPlayingLang] = useState(null); // null | 'te' | 'hi'
  const [errorMsg, setErrorMsg] = useState("");
  const cameraRef = useRef(null);
  const soundRef = useRef(null);

  // ── Unload any existing sound ──────────────────────────────────────────────
  async function unloadSound() {
    if (soundRef.current) {
      try {
        await soundRef.current.unloadAsync();
      } catch {}
      soundRef.current = null;
    }
    setPlayingLang(null);
  }

  // ── Play base64 MP3 audio for a given language ──────────────────────────────
  async function playAudio(base64Audio, lang) {
    await unloadSound();
    if (!base64Audio) return;
    try {
      await Audio.setAudioModeAsync({ playsInSilentModeIOS: true });
      const { sound } = await Audio.Sound.createAsync(
        { uri: `data:audio/mp3;base64,${base64Audio}` },
        { shouldPlay: true },
      );
      soundRef.current = sound;
      setPlayingLang(lang);
      sound.setOnPlaybackStatusUpdate((status) => {
        if (status.didJustFinish || status.error) setPlayingLang(null);
      });
    } catch (e) {
      console.warn("Audio playback error:", e);
      setPlayingLang(null);
    }
  }

  // ── Toggle Telugu audio ─────────────────────────────────────────────────────
  async function toggleTelugu() {
    if (!result?.audio_telugu_base64) return;
    if (playingLang === "te") {
      try {
        await soundRef.current?.pauseAsync();
      } catch {}
      setPlayingLang(null);
    } else {
      await playAudio(result.audio_telugu_base64, "te");
    }
  }

  // ── Toggle Hindi audio ──────────────────────────────────────────────────────
  async function toggleHindi() {
    if (!result?.audio_hindi_base64) return;
    if (playingLang === "hi") {
      try {
        await soundRef.current?.pauseAsync();
      } catch {}
      setPlayingLang(null);
    } else {
      await playAudio(result.audio_hindi_base64, "hi");
    }
  }

  // ── Process image through the backend pipeline ──────────────────────────────
  async function processImage(uri) {
    setMode("loading");
    setErrorMsg("");
    try {
      const data = await scanMedicineLabel(uri);
      setResult(data);
      setMode("result");
      await playAudio(data.audio_telugu_base64, "te");
    } catch (e) {
      const msg = e.message || "Something went wrong. Please try again.";
      setErrorMsg(msg);
      setMode("home");
      Alert.alert("Error", msg);
    }
  }

  // ── Take photo ──────────────────────────────────────────────────────────────
  async function takePicture() {
    if (!cameraRef.current) return;
    try {
      const photo = await cameraRef.current.takePictureAsync({ quality: 0.85 });
      await processImage(photo.uri);
    } catch (e) {
      Alert.alert("Camera error", "Could not take photo. Please try again.");
      setMode("home");
    }
  }

  // ── Pick from gallery ───────────────────────────────────────────────────────
  async function pickFromGallery() {
    try {
      const res = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ["images"], // SDK 54: use array instead of MediaTypeOptions
        quality: 0.85,
      });
      if (!res.canceled && res.assets?.[0]?.uri) {
        await processImage(res.assets[0].uri);
      }
    } catch (e) {
      Alert.alert("Gallery error", "Could not open gallery. Please try again.");
    }
  }

  // ── Reset ───────────────────────────────────────────────────────────────────
  async function resetToHome() {
    await unloadSound();
    setResult(null);
    setErrorMsg("");
    setPlayingLang(null);
    setMode("home");
  }

  // ── Open camera with permission check ──────────────────────────────────────
  async function openCamera() {
    if (!cameraPermission?.granted) {
      const res = await requestCameraPermission();
      if (!res.granted) {
        Alert.alert(
          "Permission needed",
          "Camera permission is required to scan labels.",
        );
        return;
      }
    }
    setMode("camera");
  }

  // ════════════════════════════════════════════════════════════════════════════
  // RENDER
  // ════════════════════════════════════════════════════════════════════════════

  // Loading
  if (mode === "loading") {
    return (
      <View style={styles.center}>
        <ActivityIndicator size="large" color="#4CAF8D" />
        <Text style={styles.loadingTitle}>Reading label...</Text>
        <Text style={styles.loadingSubtitle}>OCR→Voice Loading </Text>
      </View>
    );
  }

  // Camera
  if (mode === "camera") {
    return (
      <View style={{ flex: 1 }}>
        <CameraView style={{ flex: 1 }} ref={cameraRef}>
          <View style={styles.cameraOverlay}>
            <View style={styles.scanFrame} />
            <Text style={styles.cameraHint}>Point at the medicine label</Text>
            <View style={styles.cameraRow}>
              <TouchableOpacity
                onPress={() => setMode("home")}
                style={styles.camTextBtn}
              >
                <Text style={styles.camTextBtnLabel}>Cancel</Text>
              </TouchableOpacity>
              <TouchableOpacity onPress={takePicture} style={styles.captureBtn}>
                <View style={styles.captureInner} />
              </TouchableOpacity>
              <TouchableOpacity
                onPress={pickFromGallery}
                style={styles.camTextBtn}
              >
                <Text style={styles.camTextBtnLabel}>Gallery</Text>
              </TouchableOpacity>
            </View>
          </View>
        </CameraView>
      </View>
    );
  }

  // Result
  if (mode === "result" && result) {
    return (
      <ScrollView
        style={styles.scroll}
        contentContainerStyle={styles.scrollContent}
        keyboardShouldPersistTaps="handled"
      >
        <Text style={styles.pageTitle}>
          💊 {result.medicine_name || "Medicine Summary"}
        </Text>

        {/* Audio buttons — Telugu and Hindi side by side */}
        <View style={styles.audioBtnRow}>
          <TouchableOpacity
            style={[
              styles.audioBtn,
              playingLang === "te" && styles.audioBtnActive,
            ]}
            onPress={toggleTelugu}
          >
            <Text style={styles.audioBtnText}>
              {playingLang === "te" ? "⏸" : "▶"}
              {"  "}తెలుగు
            </Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[
              styles.audioBtn,
              playingLang === "hi" && styles.audioBtnActive,
            ]}
            onPress={toggleHindi}
          >
            <Text style={styles.audioBtnText}>
              {playingLang === "hi" ? "⏸" : "▶"}
              {"  "}हिंदी
            </Text>
          </TouchableOpacity>
        </View>

        {/* Telugu summary box */}
        <View style={styles.teluguBox}>
          <Text style={styles.teluguLabel}>తెలుగు సారాంశం</Text>
          <Text style={styles.teluguText}>{result.simple_summary_telugu}</Text>
        </View>

        {/* How to take section */}
        <Text style={styles.sectionHeader}>HOW TO TAKE</Text>
        <ResultCard label="Dosage" value={result.dosage} icon="⚖️" />
        <ResultCard label="Frequency" value={result.frequency} icon="🕐" />
        {!!result.duration && result.duration !== "Not mentioned" && (
          <ResultCard label="Duration" value={result.duration} icon="📅" />
        )}

        {/* About this medicine */}
        {!!result.uses && (
          <>
            <Text style={styles.sectionHeader}>ABOUT THIS MEDICINE</Text>
            <ResultCard label="Used For" value={result.uses} icon="🩺" />
            <ResultCard
              label="Side Effects"
              value={result.side_effects}
              icon="💬"
            />
            <ResultCard label="Storage" value={result.storage} icon="🌡️" />
          </>
        )}

        {/* Warning */}
        {!!result.warnings && (
          <>
            <Text style={styles.sectionHeader}>WARNING</Text>
            <ResultCard
              label="Important"
              value={result.warnings}
              icon="⚠️"
              isWarning
            />
          </>
        )}

        {/* English spoken summary */}
        <View style={styles.englishBox}>
          <Text style={styles.englishLabel}>English Summary</Text>
          <Text style={styles.englishText}>
            {result.spoken_summary_english || result.simple_summary_english}
          </Text>
        </View>

        <TouchableOpacity style={styles.resetBtn} onPress={resetToHome}>
          <Text style={styles.resetBtnText}>Scan Another Label</Text>
        </TouchableOpacity>
      </ScrollView>
    );
  }

  // Home
  return (
    <View style={styles.center}>
      <Text style={styles.appTitle}>💊 BharatLens</Text>
      <Text style={styles.appSubtitle}>
        Scan any medicine label{"\n"}Hear it explained in Telugu
      </Text>

      {!!errorMsg && (
        <View style={styles.errorBox}>
          <Text style={styles.errorText}>{errorMsg}</Text>
        </View>
      )}

      <TouchableOpacity style={styles.primaryBtn} onPress={openCamera}>
        <Text style={styles.primaryBtnText}>📷 Scan Medicine Label</Text>
      </TouchableOpacity>

      <TouchableOpacity style={styles.secondaryBtn} onPress={pickFromGallery}>
        <Text style={styles.secondaryBtnText}>🖼️ Choose from Gallery</Text>
      </TouchableOpacity>

      <Text style={styles.hint}>
        Make sure your backend is running and you're on the same WiFi
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  // Shared
  center: {
    flex: 1,
    backgroundColor: "#0F1923",
    justifyContent: "center",
    alignItems: "center",
    padding: 24,
  },
  scroll: { flex: 1, backgroundColor: "#0F1923" },
  scrollContent: { padding: 20, paddingBottom: 48 },

  // Home
  appTitle: {
    fontSize: 34,
    fontWeight: "800",
    color: "#4CAF8D",
    marginBottom: 10,
  },
  appSubtitle: {
    fontSize: 16,
    color: "#8899AA",
    textAlign: "center",
    lineHeight: 24,
    marginBottom: 40,
  },
  primaryBtn: {
    backgroundColor: "#4CAF8D",
    borderRadius: 14,
    paddingVertical: 18,
    paddingHorizontal: 32,
    width: "100%",
    alignItems: "center",
    marginBottom: 14,
  },
  primaryBtnText: { color: "#fff", fontSize: 17, fontWeight: "700" },
  secondaryBtn: {
    backgroundColor: "#1E2D3D",
    borderRadius: 14,
    paddingVertical: 16,
    paddingHorizontal: 32,
    width: "100%",
    alignItems: "center",
    borderWidth: 1,
    borderColor: "#2E4055",
  },
  secondaryBtnText: { color: "#8899AA", fontSize: 16, fontWeight: "600" },
  hint: {
    color: "#445566",
    fontSize: 12,
    textAlign: "center",
    marginTop: 28,
    lineHeight: 18,
  },
  errorBox: {
    backgroundColor: "#2D1E1E",
    borderRadius: 10,
    padding: 12,
    marginBottom: 16,
    borderWidth: 1,
    borderColor: "#FF6B35",
    width: "100%",
  },
  errorText: { color: "#FFB8A0", fontSize: 13, lineHeight: 20 },

  // Loading
  loadingTitle: {
    color: "#fff",
    fontSize: 18,
    fontWeight: "600",
    marginTop: 20,
  },
  loadingSubtitle: { color: "#8899AA", fontSize: 13, marginTop: 8 },

  // Camera
  cameraOverlay: {
    flex: 1,
    justifyContent: "space-between",
    alignItems: "center",
    paddingTop: 80,
    paddingBottom: 50,
  },
  scanFrame: {
    width: 280,
    height: 170,
    borderWidth: 2,
    borderColor: "#4CAF8D",
    borderRadius: 12,
    backgroundColor: "transparent",
  },
  cameraHint: {
    color: "#fff",
    fontSize: 14,
    backgroundColor: "rgba(0,0,0,0.55)",
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 8,
  },
  cameraRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    width: "80%",
  },
  captureBtn: {
    width: 72,
    height: 72,
    borderRadius: 36,
    backgroundColor: "rgba(255,255,255,0.25)",
    justifyContent: "center",
    alignItems: "center",
    borderWidth: 3,
    borderColor: "#fff",
  },
  captureInner: {
    width: 54,
    height: 54,
    borderRadius: 27,
    backgroundColor: "#fff",
  },
  camTextBtn: { padding: 12 },
  camTextBtnLabel: { color: "#fff", fontSize: 15 },

  // Result
  pageTitle: {
    fontSize: 20,
    fontWeight: "700",
    color: "#fff",
    marginBottom: 14,
    marginTop: 4,
  },
  sectionHeader: {
    fontSize: 11,
    fontWeight: "700",
    color: "#445566",
    letterSpacing: 1.2,
    marginTop: 16,
    marginBottom: 8,
  },
  teluguBox: {
    backgroundColor: "#1A2E20",
    borderRadius: 14,
    padding: 18,
    marginBottom: 14,
    borderLeftWidth: 3,
    borderLeftColor: "#4CAF8D",
  },
  teluguLabel: {
    color: "#4CAF8D",
    fontSize: 12,
    fontWeight: "700",
    marginBottom: 8,
  },
  teluguText: { color: "#D4F0E2", fontSize: 17, lineHeight: 28 },
  audioBtnRow: {
    flexDirection: "row",
    gap: 10,
    marginBottom: 14,
  },
  audioBtn: {
    flex: 1,
    backgroundColor: "#1E2D3D",
    borderRadius: 14,
    paddingVertical: 16,
    alignItems: "center",
    borderWidth: 1.5,
    borderColor: "#4CAF8D",
  },
  audioBtnActive: {
    backgroundColor: "#4CAF8D",
  },
  audioBtnText: { color: "#fff", fontSize: 16, fontWeight: "700" },
  englishBox: {
    backgroundColor: "#1E2D3D",
    borderRadius: 12,
    padding: 14,
    marginBottom: 14,
    borderWidth: 1,
    borderColor: "#2E4055",
  },
  englishLabel: {
    color: "#8899AA",
    fontSize: 11,
    fontWeight: "700",
    marginBottom: 6,
    textTransform: "uppercase",
  },
  englishText: { color: "#8899AA", fontSize: 14, lineHeight: 22 },
  resetBtn: {
    backgroundColor: "#1E2D3D",
    borderRadius: 14,
    paddingVertical: 14,
    alignItems: "center",
    borderWidth: 1,
    borderColor: "#2E4055",
  },
  resetBtnText: { color: "#8899AA", fontSize: 15, fontWeight: "600" },
});
