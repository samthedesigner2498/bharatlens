// ─── IMPORTANT ────────────────────────────────────────────────────────────────
// Replace the IP below with your computer's local WiFi IP.
// Find it:  Windows → open CMD → type ipconfig → look for IPv4 Address
//           Mac     → System Settings → Network → WiFi → IP Address
//           Linux   → hostname -I
//
// Your phone and computer must be on the SAME WiFi network.
// ──────────────────────────────────────────────────────────────────────────────
const BASE_URL = "http://192.168.29.222:8000"; // <-- CHANGE THIS

export async function scanMedicineLabel(imageUri) {
  const formData = new FormData();
  formData.append("image", {
    uri: imageUri,
    type: "image/jpeg",
    name: "scan.jpg",
  });

  const response = await fetch(`${BASE_URL}/scan-label`, {
    method: "POST",
    body: formData,
    headers: { "Content-Type": "multipart/form-data" },
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Server error. Is the backend running?");
  }

  return data;
}

export async function checkHealth() {
  try {
    const response = await fetch(`${BASE_URL}/health`, { timeout: 5000 });
    return response.ok;
  } catch {
    return false;
  }
}
