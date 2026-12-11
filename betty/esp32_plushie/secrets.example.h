// Copy this file to secrets.h (which Git ignores) and fill in your Wi-Fi.
// The ESP32-S3 only joins 2.4 GHz WPA2-Personal networks (a phone hotspot works;
// eduroam / Tufts_Secure enterprise logins do not).
#pragma once
#define WIFI_SSID "your-network"
#define WIFI_PASS "your-password"
#define OTA_PASS "pick-a-password"   // optional: enables flashing over Wi-Fi
// Optional second network (e.g. home): she joins whichever is in range.
#define WIFI_SSID2 "home-network"
#define WIFI_PASS2 "home-password"
