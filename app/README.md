# Ilma AI — Android অ্যাপ

Flutter দিয়ে বানানো। APK বানানো আর install করার নিয়ম মূল `README.md`-এর "Android অ্যাপ (APK)" অংশে আছে।

তিনটা থিম আছে: **Neo Dark** (ডিফল্ট), **Dark** আর **Light**। বাঁ দিকের মেনু (☰) বা Settings থেকে বদলানো যায়।

| ফাইল | কাজ |
|---|---|
| `lib/main.dart` | অ্যাপের কাঠামো: নিচের ভাসমান বার (Home, Projects, History, Settings) আর বাঁ দিকের মেনু |
| `lib/home_screen.dart` | হোম: 3D লোগো, "Ask anything" বার, Chat আর Code কার্ড, মডেল, সাম্প্রতিক কাজ |
| `lib/chat_screen.dart` | Chat আর Code স্ক্রিন, মডেল বেছে নেওয়া, প্রজেক্ট কার্ড |
| `lib/pages.dart` | Projects, History আর Settings |
| `lib/app_state.dart` | পুরো অ্যাপের অবস্থা: চ্যাট, মডেল, সার্ভার, থিম |
| `lib/theme.dart` | তিনটা থিমের রং |
| `lib/widgets.dart` | কার্ড, বোতাম, চকচকে আইকন, মুকুট, ব্যাজ |
| `lib/api.dart` | সার্ভারের সাথে কথা বলা (streaming) |
| `lib/store.dart` | ফোনে সেভ রাখা: চ্যাট, সার্ভারের ঠিকানা, থিম, নাম |
| `lib/message_view.dart` | মেসেজ আর কোড ব্লক দেখানো |
| `lib/project.dart` | উত্তর থেকে প্রজেক্টের ফাইল বের করা আর চালানোর HTML বানানো |
| `lib/preview_screen.dart` | গেম বা প্রজেক্ট অ্যাপের ভেতরেই চালানো |
| `assets/` | 3D লোগো, হিরো ছবি, আর Chat ও Code-এর 3D আইকন |
