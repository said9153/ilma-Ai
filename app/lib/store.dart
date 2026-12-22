// চ্যাট আর সেটিংস ফোনেই সেভ থাকে (shared_preferences)।

import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

import 'api.dart';

/// বিল্ডের সময় দেওয়া যায়:  flutter build apk --dart-define=ILMA_SERVER=https://your-domain.com
const defaultServer = String.fromEnvironment(
  'ILMA_SERVER',
  defaultValue: 'http://10.0.2.2:8000',
);

class Chat {
  Chat({
    required this.id,
    required this.title,
    this.mode = 'chat',
    int? updatedAt,
    List<ChatMessage>? messages,
  }) : updatedAt = updatedAt ?? DateTime.now().millisecondsSinceEpoch,
       messages = messages ?? [];

  final String id;
  String title;
  final String mode; // chat অথবা code
  int updatedAt; // শেষ কবে কথা হয়েছে (milliseconds)
  final List<ChatMessage> messages;

  void touch() => updatedAt = DateTime.now().millisecondsSinceEpoch;

  Map<String, dynamic> toJson() => {
    'id': id,
    'title': title,
    'mode': mode,
    'updatedAt': updatedAt,
    'messages': messages.map((m) => m.toJson()).toList(),
  };

  factory Chat.fromJson(Map<String, dynamic> j) => Chat(
    id: j['id'] as String,
    title: j['title'] as String,
    mode: j['mode'] == 'code' ? 'code' : 'chat',
    updatedAt: (j['updatedAt'] as num?)?.toInt() ?? 0,
    messages: (j['messages'] as List)
        .map((m) => ChatMessage.fromJson(m as Map<String, dynamic>))
        .toList(),
  );
}

class Store {
  // 'codyzen.' নামটা ইচ্ছা করে রাখা: বদলালে আগে সেভ করা চ্যাট আর সেটিং হারিয়ে যাবে।
  static const _chatsKey = 'codyzen.chats.v1';
  static const _serverKey = 'codyzen.server';
  static const _modelKey = 'codyzen.model';
  static const _modeKey = 'codyzen.mode';
  static const _themeKey = 'codyzen.theme';
  static const _nameKey = 'codyzen.name';
  static const _webKey = 'codyzen.web';
  static const _thinkKey = 'codyzen.think';

  late SharedPreferences _prefs;

  Future<void> init() async => _prefs = await SharedPreferences.getInstance();

  String get server => _prefs.getString(_serverKey) ?? defaultServer;
  Future<void> setServer(String url) =>
      _prefs.setString(_serverKey, url.trim());

  String? get model => _prefs.getString(_modelKey);
  Future<void> setModel(String id) => _prefs.setString(_modelKey, id);

  String get mode => _prefs.getString(_modeKey) == 'code' ? 'code' : 'chat';
  Future<void> setMode(String m) => _prefs.setString(_modeKey, m);

  String? get theme => _prefs.getString(_themeKey);
  Future<void> setTheme(String t) => _prefs.setString(_themeKey, t);

  bool get web => _prefs.getBool(_webKey) ?? false;
  Future<void> setWeb(bool on) => _prefs.setBool(_webKey, on);

  bool get think => _prefs.getBool(_thinkKey) ?? false;
  Future<void> setThink(bool on) => _prefs.setBool(_thinkKey, on);

  String get name => _prefs.getString(_nameKey) ?? '';
  Future<void> setName(String n) => _prefs.setString(_nameKey, n.trim());

  List<Chat> loadChats() {
    final raw = _prefs.getString(_chatsKey);
    if (raw == null) return [];
    try {
      return (jsonDecode(raw) as List)
          .map((c) => Chat.fromJson(c as Map<String, dynamic>))
          .toList();
    } catch (_) {
      return [];
    }
  }

  Future<void> saveChats(List<Chat> chats) => _prefs.setString(
    _chatsKey,
    jsonEncode(chats.take(200).map((c) => c.toJson()).toList()),
  );
}
