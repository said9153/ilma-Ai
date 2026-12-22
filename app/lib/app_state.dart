// Ilma AI — পুরো অ্যাপের অবস্থা এক জায়গায়: চ্যাট, মডেল, সার্ভার, থিম, নাম, কোন ট্যাব খোলা।

import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'chat_screen.dart';
import 'project.dart';
import 'store.dart';
import 'theme.dart';

/// নিচের ট্যাব: Home, Projects, History, Settings
/// (Chat আর Code হোমের কার্ড থেকে আলাদা স্ক্রিনে খোলে)
enum AppTab { home, projects, history, settings }

class AppState extends ChangeNotifier {
  AppState(this.store);

  final Store store;
  late List<Chat> chats;
  late IlmaApi api;
  late AppTheme theme;
  late String name;

  List<ModelInfo> models = [];
  String? selectedModel;
  bool plansEnabled = false;
  bool webEnabled = false; // সার্ভারে web search আছে কি না
  bool useWeb = false; // 🌐 বোতাম চালু
  bool useThink = false; // 🧠 বোতাম চালু
  HealthStatus? health;
  AppTab tab = AppTab.home;
  Timer? _timer;

  /// কোনো স্ক্রিন খোলার জন্য (context ছাড়াই)
  final navigatorKey = GlobalKey<NavigatorState>();

  Future<void> init() async {
    chats = store.loadChats()
      ..sort((a, b) => b.updatedAt.compareTo(a.updatedAt));
    api = IlmaApi(store.server);
    theme = themeFromName(store.theme);
    name = store.name;
    selectedModel = store.model;
    useWeb = store.web;
    useThink = store.think;
    refresh();
    _timer = Timer.periodic(const Duration(seconds: 30), (_) => refresh());
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  String get displayName => name.isEmpty ? 'Guest' : name;

  // --- সার্ভার ---------------------------------------------------------------
  Future<void> refresh() async {
    final results = await Future.wait([api.health(), api.models()]);
    health = results[0] as HealthStatus;
    final list = results[1] as ModelList?;
    if (list != null) {
      models = list.models;
      plansEnabled = list.plansEnabled;
      webEnabled = list.webEnabled;
      final chosen = models.where((m) => m.id == selectedModel).firstOrNull;
      if (chosen == null || chosen.status == 'off') {
        selectedModel = list.defaultId;
      }
    }
    notifyListeners();
  }

  Future<void> setServer(String url) async {
    await store.setServer(url);
    api = IlmaApi(store.server);
    health = null;
    models = [];
    notifyListeners();
    await refresh();
  }

  ModelInfo? get currentModel =>
      models.where((m) => m.id == selectedModel).firstOrNull;

  void setWeb(bool on) {
    useWeb = on;
    store.setWeb(on);
    notifyListeners();
  }

  void setThink(bool on) {
    useThink = on;
    store.setThink(on);
    notifyListeners();
  }

  void selectModel(String id) {
    selectedModel = id;
    store.setModel(id);
    notifyListeners();
  }

  // --- থিম আর নাম ------------------------------------------------------------
  void setTheme(AppTheme t) {
    theme = t;
    store.setTheme(t.name);
    notifyListeners();
  }

  void setName(String n) {
    name = n.trim();
    store.setName(name);
    notifyListeners();
  }

  // --- নেভিগেশন ---------------------------------------------------------------
  void goTo(AppTab t) {
    tab = t;
    notifyListeners();
  }

  /// Chat বা Code স্ক্রিন খোলা — chatId দিলে সেই চ্যাট, prompt দিলে সাথে সাথে পাঠানো
  void openChat(String mode, [String? chatId, String? prompt]) {
    navigatorKey.currentState?.push(
      MaterialPageRoute<void>(
        builder: (_) =>
            ChatScreen(app: this, mode: mode, chatId: chatId, prompt: prompt),
      ),
    );
  }

  // --- চ্যাট -----------------------------------------------------------------
  Future<void> saveChats() async {
    chats.sort((a, b) => b.updatedAt.compareTo(a.updatedAt));
    await store.saveChats(chats);
    notifyListeners();
  }

  Future<void> deleteChat(Chat c) async {
    chats.remove(c);
    await saveChats();
  }

  Future<void> deleteAll() async {
    chats.clear();
    await saveChats();
  }

  bool hasFiles(Chat c) => c.messages.any(
    (m) =>
        m.role == 'assistant' && !m.error && parseFiles(m.content).isNotEmpty,
  );

  List<Chat> get projects =>
      chats.where((c) => c.mode == 'code' && hasFiles(c)).toList();

  static bool _isToday(int ts) {
    final d = DateTime.fromMillisecondsSinceEpoch(ts);
    final n = DateTime.now();
    return d.year == n.year && d.month == n.month && d.day == n.day;
  }

  int get messagesToday => chats
      .expand((c) => c.messages)
      .where((m) => m.role == 'user' && _isToday(m.ts))
      .length;

  int get codeSessionsToday =>
      chats.where((c) => c.mode == 'code' && _isToday(c.updatedAt)).length;

  // --- নোটিফিকেশন ------------------------------------------------------------
  List<({IconData icon, Color color, String title, String detail})>
  get notifications {
    final out = <({IconData icon, Color color, String title, String detail})>[];
    final h = health;
    if (h == null || h.status == 'error') {
      out.add((
        icon: Icons.cloud_off_rounded,
        color: CzColors.err,
        title: 'Server offline',
        detail: "Ilma AI can't reach its model server right now.",
      ));
    } else if (h.status == 'ok') {
      out.add((
        icon: Icons.check_circle_rounded,
        color: CzColors.ok,
        title: 'Ilma AI is online',
        detail: '${h.model} is ready to help.',
      ));
    }
    for (final m in models.where((m) => m.status == 'downloading')) {
      out.add((
        icon: Icons.downloading_rounded,
        color: CzColors.warn,
        title: '${m.name} is getting ready',
        detail: m.detail,
      ));
    }
    out.add((
      icon: Icons.auto_awesome_rounded,
      color: const Color(0xFFB9A2FF),
      title: 'Everything is free',
      detail: 'All models and features are unlocked for you.',
    ));
    return out;
  }

  bool get hasAlert =>
      health == null ||
      health!.status == 'error' ||
      models.any((m) => m.status == 'downloading');
}

String timeAgo(int ts) {
  if (ts <= 0) return 'earlier';
  final s = (DateTime.now().millisecondsSinceEpoch - ts) ~/ 1000;
  if (s < 60) return 'just now';
  if (s < 3600) return '${s ~/ 60}m ago';
  if (s < 86400) return '${s ~/ 3600}h ago';
  if (s < 86400 * 7) return '${s ~/ 86400}d ago';
  final d = DateTime.fromMillisecondsSinceEpoch(ts);
  return '${d.day}/${d.month}/${d.year}';
}

/// মডেলের ইংরেজি পরিচয় (website-এর MODEL_INFO-এর মতো)
const modelInfo = {
  'spark': (
    icon: Icons.bolt_rounded,
    title: 'Fast & Helpful',
    blurb: 'Great for quick answers.',
    tint: Color(0xFF3B82F6),
    g1: Color(0xFFFDE047),
    g2: Color(0xFFF59E0B),
  ),
  'flow': (
    icon: Icons.psychology_rounded,
    title: 'Smart & Powerful',
    blurb: 'Perfect for deep study.',
    tint: Color(0xFFA855F7),
    g1: Color(0xFFF0ABFC),
    g2: Color(0xFFA855F7),
  ),
  'summit': (
    icon: Icons.diamond_rounded,
    title: 'Ultra Intelligence',
    blurb: 'For complex problems.',
    tint: Color(0xFF22D3EE),
    g1: Color(0xFF67E8F9),
    g2: Color(0xFF3B82F6),
  ),
};
