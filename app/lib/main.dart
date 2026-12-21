// Ilma AI — Android অ্যাপ
// নিচের ভাসমান বারে চারটা ট্যাব: Home, Projects, History, Settings।
// Chat আর Code হোমের কার্ড থেকে আলাদা স্ক্রিনে খোলে।

import 'dart:ui' show ImageFilter;

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'app_state.dart';
import 'home_screen.dart';
import 'pages.dart';
import 'store.dart';
import 'theme.dart';
import 'widgets.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final store = Store();
  await store.init();
  final app = AppState(store);
  await app.init();
  runApp(IlmaApp(app: app));
}

class IlmaApp extends StatelessWidget {
  const IlmaApp({super.key, required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: app,
      builder: (context, _) {
        final light = app.theme == AppTheme.light;
        SystemChrome.setSystemUIOverlayStyle(
          light ? SystemUiOverlayStyle.dark : SystemUiOverlayStyle.light,
        );
        return MaterialApp(
          title: 'Ilma AI',
          debugShowCheckedModeBanner: false,
          navigatorKey: app.navigatorKey,
          theme: buildTheme(app.theme),
          home: Shell(app: app),
        );
      },
    );
  }
}

class Shell extends StatelessWidget {
  const Shell({super.key, required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    return CzBackground(
      child: Scaffold(
        extendBody: true,
        drawer: AppDrawer(app: app),
        body: IndexedStack(
          index: app.tab.index,
          children: [
            HomeScreen(app: app),
            ProjectsPage(app: app),
            HistoryPage(app: app),
            SettingsPage(app: app),
          ],
        ),
        bottomNavigationBar: FloatingNav(app: app),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// নিচের ভাসমান নেভিগেশন বার
// ---------------------------------------------------------------------------
class FloatingNav extends StatelessWidget {
  const FloatingNav({super.key, required this.app});

  final AppState app;

  static const _items = [
    (AppTab.home, Icons.home_rounded, Icons.home_outlined, 'Home'),
    (AppTab.projects, Icons.folder_rounded, Icons.folder_outlined, 'Projects'),
    (AppTab.history, Icons.history_rounded, Icons.history_rounded, 'History'),
    (
      AppTab.settings,
      Icons.settings_rounded,
      Icons.settings_outlined,
      'Settings',
    ),
  ];

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return SafeArea(
      top: false,
      minimum: const EdgeInsets.only(bottom: 8),
      child: Container(
        height: 76,
        margin: const EdgeInsets.fromLTRB(12, 0, 12, 4),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(30),
          boxShadow: [
            ...c.glow,
            BoxShadow(
              color: Colors.black.withAlpha(c.isLight ? 20 : 90),
              blurRadius: 24,
              offset: const Offset(0, 8),
            ),
          ],
        ),
        // পেছনের লেখা ঝাপসা করে দেখানো (frosted glass)
        child: ClipRRect(
          borderRadius: BorderRadius.circular(30),
          child: BackdropFilter(
            filter: ImageFilter.blur(sigmaX: 18, sigmaY: 18),
            child: Container(
              padding: const EdgeInsets.all(7),
              decoration: BoxDecoration(
                color: c.navBg,
                borderRadius: BorderRadius.circular(30),
                border: Border.all(color: c.borderStrong),
              ),
              child: Row(
                children: [
                  for (final (tab, active, inactive, label) in _items)
                    Expanded(
                      child: Semantics(
                        selected: app.tab == tab,
                        button: true,
                        label: label,
                        child: GestureDetector(
                          behavior: HitTestBehavior.opaque,
                          onTap: () {
                            HapticFeedback.selectionClick();
                            app.goTo(tab);
                          },
                          child: AnimatedContainer(
                            duration: const Duration(milliseconds: 220),
                            curve: Curves.easeOut,
                            margin: const EdgeInsets.symmetric(horizontal: 3),
                            decoration: BoxDecoration(
                              gradient: app.tab == tab
                                  ? const LinearGradient(
                                      begin: Alignment.topCenter,
                                      end: Alignment.bottomCenter,
                                      colors: [
                                        Color(0xFF7C3AED),
                                        Color(0xFF5B21B6),
                                      ],
                                    )
                                  : null,
                              borderRadius: BorderRadius.circular(20),
                              border: app.tab == tab
                                  ? Border.all(color: const Color(0x99C4B5FD))
                                  : null,
                              boxShadow: app.tab == tab
                                  ? [
                                      const BoxShadow(
                                        color: Color(0x997C3AED),
                                        blurRadius: 18,
                                        spreadRadius: -4,
                                        offset: Offset(0, 6),
                                      ),
                                    ]
                                  : null,
                            ),
                            // ছোট ফোনে বা বড় ফন্টে লেখা কেটে না যায়
                            child: FittedBox(
                              fit: BoxFit.scaleDown,
                              child: Column(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  app.tab == tab
                                      ? ShaderMask(
                                          blendMode: BlendMode.srcIn,
                                          shaderCallback: (r) =>
                                              const LinearGradient(
                                                colors: [
                                                  Color(0xFFFFFFFF),
                                                  Color(0xFFE9D5FF),
                                                ],
                                              ).createShader(r),
                                          child: Icon(
                                            active,
                                            size: 26,
                                            color: Colors.white,
                                          ),
                                        )
                                      : Icon(
                                          inactive,
                                          size: 25,
                                          color: c.text.withAlpha(
                                            c.isLight ? 170 : 210,
                                          ),
                                        ),
                                  const SizedBox(height: 3),
                                  Text(
                                    label,
                                    style: TextStyle(
                                      fontSize: 12,
                                      fontWeight: app.tab == tab
                                          ? FontWeight.w700
                                          : FontWeight.w500,
                                      color: app.tab == tab
                                          ? Colors.white
                                          : c.text.withAlpha(
                                              c.isLight ? 170 : 210,
                                            ),
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// বাঁ দিকের মেনু (হোমের ☰ বোতাম)
// ---------------------------------------------------------------------------
class AppDrawer extends StatelessWidget {
  const AppDrawer({super.key, required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    void go(VoidCallback f) {
      Navigator.pop(context);
      f();
    }

    Widget item(
      IconData icon,
      String label,
      VoidCallback onTap, {
      bool active = false,
      Color? color,
    }) => Padding(
      padding: const EdgeInsets.only(bottom: 4),
      child: Container(
        decoration: BoxDecoration(
          gradient: active ? c.accentGrad : null,
          borderRadius: BorderRadius.circular(14),
          boxShadow: active
              ? [
                  BoxShadow(
                    color: c.accent.withAlpha(110),
                    blurRadius: 16,
                    spreadRadius: -6,
                  ),
                ]
              : null,
        ),
        child: ListTile(
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
          ),
          leading: Icon(
            icon,
            color: active ? Colors.white : (color ?? c.muted),
          ),
          title: Text(
            label,
            style: TextStyle(
              color: active ? Colors.white : c.text,
              fontWeight: active ? FontWeight.w700 : FontWeight.w500,
            ),
          ),
          onTap: onTap,
        ),
      ),
    );

    return Drawer(
      backgroundColor: c.isLight ? Colors.white : const Color(0xFF0D0928),
      child: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            const Padding(
              padding: EdgeInsets.only(bottom: 20, top: 4),
              child: BrandMark(size: 42),
            ),
            item(
              Icons.home_rounded,
              'Home',
              () => go(() => app.goTo(AppTab.home)),
              active: app.tab == AppTab.home,
            ),
            item(
              Icons.chat_bubble_outline_rounded,
              'Ilma Chat',
              () => go(() => app.openChat('chat')),
              color: const Color(0xFFC084FC),
            ),
            item(
              Icons.code_rounded,
              'Ilma Code',
              () => go(() => app.openChat('code')),
              color: const Color(0xFF60A5FA),
            ),
            item(
              Icons.folder_outlined,
              'Projects',
              () => go(() => app.goTo(AppTab.projects)),
              active: app.tab == AppTab.projects,
            ),
            item(
              Icons.history_rounded,
              'History',
              () => go(() => app.goTo(AppTab.history)),
              active: app.tab == AppTab.history,
            ),
            item(
              Icons.settings_outlined,
              'Settings',
              () => go(() => app.goTo(AppTab.settings)),
              active: app.tab == AppTab.settings,
            ),
            Divider(height: 28, color: c.border),
            item(
              app.hasAlert
                  ? Icons.notifications_active_outlined
                  : Icons.notifications_none_rounded,
              'Notifications',
              () => go(() => showNotifications(app)),
              color: app.hasAlert ? CzColors.warn : null,
            ),
            const SizedBox(height: 10),
            Text(
              '  Theme',
              style: TextStyle(color: c.muted, fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                for (final (t, icon, label) in const [
                  (AppTheme.neo, Icons.auto_awesome_outlined, 'Neo'),
                  (AppTheme.dark, Icons.dark_mode_outlined, 'Dark'),
                  (AppTheme.light, Icons.light_mode_outlined, 'Light'),
                ]) ...[
                  Expanded(
                    child: GestureDetector(
                      onTap: () => app.setTheme(t),
                      child: Semantics(
                        selected: app.theme == t,
                        button: true,
                        label: '$label theme',
                        child: AnimatedContainer(
                          duration: const Duration(milliseconds: 180),
                          padding: const EdgeInsets.symmetric(vertical: 10),
                          decoration: BoxDecoration(
                            gradient: app.theme == t ? c.accentGrad : null,
                            color: app.theme == t ? null : c.panel2,
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(
                              color: app.theme == t
                                  ? Colors.transparent
                                  : c.border,
                            ),
                          ),
                          child: Column(
                            children: [
                              Icon(
                                icon,
                                size: 20,
                                color: app.theme == t ? Colors.white : c.muted,
                              ),
                              const SizedBox(height: 2),
                              Text(
                                label,
                                style: TextStyle(
                                  fontSize: 12,
                                  fontWeight: FontWeight.w600,
                                  color: app.theme == t
                                      ? Colors.white
                                      : c.muted,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ),
                  if (t != AppTheme.light) const SizedBox(width: 8),
                ],
              ],
            ),
            const SizedBox(height: 20),
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: c.panel2,
                borderRadius: BorderRadius.circular(18),
                border: Border.all(color: c.border),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Row(
                    children: [
                      CrownIcon(size: 22),
                      SizedBox(width: 8),
                      Text(
                        'Free Plan',
                        style: TextStyle(
                          color: CzColors.gold,
                          fontWeight: FontWeight.w700,
                          fontSize: 16,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Text(
                    'Every model and feature is unlocked for you.',
                    style: TextStyle(color: c.muted),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

void showNotifications(AppState app) {
  final context = app.navigatorKey.currentContext;
  if (context == null) return;
  final c = context.cz;
  showModalBottomSheet<void>(
    context: context,
    showDragHandle: true,
    builder: (_) => SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Notifications',
              style: TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.w700,
                color: c.text,
              ),
            ),
            const SizedBox(height: 8),
            for (final n in app.notifications)
              ListTile(
                contentPadding: EdgeInsets.zero,
                leading: Container(
                  width: 38,
                  height: 38,
                  decoration: BoxDecoration(
                    color: n.color.withAlpha(36),
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Icon(n.icon, color: n.color, size: 20),
                ),
                title: Text(
                  n.title,
                  style: TextStyle(fontWeight: FontWeight.w600, color: c.text),
                ),
                subtitle: Text(n.detail, style: TextStyle(color: c.muted)),
              ),
          ],
        ),
      ),
    ),
  );
}
