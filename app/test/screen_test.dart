import 'package:ilma_ai/app_state.dart';
import 'package:ilma_ai/main.dart';
import 'package:ilma_ai/store.dart';
import 'package:ilma_ai/theme.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

Future<AppState> _app() async {
  SharedPreferences.setMockInitialValues({'codyzen.name': 'Said'});
  final store = Store();
  await store.init();
  final app = AppState(store);
  await app.init();
  return app;
}

void main() {
  for (final theme in AppTheme.values) {
    testWidgets(
      'ফোনের মাপে হোম, ট্যাব আর Chat স্ক্রিন ঠিকমতো আঁকা হয় (${theme.name})',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 3, 844 * 3);
        tester.view.devicePixelRatio = 3;
        addTearDown(tester.view.reset);

        final app = await _app();
        app.setTheme(theme);
        await tester.pumpWidget(IlmaApp(app: app));
        await tester.pump(const Duration(milliseconds: 200));

        expect(find.text('Welcome Back,'), findsOneWidget);
        expect(find.text('Said 👋'), findsOneWidget);
        expect(find.text('Ilma Chat'), findsOneWidget);

        await tester.tap(find.text('Projects'));
        await tester.pump(const Duration(milliseconds: 300));
        expect(find.text('No projects yet'), findsOneWidget);

        await tester.tap(find.text('History'));
        await tester.pump(const Duration(milliseconds: 300));
        expect(find.text('No conversations yet.'), findsOneWidget);

        await tester.tap(find.text('Settings'));
        await tester.pump(const Duration(milliseconds: 300));
        expect(find.text('Make Ilma AI yours.'), findsOneWidget);

        await tester.tap(find.text('Home'));
        await tester.pump(const Duration(milliseconds: 300));
        // কার্ডটা ভাসমান নেভিগেশন বারের নিচে না থাকে, তাই একটু ওপরে স্ক্রল
        await tester.drag(find.byType(ListView).first, const Offset(0, -320));
        await tester.pump(const Duration(milliseconds: 300));
        await tester.tap(find.text('Start Coding'));
        await tester.pump(const Duration(milliseconds: 500));
        await tester.pump(const Duration(milliseconds: 500));
        expect(find.text('What are we building?'), findsOneWidget);

        // স্ক্রিন সরিয়ে ফেলা, যাতে timer আর animation বন্ধ হয়
        await tester.pumpWidget(const SizedBox());
        app.dispose();
      },
    );
  }
}
