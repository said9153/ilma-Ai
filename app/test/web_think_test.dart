import 'package:flutter_test/flutter_test.dart';
import 'package:ilma_ai/api.dart';
import 'package:ilma_ai/message_view.dart';
import 'package:ilma_ai/theme.dart';
import 'package:material_ui/material_ui.dart';

void main() {
  test('stream-এর প্রতিটা লাইন ঠিক event হয়', () {
    expect((parseEvent({'delta': 'hi'}) as DeltaEvent).text, 'hi');
    expect((parseEvent({'thinking': 't'}) as ThinkingEvent).text, 't');
    final s = parseEvent({
      'status': {'kind': 'search', 'text': 'q'},
    }) as StatusEvent;
    expect([s.kind, s.text], ['search', 'q']);
    final src = parseEvent({
      'sources': [
        {'n': 1, 'title': 'A', 'url': 'https://a.com/'},
      ],
    }) as SourcesEvent;
    expect(src.sources.single.url, 'https://a.com/');
    expect(
      (parseEvent({'model': 'Ilma Flow'}) as ModelEvent).name,
      'Ilma Flow',
    );
    expect(parseEvent({'done': true}), isNull);
    expect(() => parseEvent({'error': 'boom'}), throwsA(isA<IlmaException>()));
  });

  test(
    'পুরনো সেভ করা মেসেজ (thinking/sources ছাড়া) পড়া যায়, নতুনটা ফিরে আসে',
    () {
      final old = ChatMessage.fromJson({'role': 'assistant', 'content': 'hi'});
      expect(old.thinking, isNull);
      expect(old.sources, isEmpty);
      final m = ChatMessage(role: 'assistant', content: 'x [1]')
        ..thinking = 'step'
        ..sources = [SourceRef(1, 'A', 'https://a.com/')];
      final back = ChatMessage.fromJson(m.toJson());
      expect(back.thinking, 'step');
      expect(back.sources.single.title, 'A');
    },
  );

  testWidgets('উত্তরে ভাবনা আর উৎস দেখায়', (tester) async {
    final m = ChatMessage(role: 'assistant', content: 'Use 0.165.0 [1]')
      ..thinking = 'PyPI says 0.165.0'
      ..sources = [
        SourceRef(1, 'fastapi · PyPI', 'https://pypi.org/project/fastapi/'),
      ];
    await tester.pumpWidget(
      MaterialApp(
        theme: buildTheme(AppTheme.dark),
        home: Scaffold(
          body: SingleChildScrollView(child: MessageView(message: m)),
        ),
      ),
    );
    expect(find.textContaining('Thinking'), findsOneWidget);
    expect(find.text('fastapi · PyPI'), findsOneWidget);
    expect(find.text('pypi.org'), findsOneWidget);
    expect(find.text('PyPI says 0.165.0'), findsNothing); // ভাঁজ করা
    await tester.tap(find.textContaining('Thinking'));
    await tester.pumpAndSettle();
    expect(find.text('PyPI says 0.165.0'), findsOneWidget);
  });

  testWidgets('উত্তর আসার আগে অগ্রগতি দেখায়', (tester) async {
    final m = ChatMessage(role: 'assistant', content: '')
      ..status = 'search: fastapi';
    await tester.pumpWidget(
      MaterialApp(
        theme: buildTheme(AppTheme.dark),
        home: Scaffold(body: MessageView(message: m, streaming: true)),
      ),
    );
    expect(find.textContaining('fastapi'), findsOneWidget);
  });
}
